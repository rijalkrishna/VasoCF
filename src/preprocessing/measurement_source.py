"""Capped extraction and private replay of ICU measurements."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Iterator

import pyarrow as pa
import pyarrow.parquet as pq
from google.cloud.bigquery.table import RowIterator

from ..utils import Config, ExperimentLogger, MIMICDatabase
from ..utils.database import QueryLimitError
from ..utils.storage import write_parquet
from .cohort import CohortError

Query = tuple[str, list[Any]]
BASE_FIELDS = ("stay_id", "itemid", "charttime", "storetime", "valuenum")


def measurement_query(
    candidates: Query, treatments: Query, body: str, extra: list[Any]
) -> Query:
    """Join the cohort queries to measurements using one shared landmark parameter."""
    params = {}
    for param in candidates[1] + treatments[1] + extra:
        if (
            param.name in params
            and params[param.name].to_api_repr() != param.to_api_repr()
        ):
            raise CohortError("Inconsistent cohort query parameters.")
        params[param.name] = param
    sql = (
        f"WITH candidates AS (\n{candidates[0]}\n),\n"
        f"treatments AS (\n{treatments[0]}\n)\n{body}"
    )
    return sql, list(params.values())


def _checked_batches(
    batches: Iterable[pa.RecordBatch], total: int, expected_stays: set[int]
) -> Iterator[pa.RecordBatch]:
    """Reject a partial download or different stay set before atomic replacement."""
    seen = set()
    received = 0
    for batch in batches:
        seen.update(batch.column("stay_id").unique().to_pylist())
        received += batch.num_rows
        yield batch
    if received != total or seen != expected_stays:
        raise CohortError(
            "Download count or stay set differs. Previous file preserved."
        )


def _previous_job(db: MIMICDatabase, query: Query, log: Path, label: str) -> Any:
    record = log.read_text(encoding="utf-8")
    caps = re.findall(rf"{re.escape(label)} live cap ([\d,]+) bytes", record)
    if len(caps) != 1 or "Submitting capped SELECT" not in record:
        raise CohortError("Supply the original live extraction log.")
    start = datetime.fromisoformat(record[:19]).astimezone()
    jobs = [
        job
        for job in db.query_jobs_since(start)
        if (job.query or "").strip() == query[0].strip()
    ]
    if len(jobs) != 1:
        raise CohortError("Expected a single matching job. No SQL submitted.")
    job = jobs[0]
    if (
        job.location != db.config.get("database.location")
        or job.maximum_bytes_billed != int(caps[0].replace(",", ""))
        or {p.name: p.to_api_repr() for p in job.query_parameters or []}
        != {p.name: p.to_api_repr() for p in query[1]}
        or job.error_result
        or job.state != "DONE"
    ):
        raise CohortError(
            "Prior job settings differ or job did not complete successfully."
        )
    return job


@dataclass(frozen=True)
class MeasurementSource:
    """Describe a private BigQuery extract and its replay contract."""

    stem: str
    label: str
    item_key: str
    fields: tuple[str, ...]
    extra_keys: tuple[str, ...] = ()

    @property
    def command(self) -> str:
        """Return the CLI and SQL name for this measurement source."""
        return self.stem if self.stem == "sofa" else f"{self.stem}s"

    def path(self, config: Config) -> Path:
        """Locate the timestamped source for the configured prediction horizon."""
        landmark = config.get("experiment.primary_landmark")
        return (
            Path(config.get("paths.data_dir"))
            / f"{self.stem}_events_{landmark}h.parquet"
        )

    def _provenance(self, config: Config) -> bytes:
        settings = {
            "build": config.expected_derived_build(),
            "datasets": config.get("database.datasets"),
            "landmark": config.get("experiment.primary_landmark"),
            "itemids": config.get(self.item_key),
        }
        if self.extra_keys:
            settings["selection"] = {key: config.get(key) for key in self.extra_keys}
        return json.dumps(settings, sort_keys=True).encode()

    def batches(self, config: Config) -> Iterator[pa.RecordBatch]:
        """Read a completed download after checking its schema and provenance."""
        path = self.path(config)
        if not path.is_file():
            raise CohortError(
                f"Missing private source. Run --extract-{self.command} first."
            )
        with pq.ParquetFile(path) as source:
            metadata = source.schema_arrow.metadata or {}
            if (
                metadata.get(f"{self.stem}_source".encode()) != self._provenance(config)
                or metadata.get(b"source_rows")
                != str(source.metadata.num_rows).encode()
                or tuple(source.schema_arrow.names) != self.fields
            ):
                raise CohortError(
                    "Source metadata or columns differ from the configured extract."
                )
            yield from source.iter_batches()

    def _download(
        self,
        rows: RowIterator,
        config: Config,
        logger: ExperimentLogger,
        stays: set[int],
    ) -> None:
        total = rows.total_rows
        if not total:
            raise CohortError("No source rows returned.")
        logger.info(f"Downloading {total:,} {self.stem} source rows.")
        metadata = {
            f"{self.stem}_source".encode(): self._provenance(config),
            b"source_rows": str(total).encode(),
        }

        def batches() -> Iterator[pa.RecordBatch]:
            received = 0
            next_percent = 10
            for batch in _checked_batches(rows.to_arrow_iterable(), total, stays):
                if tuple(batch.schema.names) != self.fields:
                    raise CohortError("Unexpected columns in the measurement download.")
                received += batch.num_rows
                percent = 100 * received // total
                if percent >= next_percent:
                    logger.info(f"{self.label} download {percent}% complete.")
                    next_percent = percent + 10
                yield batch.replace_schema_metadata(metadata)

        write_parquet(
            batches(), self.path(config), config.get("storage.parquet_compression")
        )
        logger.info(
            f"Saved the private source. Use --build-{self.command} to rebuild offline."
        )

    def extract(
        self,
        db: MIMICDatabase,
        query: Query,
        logger: ExperimentLogger,
        stays: set[int],
        live: bool,
        budget: int | None,
        resume: Path | None,
    ) -> None:
        """Estimate one SELECT, or reuse its completed results without resubmission.

        Args:
            db: Configured MIMIC access with a default byte cap.
            query: Composed source SQL and study parameters.
            logger: Aggregate progress and recovery log.
            stays: ICU stay keys from the verified local observation schedule.
            live: Permit a download and private output.
            budget: Optional single-job override in bytes for a new extraction.
            resume: Original live log for a metadata check or download retry.
        """
        if resume:
            logger.info(
                "Checking personal BigQuery job history without submitting SQL."
            )
            job = _previous_job(db, query, resume, self.label)
            logger.info("Verified the completed measurement job.")
            if not live:
                return
            db.check_release()
            rows = db.query_results(job)
        else:
            cap = db.limit if budget is None else budget
            logger.info(
                f"Estimating the {self.stem} query, including index stay selection."
            )
            try:
                db.estimate(*query, job_limit=cap)
            except QueryLimitError:
                logger.info(
                    f"Review the estimate before using --{self.command}-budget-gib."
                )
                raise
            if not live:
                logger.info("Dry run passed. No measurements downloaded.")
                return
            db.check_release()
            logger.info(f"{self.label} live cap {cap:,} bytes.")
            rows = db.execute_query(*query, job_limit=cap)
        self._download(rows, db.config, logger, stays)
