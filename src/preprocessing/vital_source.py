"""Capped extraction and private replay of ICU vital sign chart events."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Iterator

import pyarrow as pa
import pyarrow.parquet as pq
from google.cloud import bigquery
from google.cloud.bigquery.table import RowIterator

from ..utils import Config, ExperimentLogger, MIMICDatabase
from ..utils.database import QueryLimitError
from ..utils.storage import write_parquet
from .cohort import CohortError

Query = tuple[str, list[Any]]
SOURCE_FIELDS = ("stay_id", "itemid", "charttime", "storetime", "valuenum")


def vital_query(
    config: Config, candidates: Query, treatments: Query, body: str
) -> Query:
    """Join the cohort queries to chart events using one shared landmark parameter."""
    params = {}
    for param in candidates[1] + treatments[1]:
        if (
            param.name in params
            and params[param.name].to_api_repr() != param.to_api_repr()
        ):
            raise CohortError("Inconsistent cohort query parameters.")
        params[param.name] = param
    ids = [
        item
        for group in config.get("features.vital_sign_itemids").values()
        for item in group
    ]
    params["vital_ids"] = bigquery.ArrayQueryParameter("vital_ids", "INT64", ids)
    sql = (
        f"WITH candidates AS (\n{candidates[0]}\n),\n"
        f"treatments AS (\n{treatments[0]}\n)\n{body}"
    )
    return sql, list(params.values())


def vital_events_path(config: Config) -> Path:
    """Locate the private timestamped source for this prediction horizon."""
    landmark = config.get("experiment.primary_landmark")
    return Path(config.get("paths.data_dir")) / f"vital_events_{landmark}h.parquet"


def _provenance(config: Config) -> bytes:
    settings = {
        "build": config.expected_derived_build(),
        "datasets": config.get("database.datasets"),
        "landmark": config.get("experiment.primary_landmark"),
        "itemids": config.get("features.vital_sign_itemids"),
    }
    return json.dumps(settings, sort_keys=True).encode()


def vital_batches(config: Config) -> Iterator[pa.RecordBatch]:
    """Read a completed private download with matching release, horizon and IDs."""
    path = vital_events_path(config)
    if not path.is_file():
        raise CohortError("No private vital events found. Run --extract-vitals first.")
    with pq.ParquetFile(path) as source:
        metadata = source.schema_arrow.metadata or {}
        if (
            metadata.get(b"vital_source") != _provenance(config)
            or metadata.get(b"source_rows") != str(source.metadata.num_rows).encode()
            or tuple(source.schema_arrow.names) != SOURCE_FIELDS
        ):
            raise CohortError(
                "Vital event metadata differs from the configured source."
            )
        yield from source.iter_batches()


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
            "Vital sign download count or stay set differs. Previous file preserved."
        )


def _download(
    rows: RowIterator, config: Config, logger: ExperimentLogger, stays: set[int]
) -> None:
    total = rows.total_rows
    if not total:
        raise CohortError("No vital sign source rows returned.")
    logger.info(f"Downloading {total:,} vital sign source rows.")
    metadata = {
        b"vital_source": _provenance(config),
        b"source_rows": str(total).encode(),
    }

    def batches() -> Iterator[pa.RecordBatch]:
        received = 0
        next_percent = 10
        for batch in _checked_batches(rows.to_arrow_iterable(), total, stays):
            if tuple(batch.schema.names) != SOURCE_FIELDS:
                raise CohortError("Unexpected columns in the vital sign download.")
            received += batch.num_rows
            percent = 100 * received // total
            if percent >= next_percent:
                logger.info(f"Vital sign download {percent}% complete.")
                next_percent = percent + 10
            yield batch.replace_schema_metadata(metadata)

    write_parquet(
        batches(), vital_events_path(config), config.get("storage.parquet_compression")
    )
    logger.info("Saved the private source. Use --build-vitals for offline processing.")


def _previous_job(db: MIMICDatabase, query: Query, log: Path) -> Any:
    record = log.read_text(encoding="utf-8")
    caps = re.findall(r"Vital signs live cap ([\d,]+) bytes", record)
    if len(caps) != 1 or "Submitting capped SELECT" not in record:
        raise CohortError("Supply the original live vital sign extraction log.")
    start = datetime.fromisoformat(record[:19]).astimezone()
    jobs = [
        job
        for job in db.query_jobs_since(start)
        if (job.query or "").strip() == query[0].strip()
    ]
    if len(jobs) != 1:
        raise CohortError(
            "Expected a single matching vital sign job. No SQL submitted."
        )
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


def extract_vital_events(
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
        logger.info("Checking personal BigQuery job history without submitting SQL.")
        job = _previous_job(db, query, resume)
        logger.info("Verified the completed vital sign job.")
        if not live:
            return
        db.check_release()
        rows = db.query_results(job)
    else:
        cap = db.limit if budget is None else budget
        logger.info("Estimating the vital sign query, including index stay selection.")
        try:
            db.estimate(*query, job_limit=cap)
        except QueryLimitError:
            logger.info(
                "Review the estimate before setting a one-run --vitals-budget-gib."
            )
            raise
        if not live:
            logger.info("Dry run passed. No measurements downloaded.")
            return
        db.check_release()
        logger.info(f"Vital signs live cap {cap:,} bytes.")
        rows = db.execute_query(*query, job_limit=cap)
    _download(rows, db.config, logger, stays)
