"""BigQuery access for MIMIC-IV using Application Default Credentials."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Iterable, Optional, Sequence

from .config import Config
from .logging_utils import ExperimentLogger


class QueryLimitError(ValueError):
    """A query cannot run within the configured scan limit."""


class ReleaseMismatchError(ValueError):
    """The derived dataset's metadata does not match the pinned release."""


class MIMICDatabase:
    """Run read-only GoogleSQL queries with a dry run and a per-job billing cap."""

    def __init__(self, config: Config, logger: ExperimentLogger) -> None:
        project = config.billing_project()
        from google.cloud import bigquery
        from google.cloud.bigquery.retry import DEFAULT_RETRY

        self.config = config
        self.logger = logger
        self.limit = config.get("database.maximum_bytes_billed")
        self.request_timeout = config.get("database.request_timeout_seconds")
        self.query_timeout = config.get("database.query_timeout_seconds")
        self.retry = DEFAULT_RETRY.with_timeout(self.request_timeout)
        self.client = bigquery.Client(
            project=project, location=config.get("database.location")
        )

    def table(self, name: str) -> str:
        """Resolve a configured logical table to a quoted BigQuery identifier."""
        if name not in self.config.access_check_tables():
            raise ValueError("Unconfigured MIMIC table.")
        alias, table = name.split(".")
        return f"`{self.config.dataset(alias)}.{table}`"

    def visible_tables(self, alias: str) -> set[str]:
        """List table names visible to this account without reading records."""
        dataset = self.config.dataset(alias)
        return {table.table_id for table in self.client.list_tables(dataset)}

    def read_sql(self, path: Path) -> str:
        """Resolve only allowlisted table placeholders in project SQL."""
        return re.sub(
            r"\{([a-z]+\.\w+)\}",
            lambda match: self.table(match[1]),
            path.read_text(encoding="utf-8"),
        )

    def estimate(
        self, sql: str, params: Sequence[Any] = (), *, job_limit: Optional[int] = None
    ) -> int:
        """Validate a single SELECT and estimate bytes without running it."""
        from google.cloud import bigquery

        limit = self.limit if job_limit is None else job_limit
        if type(limit) is not int or limit <= 0:
            raise QueryLimitError("A job requires a positive integer byte limit.")
        settings = bigquery.QueryJobConfig(
            use_legacy_sql=False,
            dry_run=True,
            use_query_cache=False,
            query_parameters=list(params),
        )
        job = self.client.query(
            sql, job_config=settings, timeout=self.request_timeout, retry=self.retry
        )
        if job.statement_type != "SELECT":
            raise ValueError("Only a single SELECT is allowed.")
        size = job.total_bytes_processed
        if type(size) is not int or size < 0:
            raise QueryLimitError("BigQuery did not provide a scan estimate.")
        self.logger.info(f"Estimated scan {size:,} bytes. Job cap {limit:,}.")
        if size > limit:
            raise QueryLimitError("Estimated scan exceeds maximum_bytes_billed.")
        return size

    def execute_query(
        self, sql: str, params: Sequence[Any] = (), *, job_limit: Optional[int] = None
    ) -> Iterable[Any]:
        """Return paged query results only after a successful cost check."""
        from google.cloud import bigquery

        limit = self.limit if job_limit is None else job_limit
        self.estimate(sql, params, job_limit=limit)
        settings = bigquery.QueryJobConfig(
            use_legacy_sql=False,
            use_query_cache=True,
            maximum_bytes_billed=limit,
            query_parameters=list(params),
        )
        self.logger.info("Submitting capped SELECT to BigQuery.")
        job = self.client.query(
            sql,
            job_config=settings,
            timeout=self.request_timeout,
            retry=self.retry,
            job_retry=None,
        )
        self.logger.info("BigQuery accepted the job. Waiting for results.")
        rows = self.query_results(job)
        if job.total_bytes_billed is not None:
            self.logger.info(
                f"BigQuery reported {job.total_bytes_billed:,} bytes billed."
            )
        return rows

    def query_jobs_since(self, start: datetime) -> Iterable[Any]:
        """List only this user's query job metadata in the configured project."""
        jobs = self.client.list_jobs(
            min_creation_time=start,
            all_users=False,
            timeout=self.request_timeout,
            retry=self.retry,
        )
        for job in jobs:
            if job.job_type == "query" and not job.dry_run:
                yield job

    def query_results(self, job: Any) -> Iterable[Any]:
        """Read a submitted job without automatically starting a replacement."""
        return job.result(timeout=self.query_timeout, retry=self.retry, job_retry=None)

    def check_table_read(self, name: str, dry_run: bool = False) -> bool:
        """Check the same columns in both modes and discard the private sample."""
        table = self.table(name)
        columns = self.config.get("database.access_check_tables")[name]
        fields = ", ".join(f"`{column}`" for column in columns)
        sql = f"SELECT {fields} FROM {table}"
        if name == "hosp.patients":
            sql += " LIMIT 1"
        elif name == "derived._metadata":
            sql += (
                " WHERE attribute IN ('mimic_version', 'mimic_code_version', "
                "'mimic_code_commit_hash')"
            )
        else:
            # Validate SELECT permissions and the schema without reading events.
            sql += " WHERE FALSE"
        if dry_run:
            self.estimate(sql)
            return True
        rows = self.execute_query(sql)
        if name == "derived._metadata":
            self._verify_release(rows)
        return name != "hosp.patients" or next(iter(rows), None) is not None

    def check_release(self) -> None:
        """Recheck only the derived build via tabledata.list, without a query job."""
        from google.cloud import bigquery

        rows = self.client.list_rows(
            f"{self.config.dataset('derived')}._metadata",
            selected_fields=[
                bigquery.SchemaField("attribute", "STRING"),
                bigquery.SchemaField("value", "STRING"),
            ],
        )
        self._verify_release(rows)

    def _verify_release(self, rows: Iterable[Any]) -> None:
        """Report only well-formed build identifiers, then enforce all three pins."""
        expected = self.config.expected_derived_build()
        metadata = {}
        for row in rows:
            key = row["attribute"]
            if key not in expected:
                continue
            if key in metadata:
                raise ReleaseMismatchError(f"Duplicate {key} in derived._metadata.")
            value = row["value"]
            metadata[key] = value.strip() if isinstance(value, str) else ""

        mismatches = []
        for key, pin in expected.items():
            value = metadata.get(key, "")
            is_hash = key == "mimic_code_commit_hash"
            pattern = r"[a-fA-F0-9]{40}" if is_hash else r"[vV]?[0-9]+(?:\.[0-9]+){1,2}"
            if not re.fullmatch(pattern, value):
                mismatches.append(f"{key} missing or invalid")
                continue
            self.logger.info(f"Derived build {key}={value}")
            if is_hash:
                matches = value.lower() == pin.lower()
            else:
                matches = value.lstrip("vV") == pin.lstrip("vV")
            if not matches:
                mismatches.append(f"{key} expected {pin}, received {value}")
        if mismatches:
            raise ReleaseMismatchError(". ".join(mismatches) + ".")

    def close(self) -> None:
        """Release the BigQuery client's HTTP resources."""
        self.client.close()

    def __enter__(self) -> MIMICDatabase:
        return self

    def __exit__(
        self,
        exc_type: Optional[type],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        self.close()
