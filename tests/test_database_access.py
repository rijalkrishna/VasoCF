"""Check BigQuery client behavior without constructing patient records."""

from pathlib import Path
from typing import Iterator, Optional
from unittest.mock import MagicMock, patch, sentinel

import pytest
from google.api_core.exceptions import Forbidden, NotFound
from google.auth.exceptions import DefaultCredentialsError
from google.cloud import bigquery

from src.check_database import check_access, main
from src.utils import Config, MIMICDatabase
from src.utils.database import QueryLimitError, ReleaseMismatchError

TEMPLATE = Path(__file__).resolve().parents[1] / "config_template.yaml"


@pytest.fixture
def config() -> Config:
    """Isolate job settings from the user’s billing account."""
    settings = Config(TEMPLATE)
    settings["database"]["bigquery_project"] = "example-project"
    return settings


@pytest.fixture
def client() -> Iterator[MagicMock]:
    """Replace only the network client, including credential discovery."""
    with patch.object(bigquery, "Client", autospec=True) as constructor:
        yield constructor.return_value


def _job(rows: tuple = ()) -> MagicMock:
    job = MagicMock(
        statement_type="SELECT", total_bytes_processed=0, total_bytes_billed=0
    )
    job.result.return_value = rows
    return job


def _metadata(config: Config) -> tuple:
    return (
        {
            "attribute": "mimic_version",
            "value": "v" + config.get("database.mimic_version"),
        },
        {
            "attribute": "mimic_code_version",
            "value": config.get("database.mimic_code_version").lstrip("v"),
        },
        {
            "attribute": "mimic_code_commit_hash",
            "value": config.get("database.mimic_code_commit"),
        },
    )


def test_live_checks_validate_columns_cap_jobs_and_discard_sample(
    config: Config, client: MagicMock
) -> None:
    """Each executed job must have an identical dry run and a server-side cap."""
    logger = MagicMock()
    tables = config.access_check_tables()
    assert len(tables) == 17
    responses = []
    for name in tables:
        rows = ()
        if name == "hosp.patients":
            rows = (sentinel.private_result,)
        elif name == "derived._metadata":
            rows = _metadata(config)
        responses.extend([_job(), _job(rows)])
    client.query.side_effect = responses
    assert check_access(config, logger)
    bigquery.Client.assert_called_once_with(project="example-project", location="US")
    client.close.assert_called_once()
    assert str(sentinel.private_result) not in str(logger.mock_calls)
    assert len(client.query.call_args_list) == 2 * len(tables)
    for index, name in enumerate(tables):
        dry = client.query.call_args_list[2 * index]
        live = client.query.call_args_list[2 * index + 1]
        assert dry.args == live.args
        sql = dry.args[0]
        alias, table = name.split(".")
        assert f"`{config.get('database.datasets')[alias]}.{table}`" in sql
        for column in config.get("database.access_check_tables")[name]:
            assert f"`{column}`" in sql
        if name == "hosp.patients":
            assert sql.endswith("LIMIT 1")
        elif name != "derived._metadata":
            assert sql.endswith("WHERE FALSE")
        estimate = dry.kwargs["job_config"]
        assert estimate.dry_run and not estimate.use_query_cache
        settings = live.kwargs["job_config"]
        assert not settings.dry_run and not settings.use_legacy_sql
        assert settings.maximum_bytes_billed == config.get(
            "database.maximum_bytes_billed"
        )
        responses[2 * index].result.assert_not_called()


def test_dry_run_continues_after_denial_without_fetching(
    config: Config, client: MagicMock
) -> None:
    """A permission failure must be visible without leaking provider details."""
    logger = MagicMock()
    job = _job()
    count = len(config.access_check_tables())
    client.query.side_effect = [Forbidden("private server detail")] + [job] * (
        count - 1
    )
    assert not check_access(config, logger, dry_run=True)
    assert client.query.call_count == count
    assert all(c.kwargs["job_config"].dry_run for c in client.query.call_args_list)
    job.result.assert_not_called()
    assert "hosp.patients failed (Forbidden)" in str(logger.mock_calls)
    assert "private server detail" not in str(logger.mock_calls)
    client.close.assert_called_once()


def test_partial_derived_access_reports_only_expected_names(
    config: Config, client: MagicMock
) -> None:
    """Identify missing and visible derived tables without counting either as passed."""
    job = _job()
    logger = MagicMock()
    client.query.side_effect = [
        (
            Forbidden("sensitive", errors=[{"reason": "accessDenied"}])
            if name == "derived.sofa"
            else NotFound("sensitive") if name == "derived.ventilation" else job
        )
        for name in config.access_check_tables()
    ]
    client.list_tables.return_value = [
        MagicMock(table_id="sofa"),
        MagicMock(table_id="unrelated_private_table"),
    ]
    assert not check_access(config, logger, dry_run=True)
    client.list_tables.assert_called_once_with("physionet-data.mimiciv_3_1_derived")
    assert all(c.kwargs["job_config"].dry_run for c in client.query.call_args_list)
    job.result.assert_not_called()
    messages = str(logger.mock_calls)
    assert "derived.sofa is listed" in messages
    assert "derived.ventilation is absent" in messages
    assert "accessDenied" in messages
    assert "Passed 15/17" in messages
    assert "unrelated_private_table" not in messages
    assert "sensitive" not in messages


def test_derived_denials_keep_all_six_failures(
    config: Config, client: MagicMock
) -> None:
    """A denied catalog must leave the original dry-run result intact."""
    logger = MagicMock()
    client.query.side_effect = [
        Forbidden("private") if name.startswith("derived.") else _job()
        for name in config.access_check_tables()
    ]
    client.list_tables.side_effect = Forbidden("private")
    assert not check_access(config, logger, dry_run=True)
    messages = str(logger.mock_calls)
    assert "Could not list derived tables (Forbidden)" in messages
    assert "Passed 11/17" in messages
    assert "private" not in messages
    assert all("mimiciv_3_1_" in c.args[0] for c in client.query.call_args_list)


def test_empty_sample_and_wrong_release(config: Config, client: MagicMock) -> None:
    """Neither an empty sample nor unverified upstream code counts as success."""
    db = MIMICDatabase(config, MagicMock())
    metadata = _metadata(config)
    metadata[-1]["value"] = "a" * 40
    client.query.side_effect = [_job(), _job(), _job(), _job(metadata), _job(), _job()]
    assert not db.check_table_read("hosp.patients")
    with pytest.raises(ReleaseMismatchError, match="commit"):
        db.check_table_read("derived._metadata")
    with pytest.raises(ReleaseMismatchError, match="mimic_version"):
        db.check_table_read("derived._metadata")


def test_live_access_distinct_from_release_match(
    config: Config, client: MagicMock
) -> None:
    """A readable dataset with a different build must still fail verification."""
    logger = MagicMock()
    metadata = _metadata(config)
    metadata[1]["value"] = "v9.8.7"
    metadata[2]["value"] = "a" * 40
    jobs = []
    for name in config.access_check_tables():
        rows = metadata if name == "derived._metadata" else (sentinel.private_result,)
        jobs.extend([_job(), _job(rows)])
    client.query.side_effect = jobs
    assert not check_access(config, logger)
    messages = str(logger.mock_calls)
    assert "SELECT succeeded on 17/17 tables" in messages
    assert "Passed 16/17 BigQuery live checks" in messages
    assert "mimic_code_version=v9.8.7" in messages
    assert "mimic_code_commit_hash=" + "a" * 40 in messages
    assert config.get("database.mimic_code_commit") in messages
    assert "private" not in messages.replace("private sample retrieved", "")


@pytest.mark.parametrize("match", [True, False])
def test_release_only_previews_metadata_without_querying_patients(
    config: Config, client: MagicMock, monkeypatch: pytest.MonkeyPatch, match: bool
) -> None:
    """The diagnostic must make just a table preview and preserve exit status."""
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "example-project")
    monkeypatch.setattr(
        "sys.argv", ["check_database", "--config", str(TEMPLATE), "--release-only"]
    )
    rows = _metadata(config)
    if not match:
        rows[1]["value"] = "untrusted text"
    client.list_rows.return_value = rows + ({"attribute": "other", "value": "secret"},)
    with patch("src.check_database.ExperimentLogger") as log:
        assert main() == (0 if match else 1)
        assert "secret" not in str(log.mock_calls)
        assert "untrusted text" not in str(log.mock_calls)
    client.query.assert_not_called()
    client.list_rows.assert_called_once()
    assert client.list_rows.call_args.args == (
        "physionet-data.mimiciv_3_1_derived._metadata",
    )
    client.close.assert_called_once()


@pytest.mark.parametrize("estimate", [None, -1, 101])
def test_unknown_or_excess_scan_blocks_execution(
    config: Config, client: MagicMock, estimate: Optional[int]
) -> None:
    """Unknown and excessive scan sizes must fail before any live query."""
    config["database"]["maximum_bytes_billed"] = 100
    job = _job()
    job.total_bytes_processed = estimate
    client.query.return_value = job
    with pytest.raises(QueryLimitError):
        MIMICDatabase(config, MagicMock()).execute_query("SELECT 1")
    client.query.assert_called_once()
    assert client.query.call_args.kwargs["job_config"].dry_run


@pytest.mark.parametrize("kind", ["DELETE", "SCRIPT", None])
def test_non_select_rejected(
    config: Config, client: MagicMock, kind: Optional[str]
) -> None:
    """Only a confirmed single SELECT can proceed."""
    job = _job()
    job.statement_type = kind
    client.query.return_value = job
    with pytest.raises(ValueError, match="SELECT"):
        MIMICDatabase(config, MagicMock()).execute_query("SELECT 1")
    client.query.assert_called_once()


@pytest.mark.parametrize("cap", [0, -1, True, "1"])
def test_invalid_limits(config: Config, cap: object) -> None:
    """Reject settings that would weaken the billing limit."""
    config["database"]["maximum_bytes_billed"] = cap
    with pytest.raises(ValueError, match="maximum_bytes_billed"):
        config.validate_config()


def test_validate_identifiers_and_required_checks(config: Config) -> None:
    """Configuration must not supply arbitrary SQL or omit the required tables."""
    tables = config.get("database.access_check_tables")
    tables["icu.icustays"].append("stay_id` FROM other")
    with pytest.raises(ValueError, match="columns"):
        config.validate_config()
    tables["icu.icustays"].pop()
    del tables["hosp.patients"]
    with pytest.raises(ValueError, match="patients"):
        config.validate_config()


def test_billing_project(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the data owner's project separate from the researcher's job project."""
    config["database"]["bigquery_project"] = ""
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "research-123")
    assert config.billing_project() == "research-123"
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "physionet-data")
    with pytest.raises(ValueError, match="job project"):
        config.billing_project()


def test_no_adc_is_actionable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The CLI must fail safely before submitting any query."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "research-123")
    monkeypatch.setattr("sys.argv", ["check_database", "--config", str(TEMPLATE)])
    with patch.object(
        bigquery, "Client", side_effect=DefaultCredentialsError("private")
    ):
        assert main() == 1
    log = next((tmp_path / "logs").glob("*.log")).read_text()
    assert "gcloud auth application-default login" in log
    assert "private" not in log


def test_audit_budget_enforces_server_limits(config: Config, client: MagicMock) -> None:
    """Check combined and per-job guards using only client settings and byte counts."""
    from src.preprocessing.sofa_audit import audit_limits

    default = config.get("database.maximum_bytes_billed")
    scans = {"small": default // 2, "large": default * 2}
    budget = default * 4
    with pytest.raises(QueryLimitError, match="Combined estimate"):
        audit_limits(scans, sum(scans.values()) - 1, default)
    limits = audit_limits(scans, budget, default)
    assert sum(limits.values()) <= budget
    assert limits["small"] <= default
    assert limits["large"] >= scans["large"]

    db = MIMICDatabase(config, MagicMock())
    estimate = _job()
    estimate.total_bytes_processed = scans["large"]
    client.query.side_effect = [estimate, _job(), estimate]
    db.execute_query("SELECT 1", job_limit=limits["large"])
    settings = client.query.call_args_list[1].kwargs["job_config"]
    assert settings.maximum_bytes_billed == limits["large"]
    with pytest.raises(QueryLimitError):
        db.execute_query("SELECT 1")
    assert client.query.call_count == 3
    assert db.limit == default


def test_audit_rechecks_changed_scan(config: Config, client: MagicMock) -> None:
    """An increase after preflight must stop before the paid job."""
    db = MIMICDatabase(config, MagicMock())
    estimate = _job()
    estimate.total_bytes_processed = db.limit
    client.query.return_value = estimate
    with pytest.raises(QueryLimitError):
        db.execute_query("SELECT 1", job_limit=db.limit - 1)
    client.query.assert_called_once()
    assert client.query.call_args.kwargs["job_config"].dry_run


def _audit_history_inputs(config: Config, client: MagicMock, tmp_path: Path) -> tuple:
    """Build job metadata from the actual audit settings without reading data."""
    from src.preprocessing.extract_cohort import _queries
    from src.preprocessing.sofa_audit import audit_queries

    client.project = config.billing_project()
    db = MIMICDatabase(config, MagicMock())
    queries = audit_queries(db, config, _queries(db, config)["candidates"])
    budget = len(queries) * db.limit
    lines = [f"2026-12-19 22:40:33,978 - INFO - One-run SOFA budget {budget:,} bytes."]
    jobs = []
    for name, (sql, params) in queries.items():
        lines.append(f"SOFA {name} live cap {db.limit:,} bytes.")
        settings = bigquery.QueryJobConfig(
            query_parameters=params,
            maximum_bytes_billed=db.limit,
            use_legacy_sql=False,
        )
        resource = {
            "jobReference": {
                "location": config.get("database.location"),
                "projectId": config.billing_project(),
                "jobId": name,
            },
            "configuration": settings.to_api_repr(),
            "status": {"state": "DONE"},
        }
        resource["configuration"]["query"]["query"] = sql
        jobs.append(bigquery.QueryJob.from_api_repr(resource, client))
    for name in ("components", "infusions", "labs"):
        lines.append(f"Checking SOFA evidence from {name}.")
        if name != "labs":
            lines.append("BigQuery reported 0 bytes billed.")
    log = tmp_path / "original.log"
    log.write_text("\n".join(lines), encoding="utf-8")
    return db, queries, jobs, log, budget


def test_status_reads_only_personal_history(
    config: Config, client: MagicMock, tmp_path: Path
) -> None:
    """A history check never fetches results, estimates scans or submits SQL."""
    from src.preprocessing.sofa_audit import audit_history

    db, queries, jobs, log, budget = _audit_history_inputs(config, client, tmp_path)
    client.list_jobs.return_value = jobs[:2]
    found, caps = audit_history(db, db.logger, queries, log, None)
    assert set(found) == {"components", "infusions"}
    assert sum(caps.values()) == budget
    assert client.list_jobs.call_args.kwargs["all_users"] is False
    assert client.list_jobs.call_args.kwargs["min_creation_time"].tzinfo
    assert client.list_jobs.call_args.kwargs["timeout"] == db.request_timeout
    assert len(client.method_calls) == 1
    assert "SOFA labs — no matching job" in str(db.logger.mock_calls)
    assert config.billing_project() not in str(db.logger.mock_calls)


@pytest.mark.parametrize(
    "case",
    ["empty", "missing", "duplicate", "pending", "failed", "cap", "params", "budget"],
)
def test_unsafe_audit_resume_stops_before_sql(
    config: Config, client: MagicMock, tmp_path: Path, case: str
) -> None:
    """Reject ambiguous recovery before querying the dataset."""
    from src.preprocessing.cohort import CohortError
    from src.preprocessing.extract_cohort import run

    db, _, jobs, log, budget = _audit_history_inputs(config, client, tmp_path)
    jobs = jobs[:3]
    if case == "empty":
        jobs = []
    elif case == "missing":
        jobs.pop(1)
    elif case == "duplicate":
        jobs.append(jobs[0])
    elif case == "pending":
        jobs[-1]._properties["status"]["state"] = "RUNNING"
    elif case == "failed":
        jobs[-1]._properties["status"]["errorResult"] = {"reason": "private"}
    elif case == "cap":
        jobs[-1].configuration.maximum_bytes_billed = db.limit + 1
    elif case == "params":
        jobs[-1].configuration.query_parameters = []
    elif case == "budget":
        budget += 1
    client.list_jobs.return_value = jobs
    with pytest.raises((CohortError, QueryLimitError)):
        run(config, db.logger, live=True, audit_budget=budget, resume=log)
    client.query.assert_not_called()
    client.list_rows.assert_not_called()
    assert "private" not in str(db.logger.mock_calls)


def test_completed_job_result_does_not_resubmit(
    config: Config, client: MagicMock
) -> None:
    """Result timeouts leave the original job available for a history check."""
    db = MIMICDatabase(config, MagicMock())
    job = _job()
    job.result.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        db.query_results(job)
    assert job.result.call_args.kwargs["timeout"] == db.query_timeout
    assert job.result.call_args.kwargs["job_retry"] is None
    client.query.assert_not_called()
