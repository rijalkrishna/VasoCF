"""Screen the selected rolling SOFA threshold for documentation delays."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from google.cloud import bigquery

from ..utils import Config, ExperimentLogger, MIMICDatabase
from ..utils.database import QueryLimitError
from .cohort import CohortError
from .review_cohort import load_verified_cohort, save_review

KEYS = ["stay_id", "sofa_time", "landmark_time", "sofa_score"]
COMPONENTS = ["cardiovascular", "coagulation", "liver", "renal", "cns", "respiration"]


def audit_queries(
    db: MIMICDatabase, config: Config, candidates: tuple[str, list[Any]]
) -> dict[str, tuple[str, list[Any]]]:
    """Bind each source check to the same selection query and timestamp rules."""
    sql, params = candidates
    folder = Path(config.get("paths.sql_dir")) / "cohort" / "audit"
    items = config["sofa_audit"]
    pressors = config.get("features.vasopressor_itemids")
    drugs = [pressors[k] for k in ("dopamine", "epinephrine", "norepinephrine")]
    drugs.append(items["dobutamine"])
    scalar = bigquery.ScalarQueryParameter
    array = bigquery.ArrayQueryParameter
    window = scalar("window_hours", "INT64", items["window_hours"])
    extra = {
        "components": [],
        "infusions": [window, array("infusion_ids", "INT64", drugs)],
        "labs": [window]
        + [
            scalar(key, "INT64", items[key])
            for key in ("platelet", "bilirubin", "creatinine")
        ]
        + [
            scalar(key, "INT64", item)
            for key, item in zip(("specimen", "pao2", "lab_fio2"), items["blood_gas"])
        ],
        "outputs": [],
        "charts": [
            window,
            array("gcs_ids", "INT64", items["gcs"]),
            array("map_ids", "INT64", items["map"]),
            scalar("chart_fio2", "INT64", items["chart_fio2"]),
            scalar(
                "oxygen_hours",
                "INT64",
                items["window_hours"] + items["fio2_lookback_hours"],
            ),
        ],
    }
    return {
        name: (
            f"WITH candidates AS (\n{sql}\n)\n" + db.read_sql(folder / f"{name}.sql"),
            params + values,
        )
        for name, values in extra.items()
    }


def screen_components(evidence: pd.DataFrame, minimum: int) -> pd.DataFrame:
    """Count supported points conservatively for the two-point study threshold.

    Missing checks contribute zero. Cap respiratory points at two because
    higher levels depend on the retrospective ventilation interval.
    """
    scores = evidence[COMPONENTS]
    if (
        scores.isna().any().any()
        or not scores.isin(range(5)).all().all()
        or not scores.sum(axis=1).eq(evidence["sofa_score"]).all()
    ):
        raise CohortError("Published SOFA components failed score reconciliation.")

    def available(field: str) -> pd.Series:
        if field not in evidence:
            return pd.Series(False, index=evidence.index)
        return evidence[field].eq(True).fillna(False)

    cardio = evidence["cardiovascular"]
    # Positive qualifying rates support at least two points.
    supported = cardio.clip(upper=2).where(
        (cardio.ge(2) & available("infusion_available"))
        | (cardio.eq(1) & available("map_available")),
        0,
    )
    for organ, mask in (
        ("coagulation", available("platelet_available")),
        ("liver", available("bilirubin_available")),
        ("renal", available("creatinine_available") & available("output_available")),
        ("cns", available("gcs_available")),
    ):
        supported = supported + scores[organ].where(mask, 0)
    oxygen = (
        available("blood_gas_available")
        & available("chart_fio2_timely")
        & (available("lab_fio2_present") | available("chart_fio2_present"))
    )
    supported += scores["respiration"].clip(upper=2).where(oxygen, 0)
    reviewed = evidence.copy()
    reviewed["supported_points"] = supported
    reviewed["sofa_threshold_supported"] = supported.ge(minimum)
    return reviewed


def audit_limits(
    estimates: dict[str, int], budget: int, default_limit: int
) -> dict[str, int]:
    """Divide one explicit audit budget across all jobs before any live query."""
    if not estimates or type(budget) is not int or not 0 < budget < 2**63:
        raise QueryLimitError("Provide a positive audit budget in bytes.")
    if any(type(size) is not int or size < 0 for size in estimates.values()):
        raise QueryLimitError("A valid scan estimate is required for every source.")
    total = sum(estimates.values())
    if total > budget:
        raise QueryLimitError(
            f"Combined estimate {total:,} bytes exceeds the {budget:,} byte budget. "
            "No live queries submitted."
        )
    # Leave equal room for billing rounding while retaining lower default caps.
    headroom = (budget - total) // len(estimates)
    limits = {
        name: (
            min(default_limit, size + headroom)
            if size <= default_limit
            else size + headroom
        )
        for name, size in estimates.items()
    }
    if min(limits.values()) <= 0:
        raise QueryLimitError(
            "Insufficient budget to assign a positive cap to each job."
        )
    return limits


def audit_history(
    db: MIMICDatabase,
    logger: ExperimentLogger,
    queries: dict[str, tuple[str, list[Any]]],
    log: Path,
    budget: int | None,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Check a previous budgeted run against personal job history, without SQL."""
    record = log.read_text(encoding="utf-8")
    match = re.search(r"One-run SOFA budget ([\d,]+) bytes", record.partition("\n")[0])
    limits = {
        name: int(size.replace(",", ""))
        for name, size in re.findall(r"SOFA (\w+) live cap ([\d,]+) bytes", record)
    }
    started = re.findall(r"Checking SOFA evidence from (\w+)\.", record)
    if not match or set(limits) != set(queries) or not started:
        raise CohortError("Select the original live log from a budgeted SOFA audit.")
    previous = int(match[1].replace(",", ""))
    if budget is not None and budget != previous:
        raise QueryLimitError("Resume with the original combined budget.")
    if min(limits.values()) <= 0 or sum(limits.values()) > previous:
        raise QueryLimitError("Invalid per-source limits in the audit log.")
    # The logger records local wall time. Resolve it on the original computer.
    start = datetime.fromisoformat(record[:19]).astimezone()
    logger.info("Checking personal BigQuery job history using metadata only.")
    by_sql = {sql.strip(): name for name, (sql, _) in queries.items()}
    found: dict[str, Any] = {}
    blocked = set()
    for job in db.query_jobs_since(start):
        name = by_sql.get((job.query or "").strip())
        if name is None:
            continue
        params = {p.name: p.to_api_repr() for p in queries[name][1]}
        actual = {p.name: p.to_api_repr() for p in job.query_parameters or []}
        if (
            name in found
            or job.location != db.config.get("database.location")
            or job.maximum_bytes_billed != limits[name]
            or actual != params
        ):
            blocked.add(name)
        found[name] = job

    for name in queries:
        job = found.get(name)
        if name in blocked:
            state = "multiple jobs or mismatched settings"
        elif job is None:
            state = "no matching job"
        elif job.error_result:
            state = "failed or cancelled"
        elif job.state == "DONE":
            state = "completed"
        else:
            state = "pending or running"
        logger.info(f"SOFA {name} — {state}.")
        if job is not None and state != "completed":
            blocked.add(name)

    # The previous client logged the billed total before reading the next source.
    billed = record.count("BigQuery reported ")
    required = set(started[:-1]) | set(started[:billed])
    if (
        not found
        or not required.issubset(found)
        or set(found) != set(list(queries)[: len(found)])
    ):
        raise CohortError(
            "Missing prior jobs. Check the original job project, account and log. "
            "No queries submitted."
        )
    if blocked:
        raise CohortError("Resolve the job states above before resuming. No SQL run.")
    return found, limits


def audit_sofa(
    db: MIMICDatabase,
    config: Config,
    logger: ExperimentLogger,
    candidates: tuple[str, list[Any]],
    live: bool,
    budget: int | None = None,
    resume: Path | None = None,
) -> None:
    """Estimate all source checks and run only cost-approved reads when requested."""
    queries = audit_queries(db, config, candidates)
    existing = {}
    if resume is not None:
        if live and budget is None:
            raise QueryLimitError("Supply the original audit budget to resume.")
        existing, original_limits = audit_history(db, logger, queries, resume, budget)
        if not live:
            logger.info("History check finished. No patient rows retrieved.")
            return
    cohort = load_verified_cohort(config)
    allowed = {}
    skipped = []
    if budget is not None:
        logger.info(
            f"One-run SOFA budget {budget:,} bytes. All sources are required. "
            "Live job caps will be assigned after all estimates."
        )
    for name, query in queries.items():
        logger.info(f"Estimating SOFA audit query for {name}.")
        try:
            allowed[name] = db.estimate(*query, job_limit=budget)
        except QueryLimitError as error:
            if budget is not None:
                raise
            skipped.append(name)
            logger.warning(f"Skipping {name}. {error}")
    if "labs" not in allowed and "outputs" in allowed:
        # Renal screening requires both creatinine and urine output.
        del allowed["outputs"]
        skipped.append("outputs")
        logger.warning("Skipping output records because the lab check is unavailable.")
    logger.info(
        f"Estimated scan for eligible audit jobs {sum(allowed.values()):,} bytes."
    )
    if "components" not in allowed:
        raise CohortError(
            "The component query needs a valid estimate under the job cap."
        )
    if budget is not None:
        limits = audit_limits(allowed, budget, db.limit)
        if resume is not None:
            if limits != original_limits:
                raise QueryLimitError("Scan limits changed since the original audit.")
            remaining = sum(
                size for name, size in limits.items() if name not in existing
            )
            logger.info(f"Combined cap for new jobs only {remaining:,} bytes.")
        for name, limit in limits.items():
            logger.info(f"SOFA {name} live cap {limit:,} bytes.")
        logger.info(f"Combined live caps {sum(limits.values()):,} bytes.")
    else:
        limits = {name: db.limit for name in allowed}
    if skipped:
        logger.warning(f"Partial audit only. Missing checks: {', '.join(skipped)}.")
    if not live:
        logger.info("Audit preflight finished. No source data retrieved.")
        return
    if len(allowed) == 1:
        raise CohortError(
            "No raw source check fits the cap. No live queries submitted."
        )

    db.check_release()
    evidence = cohort[KEYS].copy()
    for name in allowed:
        logger.info(f"Checking SOFA evidence from {name}.")
        if name in existing:
            logger.info(f"Reading completed {name} job without resubmission.")
            rows = db.query_results(existing[name])
        else:
            rows = db.execute_query(*queries[name], job_limit=limits[name])
        logger.info(f"Downloading {name} results.")
        source = pd.DataFrame.from_records(dict(row.items()) for row in rows)
        if source.empty or source["stay_id"].duplicated().any():
            raise CohortError(f"Empty or duplicate evidence from {name}.")
        for field in ("landmark_time", "sofa_time"):
            source[field] = pd.to_datetime(source[field])
        evidence = evidence.merge(source, on=KEYS, how="inner", validate="one_to_one")
        if len(evidence) != len(cohort):
            raise CohortError(f"Source and saved cohort differ for {name}.")
        logger.info(f"Verified {name} for {len(evidence):,} selected stays.")

    minimum = config.get("experiment.min_sofa")
    flags = screen_components(evidence, minimum)
    supported = int(flags["sofa_threshold_supported"].sum())
    report = {
        "n": len(cohort),
        "derived_build": config.expected_derived_build(),
        "source_datasets": config.get("database.datasets"),
        "minimum_sofa": minimum,
        "estimated_bytes_by_source": allowed,
        "budget_bytes": budget,
        "maximum_bytes_billed_by_source": limits,
        "reused_sources": list(existing),
        "all_sources_checked": not skipped,
        "skipped_sources": skipped,
        "supported": supported,
        "unresolved": len(cohort) - supported,
        "respiratory_point_cap": 2,
        "full_sofa_recalculated": False,
    }
    name = "sofa_audit_partial" if skipped else "sofa_audit"
    save_review(config, name, flags, report)
    logger.info(
        f"SOFA threshold supported for {supported:,} of {len(cohort):,} stays. "
        f"Unresolved {len(cohort) - supported:,}. Skipped sources {len(skipped)}."
    )
