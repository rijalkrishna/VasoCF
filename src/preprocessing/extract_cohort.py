"""Validate or extract the MIMIC-IV operational septic shock cohort in BigQuery."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import pyarrow as pa
import yaml
from google.api_core.exceptions import DeadlineExceeded, RetryError
from google.cloud import bigquery

from ..reporting.figures import plot_vasopressor_timing
from ..utils import Config, ExperimentLogger, MIMICDatabase
from ..utils.database import QueryLimitError, ReleaseMismatchError
from ..utils.storage import private_output, write_parquet
from .cohort import CohortError, add_outcomes, select_index_stays, summarize
from .review_cohort import load_verified_cohort, review_saved
from .review_sofa import review_sofa
from .sofa_audit import audit_sofa
from .windows import build_windows


def _queries(db: MIMICDatabase, config: Config) -> dict[str, tuple[str, list[Any]]]:
    directory = Path(config.get("paths.sql_dir")) / "cohort"
    settings = config["experiment"]
    pressors = list(config.get("features.vasopressor_itemids").values())
    fluids = list(config.get("features.crystalloid_itemids").values())
    item_ids = bigquery.ArrayQueryParameter("item_ids", "INT64", pressors + fluids)
    landmark = bigquery.ScalarQueryParameter(
        "landmark_hours", "INT64", settings["primary_landmark"]
    )
    scalar = bigquery.ScalarQueryParameter
    parameters = {
        "dictionary": [item_ids],
        "candidates": [
            landmark,
            scalar("min_age", "INT64", settings["min_age"]),
            scalar("min_sofa", "INT64", settings["min_sofa"]),
            scalar("before_hours", "INT64", settings["sofa_hours_before_suspicion"]),
            scalar("after_hours", "INT64", settings["sofa_hours_after_suspicion"]),
        ],
        "treatments": [
            landmark,
            item_ids,
            bigquery.ArrayQueryParameter("pressor_ids", "INT64", pressors),
            scalar("fluid_hours", "INT64", settings["fluid_window_hours"]),
        ],
    }
    return {
        name: (db.read_sql(directory / f"{name}.sql"), params)
        for name, params in parameters.items()
    }


def _check_dictionary(rows: Iterable[Any], config: Config) -> None:
    expected = {
        item: label.casefold()
        for group in ("vasopressor_itemids", "crystalloid_itemids")
        for label, item in config.get(f"features.{group}").items()
    }
    seen = set()
    for row in rows:
        item = row["itemid"]
        if (
            item in seen
            or row["linksto"] != "inputevents"
            or str(row["label"]).strip().casefold() != expected.get(item)
        ):
            raise CohortError(
                "Check configured medication and fluid IDs against d_items."
            )
        seen.add(item)
    if seen != set(expected):
        raise CohortError("Missing medication or fluid IDs in d_items.")


def _save(cohort: pd.DataFrame, summary: dict[str, Any], config: Config) -> None:
    landmark = config.get("experiment.primary_landmark")
    data = Path(config.get("paths.data_dir")) / f"cohort_landmark_{landmark}h"
    report = Path(config.get("paths.results_dir")) / "cohort_summary.json"
    figure = Path(config.get("paths.figures_dir")) / "time_to_vasopressor.png"
    # Stage every artifact before publishing any of them.
    with (
        private_output(data.with_suffix(".csv")) as csv,
        private_output(data.with_suffix(".parquet")) as parquet,
        private_output(report) as stats,
        private_output(figure) as plot,
    ):
        cohort.to_csv(csv, index=False)
        write_parquet(
            pa.Table.from_pandas(cohort, preserve_index=False).to_batches(),
            parquet,
            config.get("storage.parquet_compression"),
        )
        stats.write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        plot_vasopressor_timing(cohort["time_to_vasopressor_hours"], landmark, plot)


def run(
    config: Config,
    logger: ExperimentLogger,
    live: bool = False,
    audit: bool = False,
    audit_budget: int | None = None,
    resume: Path | None = None,
) -> None:
    """Preflight all jobs, then optionally verify the snapshot and save the cohort.

    Args:
        config: Validated local database, storage and study settings.
        logger: Logger for aggregate checks, never individual records.
        live: Explicitly enable capped SELECT jobs and private file writes.
        audit: Review source availability for the existing cohort.
        audit_budget: Optional combined limit in bytes for this audit only.
        resume: Original audit log to check or continue with completed results.
    """
    if audit_budget is not None and not (audit or resume):
        raise CohortError("A one-run budget can only be used with the SOFA audit.")
    with MIMICDatabase(config, logger) as db:
        queries = _queries(db, config)
        if audit or resume:
            audit_sofa(
                db, config, logger, queries["candidates"], live, audit_budget, resume
            )
            return
        total = 0
        for name, query in queries.items():
            logger.info(f"Checking {name} SQL.")
            total += db.estimate(*query)
        logger.info(f"Total estimated scan across all jobs {total:,} bytes.")
        if not live:
            logger.info("Dry run passed. No records retrieved or cohort files written.")
            return

        db.check_release()
        _check_dictionary(db.execute_query(*queries["dictionary"]), config)
        logger.info("ICU medication and fluid dictionary verified.")

        def fetch(name: str) -> pd.DataFrame:
            logger.info(f"Reading {name} by ICU stay.")
            rows = db.execute_query(*queries[name])
            frame = pd.DataFrame.from_records(dict(row.items()) for row in rows)
            if frame.empty:
                raise CohortError(f"No {name} returned. Check the study definitions.")
            return frame

        stays, flow = select_index_stays(
            fetch("candidates"), fetch("treatments"), config
        )

    cohort = add_outcomes(stays, config)
    summary = summarize(cohort, flow, config)
    _save(cohort, summary, config)
    logger.info(
        f"Saved private cohort and reports for {len(cohort):,} patients. "
        f"Unknown outcomes {summary['unknown_outcomes']:,}."
    )


def main() -> int:
    """Run a dry run by default and keep sensitive provider details out of logs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument(
        "--review-local", action="store_true", help="Check the saved cohort offline."
    )
    operation.add_argument(
        "--build-windows",
        action="store_true",
        help="Build observation windows and hourly initiation history offline.",
    )
    operation.add_argument(
        "--audit-sofa", action="store_true", help="Check SOFA source timestamps."
    )
    operation.add_argument(
        "--resume-audit",
        type=Path,
        metavar="LOG",
        help="Check prior SOFA jobs. Add --live and the original budget to resume.",
    )
    parser.add_argument(
        "--audit-budget-gib",
        type=int,
        metavar="GIB",
        help="Set a combined SOFA audit budget for this invocation only.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run", action="store_true", help="Validate SQL and estimate scans."
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="Run capped queries and save private outputs.",
    )
    args = parser.parse_args()
    audit_budget = None
    if args.audit_budget_gib is not None:
        if not (args.audit_sofa or args.resume_audit):
            parser.error("--audit-budget-gib requires --audit-sofa or --resume-audit.")
        audit_budget = args.audit_budget_gib * 2**30
        if not 0 < audit_budget < 2**63:
            parser.error(
                "Use a positive whole GiB amount within the 64-bit byte range."
            )
    offline = args.review_local or args.build_windows
    if offline and (args.live or args.dry_run):
        parser.error("Local review and window construction run without cloud options.")
    if args.resume_audit and args.live and audit_budget is None:
        parser.error("A live resume requires the original --audit-budget-gib.")
    if args.resume_audit and not args.resume_audit.is_file():
        parser.error("Supply the original audit log file.")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        config = Config(args.config)
        if not offline:
            try:
                project = config.billing_project()
            except ValueError:
                if not sys.stdin.isatty():
                    raise
                config["database"]["bigquery_project"] = input(
                    "Your Google Cloud project ID for BigQuery jobs: "
                ).strip()
                project = config.billing_project()
            # ADC discovers a default project separately from BigQuery's job project.
            if not os.environ.get("GOOGLE_CLOUD_PROJECT"):
                os.environ["GOOGLE_CLOUD_PROJECT"] = project
        logger = ExperimentLogger(
            "cohort_extraction", log_dir=Path(config.get("logging.log_file")).parent
        )
    except ValueError as error:
        logging.error("%s", error)
        return 1
    except (EOFError, OSError, KeyError, TypeError, yaml.YAMLError) as error:
        logging.error("Check local settings and log path (%s).", type(error).__name__)
        return 1
    try:
        if args.build_windows:
            report = build_windows(config)
            logger.info(
                f"Saved observation windows for {report['n']:,} stays and "
                f"{report['hourly_rows']:,} hourly treatment records."
            )
            support = report["sofa_support"]
            logger.info(
                f"SOFA evidence supported {support['supported']:,}. "
                f"Unresolved {support['unresolved']:,}. "
                f"Unaudited {support['unaudited']:,}."
            )
        elif args.review_local:
            cohort = load_verified_cohort(config)
            sofa = review_sofa(config, cohort)
            report = review_saved(config, cohort)
            logger.info(
                f"Verified {report['n']:,} saved stays. Indeterminate fluid results "
                f"{report['fluid_review']['indeterminate']:,}."
            )
            if sofa is None:
                logger.info("No complete source audit found. Use --audit-sofa.")
            else:
                logger.info(
                    f"SOFA audit replayed. Supported {sofa['supported']['n']:,}. "
                    f"Unresolved {sofa['unresolved']['n']:,}. Cohort unchanged."
                )
        else:
            run(
                config,
                logger,
                live=args.live,
                audit=args.audit_sofa,
                audit_budget=audit_budget,
                resume=args.resume_audit,
            )
    except (CohortError, QueryLimitError, ReleaseMismatchError) as error:
        logger.error(str(error))
        return 1
    except (TimeoutError, DeadlineExceeded, RetryError):
        logger.error(
            "BigQuery did not respond within the configured limits. "
            "Check job history before retrying any live queries."
        )
        return 1
    except Exception as error:
        if offline:
            logger.error(
                f"Local processing failed ({type(error).__name__}). "
                "Check the cohort, audit files and output paths."
            )
            return 1
        logger.error(
            f"Cohort extraction failed ({type(error).__name__}). "
            "Check the last logged step, ADC, table access and local output paths."
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
