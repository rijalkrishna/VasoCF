"""Check BigQuery access without displaying or storing any patient record."""

import argparse
import logging
from pathlib import Path
from typing import List

import yaml

from .utils import Config, ExperimentLogger, MIMICDatabase
from .utils.database import QueryLimitError, ReleaseMismatchError


def _report_derived_access(
    database: MIMICDatabase, failed: List[str], logger: ExperimentLogger
) -> None:
    """Distinguish a failed SELECT from a table missing in the visible catalog."""
    try:
        visible = database.visible_tables("derived")
    except Exception as error:
        logger.warning(
            f"Could not list derived tables ({type(error).__name__}). "
            "Check the dataset in Explorer with the PhysioNet-linked account."
        )
        return
    for name in failed:
        if name.split(".")[1] in visible:
            logger.warning(f"{name} is listed. Check query permissions and location.")
        else:
            logger.warning(f"{name} is absent from this account's table listing.")


def check_access(
    config: Config, logger: ExperimentLogger, dry_run: bool = False
) -> bool:
    """Check each table, continuing after individual permission failures.

    Args:
        config: Validated project settings.
        logger: Receives check results and validated release identifiers.
        dry_run: Skip live patient and version queries when true.

    Returns:
        Whether every requested check passed.
    """
    from google.api_core.exceptions import Forbidden, NotFound

    tables = config.access_check_tables()
    logger.info(f"Checking derived tables in {config.dataset('derived')}.")
    failed_derived = []
    passed = 0
    release_mismatch = False
    with MIMICDatabase(config, logger) as database:
        for table in tables:
            detail = "dry run passed" if dry_run else "SELECT and columns verified"
            try:
                if not database.check_table_read(table, dry_run=dry_run):
                    logger.error(f"{table} has no sample record.")
                    continue
                if not dry_run and table == "hosp.patients":
                    detail = "private sample retrieved"
                if not dry_run and table == "derived._metadata":
                    detail = "release verified"
            except ReleaseMismatchError as error:
                # Reading _metadata succeeded even though its values failed review.
                release_mismatch = True
                logger.error(f"{table} readable. Release verification failed. {error}")
                continue
            except QueryLimitError as error:
                logger.error(f"{table} failed. {error}")
                continue
            except (Forbidden, NotFound) as error:
                # Report only known API reason codes. Raw errors can include SQL.
                quota = {"quotaExceeded", "rateLimitExceeded"}
                allowed = {"accessDenied", "notFound"} | quota
                reasons = {
                    item["reason"]
                    for item in error.errors
                    if isinstance(item, dict) and item.get("reason") in allowed
                }
                detail = (
                    f" BigQuery reported {', '.join(sorted(reasons))}."
                    if reasons
                    else ""
                )
                logger.error(f"{table} failed ({type(error).__name__}).{detail}")
                if table.startswith("derived.") and reasons.isdisjoint(quota):
                    failed_derived.append(table)
                continue
            except Exception as error:
                # The provider's exception message can contain SQL and data.
                logger.error(f"{table} failed ({type(error).__name__}).")
                continue
            passed += 1
            logger.info(f"{table} — {detail}.")
        if failed_derived:
            _report_derived_access(database, failed_derived, logger)
    mode = "dry runs" if dry_run else "live checks"
    if release_mismatch:
        logger.info(f"SELECT succeeded on {passed + 1}/{len(tables)} tables.")
        logger.info("Review the reported build against MIT-LCP/mimic-code.")
    logger.info(f"Passed {passed}/{len(tables)} BigQuery {mode}.")
    return passed == len(tables)


def main() -> int:
    """Run the access check and return a nonzero exit code on any failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Retrieve no rows.")
    mode.add_argument(
        "--release-only",
        action="store_true",
        help="Verify only the derived release using BigQuery table preview.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        config = Config(args.config)
        config.billing_project()
        log_dir = Path(config["logging"]["log_file"]).parent
        logger = ExperimentLogger("database_access", log_dir=log_dir)
    except ValueError as error:
        logging.error("%s", error)
        return 1
    except (OSError, KeyError, TypeError, yaml.YAMLError) as error:
        logging.error("Check configuration and log path (%s).", type(error).__name__)
        return 1
    try:
        from google.auth.exceptions import DefaultCredentialsError
    except ImportError:
        logger.error("Install google-cloud-bigquery in this Python environment.")
        return 1
    try:
        if args.release_only:
            with MIMICDatabase(config, logger) as database:
                database.check_release()
            logger.info("Derived data version, code tag and commit verified.")
            return 0
        return 0 if check_access(config, logger, args.dry_run) else 1
    except ReleaseMismatchError as error:
        logger.error(f"Release verification failed. {error}")
        return 1
    except DefaultCredentialsError:
        logger.error(
            "Application Default Credentials unavailable. Run "
            "gcloud auth application-default login with the PhysioNet-linked account."
        )
        return 1
    except Exception as error:
        logger.error(
            f"BigQuery setup failed ({type(error).__name__}). Check installation, "
            "project, Application Default Credentials and network access."
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
