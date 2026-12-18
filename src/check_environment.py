"""Verify package imports and local compute without contacting Google Cloud."""

import argparse
import logging
import platform
from importlib import import_module
from pathlib import Path

import yaml

from .utils import Config, ExperimentLogger, create_directories
from .utils.device import select_device


def check_environment(
    config: Config, logger: ExperimentLogger, require_mps: bool = False
) -> bool:
    """Report all missing packages and test PyTorch even if another import fails."""
    passed = True
    logger.info(f"Python {platform.python_version()} on {platform.machine()}.")
    modules = (
        "torch",
        "pandas",
        "numpy",
        "sklearn",
        "matplotlib",
        "seaborn",
        "xgboost",
        "statsmodels",
        "pyarrow.parquet",
        "db_dtypes",
        "google.cloud.bigquery",
    )
    for module in modules:
        try:
            package = import_module(module)
            version = getattr(package, "__version__", "")
            logger.info(f"{module} {version} import passed.")
            if module == "torch":
                device = select_device(config, logger)
                logger.info(f"Forward and backward pass verified on {device}.")
                if require_mps and device != "mps":
                    logger.error("MPS verification required. CPU fallback was used.")
                    passed = False
        except Exception as error:
            logger.error(f"{module} check failed ({type(error).__name__}).")
            passed = False
    return passed


def main() -> int:
    """Validate the installation and create the configured directories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--require-mps", action="store_true", help="Fail if the test runs on CPU."
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        config = Config(args.config)
        create_directories(config)
        logger = ExperimentLogger(
            "environment", log_dir=Path(config["logging"]["log_file"]).parent
        )
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
        logging.error("Check configuration and directories (%s).", type(error).__name__)
        return 1
    return 0 if check_environment(config, logger, args.require_mps) else 1


if __name__ == "__main__":
    raise SystemExit(main())
