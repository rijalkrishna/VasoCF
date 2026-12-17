"""Validated project settings shared by the local and BigQuery commands."""

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Union

import yaml


class Config:
    """Load a full YAML configuration without reading or logging credentials."""

    def __init__(self, config_path: Union[str, Path]) -> None:
        self.config_path = Path(config_path)
        self.config = self.load_config()
        self.validate_config()

    def load_config(self) -> Dict[str, Any]:
        """Read the local project configuration."""
        with self.config_path.open(encoding="utf-8") as stream:
            return yaml.safe_load(stream)

    def validate_config(self) -> None:
        """Reject incomplete settings and unsafe SQL identifiers before connecting."""
        for key in ("database", "paths", "experiment", "model", "evaluation"):
            if not isinstance(self.get(key), dict):
                raise ValueError(f"Missing configuration section {key}.")
        cap = self.get("database.maximum_bytes_billed")
        if type(cap) is not int or cap <= 0:
            raise ValueError("Set a positive integer database.maximum_bytes_billed.")
        for key in ("location", "mimic_version", "mimic_code_version"):
            value = self.get(f"database.{key}")
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Set database.{key} in config.yaml.")
        commit = self.get("database.mimic_code_commit")
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError("Set database.mimic_code_commit to the full upstream SHA.")
        datasets = self.get("database.datasets")
        if not isinstance(datasets, dict) or not {"hosp", "icu", "derived"} <= set(
            datasets
        ):
            raise ValueError("Define hosp, icu and derived BigQuery datasets.")
        for name in datasets.values():
            if not isinstance(name, str) or not re.fullmatch(
                r"[a-z][a-z0-9-]*[a-z0-9]\.[A-Za-z0-9_]+", name
            ):
                raise ValueError("Expected a BigQuery project.dataset identifier.")
        self.access_check_tables()
        if self.get("runtime.device") not in ("auto", "cpu", "mps"):
            raise ValueError("Choose auto, cpu or mps for runtime.device.")
        if self.get("storage.parquet_compression") not in ("snappy", "zstd", "gzip"):
            raise ValueError("Choose snappy, zstd or gzip for Parquet compression.")
        items = self.get("features.vasopressor_itemids")
        if (
            not isinstance(items, dict)
            or not items
            or set(items) != set(self.get("features.vasopressor_drugs", []))
            or any(type(i) is not int or i <= 0 for i in items.values())
            or len(set(items.values())) != len(items)
        ):
            raise ValueError("Each configured vasopressor needs a distinct item ID.")

    def get(self, key_path: str, default: Any = None) -> Any:
        """Return a nested YAML setting by dotted path, or the given default."""
        value = self.config
        for key in key_path.split("."):
            if not isinstance(value, dict) or key not in value:
                return default
            value = value[key]
        return value

    def __getitem__(self, key: str) -> Any:
        """Return a required top-level section."""
        return self.config[key]

    def billing_project(self) -> str:
        """Resolve the job project only for commands that require cloud access."""
        project = self.get("database.bigquery_project") or os.getenv(
            "GOOGLE_CLOUD_PROJECT"
        )
        if (
            not isinstance(project, str)
            or not re.fullmatch(r"[a-z][a-z0-9-]{4,28}[a-z0-9]", project)
            or project in {"your-project-id", "physionet-data"}
        ):
            raise ValueError(
                "Set your own job project ID in database.bigquery_project "
                "or GOOGLE_CLOUD_PROJECT."
            )
        return project

    def dataset(self, alias: str) -> str:
        """Resolve a logical dataset to the configured BigQuery project.dataset."""
        return self.config["database"]["datasets"][alias]

    def expected_derived_build(self) -> Dict[str, str]:
        """Return the source version, latest Git tag and commit for this build."""
        database = self.config["database"]
        return {
            "mimic_version": database["mimic_version"],
            "mimic_code_version": database["mimic_code_version"],
            "mimic_code_commit_hash": database["mimic_code_commit"],
        }

    def access_check_tables(self) -> List[str]:
        """Return validated logical table names for the configured datasets."""
        tables = self.get("database.access_check_tables")
        if not isinstance(tables, dict) or not tables:
            raise ValueError("Map database.access_check_tables to lists of columns.")
        for name, columns in tables.items():
            if not isinstance(name, str) or not re.fullmatch(
                r"(hosp|icu|derived)\.[a-zA-Z_][a-zA-Z_0-9]*", name
            ):
                raise ValueError("Expected a logical dataset.table name.")
            if (
                not isinstance(columns, list)
                or not columns
                or any(
                    not isinstance(column, str)
                    or not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", column)
                    for column in columns
                )
            ):
                raise ValueError(f"Invalid access-check columns for {name}.")
        if "hosp.patients" not in tables or "derived._metadata" not in tables:
            raise ValueError("Include hosp.patients and derived._metadata.")
        return list(tables)


def create_directories(config: Config) -> None:
    """Create configured project directories without relaxing existing permissions."""
    for name, directory in config["paths"].items():
        if name.endswith("_dir"):
            Path(directory).mkdir(mode=0o700, parents=True, exist_ok=True)
    Path(config["logging"]["log_file"]).parent.mkdir(
        mode=0o700, parents=True, exist_ok=True
    )
