"""Validated project settings shared by the local and BigQuery commands."""

import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Union

import yaml

VITAL_SIGNS = ("heart_rate", "map", "sbp", "dbp", "spo2", "temperature", "resp_rate")
LAB_TESTS = (
    "lactate",
    "creatinine",
    "wbc",
    "platelet",
    "bilirubin",
    "ph",
    "pao2",
    "fio2",
)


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
        for key in ("request_timeout_seconds", "query_timeout_seconds"):
            seconds = self.get(f"database.{key}")
            if type(seconds) is not int or seconds <= 0:
                raise ValueError(f"Set a positive integer database.{key}.")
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
        version = self.get("database.mimic_version")
        if not re.fullmatch(r"[0-9]+\.[0-9]+", version):
            raise ValueError("Expected a numeric MIMIC-IV release.")
        release = version.replace(".", "_")
        for alias in ("hosp", "icu", "derived"):
            if datasets[alias] != f"physionet-data.mimiciv_{release}_{alias}":
                raise ValueError(
                    f"Use the full versioned PhysioNet MIMIC-IV dataset for {alias}."
                )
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
        fluids = self.get("features.crystalloid_itemids")
        if (
            not isinstance(fluids, dict)
            or not fluids
            or any(not isinstance(k, str) or not k.strip() for k in fluids)
            or any(type(i) is not int or i <= 0 for i in fluids.values())
            or len(set(fluids.values())) != len(fluids)
            or set(fluids.values()).intersection(items.values())
        ):
            raise ValueError("Map crystalloid labels to distinct non-drug item IDs.")
        self._validate_medications()
        self._validate_measurements()
        for key in (
            "experiment.primary_landmark",
            "experiment.min_age",
            "experiment.min_sofa",
            "experiment.sofa_hours_before_suspicion",
            "experiment.sofa_hours_after_suspicion",
            "experiment.fluid_window_hours",
            "experiment.crystalloid_ml_per_kg",
            "outcomes.followup_days",
            "outcomes.death_coverage_years",
            "outcomes.stability_icu_hour",
            "outcomes.sofa_icu_hour",
        ):
            value = self.get(key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"Set a positive integer for {key}.")
        if self.get("experiment.fluid_window_hours") > self.get(
            "experiment.primary_landmark"
        ):
            raise ValueError("The fluid window must end by the landmark.")
        if not (
            self.get("experiment.primary_landmark")
            < self.get("outcomes.stability_icu_hour")
            < self.get("outcomes.sofa_icu_hour")
        ):
            raise ValueError(
                "Schedule stability after prediction and SOFA after stability."
            )
        seed = self.get("experiment.random_seed")
        if type(seed) is not int or seed < 0:
            raise ValueError("Set a non-negative integer for experiment.random_seed.")
        fractions = [
            self.get(f"experiment.{name}_fraction") for name in ("train", "val", "test")
        ]
        if any(
            type(value) not in (int, float) or not 0 < value < 1 for value in fractions
        ) or not math.isclose(sum(fractions), 1.0, abs_tol=1e-9):
            raise ValueError(
                "Set train, val, and test fractions in (0, 1) summing to 1.0."
            )
        stratify_by = self.get("experiment.stratify_by")
        if not isinstance(stratify_by, str) or not stratify_by.strip():
            raise ValueError("Set a non-empty column name for experiment.stratify_by.")
        for key, hours in (("window_hours", 24), ("fio2_lookback_hours", 4)):
            value = self.get(f"sofa_audit.{key}")
            if type(value) is not int or value != hours:
                raise ValueError(f"Use the published {hours}-hour interval for {key}.")
        groups = ("map", "gcs", "blood_gas")
        for key in (
            "platelet",
            "bilirubin",
            "creatinine",
            "dobutamine",
            "chart_fio2",
            *groups,
        ):
            value = self.get(f"sofa_audit.{key}")
            ids = value if key in groups else [value]
            if (
                not isinstance(ids, list)
                or len(ids) != (3 if key in groups else 1)
                or any(type(i) is not int or i <= 0 for i in ids)
                or len(set(ids)) != len(ids)
            ):
                raise ValueError(f"Invalid item IDs for sofa_audit.{key}.")
        self._validate_sofa_features()
        self._validate_modeling()
        bounds = self.get("reporting.weight_review_kg")
        if (
            not isinstance(bounds, list)
            or len(bounds) != 2
            or any(type(value) not in (int, float) for value in bounds)
            or not 0 < bounds[0] < bounds[1] < float("inf")
        ):
            raise ValueError(
                "Set two increasing positive reporting.weight_review_kg bounds."
            )

    def _validate_modeling(self) -> None:
        lr = self.get("model.logistic_regression")
        if lr is not None:
            if not isinstance(lr, dict):
                raise ValueError("Configure model.logistic_regression as a mapping.")
            if lr.get("penalty") != "l2":
                raise ValueError(
                    "Use l2 penalty for model.logistic_regression.penalty."
                )
            c_grid = lr.get("c_grid")
            if (
                not isinstance(c_grid, list)
                or not c_grid
                or any(
                    type(val) not in (int, float) or not 0 < val < float("inf")
                    for val in c_grid
                )
            ):
                raise ValueError(
                    "Set positive finite values for model.logistic_regression.c_grid."
                )
            max_iter = lr.get("max_iter")
            if type(max_iter) is not int or max_iter <= 0:
                raise ValueError(
                    "Set a positive integer for model.logistic_regression.max_iter."
                )
            solver = lr.get("solver")
            if not isinstance(solver, str) or not solver.strip():
                raise ValueError("Set model.logistic_regression.solver.")
            if lr.get("class_weight") not in (None, "balanced"):
                raise ValueError(
                    "Set model.logistic_regression.class_weight to null or balanced."
                )
        n_samples = self.get("evaluation.bootstrap.n_samples")
        if type(n_samples) is not int or n_samples <= 0:
            raise ValueError(
                "Set a positive integer for evaluation.bootstrap.n_samples."
            )
        ci_alpha = self.get("evaluation.bootstrap.ci_alpha")
        if type(ci_alpha) not in (int, float) or not 0 < ci_alpha < 1:
            raise ValueError("Set evaluation.bootstrap.ci_alpha in (0, 1).")
        boot_seed = self.get("evaluation.bootstrap.random_seed")
        if type(boot_seed) is not int or boot_seed < 0:
            raise ValueError(
                "Set a non-negative integer for evaluation.bootstrap.random_seed."
            )
        n_bins = self.get("evaluation.calibration.n_bins")
        if type(n_bins) is not int or n_bins < 2:
            raise ValueError("Set an integer >= 2 for evaluation.calibration.n_bins.")

    def _validate_sofa_features(self) -> None:
        chart = self.get("sofa_features.chart")
        if (
            not isinstance(chart, dict)
            or set(chart) != {"peep", "mode", "hamilton", "device"}
            or not isinstance(chart["peep"], list)
            or len(chart["peep"]) != 2
        ):
            raise ValueError("Configure PEEP, ventilator modes and oxygen device IDs.")
        ids = [
            *chart["peep"],
            chart["mode"],
            chart["hamilton"],
            chart["device"],
            self.get("sofa_audit.chart_fio2"),
            *self.get("sofa_audit.gcs"),
        ]
        urine = self.get("sofa_features.urine")
        for items in (ids, urine):
            if (
                not isinstance(items, list)
                or any(type(item) is not int or item <= 0 for item in items)
                or len(set(items)) != len(items)
            ):
                raise ValueError("Configure distinct positive SOFA source item IDs.")
        if self.get("features.irrigant_input_itemid") not in urine or len(urine) < 2:
            raise ValueError("Include urinary output and GU irrigant in SOFA items.")
        for key, maximum in (
            ("support_gap_hours", 14),
            ("setting_max_hours", 4),
            ("gcs_lookback_hours", 6),
        ):
            limit = self.get(f"sofa_features.{key}")
            if type(limit) is not int or not 1 <= limit <= maximum:
                raise ValueError(f"Choose 1 through {maximum} hours for {key}.")

    def _validate_medications(self) -> None:
        expected = {
            drug: "units/min" if drug == "vasopressin" else "mcg/kg/min"
            for drug in self.get("features.vasopressor_itemids")
        }
        if self.get("features.dose_units") != expected:
            raise ValueError("Check the standardized vasopressor rate units.")
        groups = self.get("features.medication_groups")
        if (
            not isinstance(groups, dict)
            or set(groups) != {"sedative", "opioid", "inotrope"}
            or any(
                not isinstance(group, list) or not group for group in groups.values()
            )
        ):
            raise ValueError("Configure the ICU co-medication groups.")
        names = [name for group in groups.values() for name in group]
        if (
            any(not isinstance(s, str) or not re.fullmatch("[a-z]+", s) for s in names)
            or len(set(names)) != len(names)
            or set(names).intersection(expected)
        ):
            raise ValueError("Use distinct lowercase co-medication names.")
        irrigant = self.get("features.irrigant_input_itemid")
        if type(irrigant) is not int or irrigant <= 0:
            raise ValueError("Configure the GU irrigant input item ID.")

    def _validate_measurements(self) -> None:
        groups = self.get("features.vital_sign_itemids")
        if not isinstance(groups, dict) or set(groups) != {
            *VITAL_SIGNS,
            "temperature_f",
        }:
            raise ValueError("Configure all vital sign item IDs and temperature units.")
        seen = set()
        for ids in groups.values():
            if (
                not isinstance(ids, list)
                or not ids
                or any(type(item) is not int or item <= 0 for item in ids)
                or len(ids) != len(set(ids))
                or seen.intersection(ids)
            ):
                raise ValueError("Use distinct positive vital sign item IDs.")
            seen.update(ids)
        labs = self.get("features.lab_itemids")
        if (
            not isinstance(labs, dict)
            or set(labs) != {*LAB_TESTS, "specimen"}
            or any(type(item) is not int or item <= 0 for item in labs.values())
            or len(set(labs.values())) != len(labs)
        ):
            raise ValueError("Configure distinct positive lab and specimen item IDs.")
        duration = self.get("preprocessing.imputation_limits.labs_max_hours")
        if type(duration) is not int or not 0 <= duration <= 24:
            raise ValueError("Set the lab fill limit to 0 through 24 hours.")
        for name in (*VITAL_SIGNS, *LAB_TESTS):
            bounds = self.get(f"preprocessing.clinical_ranges.{name}")
            if (
                not isinstance(bounds, list)
                or len(bounds) != 2
                or any(type(x) not in (int, float) for x in bounds)
                or not 0 < bounds[0] < bounds[1] < float("inf")
            ):
                raise ValueError(f"Set increasing positive clinical bounds for {name}.")
        if self.get("preprocessing.clinical_ranges.fio2")[1] > 1:
            raise ValueError("Configure FiO2 as a fraction up to 1.")
        for name in VITAL_SIGNS:
            hours = self.get(f"preprocessing.imputation_limits.{name}")
            if type(hours) is not int or not 0 <= hours <= 6:
                raise ValueError(f"Set the {name} fill limit to 0 through 6 hours.")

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
