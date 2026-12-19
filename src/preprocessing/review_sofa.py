"""Reconcile the complete SOFA audit with the saved cohort offline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from ..utils import Config
from ..utils.storage import private_output
from .cohort import CohortError
from .sofa_audit import KEYS, screen_components

SOURCES = {"components", "infusions", "labs", "outputs", "charts"}
CHECKS = [
    "infusion_available",
    "platelet_available",
    "bilirubin_available",
    "creatinine_available",
    "output_available",
    "blood_gas_available",
    "lab_fio2_present",
    "chart_fio2_timely",
    "chart_fio2_present",
    "gcs_available",
    "map_available",
]


def _group_summary(frame: pd.DataFrame, outcome: str) -> dict[str, Any]:
    """Summarize outcomes after grouping solely by evidence availability."""
    label = frame[outcome]
    timing = frame["time_to_vasopressor_hours"]
    return {
        "n": len(frame),
        "known_outcomes": int(label.count()),
        "deaths": int(label.sum()),
        "mortality_rate": float(label.mean()) if label.count() else None,
        "median_pressor_hours": float(timing.median()) if len(frame) else None,
    }


def summarize_audit(
    cohort: pd.DataFrame,
    evidence: pd.DataFrame,
    audit: dict[str, Any],
    config: Config,
) -> dict[str, Any]:
    """Validate every saved flag and describe gaps without changing membership."""
    minimum = config.get("experiment.min_sofa")
    if (
        audit.get("all_sources_checked") is not True
        or audit.get("skipped_sources") != []
        or set(audit.get("estimated_bytes_by_source", {})) != SOURCES
        or audit.get("source_datasets") != config.get("database.datasets")
        or audit.get("derived_build") != config.expected_derived_build()
        or audit.get("minimum_sofa") != minimum
        or audit.get("n") != len(cohort)
        or not evidence[KEYS].equals(cohort[KEYS])
    ):
        raise CohortError("A complete SOFA audit matching this cohort is required.")
    if (
        not set(CHECKS).issubset(evidence)
        or not all(pd.api.types.is_bool_dtype(evidence[col]) for col in CHECKS)
        or evidence[CHECKS].isna().any().any()
    ):
        raise CohortError("Missing or invalid SOFA source checks.")

    replay = screen_components(evidence, minimum)
    supported = replay["sofa_threshold_supported"]
    if (
        not replay.equals(evidence)
        or audit.get("supported") != int(supported.sum())
        or audit.get("unresolved") != int((~supported).sum())
    ):
        raise CohortError("Saved SOFA support flags or totals failed reconciliation.")

    # These gaps can overlap. A later first study pressor does not establish
    # why an hourly SOFA infusion could not be verified.
    missing = evidence.loc[~supported]
    infusion = missing["cardiovascular"].ge(2) & ~missing["infusion_available"]
    renal = missing["renal"].gt(0) & ~(
        missing["creatinine_available"] & missing["output_available"]
    )
    after = cohort.loc[~supported, "first_vasopressor_time"].gt(missing["sofa_time"])
    days = config.get("outcomes.followup_days")
    outcome = f"mortality_{days}day"
    return {
        "n": len(cohort),
        "derived_build": audit["derived_build"],
        "source_datasets": audit["source_datasets"],
        "landmark_hours": config.get("experiment.primary_landmark"),
        "followup_days": days,
        "minimum_sofa": minimum,
        "supported": _group_summary(cohort.loc[supported], outcome),
        "unresolved": _group_summary(cohort.loc[~supported], outcome),
        "unresolved_by_supported_points": {
            str(points): int(missing["supported_points"].eq(points).sum())
            for points in range(minimum)
        },
        "unresolved_evidence": {
            "cardiovascular_without_matching_infusion": int(infusion.sum()),
            "first_pressor_after_sofa_among_infusion_gaps": int(
                (infusion & after).sum()
            ),
            "renal_without_both_checks": int(renal.sum()),
            "both_gaps": int((infusion & renal).sum()),
            "neither_gap": int((~infusion & ~renal).sum()),
        },
    }


def load_sofa_audit(
    config: Config, cohort: pd.DataFrame
) -> tuple[pd.Series, dict[str, Any]] | None:
    """Replay the full audit before returning aligned support flags and totals."""
    hour = config.get("experiment.primary_landmark")
    data = Path(config.get("paths.data_dir")) / f"sofa_audit_{hour}h.parquet"
    results = Path(config.get("paths.results_dir"))
    report = results / "sofa_audit.json"
    if not data.exists() and not report.exists():
        return None
    if not data.is_file() or not report.is_file():
        raise CohortError("The SOFA audit requires both the Parquet and JSON files.")
    evidence = pd.read_parquet(data)
    audit = json.loads(report.read_text(encoding="utf-8"))
    review = summarize_audit(cohort, evidence, audit, config)
    return evidence["sofa_threshold_supported"], review


def review_sofa(config: Config, cohort: pd.DataFrame) -> dict[str, Any] | None:
    """Write aggregate diagnostics when a complete local source audit exists."""
    loaded = load_sofa_audit(config, cohort)
    if loaded is None:
        return None
    _, review = loaded
    results = Path(config.get("paths.results_dir"))
    with private_output(results / "sofa_review.json") as target:
        target.write_text(
            json.dumps(review, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return review
