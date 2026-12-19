"""Recheck a real private cohort and report uncertainty in fluid documentation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from ..utils import Config
from ..utils.storage import private_output
from .cohort import CohortError, add_outcomes, select_index_stays, summarize


def load_verified_cohort(config: Config) -> pd.DataFrame:
    """Replay eligibility and outcomes on the saved index stays before review."""
    landmark = config.get("experiment.primary_landmark")
    data = Path(config.get("paths.data_dir")) / f"cohort_landmark_{landmark}h.parquet"
    summary_path = Path(config.get("paths.results_dir")) / "cohort_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    frame = pd.read_parquet(data)
    if (
        frame.empty
        or frame["stay_id"].isna().any()
        or frame["subject_id"].isna().any()
        or frame["subject_id"].duplicated().any()
        or frame["stay_id"].duplicated().any()
        or summary["selection"]["index_stays"] != len(frame)
        or summary["followup_days"] != config.get("outcomes.followup_days")
    ):
        raise CohortError("Invalid index stay counts, identifiers or follow-up.")
    treatment_fields = [
        "first_vasopressor_itemid",
        "first_vasopressor_time",
        "vasopressor_storetime",
        "weight_kg",
        "crystalloid_ml",
        "unquantified_fluid_events",
    ]
    selected, _ = select_index_stays(
        frame.drop(columns=treatment_fields),
        frame[["stay_id", *treatment_fields]],
        config,
    )
    replay = add_outcomes(selected, config).set_index("stay_id")
    saved = frame.set_index("stay_id")
    if len(saved) != len(replay) or not saved.equals(replay.reindex_like(saved)):
        raise CohortError("Saved index stays failed the eligibility or outcome replay.")
    if summarize(frame, summary["selection"], config) != summary:
        raise CohortError("Saved summary does not match the cohort and configuration.")
    return frame


def review_flags(frame: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Keep uncertain fluid results nullable in a supplementary review.

    An observed volume meeting the threshold suffices even if additional
    volumes are unknown. Only complete records establish a below-threshold result.
    """
    weight = frame["weight_kg"]
    usable = weight.between(*config.get("reporting.weight_review_kg")).fillna(False)
    unmeasured = frame["unquantified_fluid_events"].gt(0)
    met = frame["crystalloid_ml"].ge(
        weight * config.get("experiment.crystalloid_ml_per_kg")
    )
    reviewed = met.astype("Int8").where(usable & (met | ~unmeasured))
    return pd.DataFrame(
        {
            "stay_id": frame["stay_id"],
            "hospital_discharge_conflict": frame["dischtime"].le(
                frame["landmark_time"]
            ),
            "weight_missing": weight.isna(),
            "weight_outside_review_range": weight.notna() & ~usable,
            "unquantified_fluid": unmeasured,
            "fluid_proxy_reviewed": reviewed,
        }
    )


def save_review(
    config: Config, name: str, flags: pd.DataFrame, report: dict[str, Any]
) -> None:
    """Publish only the supplementary stay flags and aggregate results."""
    landmark = config.get("experiment.primary_landmark")
    data = Path(config.get("paths.data_dir")) / f"{name}_{landmark}h.parquet"
    result = Path(config.get("paths.results_dir")) / f"{name}.json"
    with private_output(data) as parquet, private_output(result) as stats:
        flags.to_parquet(
            parquet, index=False, compression=config.get("storage.parquet_compression")
        )
        stats.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


def review_saved(config: Config, frame: pd.DataFrame | None = None) -> dict[str, Any]:
    """Report decisions using the saved cohort without submitting query jobs."""
    if frame is None:
        frame = load_verified_cohort(config)
    flags = review_flags(frame, config)
    fluid = flags["fluid_proxy_reviewed"]
    conflict = flags["hospital_discharge_conflict"]
    days = config.get("outcomes.followup_days")
    mortality = frame[f"mortality_{days}day"]
    report = {
        "n": len(frame),
        "derived_build": config.expected_derived_build(),
        "landmark_hours": config.get("experiment.primary_landmark"),
        "followup_days": days,
        "deaths": int(mortality.sum()),
        "known_outcomes": int(mortality.count()),
        "mortality_rate": float(mortality.mean()) if mortality.count() else None,
        "hospital_discharge_conflicts_retained": int(conflict.sum()),
        "conflicts_with_later_exact_death": int(
            (conflict & frame["deathtime"].gt(frame["landmark_time"])).sum()
        ),
        "weight_review_kg": config.get("reporting.weight_review_kg"),
        "weight_missing": int(flags["weight_missing"].sum()),
        "weight_outside_review_range": int(flags["weight_outside_review_range"].sum()),
        "fluid_threshold_ml_per_kg": config.get("experiment.crystalloid_ml_per_kg"),
        "fluid_window_hours": config.get("experiment.fluid_window_hours"),
        "fluid_review": {
            "met": int(fluid.eq(1).sum()),
            "below": int(fluid.eq(0).sum()),
            "indeterminate": int(fluid.isna().sum()),
            "met_with_additional_unquantified_volume": int(
                (fluid.eq(1) & flags["unquantified_fluid"]).sum()
            ),
        },
        "sofa_event_times_checked": len(frame),
        "sofa_component_storage_checked_locally": False,
    }
    save_review(config, "cohort_review", flags, report)
    return report
