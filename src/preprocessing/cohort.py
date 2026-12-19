"""Assemble landmark stays and ascertain outcomes separately from eligibility."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ..utils import Config


class CohortError(ValueError):
    """An extraction failed a study check. Messages contain no patient details."""


def select_index_stays(
    candidates: pd.DataFrame, treatments: pd.DataFrame, config: Config
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Select one eligible stay per person from the two stay-level queries.

    Args:
        candidates: Adult stays with infection and SOFA evidence at the landmark.
        treatments: First pressor and early fluid totals by ICU stay.
        config: Study thresholds and medication dictionary.

    Returns:
        Index stays with exposure measures, and sequential selection counts.
    """
    flow = {"adult_sepsis_stays_in_icu_at_landmark": len(candidates)}
    frame = candidates.merge(treatments, on="stay_id", validate="one_to_one")
    flow["with_icu_pressor_start"] = len(frame)
    for column in (
        "intime",
        "outtime",
        "landmark_time",
        "deathtime",
        "dod",
        "first_vasopressor_time",
        "vasopressor_storetime",
        "antibiotic_time",
        "culture_time",
        "suspected_infection_time",
        "sofa_time",
        "admittime",
        "dischtime",
        "last_discharge",
    ):
        frame[column] = pd.to_datetime(frame[column])

    landmark = frame["landmark_time"]
    start = frame["intime"]
    experiment = config["experiment"]
    suspicion = frame["suspected_infection_time"]
    sofa_offset = frame["sofa_time"] - suspicion
    infection_start = frame[["antibiotic_time", "culture_time"]].min(axis=1)
    # Catch any drift in the SQL/parameter contract before writing patient rows.
    valid = (
        (landmark == start + pd.Timedelta(hours=experiment["primary_landmark"]))
        & (frame["age"] >= experiment["min_age"])
        & (frame["outtime"] > landmark)
        & frame["first_vasopressor_time"].between(start, landmark)
        & (frame["vasopressor_storetime"] <= landmark)
        & (frame["antibiotic_time"] <= landmark)
        & (frame["culture_time"] <= landmark)
        & (suspicion == infection_start)
        & frame["sofa_time"].between(start, landmark)
        & sofa_offset.between(
            -pd.Timedelta(hours=experiment["sofa_hours_before_suspicion"]),
            pd.Timedelta(hours=experiment["sofa_hours_after_suspicion"]),
        )
        & (frame["sofa_score"] >= experiment["min_sofa"])
    )
    if not valid.fillna(False).all():
        raise CohortError("Inconsistent landmark evidence returned by the queries.")

    # A date alone cannot resolve a death on the landmark day.
    death, dod = frame["deathtime"], frame["dod"]
    alive = (death > landmark) | (
        death.isna() & (dod.isna() | (dod > landmark.dt.normalize()))
    )
    flow["ambiguous_landmark_day_death"] = int(
        (death.isna() & (dod == landmark.dt.normalize())).sum()
    )
    frame = frame.loc[alive].sort_values(["subject_id", "intime", "stay_id"])
    flow["alive_at_landmark"] = len(frame)
    frame = frame.drop_duplicates("subject_id").reset_index(drop=True)
    flow["index_stays"] = len(frame)
    if frame.empty:
        raise CohortError("No eligible index stays. Previous outputs were preserved.")

    names = {v: k for k, v in config.get("features.vasopressor_itemids").items()}
    frame["first_vasopressor"] = frame["first_vasopressor_itemid"].map(names)
    if frame["first_vasopressor"].isna().any():
        raise CohortError("Unrecognized first vasopressor item ID.")
    frame["time_to_vasopressor_hours"] = (
        frame["first_vasopressor_time"] - frame["intime"]
    ) / pd.Timedelta(hours=1)
    frame["weight_kg"] = pd.to_numeric(frame["weight_kg"])
    frame["crystalloid_ml_per_kg"] = frame["crystalloid_ml"] / frame["weight_kg"]
    frame["adequate_fluid_proxy"] = (
        frame["crystalloid_ml_per_kg"]
        .ge(experiment["crystalloid_ml_per_kg"])
        .fillna(False)
        .astype("int8")
    )
    frame["fluid_proxy_incomplete"] = frame["weight_kg"].isna() | (
        frame["unquantified_fluid_events"] > 0
    )
    return frame, flow


def add_outcomes(stays: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Add follow-up labels without using future outcomes to select index stays.

    Exact admission death times take precedence over date-only deaths. Patients
    without evidence of survival to the horizon retain an unknown label.
    """
    frame = stays.copy()
    days = config.get("outcomes.followup_days")
    horizon = frame["landmark_time"] + pd.Timedelta(days=days)
    frame["followup_end"] = horizon
    coverage = frame["last_discharge"] + pd.DateOffset(
        years=config.get("outcomes.death_coverage_years")
    )
    frame["death_coverage_end"] = coverage
    death, dod = frame["deathtime"], frame["dod"]
    label = pd.Series(pd.NA, index=frame.index, dtype="Int8")
    source = pd.Series("unknown", index=frame.index)
    covered = (coverage >= horizon) & (frame["hospital_expire_flag"] == 0)
    label.loc[covered] = 0
    source.loc[covered] = "discharge_followup"
    for observed, cutoff, name in (
        (dod, horizon.dt.normalize(), "patients.dod"),
        (death, horizon, "admissions.deathtime"),
    ):
        known = observed.notna()
        label.loc[known] = (observed[known] <= cutoff[known]).astype("int8")
        source.loc[known] = name
    frame[f"mortality_{days}day"] = label
    frame["mortality_source"] = source
    frame["icu_los_days"] = (frame["outtime"] - frame["intime"]) / pd.Timedelta(days=1)
    return frame


def _quality_review(
    cohort: pd.DataFrame, label: pd.Series, config: Config
) -> dict[str, Any]:
    """Quantify timing conflicts and weight extremes without changing eligibility."""
    conflict = cohort["dischtime"] <= cohort["landmark_time"]
    remaining = label[~conflict]
    weight = cohort["weight_kg"]
    bounds = config.get("reporting.weight_review_kg")
    outside = weight.notna() & ~weight.between(*bounds)
    return {
        "hospital_discharge_by_landmark": int(conflict.sum()),
        "pressor_start_at_or_after_discharge": int(
            (cohort["first_vasopressor_time"] >= cohort["dischtime"]).sum()
        ),
        "excluding_discharge_conflicts_from_saved_stays": {
            "n": len(remaining),
            "known_outcomes": int(remaining.count()),
            "deaths": int(remaining.sum()),
            "mortality_rate": float(remaining.mean()) if remaining.count() else None,
        },
        "weight_review_kg": bounds,
        "outside_weight_range": int(outside.sum()),
        "missing_weight": int(weight.isna().sum()),
        "fluid_proxy_positive_outside_weight_range": int(
            cohort.loc[outside, "adequate_fluid_proxy"].sum()
        ),
        "unquantified_fluid_stays": int(
            (cohort["unquantified_fluid_events"] > 0).sum()
        ),
    }


def summarize(
    cohort: pd.DataFrame, flow: dict[str, int], config: Config
) -> dict[str, Any]:
    """Summarize timing, length of stay and mortality among known outcomes."""
    days = config.get("outcomes.followup_days")
    label = cohort[f"mortality_{days}day"]
    summary = {
        "n": len(cohort),
        "selection": flow,
        "landmark_hours": config.get("experiment.primary_landmark"),
        "followup_days": days,
        "known_outcomes": int(label.count()),
        "unknown_outcomes": int(label.isna().sum()),
        "deaths": int(label.sum()),
        "mortality_rate": float(label.mean()) if label.count() else None,
        "adequate_fluid_proxy": int(cohort["adequate_fluid_proxy"].sum()),
        "incomplete_fluid_proxy": int(cohort["fluid_proxy_incomplete"].sum()),
        "quality_review": _quality_review(cohort, label, config),
        "source_datasets": config.get("database.datasets"),
        "derived_build": config.expected_derived_build(),
        "eligibility": {
            key: config["experiment"][key]
            for key in (
                "min_age",
                "min_sofa",
                "sofa_hours_before_suspicion",
                "sofa_hours_after_suspicion",
                "fluid_window_hours",
                "crystalloid_ml_per_kg",
            )
        },
    }
    for column in ("time_to_vasopressor_hours", "icu_los_days"):
        values = cohort[column]
        summary[column] = {
            "min": float(values.min()),
            "q1": float(values.quantile(0.25)),
            "median": float(values.median()),
            "mean": float(values.mean()),
            "q3": float(values.quantile(0.75)),
            "max": float(values.max()),
        }
    return summary
