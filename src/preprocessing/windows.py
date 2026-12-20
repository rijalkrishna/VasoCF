"""Build the ICU observation schedule and time-stamped treatment history."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from ..reporting.figures import plot_observation_windows
from ..utils import Config
from ..utils.storage import private_output
from .cohort import CohortError
from .review_cohort import load_verified_cohort
from .review_sofa import load_sofa_audit

HOUR = pd.Timedelta(hours=1)
TREATMENT_FEATURES = ["vasopressor_initiated", "time_since_treatment_hours"]


def observation_windows(cohort: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Define the closed observation interval and scheduled outcome assessments.

    Args:
        cohort: Verified index stays with their original landmark and follow-up.
        config: ICU hours for prediction and assessments, and follow-up days.

    Returns:
        One row of timing metadata per stay. Assessment times are scheduled
        endpoints even if the patient dies or leaves the ICU earlier.
    """
    start = cohort["intime"]
    prediction = start + config.get("experiment.primary_landmark") * HOUR
    followup = prediction + pd.Timedelta(days=config.get("outcomes.followup_days"))
    if (
        cohort.empty
        or cohort["stay_id"].isna().any()
        or cohort["stay_id"].duplicated().any()
        or not prediction.eq(cohort["landmark_time"]).all()
        or not followup.eq(cohort["followup_end"]).all()
    ):
        raise CohortError("Check the saved index stays, landmark and follow-up.")
    return cohort[["subject_id", "hadm_id", "stay_id"]].assign(
        observation_start=start,
        observation_end=prediction,
        prediction_time=prediction,
        stability_assessment_time=start
        + config.get("outcomes.stability_icu_hour") * HOUR,
        sofa_assessment_time=start + config.get("outcomes.sofa_icu_hour") * HOUR,
        mortality_followup_end=followup,
    )


def load_verified_windows(config: Config) -> pd.DataFrame:
    """Replay the saved schedule and return only keys and observation bounds."""
    landmark = config.get("experiment.primary_landmark")
    path = (
        Path(config.get("paths.data_dir")) / f"observation_windows_{landmark}h.parquet"
    )
    if not path.is_file():
        raise CohortError("Create the local schedule with --build-windows first.")
    expected = observation_windows(load_verified_cohort(config), config)
    saved = pd.read_parquet(path, columns=list(expected))
    if not saved.equals(expected):
        raise CohortError("The saved observation schedule differs from the cohort.")
    return saved[["stay_id", "observation_start", "observation_end", "prediction_time"]]


def align_events(events: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Keep observable events and assign the first hour each can be used.

    Args:
        events: Raw event times as charttime and storetime. ICU sources use
            stay_id. Hospital labs use the subject_id and hadm_id pair.
        windows: One observation window per selected index stay.

    Returns:
        Timely events with continuous event_hour and integer icu_hour relative
        to ICU admission. Use icu_hour for aggregation before imputation.
    """
    keys = [key for key in ("subject_id", "hadm_id", "stay_id") if key in events]
    if "stay_id" not in keys and not {"subject_id", "hadm_id"}.issubset(keys):
        raise CohortError("Events require a stay or a patient and admission.")
    times = ["charttime", "storetime"]
    if not set(times).issubset(events):
        raise CohortError("Events require both charttime and storetime.")
    fields = (
        "itemid",
        "valuenum",
        "valueuom",
        "specimen_id",
        "is_arterial",
        "source_row",
    )
    values = [key for key in fields if key in events]
    link = keys if "stay_id" in keys else [*keys, "stay_id"]
    bounds = windows[[*link, "observation_start", "observation_end", "prediction_time"]]
    if bounds[keys].isna().any().any() or bounds.duplicated(keys).any():
        raise CohortError("Each event key must identify a single observation window.")
    rows = events[[*keys, *times, *values]].merge(
        bounds, on=keys, how="inner", validate="many_to_one"
    )
    for field in times:
        if pd.api.types.is_numeric_dtype(rows[field]):
            raise CohortError("Expected dated chart and storage timestamps.")
        rows[field] = pd.to_datetime(rows[field], errors="coerce")
    eligible = (
        rows["charttime"].between(rows["observation_start"], rows["observation_end"])
        & rows["charttime"].le(rows["prediction_time"])
        & rows["storetime"].le(rows["prediction_time"])
    )
    rows = rows.loc[eligible].copy()
    # Pre-charting cannot move an event earlier. Delayed entry postpones visibility.
    available = rows["charttime"].where(
        rows["charttime"].ge(rows["storetime"]), rows["storetime"]
    )
    rows["event_hour"] = (rows["charttime"] - rows["observation_start"]) / HOUR
    rows["icu_hour"] = (available - rows["observation_start"]).dt.ceil("h") // HOUR
    return rows[["stay_id", *times, *values, "event_hour", "icu_hour"]]


def hourly_grid(windows: pd.DataFrame, landmark: int) -> pd.MultiIndex:
    """Construct every stay and hour in the same order as treatment history."""
    return pd.MultiIndex.from_product(
        [windows["stay_id"], range(landmark + 1)], names=["stay_id", "icu_hour"]
    )


def fill_hourly(means: pd.DataFrame, limits: Mapping[str, int]) -> pd.DataFrame:
    """Flag missing observations before limited forward fill within each stay.

    Args:
        means: Observed values on consecutive checkpoints starting at admission.
        limits: Maximum number of subsequent hours to carry each column.

    Returns:
        Values and one binary missingness flag per input, preserving longer gaps.
    """
    groups = means.groupby(level="stay_id", sort=False)
    if not groups.cumcount().eq(means.index.get_level_values("icu_hour")).all():
        raise CohortError(
            "Hourly fill requires consecutive checkpoints from admission."
        )
    output = means.copy()
    for name in means:
        output[f"{name}_missing"] = means[name].isna().astype("int8")
        if limits[name]:
            output[name] = groups[name].ffill(limit=limits[name])
    return output


def treatment_history(starts: pd.DataFrame, landmark: int) -> pd.DataFrame:
    """Encode known initiation and elapsed hours at each hourly checkpoint.

    Args:
        starts: One eligible first administration per stay from align_events.
        landmark: Last included ICU hour.

    Returns:
        A stay and hour key plus two features. Initiation stays documented
        after the first visible checkpoint, including after a possible stop.
    """
    if (
        starts.empty
        or starts["stay_id"].duplicated().any()
        or not starts["event_hour"].between(0, landmark).all()
        or not starts["icu_hour"].between(starts["event_hour"], landmark).all()
    ):
        raise CohortError("Expected one timely first vasopressor start per stay.")
    hours = pd.DataFrame({"icu_hour": range(landmark + 1)})
    first = starts[["stay_id", "event_hour", "icu_hour"]].rename(
        columns={"icu_hour": "visible_hour"}
    )
    history = first.merge(hours, how="cross")
    visible = history["icu_hour"].ge(history["visible_hour"])
    history["vasopressor_initiated"] = visible.astype("int8")
    elapsed = history["icu_hour"] - history["event_hour"]
    history["time_since_treatment_hours"] = elapsed.where(visible, 0.0)
    return history[["stay_id", "icu_hour", *TREATMENT_FEATURES]]


def build_windows(config: Config) -> dict[str, Any]:
    """Verify local inputs and publish private schedules, features and reports."""
    cohort = load_verified_cohort(config)
    windows = observation_windows(cohort, config)
    audit = load_sofa_audit(config, cohort)
    if audit is None:
        support = pd.Series(pd.NA, index=windows.index, dtype="boolean")
    else:
        flags, _ = audit
        support = flags.astype("boolean")
    windows["sofa_threshold_supported"] = support

    events = cohort[["stay_id", "first_vasopressor_time", "vasopressor_storetime"]]
    starts = align_events(
        events.rename(
            columns={
                "first_vasopressor_time": "charttime",
                "vasopressor_storetime": "storetime",
            }
        ),
        windows,
    )
    if len(starts) != len(windows):
        raise CohortError("Missing or late first vasopressor evidence in the cohort.")
    landmark = config.get("experiment.primary_landmark")
    history = treatment_history(starts, landmark)
    summary = {
        "n": len(windows),
        "derived_build": config.expected_derived_build(),
        "source_datasets": config.get("database.datasets"),
        "landmark_hours": landmark,
        "stability_icu_hour": config.get("outcomes.stability_icu_hour"),
        "sofa_icu_hour": config.get("outcomes.sofa_icu_hour"),
        "followup_days_from_prediction": config.get("outcomes.followup_days"),
        "checkpoints_per_stay": landmark + 1,
        "hourly_rows": len(history),
        "treatment_features": TREATMENT_FEATURES,
        "starts_at_admission": int(starts["event_hour"].eq(0).sum()),
        "starts_at_prediction": int(starts["event_hour"].eq(landmark).sum()),
        "delayed_beyond_first_checkpoint": int(
            (starts["icu_hour"] - starts["event_hour"]).ge(1).sum()
        ),
        "sofa_support": {
            "supported": int(support.sum()),
            "unresolved": int((~support).sum()),
            "unaudited": int(support.isna().sum()),
        },
    }
    directory = Path(config.get("paths.data_dir"))
    report = Path(config.get("paths.results_dir")) / "observation_windows.json"
    figure = Path(config.get("paths.figures_dir")) / "observation_windows.png"
    compression = config.get("storage.parquet_compression")
    with (
        private_output(report) as stats,
        private_output(
            directory / f"observation_windows_{landmark}h.parquet"
        ) as schedule,
        private_output(directory / f"treatment_history_{landmark}h.parquet") as hourly,
        private_output(figure) as plot,
    ):
        windows.to_parquet(schedule, index=False, compression=compression)
        history.to_parquet(hourly, index=False, compression=compression)
        plot_observation_windows(starts[["event_hour", "icu_hour"]], config, plot)
        stats.write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return summary
