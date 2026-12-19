"""Hourly vital signs available to the model at each ICU checkpoint."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..reporting.figures import plot_vital_signs
from ..utils import Config
from ..utils.config import VITAL_SIGNS
from ..utils.storage import private_output
from .cohort import CohortError
from .vital_source import vital_batches
from .windows import align_events, fill_hourly, hourly_grid


def clean_readings(values: pd.Series, source: str, config: Config) -> pd.Series:
    """Convert a single item group to study units and mask out-of-range values.

    Args:
        values: Numerical chart values before any averaging.
        source: Configured item group, separating the two temperature units.
        config: Inclusive clinical ranges in the output units.

    Returns:
        A series with unusable measurements replaced by missing values.
    """
    values = pd.to_numeric(values, errors="coerce").astype("float64")
    if source == "temperature_f":
        values = (values - 32) / 1.8
        source = "temperature"
    lower, upper = config.get(f"preprocessing.clinical_ranges.{source}")
    return values.where(values.between(lower, upper))


def _hourly_means(
    windows: pd.DataFrame, config: Config
) -> tuple[pd.DataFrame, dict[str, Any]]:
    groups = config.get("features.vital_sign_itemids")
    sources = {item: name for name, ids in groups.items() for item in ids}
    grid = hourly_grid(windows, config.get("experiment.primary_landmark"))
    # Keep sums and counts across batches so each valid reading has equal weight.
    sums = np.zeros((len(grid), len(VITAL_SIGNS)), dtype="float64")
    counts = np.zeros_like(sums, dtype="int64")
    stats = {
        name: {"measurements": 0, "missing_numeric": 0, "outside_range": 0}
        for name in VITAL_SIGNS
    }
    seen = set()
    empty = set()
    delayed = 0
    for batch in vital_batches(config):
        frame = batch.to_pandas()
        # A left join produces one null marker for a stay with no timely readings.
        marker = frame["itemid"].isna()
        if (
            frame.loc[marker, ["charttime", "storetime", "valuenum"]]
            .notna()
            .any()
            .any()
        ):
            raise CohortError("Incomplete vital sign source row.")
        empty.update(frame.loc[marker, "stay_id"])
        events = frame.loc[~marker]
        if events.empty:
            continue
        rows = align_events(events, windows)
        if len(rows) != len(events):
            raise CohortError("Vital sign stay or timestamp outside the saved windows.")
        seen.update(rows["stay_id"].unique())
        delayed += int((rows["icu_hour"] > np.ceil(rows["event_hour"])).sum())
        source = rows["itemid"].map(sources)
        if source.isna().any():
            raise CohortError("Unrecognized vital sign item ID.")
        for group, readings in rows.groupby(source, sort=False):
            name = "temperature" if group == "temperature_f" else group
            column = VITAL_SIGNS.index(name)
            values = clean_readings(readings["valuenum"], group, config)
            missing = int(readings["valuenum"].isna().sum())
            stats[name]["measurements"] += len(readings)
            stats[name]["missing_numeric"] += missing
            stats[name]["outside_range"] += int(values.isna().sum()) - missing
            valid = values.notna()
            keys = pd.MultiIndex.from_frame(
                readings.loc[valid, ["stay_id", "icu_hour"]]
            )
            positions = grid.get_indexer(keys)
            if (positions < 0).any():
                raise CohortError("Invalid vital sign availability checkpoint.")
            np.add.at(sums[:, column], positions, values.loc[valid].to_numpy())
            np.add.at(counts[:, column], positions, 1)

    if seen & empty or (seen | empty) != set(windows["stay_id"]):
        raise CohortError("Vital sign source stay coverage differs from the cohort.")
    if (counts.sum(axis=0) == 0).any():
        raise CohortError(
            "A vital sign has no valid readings across the entire cohort."
        )
    means = pd.DataFrame(sums / np.where(counts, counts, np.nan), grid, VITAL_SIGNS)
    for column, name in enumerate(VITAL_SIGNS):
        stats[name]["valid_readings"] = int(counts[:, column].sum())
        stats[name]["checkpoints_with_multiple_readings"] = int(
            (counts[:, column] > 1).sum()
        )
    return means, {
        "stays_without_events": len(empty),
        "readings_delayed_past_chart_checkpoint": delayed,
        "vital_signs": stats,
    }


def build_vitals(config: Config, windows: pd.DataFrame) -> dict[str, Any]:
    """Replay private events and save hourly features, aggregate checks and plots.

    Args:
        config: Verified local source, feature rules and output locations.
        windows: Replayed stay keys and cutoff times from load_verified_windows.

    Returns:
        The aggregate coverage and provenance report.
    """
    means, report = _hourly_means(windows, config)
    hourly = fill_hourly(means, config.get("preprocessing.imputation_limits"))
    landmark = config.get("experiment.primary_landmark")
    report.update(
        n=len(windows),
        hourly_rows=len(hourly),
        landmark_hours=landmark,
        derived_build=config.expected_derived_build(),
        source_datasets=config.get("database.datasets"),
        itemids=config.get("features.vital_sign_itemids"),
    )
    for name, stats in report["vital_signs"].items():
        observed = int(means[name].notna().sum())
        remaining = int(hourly[name].isna().sum())
        stats.update(
            clinical_range=config.get(f"preprocessing.clinical_ranges.{name}"),
            fill_limit_hours=config.get(f"preprocessing.imputation_limits.{name}"),
            observed=observed,
            forward_filled=len(hourly) - observed - remaining,
            unfilled=remaining,
        )
    data = Path(config.get("paths.data_dir")) / f"vital_signs_{landmark}h.parquet"
    summary = Path(config.get("paths.results_dir")) / "vital_signs.json"
    figure = Path(config.get("paths.figures_dir")) / "vital_signs.png"
    with (
        private_output(data) as parquet,
        private_output(summary) as stats_path,
        private_output(figure) as plot,
    ):
        hourly.reset_index().to_parquet(
            parquet, index=False, compression=config.get("storage.parquet_compression")
        )
        stats_path.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        plot_vital_signs(hourly, config, plot)
    return report
