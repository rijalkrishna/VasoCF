"""Build hourly laboratory medians and specimen-matched oxygenation ratios."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..reporting.figures import plot_lab_values
from ..utils import Config
from ..utils.config import LAB_TESTS
from ..utils.storage import private_output
from .cohort import CohortError
from .lab_source import LABS
from .windows import align_events, fill_hourly, hourly_grid

LAB_UNITS = {
    "lactate": "mmol/L",
    "creatinine": "mg/dL",
    "wbc": "10^3/uL",
    "platelet": "10^3/uL",
    "bilirubin": "mg/dL",
    "ph": "pH",
    "pao2": "mmHg",
    "fio2": "fraction",
    "pao2_fio2": "mmHg",
}
SPECIMEN = ["stay_id", "specimen_id"]
CHECKPOINT = ["stay_id", "icu_hour"]

# Multiply the reported value by the factor for its source unit.
_COUNT_FACTORS = {
    "k/ul": 1.0,
    "10^3/ul": 1.0,
    "10^9/l": 1.0,
    "k/mm3": 1.0,
    "cells/ul": 0.001,
    "/ul": 0.001,
    "cells/mm3": 0.001,
}
_FACTORS = {
    "lactate": {"mmol/l": 1.0, "mg/dl": 0.111, "umol/l": 0.001},
    "creatinine": {"mg/dl": 1.0, "umol/l": 1 / 88.4, "mg/l": 0.1},
    "wbc": _COUNT_FACTORS,
    "platelet": _COUNT_FACTORS,
    "bilirubin": {"mg/dl": 1.0, "umol/l": 1 / 17.1, "mg/l": 0.1},
    "ph": {"": 1.0, "ph": 1.0, "units": 1.0, "phunits": 1.0},
    "pao2": {"mmhg": 1.0, "torr": 1.0, "kpa": 1000 / 133.322},
}


def standardize_lab(name: str, values: pd.Series, units: pd.Series) -> pd.Series:
    """Convert numerical results into the units listed in LAB_UNITS.

    Args:
        name: Laboratory concept from the configured item mapping.
        values: Reported numbers for this concept.
        units: Corresponding source unit strings.

    Returns:
        Standardized numbers with unsupported units and nonfinite results masked.
    """
    numeric = pd.to_numeric(values, errors="coerce").astype("float64")
    numeric = numeric.where(np.isfinite(numeric))
    unit = (
        units.fillna("")
        .astype(str)
        .str.casefold()
        .str.replace(r"\s+", "", regex=True)
        .str.replace("μ", "u", regex=False)
        .str.replace("³", "^3", regex=False)
        .str.replace("⁹", "^9", regex=False)
    )
    if name == "fio2":
        # The lab item can contain a fraction even when labelled as percent.
        supported = unit.isin(["", "%", "percent", "fraction", "units"])
        fraction = numeric.where(numeric.le(1), numeric / 100)
        return fraction.where(supported & fraction.gt(0.2) & fraction.le(1))
    factors = unit.map(_FACTORS[name])
    # Remove conversion roundoff at inclusive range endpoints.
    return numeric.where(factors.eq(1), (numeric * factors).round(12))


def _read_events(config: Config, windows: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    frames = []
    markers = []
    for batch in LABS.batches(config):
        frame = batch.to_pandas()
        empty = frame.itemid.isna()
        if frame.loc[empty].drop(columns="stay_id").notna().any().any():
            raise CohortError("Incomplete lab source row.")
        markers.extend(frame.loc[empty, "stay_id"])
        if empty.all():
            continue
        events = frame.loc[~empty]
        aligned = align_events(events, windows)
        if len(aligned) != len(events):
            raise CohortError("Lab timestamp or stay outside the observation windows.")
        frames.append(aligned)
    if not frames:
        raise CohortError("No laboratory records in the private extract.")
    # A specimen or checkpoint can span multiple Arrow batches.
    events = pd.concat(frames, ignore_index=True)
    missing = set(windows.stay_id) - set(events.stay_id)
    if missing != set(markers) or len(missing) != len(markers):
        raise CohortError("Lab stay coverage differs from the saved cohort.")
    ids = config.get(LABS.item_key)
    events["test"] = events.itemid.map({item: name for name, item in ids.items()})
    if events.test.isna().any():
        raise CohortError("Unrecognized lab item ID.")
    return events, len(missing)


def _arterial_pressures(pressures: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    labels = events.loc[
        events.test.eq("specimen") & events.specimen_id.notna(),
        [*SPECIMEN, "icu_hour", "is_arterial"],
    ]
    if labels.groupby(SPECIMEN).is_arterial.nunique().gt(1).any():
        raise CohortError("Conflicting arterial labels for a blood gas specimen.")
    arterial = labels.loc[labels.is_arterial.eq(True)]
    confirmed = arterial.groupby(SPECIMEN).icu_hour.min().rename("confirmed")
    matched = pressures.join(
        confirmed, on=SPECIMEN, how="inner", validate="many_to_one"
    )
    matched["icu_hour"] = np.maximum(matched.icu_hour, matched.confirmed)
    return matched.drop(columns="confirmed")


def paired_oxygen_ratios(pao2: pd.DataFrame, fio2: pd.DataFrame) -> pd.DataFrame:
    """Compute a ratio once per arterial specimen at its first complete checkpoint.

    Args:
        pao2: Validated arterial oxygen pressures in mmHg with confirmation times.
        fio2: Validated laboratory oxygen fractions before imputation.

    Returns:
        Stay, hour and ratio for each matched specimen. For repeated entries use
        only results already visible when the pair first becomes complete.
    """
    first_pressure = pao2.groupby(SPECIMEN).icu_hour.min().rename("pressure_hour")
    first_fraction = fio2.groupby(SPECIMEN).icu_hour.min().rename("fraction_hour")
    pairs = pd.concat([first_pressure, first_fraction], axis=1, join="inner")
    pairs["icu_hour"] = pairs.max(axis=1).astype("int64")

    def visible_median(rows: pd.DataFrame) -> pd.Series:
        known = rows.join(pairs.icu_hour.rename("paired"), on=SPECIMEN, how="inner")
        return (
            known.loc[known.icu_hour.le(known.paired)].groupby(SPECIMEN).value.median()
        )

    pairs["value"] = visible_median(pao2) / visible_median(fio2)
    return pairs.reset_index()[[*CHECKPOINT, "value"]]


def _lab_medians(
    events: pd.DataFrame, config: Config, grid: pd.MultiIndex
) -> tuple[pd.DataFrame, dict[str, Any]]:
    readings = {}
    stats = {}
    for name in LAB_TESTS:
        group = events.loc[events.test.eq(name)]
        values = standardize_lab(name, group.valuenum, group.valueuom)
        bounds = config.get(f"preprocessing.clinical_ranges.{name}")
        valid = values.between(*bounds)
        rows = group.loc[valid, [*SPECIMEN, "icu_hour"]].copy()
        rows["value"] = values.loc[valid]
        stats[name] = {
            "measurements": len(group),
            "missing_numeric": int(group.valuenum.isna().sum()),
            "unusable_value_or_unit": int(
                (group.valuenum.notna() & values.isna()).sum()
            ),
            "outside_range": int((values.notna() & ~valid).sum()),
            "clinical_range": bounds,
        }
        if name == "pao2":
            rows = _arterial_pressures(rows, events)
            stats[name]["without_arterial_confirmation"] = int(valid.sum()) - len(rows)
        readings[name] = rows
    readings["pao2_fio2"] = paired_oxygen_ratios(readings["pao2"], readings["fio2"])
    stats["pao2_fio2"] = {}
    medians = pd.DataFrame(index=grid)
    for name, rows in readings.items():
        grouped = rows.groupby(CHECKPOINT).value
        medians[name] = grouped.median().reindex(grid)
        stats[name].update(
            unit=LAB_UNITS[name],
            valid_readings=len(rows),
            checkpoints_with_multiple_readings=int(grouped.size().gt(1).sum()),
        )
    if not medians.notna().any().any():
        raise CohortError("No usable laboratory results. Review units and item IDs.")
    return medians, stats


def build_labs(config: Config, windows: pd.DataFrame) -> dict[str, Any]:
    """Build private hourly features from the saved lab source.

    Args:
        config: Validated study rules and output locations.
        windows: Verified observation bounds and stay keys.

    Returns:
        Aggregate source, range, pairing and imputation counts.
    """
    landmark = config.get("experiment.primary_landmark")
    events, missing = _read_events(config, windows)
    medians, stats = _lab_medians(events, config, hourly_grid(windows, landmark))
    limit = config.get("preprocessing.imputation_limits.labs_max_hours")
    hourly = fill_hourly(medians, dict.fromkeys(medians.columns, limit))
    for name, counts in stats.items():
        observed = int(medians[name].count())
        remaining = int(hourly[name].isna().sum())
        counts.update(
            observed=observed,
            forward_filled=len(hourly) - observed - remaining,
            unfilled=remaining,
        )
    report = {
        "n": len(windows),
        "hourly_rows": len(hourly),
        "landmark_hours": landmark,
        "derived_build": config.expected_derived_build(),
        "source_datasets": config.get("database.datasets"),
        "itemids": config.get(LABS.item_key),
        "stays_without_events": missing,
        "specimen_annotations": int(events.test.eq("specimen").sum()),
        "fill_limit_hours": limit,
        "labs": stats,
    }
    data = Path(config.get("paths.data_dir")) / f"lab_values_{landmark}h.parquet"
    summary = Path(config.get("paths.results_dir")) / "lab_values.json"
    figure = Path(config.get("paths.figures_dir")) / "lab_values.png"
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
        plot_lab_values(hourly, config, plot)
    return report
