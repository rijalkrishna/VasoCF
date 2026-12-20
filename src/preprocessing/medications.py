"""Point-in-time ICU medication exposure and recorded fluid balance."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..reporting.figures import plot_medications
from ..utils import Config
from ..utils.storage import private_output
from .cohort import CohortError
from .medication_source import MEDICATIONS
from .review_cohort import load_verified_cohort
from .windows import HOUR, align_events, hourly_grid

VOLUME_ML = {"ml": 1.0, "l": 1000.0}
VOLUME_ML_HOUR = {
    "ml/hour": 1.0,
    "ml/hr": 1.0,
    "ml/min": 60.0,
    "l/hour": 1000.0,
    "l/hr": 1000.0,
    "l/min": 60000.0,
}


def standardize_rate(
    target: str, rate: pd.Series, unit: pd.Series, weight: pd.Series
) -> pd.Series:
    """Convert active pressor rates without borrowing a weight from a later event.

    Args:
        target: Configured standardized rate unit.
        rate: Source infusion rates.
        unit: Lowercase rate units.
        weight: Weight in kilograms on the same record.

    Returns:
        Positive standardized rates, missing when the conversion is unsupported.
    """
    if target == "units/min":
        factor = unit.map({"units/min": 1.0, "units/hour": 1 / 60, "units/hr": 1 / 60})
    elif target == "mcg/kg/min":
        factor = unit.map({"mcg/kg/min": 1.0, "mg/kg/min": 1000.0})
        absolute = unit.map({"mcg/min": 1.0, "mg/min": 1000.0, "mg/hour": 1000 / 60})
        factor = factor.fillna(absolute / weight.where(weight.gt(1)))
    else:
        raise ValueError("Unsupported target pressor unit.")
    value = rate * factor
    return value.where(np.isfinite(value) & value.gt(0))


def _checked_events(
    rows: pd.DataFrame, windows: pd.DataFrame, landmark: int
) -> pd.DataFrame:
    """Fail closed if any downloaded event cannot be assigned to the schedule."""
    rows["source_row"] = np.arange(len(rows))
    aligned = align_events(rows, windows).sort_values("source_row")
    if len(aligned) != len(rows) or rows[["itemid", "is_output"]].isna().any().any():
        raise CohortError("Medication source contains unmatched or untimely records.")
    rows["start"] = aligned.event_hour.to_numpy()
    rows["visible"] = aligned.icu_hour.to_numpy(dtype=int)
    rows["stay"] = pd.Index(windows.stay_id).get_indexer(rows.stay_id)
    # Derive end hours from timestamps, avoiding rounding at exact hour boundaries.
    admission = windows.observation_start.to_numpy()[rows.stay]
    end = (rows.endtime - admission) / HOUR
    infusion = rows.rate.notna()
    ongoing = rows.ongoing.fillna(False)
    if (
        (rows.is_output & infusion).any()
        or (infusion & (~rows.rate.gt(0) | ~np.isfinite(rows.rate))).any()
        or (infusion & (rows.endtime.isna() != ongoing)).any()
        or (infusion & ongoing & rows.amount.notna()).any()
        or rows.endtime.lt(rows.charttime).any()
        or end.gt(landmark).any()
        or (~rows.is_output & ~infusion & ~rows.amount.gt(0)).any()
        or (rows.amount.notna() & ~np.isfinite(rows.amount)).any()
        or (rows.is_output & rows.amount.isna()).any()
    ):
        raise CohortError("Invalid administration interval, rate or amount.")
    rows["stop"] = end.where(~ongoing, landmark + 1).where(infusion, rows.start)
    return rows


def _running(rows: pd.DataFrame, hours: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find visible infusions at integer checkpoints in [start, stop)."""
    return np.nonzero(
        (rows.visible.to_numpy()[:, None] <= hours)
        & (hours < rows.stop.to_numpy()[:, None])
    )


class _Therapies:
    """Accumulate bounded event batches on a fixed stay-by-hour grid."""

    def __init__(self, config: Config, stays: int, landmark: int) -> None:
        self.pressors = config.get("features.vasopressor_itemids")
        self.units = config.get("features.dose_units")
        self.groups = config.get(MEDICATIONS.item_key)
        self.irrigant = config.get("features.irrigant_input_itemid")
        self.hours = np.arange(landmark + 1)
        shape = (stays, len(self.hours))
        self.first = np.full(shape, np.inf)
        self.overlaps_checkpoint = np.zeros(stays, dtype=bool)
        self.active = {
            k: np.zeros(shape, dtype="int8") for k in (*self.pressors, *self.groups)
        }
        self.recorded = {k: np.zeros_like(v) for k, v in self.active.items()}
        self.rates = {k: np.zeros(shape) for k in self.pressors}
        self.incoming = np.zeros(shape)
        self.outgoing = np.zeros(shape)
        self.partial = np.zeros(shape)
        self.has_input = np.zeros(shape, dtype=bool)
        self.has_output = np.zeros(shape, dtype=bool)
        self.pending = np.zeros(shape, dtype=bool)
        self.counts: Counter[str] = Counter()

    def _drug(self, name: str, rows: pd.DataFrame) -> None:
        if rows.empty:
            return
        self.counts[name] += len(rows)
        keys = (rows.stay.to_numpy(), rows.visible.to_numpy())
        self.recorded[name][keys] = 1
        position, hour = _running(rows, self.hours)
        running = (rows.stay.to_numpy()[position], hour)
        self.active[name][running] = 1
        if name in self.pressors:
            np.minimum.at(self.first, keys, rows.start.to_numpy())
            # Use retrospective overlap only in the aggregate coverage audit.
            overlaps = np.ceil(rows.start) < rows.stop
            self.overlaps_checkpoint[rows.stay[overlaps].to_numpy()] = True
            dose = standardize_rate(
                self.units[name], rows.rate, rows.rateuom, rows.weight_kg
            )
            # A missing concurrent rate makes the total unknown, not partial.
            np.add.at(self.rates[name], running, dose.to_numpy()[position])

    def _fluids(self, rows: pd.DataFrame) -> None:
        amount = rows.amount * rows.amountuom.map(VOLUME_ML)
        rate = rows.rate * rows.rateuom.map(VOLUME_ML_HOUR)
        irrigant = rows.is_output & rows.itemid.eq(self.irrigant)
        output = rows.is_output & ~irrigant & amount.notna()
        self.counts["unsupported_output_units"] += int(
            (rows.is_output & amount.isna()).sum()
        )
        self.counts["irrigant"] += int(irrigant.sum())
        keys = (rows.stay[output].to_numpy(), rows.visible[output].to_numpy())
        np.add.at(self.outgoing, keys, amount[output].to_numpy())
        self.has_output[keys] = True

        # A volumetric component contributes once. Irrigant inflow may be
        # charted with either sign in the output table.
        amount = amount.where(~irrigant, amount.abs())
        volume = (~rows.is_output | irrigant) & (
            rows.amountuom.isin(VOLUME_ML) | rate.notna()
        )
        incoming = rows.loc[volume]
        stop = incoming.stop.to_numpy()
        visible = incoming.visible.to_numpy()
        stay = incoming.stay.to_numpy()
        start = incoming.start.to_numpy()
        speed = rate[volume].to_numpy()
        total = amount[volume].to_numpy()
        self.counts["volume_inputs"] += len(incoming)
        self.counts["inputs_without_volume_rate"] += int(
            (incoming.rate.notna() & ~np.isfinite(speed)).sum()
        )

        # Book a bolus at availability and a completed infusion at the later
        # of completion and documentation. Never spread a final total backward.
        booked = np.maximum(visible, np.ceil(stop).astype(int))
        total = np.where(total > 0, total, speed * (stop - start))
        valid = (booked < len(self.hours)) & np.isfinite(total)
        keys = (stay[valid], booked[valid])
        np.add.at(self.incoming, keys, total[valid])
        self.has_input[keys] = True

        pos, hour = _running(incoming, self.hours)
        known = np.isfinite(speed[pos])
        self.pending[stay[pos[~known]], hour[~known]] = True
        pos, hour = pos[known], hour[known]
        keys = (stay[pos], hour)
        np.add.at(self.partial, keys, speed[pos] * (hour - start[pos]))
        self.has_input[keys] = True

    def consume(self, rows: pd.DataFrame) -> None:
        """Update medication intervals and volumes with one verified batch."""
        self.counts["source_rows"] += len(rows)
        self.counts["output_rows"] += int(rows.is_output.sum())
        self.counts["ongoing_infusions_at_landmark"] += int(
            (rows.rate.notna() & rows.ongoing.eq(True)).sum()
        )
        for name, item in self.pressors.items():
            self._drug(name, rows.loc[~rows.is_output & rows.itemid.eq(item)])
        for group, names in self.groups.items():
            self._drug(group, rows.loc[~rows.is_output & rows.drug.isin(names)])
        self._fluids(rows)

    def frame(self, grid: pd.MultiIndex, expected: np.ndarray) -> pd.DataFrame:
        """Calculate cumulative histories and reconcile all first starts."""
        first = np.minimum.accumulate(self.first, axis=1)
        if not np.allclose(first[:, -1], expected, rtol=0, atol=1e-9):
            raise CohortError("Medication starts differ from the verified cohort.")
        if not self.has_output.any() or not self.has_input.any():
            raise CohortError("No usable input or output volumes. Check volume units.")
        initiated = np.isfinite(first)
        output = pd.DataFrame(index=grid)
        output["vasopressor_initiated"] = initiated.ravel().astype("int8")
        output["time_since_treatment_hours"] = np.where(
            initiated, self.hours - first, 0.0
        ).ravel()
        output["vasopressor_status"] = np.maximum.reduce(
            [self.active[n] for n in self.pressors]
        ).ravel()
        for name in self.active:
            output[f"{name}_active"] = self.active[name].ravel()
            output[f"{name}_recorded"] = self.recorded[name].ravel()
            if name in self.rates:
                output[f"{name}_rate"] = self.rates[name].ravel()
        incoming = self.incoming.cumsum(axis=1) + self.partial
        outgoing = self.outgoing.cumsum(axis=1)
        output["cumulative_input_ml"] = incoming.ravel()
        output["cumulative_output_ml"] = outgoing.ravel()
        output["fluid_balance_ml"] = (incoming - outgoing).ravel()
        output["input_documented"] = np.logical_or.accumulate(
            self.has_input, axis=1
        ).ravel()
        output["output_documented"] = np.logical_or.accumulate(
            self.has_output, axis=1
        ).ravel()
        output["input_volume_pending"] = self.pending.ravel()
        return output


def build_medications(config: Config, windows: pd.DataFrame) -> dict[str, Any]:
    """Stream the private combined source into hourly medication and volume features.

    Args:
        config: Validated feature definitions and private file paths.
        windows: Verified index stays and observation bounds.

    Returns:
        Aggregate coverage, source provenance and hourly feature diagnostics.
    """
    landmark = config.get("experiment.primary_landmark")
    cohort = load_verified_cohort(config).set_index("stay_id").loc[windows.stay_id]
    state = _Therapies(config, len(windows), landmark)
    for batch in MEDICATIONS.batches(config):
        state.consume(_checked_events(batch.to_pandas(), windows, landmark))
    hourly = state.frame(
        hourly_grid(windows, landmark), cohort.time_to_vasopressor_hours.to_numpy()
    )
    active = hourly.vasopressor_status.groupby(level="stay_id").any()
    inactive = ~active.reindex(windows.stay_id).to_numpy()
    report = {
        "n": len(windows),
        "hourly_rows": len(hourly),
        "landmark_hours": landmark,
        "derived_build": config.expected_derived_build(),
        "source_datasets": config.get("database.datasets"),
        "vasopressor_itemids": state.pressors,
        "dose_units": state.units,
        "medication_groups": state.groups,
        "irrigant_input_itemid": state.irrigant,
        "events": dict(state.counts),
        "active_checkpoints": int(hourly.vasopressor_status.sum()),
        "stays_with_active_checkpoint": int(active.sum()),
        "stays_without_active_checkpoint": {
            "no_infusion_at_whole_hour": int(
                (inactive & ~state.overlaps_checkpoint).sum()
            ),
            "documentation_delay": int((inactive & state.overlaps_checkpoint).sum()),
        },
        "active_at_landmark": int(
            hourly.xs(landmark, level="icu_hour").vasopressor_status.sum()
        ),
        "unknown_rates": {k: int(np.isnan(v).sum()) for k, v in state.rates.items()},
        "stays_without_input": int((~state.has_input.any(axis=1)).sum()),
        "stays_without_output": int((~state.has_output.any(axis=1)).sum()),
        "pending_input_checkpoints": int(state.pending.sum()),
    }
    data = Path(config.get("paths.data_dir")) / f"medications_{landmark}h.parquet"
    summary = Path(config.get("paths.results_dir")) / "medications.json"
    figure = Path(config.get("paths.figures_dir")) / "medications.png"
    with (
        private_output(data) as parquet,
        private_output(summary) as stats,
        private_output(figure) as plot,
    ):
        hourly.reset_index().to_parquet(
            parquet, index=False, compression=config.get("storage.parquet_compression")
        )
        stats.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        plot_medications(hourly, config, plot)
    return report
