"""Availability-aware SOFA trajectories, ventilation settings and endpoint changes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from ..reporting.figures import plot_sofa
from ..utils import Config
from ..utils.storage import private_output
from .cohort import CohortError
from .sofa_evidence import collect_evidence
from .sofa_scoring import score_components, verify_reference
from .sofa_source import ORGANS
from .ventilation import chart_evidence, read_sofa_source
from .windows import hourly_grid


def _endpoints(hourly: pd.DataFrame, landmark: int) -> pd.DataFrame:
    endpoints = pd.DataFrame()
    for hour, name in ((0, "admission"), (1, "first_hour"), (landmark, "landmark")):
        rows = hourly.xs(hour, level="icu_hour")
        endpoints[f"sofa_{name}"] = rows.sofa_score
        endpoints[f"components_{name}"] = rows.sofa_components_observed
    endpoints["delta_sofa"] = endpoints.sofa_landmark - endpoints.sofa_admission
    endpoints["delta_sofa_from_first_hour"] = (
        endpoints.sofa_landmark - endpoints.sofa_first_hour
    )
    return endpoints


def build_sofa(config: Config, windows: pd.DataFrame) -> dict[str, Any]:
    """Verify published scoring and construct strict hourly and endpoint features.

    Args:
        config: Verified MIMIC release, study timing, and private output paths.
        windows: Verified clinical observation bounds, one row per stay.

    Returns:
        Aggregate coverage and independent reference checks.
    """
    landmark = config.get("experiment.primary_landmark")
    horizon = config.get("sofa_audit.window_hours")
    if landmark != horizon:
        raise CohortError("SOFA feature extraction requires the 24-hour landmark.")
    grid = hourly_grid(windows, landmark)
    charts, reference = read_sofa_source(config, windows)
    checks = verify_reference(reference, windows, horizon)
    inputs, arterial, fractions = collect_evidence(config, windows, grid)
    settings, chart_inputs = chart_evidence(
        config, windows, charts, arterial, fractions
    )
    if not settings.index.is_unique or not settings.index.sort_values().equals(
        grid.sort_values()
    ):
        raise CohortError("Ventilation checkpoints differ from the verified schedule.")
    scores = score_components(inputs.join(chart_inputs))
    hourly = scores.add_prefix("sofa_").astype("Int8")
    hourly["sofa_components_observed"] = scores.count(axis=1).astype("int8")
    # Missing components contribute zero only when there is some evidence.
    hourly["sofa_score"] = scores.sum(axis=1, min_count=1).astype("Int8")
    hourly = hourly.join(settings)
    endpoints = _endpoints(hourly, landmark)
    if endpoints.sofa_landmark.count() == 0:
        raise CohortError("No observable SOFA assessments at prediction.")
    # Compare only identical endpoints. The published series follows a
    # different clock and lacks storage times for the original observations.
    cutoff = windows.set_index("stay_id").prediction_time
    aligned = reference.loc[
        reference.charttime.eq(reference.stay_id.map(cutoff))
    ].set_index("stay_id")
    comparison = endpoints.sofa_landmark.reindex(aligned.index) - aligned.sofa_24hours
    checks["matched_landmark_times"] = len(aligned)
    checks["equal_landmark_totals"] = int(comparison.eq(0).sum())
    checks["lower_landmark_totals"] = int(comparison.lt(0).sum())
    checks["higher_landmark_totals"] = int(comparison.gt(0).sum())
    coverage = {}
    for hour in (0, 1, landmark):
        snapshot = hourly.xs(hour, level="icu_hour")
        coverage[hour] = {
            name: int(snapshot[f"sofa_{name}"].count()) for name in ORGANS
        }
        coverage[hour]["scored"] = int(snapshot.sofa_score.count())
        coverage[hour]["complete"] = int(
            snapshot.sofa_components_observed.eq(len(ORGANS)).sum()
        )
    report = {
        "n": len(windows),
        "landmark_hours": landmark,
        "derived_build": config.expected_derived_build(),
        "source_datasets": config.get("database.datasets"),
        "sofa_features": config["sofa_features"],
        "sofa_audit": config["sofa_audit"],
        "chart_rows": len(charts),
        "reference": checks,
        "hourly_rows": len(hourly),
        "coverage": coverage,
        "delta_available": int(endpoints.delta_sofa.count()),
        "first_hour_change_available": int(
            endpoints.delta_sofa_from_first_hour.count()
        ),
        "ventilation_checkpoints": {
            key: int(hourly[key].count())
            for key in ("mechanical_ventilation", "ventilator_fio2", "peep")
        },
        "invasive_checkpoints": int(hourly.mechanical_ventilation.sum()),
    }
    data = Path(config.get("paths.data_dir"))
    compression = config.get("storage.parquet_compression")
    summary = Path(config.get("paths.results_dir")) / "sofa_ventilation.json"
    figure = Path(config.get("paths.figures_dir")) / "sofa_ventilation.png"
    with (
        private_output(data / f"sofa_ventilation_{landmark}h.parquet") as series,
        private_output(data / f"sofa_endpoints_{landmark}h.parquet") as points,
        private_output(summary) as stats,
        private_output(figure) as plot,
    ):
        hourly.reset_index().to_parquet(series, index=False, compression=compression)
        endpoints.reset_index().to_parquet(points, index=False, compression=compression)
        plot_sofa(hourly, landmark, plot)
        stats.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return report
