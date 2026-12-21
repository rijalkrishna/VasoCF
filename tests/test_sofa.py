"""Check SOFA reference agreement and temporal constraints using the real sources."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.extract_cohort import _query_parameters, main
from src.preprocessing.sofa_scoring import score_components
from src.preprocessing.sofa_source import ORGANS, REFERENCE, SOFA, chart_ids, sofa_query
from src.preprocessing.windows import HOUR, hourly_grid, load_verified_windows
from src.utils import Config

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "config_template.yaml"


def test_sofa_source_sql() -> None:
    """Require complete bindings and distinct reference and measurement rows."""
    config = Config(TEMPLATE)
    directory = ROOT / config.get("paths.sql_dir")
    params = _query_parameters(config)

    def query(key: str) -> tuple:
        return (directory / "cohort" / f"{key}.sql").read_text(), params[key]

    body = (directory / "features" / "sofa.sql").read_text()
    sql, bindings = sofa_query(config, query("candidates"), query("treatments"), body)
    names = {p.name: p for p in bindings}
    assert len(names) == len(bindings)
    assert set(names) == set(re.findall(r"@(\w+)", sql))
    assert set(re.findall(r"\{([a-z]+\.\w+)\}", sql)) <= set(
        config.access_check_tables()
    )
    assert (
        set(names["chart_ids"].values)
        == set(chart_ids(config))
        == {220739, 223900, 223901, 220339, 224700, 223835, 223849, 229314, 226732}
    )
    assert names["verbal"].value == 223900
    assert "s.endtime BETWEEN i.intime AND i.landmark_time" in body
    assert "v.charttime BETWEEN i.intime AND i.landmark_time" in body
    assert "v.storetime <= i.landmark_time" in body
    assert all(f"s.{field}" in body for field in REFERENCE)
    assert "UNION ALL" in body


@pytest.mark.parametrize(
    "options",
    [
        "--sofa-budget-gib 2",
        "--audit-sofa --sofa-budget-gib 2",
        "--extract-sofa --audit-budget-gib 2",
        "--extract-sofa --sofa-budget-gib 0",
        "--build-sofa --live",
        "--resume-sofa missing.log",
    ],
)
def test_sofa_options(monkeypatch: pytest.MonkeyPatch, options: str) -> None:
    """Block conflicting scan approvals and incompatible offline flags."""
    monkeypatch.setattr(
        sys, "argv", ["extract_cohort", "--config", str(TEMPLATE), *options.split()]
    )
    with pytest.raises(SystemExit) as exit_code:
        main()
    assert exit_code.value.code == 2


def test_configuration_guards() -> None:
    """Reject overlapping chart IDs or unsafe lookback limits."""
    config = Config(TEMPLATE)
    config.get(SOFA.item_key)["peep"][0] = config.get("sofa_audit.chart_fio2")
    with pytest.raises(ValueError, match="SOFA source"):
        config.validate_config()
    config = Config(TEMPLATE)
    config["sofa_features"]["support_gap_hours"] = 15
    with pytest.raises(ValueError, match="support_gap_hours"):
        config.validate_config()


@pytest.fixture(scope="module")
def saved() -> tuple:
    """Read private outputs and real sources with verified observation bounds."""
    settings = ROOT / "config.yaml"
    if not settings.exists():
        pytest.skip("Local MIMIC-IV settings unavailable.")
    config = Config(settings)
    for key in ("data_dir", "figures_dir", "results_dir"):
        config["paths"][key] = ROOT / config["paths"][key]
    source = SOFA.path(config)
    if not source.is_file():
        pytest.skip("Pending real chart and SOFA reference download.")
    paths = config["paths"]
    h = config.get("experiment.primary_landmark")
    series = paths["data_dir"] / f"sofa_ventilation_{h}h.parquet"
    endpoints = paths["data_dir"] / f"sofa_endpoints_{h}h.parquet"
    stats = paths["results_dir"] / "sofa_ventilation.json"
    figure = paths["figures_dir"] / "sofa_ventilation.png"
    for path in (source, series, endpoints, stats, figure):
        assert path.stat().st_mode & 0o077 == 0
    assert figure.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    report = json.loads(stats.read_text())
    windows = load_verified_windows(config)
    hourly = pd.read_parquet(series).set_index(["stay_id", "icu_hour"])
    points = pd.read_parquet(endpoints).set_index("stay_id")
    if not hourly.index.equals(hourly_grid(windows, h)) or not points.index.equals(
        pd.Index(windows.stay_id)
    ):
        pytest.fail(
            "SOFA feature keys differ from the observation grid.", pytrace=False
        )
    assert report["derived_build"] == config.expected_derived_build()
    assert report["hourly_rows"] == len(hourly)
    assert report["n"] == len(points)
    rows = pd.read_parquet(source)
    assert tuple(rows) == SOFA.fields
    bounds = windows.set_index("stay_id")
    start = rows.stay_id.map(bounds.observation_start)
    cutoff = rows.stay_id.map(bounds.prediction_time)
    audit = rows.itemid.isna()
    if (
        not rows.charttime.between(start, cutoff).all()
        or not rows.loc[~audit, "storetime"].le(cutoff[~audit]).all()
    ):
        pytest.fail("Source evidence falls outside the study window.", pytrace=False)
    assert not rows.loc[~audit, list(REFERENCE)].notna().any().any()
    chart = rows.loc[
        ~audit, ["stay_id", "itemid", "support", "charttime", "storetime", "valuenum"]
    ].copy()
    chart["elapsed"] = (chart.charttime - start[~audit]) / HOUR
    chart["stored"] = (chart.storetime - start[~audit]) / HOUR
    assert report["chart_rows"] == len(chart)
    return config, hourly, points, report, rows.loc[audit], chart


def _same(left: pd.Series, right: pd.Series, label: str) -> None:
    if not np.array_equal(
        left.to_numpy(dtype=float, na_value=np.nan),
        right.to_numpy(dtype=float, na_value=np.nan),
        equal_nan=True,
    ):
        pytest.fail(f"Mismatch in {label}.", pytrace=False)


def test_published_sofa(saved: tuple) -> None:
    """Rescore every reference row and sum the last complete window per stay."""
    config, _, _, report, ref, _ = saved
    horizon = config.get("sofa_audit.window_hours")
    rows = ref.sort_values(["stay_id", "charttime"])
    scored = score_components(rows)
    for name in ORGANS:
        _same(scored[name], rows[name], name)
    assert len(rows) == report["reference"]["hourly_rows"]
    counts = rows.groupby("stay_id").size()
    complete = counts.index[counts.ge(horizon)]
    assert len(complete) == report["reference"]["stays_with_complete_window"] > 0
    selected = rows.loc[rows.stay_id.isin(complete)].groupby("stay_id").tail(horizon)
    last = selected.groupby("stay_id").tail(1)
    maxima = scored.loc[selected.index].groupby(selected.stay_id).max().fillna(0)
    _same(maxima.sum(axis=1), last.sofa_24hours, "published rolling total")


def test_endpoint_changes(saved: tuple) -> None:
    """Preserve unknown scores and compute changes only at the relevant endpoints."""
    config, hourly, points, report, _, _ = saved
    h = config.get("experiment.primary_landmark")
    organs = hourly[[f"sofa_{key}" for key in ORGANS]]
    assert organs.min().min() >= 0 and organs.max().max() <= 4
    _same(organs.count(axis=1), hourly.sofa_components_observed, "component count")
    _same(organs.sum(axis=1, min_count=1), hourly.sofa_score, "score")
    for hour, name in ((0, "admission"), (1, "first_hour"), (h, "landmark")):
        _same(hourly.xs(hour, level=1).sofa_score, points[f"sofa_{name}"], name)
    _same(
        points.sofa_landmark - points.sofa_admission,
        points.delta_sofa,
        "admission change",
    )
    _same(
        points.sofa_landmark - points.sofa_first_hour,
        points.delta_sofa_from_first_hour,
        "first hour change",
    )
    assert int(points.delta_sofa.count()) == report["delta_available"]


def test_landmark_alignment(saved: tuple) -> None:
    """Count raw versus published differences only at identical prediction times."""
    config, _, points, report, ref, _ = saved
    end = load_verified_windows(config).set_index("stay_id").prediction_time
    paired = ref.set_index(["stay_id", "charttime"]).sofa_24hours.reindex(
        pd.MultiIndex.from_arrays([end.index, end])
    )
    paired.index = end.index
    diff = points.sofa_landmark - paired
    audit = report["reference"]
    assert audit["matched_landmark_times"] == paired.count()
    assert audit["equal_landmark_totals"] == diff.eq(0).sum()
    assert audit["higher_landmark_totals"] == diff.gt(0).sum()
    assert audit["lower_landmark_totals"] == diff.lt(0).sum()


def test_observation_times(saved: tuple) -> None:
    """Check GCS coverage and two laboratory components against raw timestamps."""
    config, hourly, _, _, _, chart = saved
    gcs = chart.loc[chart.itemid.isin(config.get("sofa_audit.gcs"))]
    first = gcs[["stored", "elapsed"]].max(axis=1).groupby(gcs.stay_id).min()
    for hour, frame in hourly.groupby(level=1):
        available = first.reindex(frame.index.get_level_values(0)).le(hour)
        _same(frame.sofa_cns.notna(), available, "GCS availability")

    from src.preprocessing.lab_source import LABS

    labs = pd.read_parquet(LABS.path(config))
    start = load_verified_windows(config).set_index("stay_id").observation_start
    for name, organ, thresholds in (
        ("platelet", "coagulation", [20, 50, 100, 150]),
        ("bilirubin", "liver", [1.2, 2, 6, 12]),
    ):
        raw = labs.loc[labs.itemid.eq(config.get(f"features.lab_itemids.{name}"))]
        limits = config.get(f"preprocessing.clinical_ranges.{name}")
        valid = raw.valuenum.between(*limits)
        for hour in (0, 1, 12, config.get("experiment.primary_landmark")):
            cutoff = raw.stay_id.map(start) + hour * HOUR
            known = raw.loc[valid & raw.charttime.le(cutoff) & raw.storetime.le(cutoff)]
            bins = np.searchsorted(thresholds, known.valuenum, side="right")
            points = pd.Series(
                4 - bins if name == "platelet" else bins, index=known.index
            )
            worst = points.groupby(known.stay_id).max()
            frame = hourly.xs(hour, level=1)
            _same(frame[f"sofa_{organ}"], worst.reindex(frame.index), name)


def test_chart_settings(saved: tuple) -> None:
    """Reconstruct FiO2 and PEEP from timely original chart values at each hour."""
    config, hourly, _, _, _, chart = saved
    limit = config.get("sofa_features.setting_max_hours")
    support = chart.dropna(subset=["support"]).copy()
    support["state"] = pd.Categorical(
        support.support,
        ["tracheostomy", "invasive", "noninvasive", "high_flow", "oxygen", "none"],
        ordered=True,
    )
    resets = {}
    for hour in hourly.index.get_level_values(1).unique():
        known = support.loc[support.elapsed.le(hour) & support.stored.le(hour)]
        devices = known.groupby(["stay_id", "elapsed"]).state.min().reset_index()
        prior = devices.groupby("stay_id").state.shift()
        changed = prior.notna() & devices.state.ne(prior)
        for feature, off in (
            ("peep", ["high_flow", "oxygen", "none"]),
            ("ventilator_fio2", ["none"]),
        ):
            stop = devices.loc[changed | devices.state.isin(off)]
            resets[hour, feature] = stop.groupby("stay_id").elapsed.max()
    for name, ids in (
        ("peep", config.get("sofa_features.chart.peep")),
        ("ventilator_fio2", [config.get("sofa_audit.chart_fio2")]),
    ):
        r = chart.loc[chart.itemid.isin(ids)].copy()
        if name == "peep":
            r = r.loc[r.valuenum.between(0, 100)]
        else:
            r = r.loc[r.valuenum.between(0.2, 1) | r.valuenum.between(20, 100)].copy()
            r.loc[r.valuenum.ge(20), "valuenum"] /= 100
        assert len(r) > 0
        for hour, frame in hourly.groupby(level=1):
            known = r.loc[r.elapsed.between(hour - limit, hour) & r.stored.le(hour)]
            stop = known.stay_id.map(resets[hour, name])
            known = known.loc[stop.isna() | known.elapsed.ge(stop)]
            recent = known.loc[
                known.elapsed.eq(known.groupby("stay_id").elapsed.transform("max"))
            ]
            values = recent.groupby("stay_id").valuenum.max()
            _same(frame[name], values.reindex(frame.index.get_level_values(0)), name)


def test_support_state(saved: tuple) -> None:
    """Check time order, support conflicts and expiry independently of the builder."""
    config, hourly, _, _, _, chart = saved
    priority = [
        "tracheostomy",
        "invasive",
        "noninvasive",
        "high_flow",
        "oxygen",
        "none",
    ]
    evidence = chart.dropna(subset=["support"]).copy()
    evidence["rank"] = evidence.support.map(dict(zip(priority, range(len(priority)))))
    gap = config.get("sofa_features.support_gap_hours")
    for hour, frame in hourly.groupby(level=1):
        active = evidence.loc[
            evidence.elapsed.le(hour)
            & evidence.stored.le(hour)
            & evidence.elapsed.gt(hour - gap)
        ]
        latest = active.loc[
            active.elapsed.eq(active.groupby("stay_id").elapsed.transform("max"))
        ]
        code = (
            latest.groupby("stay_id")["rank"]
            .min()
            .reindex(frame.index.get_level_values(0))
        )
        valid = code.notna() & code.ne(0)
        _same(
            frame.mechanical_ventilation,
            code.eq(1).astype(float).where(valid),
            "invasive ventilation",
        )
        _same(
            frame.noninvasive_ventilation,
            code.eq(2).astype(float).where(valid),
            "noninvasive ventilation",
        )
