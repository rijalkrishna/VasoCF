"""Point-in-time ventilation, gas exchange and neurologic evidence."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils import Config
from .cohort import CohortError
from .labs import SPECIMEN
from .sofa_source import CHART, REFERENCE, SOFA, chart_ids
from .windows import align_events

# At the same chart time the first recognized support category takes priority.
SUPPORT = ("tracheostomy", "invasive", "noninvasive", "high_flow", "oxygen", "none")
SUPPORT_CODE = {name: -i for i, name in enumerate(SUPPORT)}


def read_sofa_source(
    config: Config, windows: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate the private download and isolate audit rows before alignment."""
    charts, references = [], []
    for batch in SOFA.batches(config):
        rows = batch.to_pandas()
        audit = rows.itemid.isna()
        if (
            rows.loc[~audit, list(REFERENCE)].notna().any().any()
            or rows.loc[audit, ["storetime", "valuenum", "support"]].notna().any().any()
            or rows.loc[audit, "sofa_24hours"].isna().any()
        ):
            raise CohortError("Mixed chart and SOFA reference fields.")
        if audit.any():
            references.append(rows.loc[audit, ["stay_id", "charttime", *REFERENCE]])
        if audit.all():
            continue
        chart = rows.loc[~audit, list(CHART)].copy()
        chart["source_row"] = np.arange(len(chart))
        aligned = align_events(chart, windows)
        if (
            len(aligned) != len(chart)
            or not aligned.itemid.isin(chart_ids(config)).all()
        ):
            raise CohortError("Unexpected SOFA chart time or item.")
        aligned["support"] = chart.support.to_numpy()[aligned.source_row]
        if not aligned.support.dropna().isin(SUPPORT).all():
            raise CohortError("Unexpected ventilation category.")
        charts.append(aligned)
    if not charts or not references:
        raise CohortError("Missing chart or SOFA reference evidence.")
    return pd.concat(charts, ignore_index=True), pd.concat(
        references, ignore_index=True
    )


def _gcs(rows: pd.DataFrame, items: list[int], lookback: int) -> pd.Series:
    scores = (
        rows.groupby(["stay_id", "event_hour", "itemid"])
        .valuenum.max()
        .unstack("itemid")
        .reindex(columns=items)
    )
    scores.columns = ["eye", "verbal", "motor"]
    normal = {"eye": 4, "verbal": 5, "motor": 6}
    for name, maximum in normal.items():
        scores[name] = scores[name].where(
            scores[name].between(int(name != "verbal"), maximum)
        )
    scores = scores.dropna(how="all")
    previous = scores.groupby(level=0).shift()
    gap = (
        scores.index.get_level_values(1)
        .to_series(index=scores.index)
        .groupby(level=0)
        .diff()
    )
    previous.loc[gap.ge(lookback)] = np.nan
    intubated = scores.verbal.fillna(previous.verbal).eq(0)
    previous.loc[previous.verbal.eq(0)] = np.nan
    total = scores.fillna(previous).fillna(normal).sum(axis=1)
    return total.mask(intubated, 15).groupby(level=0).min()


def _chart_signals(chart: pd.DataFrame, config: Config) -> dict[str, pd.DataFrame]:
    items = config.get(SOFA.item_key)
    support = chart.loc[chart.support.notna()].copy()
    support["value"] = support.support.map(SUPPORT_CODE)
    peep = chart.loc[chart.itemid.isin(items["peep"])].copy()
    peep["value"] = peep.valuenum.where(peep.valuenum.between(0, 100))
    oxygen = chart.loc[chart.itemid.eq(config.get("sofa_audit.chart_fio2"))].copy()
    fraction = oxygen.valuenum
    oxygen["value"] = fraction.where(fraction.between(0.20, 1)).fillna(
        fraction.where(fraction.between(20, 100)) / 100
    )
    streams = {"ventilation_status": support, "peep": peep, "ventilator_fio2": oxygen}
    return {
        name: rows.loc[
            rows.value.notna(), ["stay_id", "event_hour", "icu_hour", "value"]
        ].sort_values(["event_hour", "value", "icu_hour"])
        for name, rows in streams.items()
    }


def _settings(
    streams: dict[str, pd.DataFrame], hour: int, stays: pd.Index, config: Config
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    snapshot = pd.DataFrame(index=stays)
    visible = {name: rows.loc[rows.icu_hour.le(hour)] for name, rows in streams.items()}
    support = visible["ventilation_status"].drop_duplicates(
        ["stay_id", "event_hour"], keep="last"
    )
    # A device change invalidates a setting carried from the earlier device.
    # A new reading at the transition time takes precedence over the reset.
    previous = support.groupby("stay_id").value.shift()
    changed = previous.notna() & support.value.ne(previous)
    for name, reset in (
        ("peep", changed | support.value.le(SUPPORT_CODE["high_flow"])),
        ("ventilator_fio2", changed | support.value.eq(SUPPORT_CODE["none"])),
    ):
        stops = support.loc[reset].assign(value=np.nan)
        visible[name] = pd.concat([stops, visible[name]]).sort_values(
            "event_hour", kind="stable"
        )
    for name, known in visible.items():
        latest = known.drop_duplicates("stay_id", keep="last").set_index("stay_id")
        age = hour - latest.event_hour
        if name == "ventilation_status":
            current = age.lt(config.get("sofa_features.support_gap_hours"))
        else:
            current = (
                age.le(config.get("sofa_features.setting_max_hours"))
                & latest.value.notna()
            )
        snapshot[name] = latest.value.where(current)
        snapshot[f"{name}_missing"] = (
            ~stays.isin(latest.index[current & latest.icu_hour.eq(hour)])
        ).astype("int8")
    state = snapshot.ventilation_status.map(
        {-i: name for i, name in enumerate(SUPPORT)}
    )
    snapshot["ventilation_status"] = state
    # A tracheostomy by itself cannot establish positive-pressure ventilation.
    established = state.notna() & state.ne("tracheostomy")
    snapshot["mechanical_ventilation"] = (
        state.eq("invasive").astype(float).where(established)
    )
    snapshot["noninvasive_ventilation"] = (
        state.eq("noninvasive").astype(float).where(established)
    )
    return snapshot, visible


def _at_draw(
    gas: pd.DataFrame, rows: pd.DataFrame, hours: int, inclusive: bool
) -> pd.Series:
    """Match the most recent visible setting at or before each arterial draw."""
    prior = rows[["stay_id", "event_hour", "value"]].rename(
        columns={"event_hour": "setting_hour", "value": "setting"}
    )
    matched = pd.merge_asof(
        gas[["stay_id", "event_hour"]],
        prior,
        by="stay_id",
        left_on="event_hour",
        right_on="setting_hour",
        direction="backward",
    )
    age = matched.event_hour - matched.setting_hour
    return matched.setting.where(age.le(hours) if inclusive else age.lt(hours))


def _gas_ratios(
    pressure: pd.DataFrame,
    fractions: pd.DataFrame,
    visible: dict[str, pd.DataFrame],
    hour: int,
    config: Config,
) -> tuple[pd.Series, pd.Series]:
    gas = pressure.loc[pressure.icu_hour.le(hour)].reset_index(drop=True)
    lab = fractions.loc[fractions.icu_hour.le(hour)].groupby(SPECIMEN).value.median()
    paired = gas.join(lab.rename("fio2"), on=SPECIMEN)
    oxygen = _at_draw(
        gas,
        visible["ventilator_fio2"],
        config.get("sofa_audit.fio2_lookback_hours"),
        True,
    )
    support = _at_draw(
        gas,
        visible["ventilation_status"],
        config.get("sofa_features.support_gap_hours"),
        False,
    )
    ratio = gas.value / paired.fio2.fillna(oxygen)
    invasive = support.eq(SUPPORT_CODE["invasive"])
    return (
        ratio.where(invasive).groupby(gas.stay_id).min(),
        ratio.where(~invasive).groupby(gas.stay_id).min(),
    )


def chart_evidence(
    config: Config,
    windows: pd.DataFrame,
    chart: pd.DataFrame,
    arterial: pd.DataFrame,
    fractions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reevaluate all visible GCS observations and arterial gases at each checkpoint.

    Args:
        config: Study windows and measurement IDs.
        windows: Verified ICU admission and prediction bounds.
        chart: Available chart observations, excluding all reference fields.
        arterial: Timed oxygen pressures with arterial confirmation.
        fractions: Laboratory FiO2 records with specimen keys.

    Returns:
        Hourly ventilation settings and the corresponding SOFA inputs.
    """
    items = config.get("sofa_audit.gcs")
    gcs = chart.loc[chart.itemid.isin(items)]
    streams = _chart_signals(chart, config)
    stays = pd.Index(windows.stay_id)
    pressure = arterial.sort_values("event_hour")
    snapshots = []
    for hour in range(config.get("experiment.primary_landmark") + 1):
        snapshot, visible = _settings(streams, hour, stays, config)
        snapshot["icu_hour"] = hour
        snapshot["gcs_min"] = _gcs(
            gcs.loc[gcs.icu_hour.le(hour)],
            items,
            config.get("sofa_features.gcs_lookback_hours"),
        )
        vent, other = _gas_ratios(pressure, fractions, visible, hour, config)
        snapshot["pao2fio2ratio_vent"] = vent
        snapshot["pao2fio2ratio_novent"] = other
        snapshots.append(snapshot)
    data = pd.concat(snapshots).set_index("icu_hour", append=True)
    inputs = ["gcs_min", "pao2fio2ratio_vent", "pao2fio2ratio_novent"]
    return data.drop(columns=inputs), data[inputs]
