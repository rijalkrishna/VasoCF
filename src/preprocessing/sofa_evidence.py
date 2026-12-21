"""Build time-limited SOFA evidence from the saved ICU and laboratory sources."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils import Config
from .cohort import CohortError
from .labs import SPECIMEN, _arterial_pressures, _read_events, standardize_lab
from .medication_source import MEDICATIONS
from .medications import VOLUME_ML, _checked_events, standardize_rate
from .vital_source import VITALS
from .vitals import clean_readings
from .windows import HOUR, align_events

KEY = ["stay_id", "icu_hour"]


def _extreme(rows: pd.DataFrame, grid: pd.MultiIndex, maximum: bool) -> pd.Series:
    grouped = rows.groupby(KEY).value
    hourly = (grouped.max() if maximum else grouped.min()).reindex(grid)
    by_stay = hourly.groupby(level="stay_id")
    worst = by_stay.cummax() if maximum else by_stay.cummin()
    return worst.groupby(level="stay_id").ffill()


def _vitals(config: Config, windows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ids = config.get("features.vital_sign_itemids")
    frames = []
    for batch in VITALS.batches(config):
        rows = batch.to_pandas()
        selected = rows.loc[rows.itemid.isin(ids["map"] + ids["heart_rate"])]
        aligned = align_events(selected, windows)
        if len(selected) != len(aligned):
            raise CohortError("Invalid vital sign time for SOFA.")
        frames.append(aligned)
    readings = pd.concat(frames, ignore_index=True)
    bp = readings.loc[readings.itemid.isin(ids["map"])].copy()
    bp["value"] = clean_readings(bp.valuenum, "map", config)
    heart = readings.loc[readings.itemid.isin(ids["heart_rate"]), [*KEY, "charttime"]]
    return bp, heart


def _medications(
    config: Config, windows: pd.DataFrame, inputs: pd.DataFrame
) -> pd.DataFrame:
    hours = config.get("experiment.primary_landmark")
    pressors = config.get("features.vasopressor_itemids")
    ids = {k: pressors[k] for k in ("norepinephrine", "epinephrine", "dopamine")}
    ids["dobutamine"] = config.get("sofa_audit.dobutamine")
    urine_ids = config.get("sofa_features.urine")
    frames = []
    for batch in MEDICATIONS.batches(config):
        events = _checked_events(batch.to_pandas(), windows, hours)
        frames.append(events.loc[events.itemid.isin([*ids.values(), *urine_ids])])
    rows = pd.concat(frames, ignore_index=True).rename(columns={"visible": "icu_hour"})
    # MIT-LCP samples intervals at endpoints strictly after start, including stop.
    # A delayed record contributes to the history only once it has been stored.
    endpoint = np.floor(rows.start) + 1
    eligible = ~rows.is_output & rows.rate.gt(0) & endpoint.le(rows.stop)
    for drug, item in ids.items():
        doses = rows.loc[eligible & rows.itemid.eq(item)].copy()
        doses["icu_hour"] = np.maximum(
            doses.icu_hour, endpoint.loc[doses.index]
        ).astype(int)
        doses["value"] = doses.rate
        if drug != "dobutamine":
            doses["value"] = standardize_rate(
                config.get(f"features.dose_units.{drug}"),
                doses.rate,
                doses.rateuom,
                doses.weight_kg,
            )
        inputs[f"rate_{drug}"] = _extreme(doses, inputs.index, True)
    urine = rows.loc[rows.is_output & rows.itemid.isin(urine_ids)].copy()
    ml = urine.amount * urine.amountuom.map(VOLUME_ML)
    irrigant = urine.itemid.eq(config.get("features.irrigant_input_itemid"))
    urine["value"] = ml.where(~irrigant, -ml.abs())
    return urine.loc[urine.value.notna(), [*KEY, "charttime", "value"]]


def _urine_volume(
    urine: pd.DataFrame, heart: pd.DataFrame, hour: int, admission: pd.Series
) -> pd.Series:
    """Reconstruct the published urine coverage rule using only visible records."""
    # The first interval begins at the first observed heart-rate chart time.
    first = heart.loc[heart.icu_hour.le(hour)].groupby("stay_id").charttime.min()
    flow = (
        urine.loc[urine.icu_hour.le(hour)]
        .groupby(["stay_id", "charttime"])
        .value.sum()
        .reset_index()
    )
    flow["charttime"] = flow.charttime.astype("datetime64[ns]")
    flow["origin"] = flow.stay_id.map(first)
    flow = flow.loc[flow.origin.notna()].copy()
    flow["total"] = flow.groupby("stay_id").value.cumsum()
    # The earliest included output accounts for its preceding chart interval.
    # Subtract the cumulative volume just before the inclusive 23-hour window.
    flow["cutoff"] = flow.charttime - 23 * HOUR
    prior = flow[["stay_id", "charttime", "total"]].rename(
        columns={"charttime": "prior_time", "total": "prior_total"}
    )
    matched = pd.merge_asof(
        flow.sort_values("cutoff"),
        prior.sort_values("prior_time"),
        by="stay_id",
        left_on="cutoff",
        right_on="prior_time",
        allow_exact_matches=False,
    )
    origin = matched.prior_time.fillna(matched.origin)
    duration = (matched.charttime.dt.floor("min") - origin.dt.floor("min")) / HOUR
    volume = matched.total - matched.prior_total.fillna(0)
    normalized = 24 * volume / duration.where(duration.between(22, 30))
    # Use the maximum normalized reading within each hour, then score the worst hour.
    relative_hour = np.ceil((matched.charttime - matched.stay_id.map(admission)) / HOUR)
    by_hour = normalized.groupby([matched.stay_id, relative_hour]).max()
    return by_hour.groupby(level=0).min()


def collect_evidence(
    config: Config, windows: pd.DataFrame, grid: pd.MultiIndex
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Collect extrema and timed arterial gas records on the verified grid.

    Args:
        config: Source selection, clinical ranges and landmark.
        windows: Verified observation bounds.
        grid: All selected stays and elapsed ICU hours.

    Returns:
        Available cardiovascular, renal, coagulation and liver inputs, plus
        arterial pressure and laboratory oxygen fraction records.
    """
    inputs = pd.DataFrame(index=grid)
    bp, heart = _vitals(config, windows)
    inputs["meanbp_min"] = _extreme(bp, grid, False)
    urine = _medications(config, windows, inputs)
    inputs["uo_24hr"] = np.nan
    for hour in range(22, config.get("experiment.primary_landmark") + 1):
        volume = _urine_volume(
            urine, heart, hour, windows.set_index("stay_id").observation_start
        )
        inputs.loc[(slice(None), hour), "uo_24hr"] = volume.reindex(
            windows.stay_id
        ).to_numpy()

    labs, _ = _read_events(config, windows)
    gases = {}
    for name in ("creatinine", "platelet", "bilirubin", "pao2", "fio2"):
        readings = labs.loc[labs.test.eq(name)].copy()
        value = standardize_lab(name, readings.valuenum, readings.valueuom)
        bounds = config.get(f"preprocessing.clinical_ranges.{name}")
        readings["value"] = value.where(value.between(*bounds))
        if name in ("pao2", "fio2"):
            gases[name] = readings.dropna(subset=["value", "specimen_id"])[
                [*SPECIMEN, "event_hour", "icu_hour", "value"]
            ]
        else:
            maximum = name != "platelet"
            inputs[name + ("_max" if maximum else "_min")] = _extreme(
                readings, grid, maximum
            )
    arterial = _arterial_pressures(gases["pao2"], labs)
    return inputs, arterial, gases["fio2"]
