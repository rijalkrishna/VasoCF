"""MIT-LCP SOFA thresholds and validation against published hourly inputs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .cohort import CohortError
from .sofa_source import ORGANS
from .windows import HOUR


def score_components(x: pd.DataFrame) -> pd.DataFrame:
    """Apply the six published SOFA rules, preserving unobserved components.

    Args:
        x: Hourly or interval extrema in the units of the MIT-LCP SOFA table.

    Returns:
        One nullable point value per organ system, on the input index.
    """

    def points(conditions: list[pd.Series], evidence: list[str]) -> pd.Series:
        values = np.select(conditions, [4, 3, 2, 1], default=0)
        return pd.Series(values, index=x.index).where(x[evidence].notna().any(axis=1))

    result = pd.DataFrame(index=x.index)
    vent = x.pao2fio2ratio_vent
    ratio = np.fmin(vent, x.pao2fio2ratio_novent)
    result["respiration"] = points(
        [vent < 100, vent < 200, ratio < 300, ratio < 400],
        ["pao2fio2ratio_vent", "pao2fio2ratio_novent"],
    )
    result["coagulation"] = points(
        [x.platelet_min < cut for cut in (20, 50, 100, 150)], ["platelet_min"]
    )
    result["liver"] = points(
        [x.bilirubin_max >= cut for cut in (12, 6, 2, 1.2)], ["bilirubin_max"]
    )
    epi, nor, dop = x.rate_epinephrine, x.rate_norepinephrine, x.rate_dopamine
    result["cardiovascular"] = points(
        [
            (dop > 15) | (epi > 0.1) | (nor > 0.1),
            (dop > 5) | (epi <= 0.1) | (nor <= 0.1),
            (dop > 0) | (x.rate_dobutamine > 0),
            x.meanbp_min < 70,
        ],
        [
            "rate_epinephrine",
            "rate_norepinephrine",
            "rate_dopamine",
            "rate_dobutamine",
            "meanbp_min",
        ],
    )
    gcs = x.gcs_min
    result["cns"] = points(
        [gcs < 6, gcs.between(6, 9), gcs.between(10, 12), gcs.between(13, 14)],
        ["gcs_min"],
    )
    cr = x.creatinine_max
    result["renal"] = points(
        [
            (cr >= 5) | (x.uo_24hr < 200),
            (cr >= 3.5) | (x.uo_24hr < 500),
            cr >= 2,
            cr >= 1.2,
        ],
        ["creatinine_max", "uo_24hr"],
    )
    return result


def verify_reference(
    reference: pd.DataFrame, windows: pd.DataFrame, hours: int
) -> dict[str, int]:
    """Rescore the actual published inputs, including complete rolling windows.

    Args:
        reference: Timed reference rows from the verified derived release.
        windows: Eligible stays and their closed observation windows.
        hours: Published SOFA horizon.

    Returns:
        Counts of verified hourly and full-window results.
    """
    bounds = windows.set_index("stay_id")
    rows = reference.sort_values(["stay_id", "charttime"]).reset_index(drop=True)
    times = rows.charttime
    groups = rows.groupby("stay_id", sort=False)
    if (
        set(rows.stay_id) != set(bounds.index)
        or not times.between(
            rows.stay_id.map(bounds.observation_start),
            rows.stay_id.map(bounds.prediction_time),
        ).all()
        or not groups.charttime.diff().dropna().eq(HOUR).all()
    ):
        raise CohortError("Published SOFA hours or stay coverage differ.")
    calculated = score_components(rows)
    for organ in ORGANS:
        if not np.array_equal(calculated[organ], rows[organ], equal_nan=True):
            raise CohortError(f"Published SOFA point mismatch for {organ}.")
    totals = rows[[f"{name}_24hours" for name in ORGANS]]
    if not totals.sum(axis=1, min_count=len(ORGANS)).eq(rows.sofa_24hours).all():
        raise CohortError("Published SOFA total differs from its components.")
    # Earlier reference windows may include measurements before ICU admission.
    complete = groups.cumcount().ge(hours - 1)
    rolling = (
        calculated.fillna(0)
        .groupby(rows.stay_id, sort=False)
        .rolling(hours)
        .max()
        .droplevel(0)
    )
    if not complete.any() or not np.array_equal(
        rolling.loc[complete].to_numpy(), totals.loc[complete].to_numpy()
    ):
        raise CohortError("Complete rolling SOFA windows do not match the release.")
    return {
        "hourly_rows": len(rows),
        "complete_windows": int(complete.sum()),
        "stays_with_complete_window": rows.loc[complete, "stay_id"].nunique(),
    }
