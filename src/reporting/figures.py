"""Study figures for private local use."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ..utils.config import Config


def plot_vasopressor_timing(hours: pd.Series, landmark: int, path: Path) -> None:
    """Write a headless, hourly histogram including starts at the landmark."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(9, 4.8), layout="constrained")
    ax = fig.subplots()
    ax.hist(hours, bins=range(landmark + 1), color="#126E73", edgecolor="white")
    median = hours.median()
    ax.axvline(median, color="#A23E20", ls="--", lw=2, label=f"Median {median:.1f} h")
    ax.set(
        xlabel="Hours since ICU admission",
        ylabel="Patients",
        xlim=(0, landmark),
    )
    ax.set_title(
        f"Time to first vasopressor  ·  {len(hours):,} patients",
        loc="left",
        pad=14,
        weight="bold",
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(path, format="png", dpi=160)


def plot_observation_windows(starts: pd.DataFrame, config: Config, path: Path) -> None:
    """Plot the study schedule and observed examples using only relative hours.

    Args:
        starts: First administration hour and first visible hourly checkpoint.
        config: Landmark and outcome assessment settings.
        path: Private PNG destination.
    """
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    landmark = config.get("experiment.primary_landmark")
    stability = config.get("outcomes.stability_icu_hour")
    sofa = config.get("outcomes.sofa_icu_hour")
    followup = config.get("outcomes.followup_days")
    event = starts["event_hour"]
    midpoint = landmark / 2
    groups = (
        ("At admission", event.eq(0)),
        ("First half", event.gt(0) & event.lt(midpoint)),
        ("Second half", event.ge(midpoint) & event.lt(landmark)),
        ("At prediction", event.eq(landmark)),
    )
    examples = []
    for label, select in groups:
        group = starts.loc[select].sort_values(["event_hour", "icu_hour"])
        if len(group):
            row = group.iloc[len(group) // 2]
            examples.append((label, row["event_hour"], row["icu_hour"]))

    ink, muted, rule = "#152E43", "#455F70", "#CBD8DE"
    teal, orange = "#006C69", "#B94919"
    fig = Figure(figsize=(13, 7.4), facecolor="white")
    fig.text(
        0.048,
        0.923,
        "Observation and prediction windows",
        size=22,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.048,
        0.867,
        f"Prediction uses data available by ICU hour {landmark}. "
        f"Mortality follow-up ends {followup} days later.",
        size=12,
        color=muted,
    )
    schedule = fig.add_axes([0.09, 0.648, 0.8, 0.19])
    schedule.set(xlim=(0, 1), ylim=(-1, 1))
    schedule.axis("off")
    # Mark the compressed interval between the acute assessments and follow-up.
    schedule.plot([0, 1], [0, 0], lw=3, color=rule)
    schedule.plot([0, 0.24], [0, 0], lw=9, color=teal)
    for x in (0.848, 0.86):
        schedule.plot([x - 0.005, x + 0.005], [-0.095, 0.095], color="white", lw=6)
        schedule.plot([x - 0.005, x + 0.005], [-0.095, 0.095], color=muted, lw=1.2)
    milestones = (
        (0.0, "ICU admission", "Hour 0"),
        (0.24, "Prediction", f"Hour {landmark}"),
        (0.48, "Hemodynamic stability", f"Hour {stability}"),
        (0.72, "SOFA assessment", f"Hour {sofa}"),
        (1.0, "Mortality", f"Day {followup} after prediction"),
    )
    for x, label, time in milestones:
        color = teal if x <= 0.24 else ink
        schedule.plot(
            x, 0, "o", color=color, ms=11, mec="white", mew=1.5, clip_on=False
        )
        schedule.text(x, 0.3, label, ha="center", size=11, color=color, weight="bold")
        schedule.text(x, -0.48, time, ha="center", color=muted, size=10.5)
    fig.add_artist(Line2D([0.048, 0.952], [0.631, 0.631], color=rule, lw=1))
    fig.text(0.048, 0.56, "First vasopressor dose", size=16, weight="bold", color=ink)
    fig.legend(
        handles=[
            Line2D([], [], color=orange, marker="D", ls="", label="Dose started"),
            Line2D([], [], color=teal, lw=3, marker="o", label="Initiation known"),
        ],
        loc="center",
        bbox_to_anchor=(0.555, 0.572),
        ncol=2,
        frameon=False,
        labelcolor=ink,
        fontsize=11,
    )
    fig.text(
        0.89,
        0.56,
        "Hours since start\nat prediction",
        ha="center",
        size=10.5,
        color=muted,
        weight="bold",
    )
    ax = fig.add_axes([0.2, 0.193, 0.585, 0.327])
    count = len(examples)
    ax.set(xlim=(0, landmark), ylim=(-0.5, count - 0.5), yticks=[])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E5ECEF", lw=1)
    ax.tick_params(axis="x", labelsize=10, colors=muted, length=0, pad=6)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Hours from ICU admission", size=11, color=ink, labelpad=6)
    for i, (label, start, visible) in enumerate(examples):
        y = count - 1 - i
        ax.text(
            -0.26,
            y,
            label,
            transform=ax.get_yaxis_transform(),
            va="center",
            color=ink,
            size=11,
            weight="bold",
        )
        ax.hlines(y, 0, landmark, color=rule, lw=3)
        ax.hlines(y, visible, landmark, color=teal, lw=4)
        ax.plot(visible, y, "o", color=teal, ms=11, clip_on=False)
        ax.plot(start, y, "D", color=orange, ms=7, mec="white", mew=1, clip_on=False)
        ax.text(
            1.18,
            y,
            f"{landmark-start:.1f} h",
            transform=ax.get_yaxis_transform(),
            ha="center",
            va="center",
            size=12,
            weight="bold",
            color=ink,
        )
    fig.text(
        0.048,
        0.044,
        "Each row shows one observed stay. A dose counts at the first hourly "
        "checkpoint when it has been both given and recorded.",
        size=10.5,
        color=muted,
    )
    fig.savefig(path, format="png", dpi=180)


def plot_vital_signs(hourly: pd.DataFrame, config: Config, path: Path) -> None:
    """Show three observed stays with differing measurement coverage.

    Args:
        hourly: Stay and hour indexed readings with pre-fill missingness flags.
        config: ICU prediction horizon in hours.
        path: Owner-only PNG destination.
    """
    labels = {
        "heart_rate": "Heart rate\nbeats/min",
        "map": "MAP\nmmHg",
        "sbp": "SBP\nmmHg",
        "dbp": "DBP\nmmHg",
        "spo2": "SpO₂\n%",
        "temperature": "Temperature\n°C",
        "resp_rate": "Respiration\nbreaths/min",
    }
    _plot_measurements(hourly, config, path, labels, "Vital signs", "Observed mean")


def plot_lab_values(hourly: pd.DataFrame, config: Config, path: Path) -> None:
    """Plot observed lab medians, carried values and remaining gaps in real stays."""
    labels = {
        "lactate": "Lactate\nmmol/L",
        "creatinine": "Creatinine\nmg/dL",
        "wbc": "WBC\n10³/µL",
        "platelet": "Platelets\n10³/µL",
        "bilirubin": "Bilirubin\nmg/dL",
        "ph": "Blood pH",
        "pao2": "PaO₂\nmmHg",
        "fio2": "FiO₂\nfraction",
        "pao2_fio2": "PaO₂/FiO₂\nmmHg",
    }
    _plot_measurements(hourly, config, path, labels, "Lab values", "Observed median")


def _plot_measurements(
    hourly: pd.DataFrame,
    config: Config,
    path: Path,
    labels: dict[str, str],
    title: str,
    observed_label: str,
) -> None:
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    flags = hourly[[f"{name}_missing" for name in labels]]
    coverage = (1 - flags).mean(axis=1).groupby(level="stay_id", sort=False).mean()
    coverage = coverage.sort_values(kind="stable")
    positions = sorted({round((len(coverage) - 1) * q) for q in (0.1, 0.5, 0.9)})
    examples = coverage.iloc[positions]
    landmark = config.get("experiment.primary_landmark")
    ink, measured, carried, gap = "#22334A", "#00766D", "#B66219", "#A13854"
    height = round(2.3 + 1.3 * len(labels), 1)
    fig = Figure(figsize=(4 * len(examples) + 1.6, height))
    axes = fig.subplots(
        len(labels), len(examples), sharex=True, sharey="row", squeeze=False
    )
    fig.subplots_adjust(
        left=0.12, right=0.98, bottom=0.08, top=0.86, hspace=0.37, wspace=0.10
    )
    fig.text(
        0.04,
        0.958,
        f"{title} during ICU observation",
        size=20,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.04,
        0.926,
        "Each column shows one stay. Coverage is measured before forward fill.",
        color=ink,
        size=11,
    )
    for col, (stay, fraction) in enumerate(examples.items()):
        sample = hourly.xs(stay, level="stay_id")
        hours = sample.index
        axes[0, col].set_title(
            f"Stay {col + 1}   ·   {fraction:.0%} observed",
            color=ink,
            weight="bold",
            pad=12,
        )
        for row, (name, label) in enumerate(labels.items()):
            ax = axes[row, col]
            values = sample[name]
            missing = sample[f"{name}_missing"].astype(bool)
            ax.plot(hours, values, lw=1.1, color="#ABBCCB")
            ax.plot(hours, values.where(~missing), "o", ms=4.5, color=measured)
            ax.plot(hours, values.where(missing), "s", ms=4, mfc="white", mec=carried)
            gaps = hours[values.isna()]
            ax.plot(
                gaps,
                [0.035] * len(gaps),
                "|",
                ms=7,
                color=gap,
                transform=ax.get_xaxis_transform(),
                clip_on=False,
            )
            ax.set_xlim(-0.5, landmark + 0.5)
            ax.margins(y=0.21)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#E5EBF0")
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#CAD4DA")
            ax.tick_params(colors=ink, length=0, labelsize=9)
            if col == 0:
                ax.set_ylabel(
                    label, rotation=0, ha="right", va="center", labelpad=12, color=ink
                )
    axes[-1, 0].set_xticks(sorted({round(landmark * i / 6) for i in range(7)}))
    fig.supxlabel("Hours since ICU admission", y=0.026, color=ink)
    keys = [
        Line2D([], [], ls="", marker="o", color=measured, label=observed_label),
        Line2D(
            [],
            [],
            ls="",
            marker="s",
            color=carried,
            mfc="white",
            label="Carried forward",
        ),
        Line2D([], [], ls="", marker="|", ms=10, color=gap, label="Still missing"),
    ]
    fig.legend(
        handles=keys,
        loc="upper right",
        bbox_to_anchor=(0.986, 0.986),
        ncol=3,
        frameon=False,
        labelcolor=ink,
    )
    fig.savefig(path, format="png", dpi=160)


def plot_medications(hourly: pd.DataFrame, config: Config, path: Path) -> None:
    """Plot selected real treatment timelines without identifiers or dates.

    Args:
        hourly: Medication and volume features indexed by stay and ICU hour.
        config: Study landmark and medication names.
        path: Staged private PNG destination.
    """
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    landmark = config.get("experiment.primary_landmark")
    last = hourly.xs(landmark, level="icu_hour")
    starts = (landmark - last.time_since_treatment_hours).sort_values(kind="stable")
    drugs = list(config.get("features.vasopressor_itemids"))
    names = [*drugs, *config.get("features.medication_groups")]
    fig = Figure(figsize=(14, 7.5))
    fig.subplots_adjust(
        left=0.125, right=0.98, top=0.84, bottom=0.16, wspace=0.17, hspace=0.11
    )
    panels = fig.subplots(2, 3, sharex=True, height_ratios=[1.25, 1])
    fig.suptitle(
        "Vasopressor timing and recorded fluid balance", weight="bold", size=17
    )
    lines = {
        "cumulative_input_ml": ("Input", "#216DAB"),
        "cumulative_output_ml": ("Output", "#AE5616"),
        "fluid_balance_ml": ("Net", "#126E64"),
    }
    handles = [
        Line2D([], [], ls="", marker="s", color="#19756E", label="Running"),
        Line2D([], [], ls="", marker=".", color="#17283F", label="New record"),
        Line2D([], [], ls="--", color="#87438D", label="First dose"),
        *(
            Line2D([], [], color=color, lw=2, label=label)
            for label, color in lines.values()
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        frameon=False,
        borderaxespad=1.0,
    )
    for col, quantile in enumerate((0.2, 0.5, 0.8)):
        index = round((len(starts) - 1) * quantile)
        sample = hourly.loc[starts.index[index]]
        start = starts.iloc[index]
        top, bottom = panels[:, col]
        top.set_title(f"First dose at {start:.1f} h", loc="left", weight="bold", pad=12)
        for row, name in enumerate(names):
            active = sample.index[sample[f"{name}_active"].eq(1)]
            recorded = sample.index[sample[f"{name}_recorded"].eq(1)]
            top.scatter(active, [row] * len(active), marker="s", s=72, color="#19756E")
            top.scatter(recorded, [row] * len(recorded), s=10, color="#17283F")
        top.set_yticks(
            range(len(names)), [n.capitalize() for n in names] if col == 0 else []
        )
        top.set_ylim(len(names) - 0.5, -0.5)
        top.grid(axis="y", color="#E0E6ED")
        top.axhline(len(drugs) - 0.5, color="#8096A4", lw=1)
        bottom.axhline(0, color="#A8B6BE", lw=1)
        for name, (label, color) in lines.items():
            bottom.step(
                sample.index,
                sample[name] / 1000,
                where="post",
                color=color,
                label=label,
                lw=2,
            )
        bottom.set_xlabel("Hours since ICU admission")
        bottom.set_xlim(-0.6, landmark + 0.6)
        bottom.set_xticks(sorted({round(landmark * i / 6) for i in range(7)}))
        if col == 0:
            bottom.set_ylabel("Recorded volume (L)")
        for ax in (top, bottom):
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#E0E6ED")
            ax.axvline(start, ls="--", color="#87438D", lw=1.4)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(length=0, pad=6)
    fig.savefig(path, format="png", dpi=160)


def plot_sofa(hourly: pd.DataFrame, landmark: int, path: Path) -> None:
    """Show three private stays at admission, first hour and prediction.

    Args:
        hourly: SOFA point values on the verified hourly grid.
        landmark: Prediction time in hours.
        path: Private staged PNG path.
    """
    import numpy as np
    from matplotlib.colors import ListedColormap
    from matplotlib.figure import Figure

    labels = {
        "respiration": "Respiratory",
        "coagulation": "Coagulation",
        "liver": "Liver",
        "cardiovascular": "Cardiovascular",
        "cns": "Neurologic",
        "renal": "Renal",
    }
    first = hourly.xs(1, level="icu_hour")
    last = hourly.xs(landmark, level="icu_hour")
    pool = last.loc[first.sofa_score.notna(), "sofa_score"].dropna()
    if len(pool) < 3:
        pool = last.sofa_score.dropna()
    pool = pool.sort_values(kind="stable")
    examples = [pool.index[round((len(pool) - 1) * q)] for q in (0.2, 0.5, 0.8)]
    baseline = hourly.xs(0, level="icu_hour").sofa_score.dropna()
    observed = baseline.index.intersection(last.sofa_score.dropna().index)
    if len(observed) and not observed.isin(examples).any():
        examples[0] = observed[0]
    fig = Figure(figsize=(12, 6.6))
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.20, top=0.78, wspace=0.12)
    fig.suptitle(
        "SOFA components during ICU observation", weight="bold", size=17, y=0.96
    )
    fig.text(
        0.5,
        0.88,
        "Each score uses evidence available by the named checkpoint.",
        ha="center",
    )
    palette = ListedColormap(["#E0F1EE", "#ABDAD4", "#62B8B3", "#166B71", "#133F54"])
    palette.set_bad("#F0F1F4")
    for col, (ax, stay) in enumerate(zip(axes, examples)):
        sample = hourly.loc[stay].loc[[0, 1, landmark]]
        points = (
            sample[[f"sofa_{k}" for k in labels]]
            .to_numpy(dtype=float, na_value=np.nan)
            .T
        )
        ax.imshow(points, cmap=palette, vmin=0, vmax=4, aspect="auto")
        ax.set_title(f"Stay {col+1}", pad=10, weight="bold", loc="left")
        ax.set_yticks(range(len(labels)), list(labels.values()) if col == 0 else [])
        ax.set_xticks(range(3), ["Admission", "Hour 1", f"Hour {landmark}"])
        ax.tick_params(length=0, pad=7)
        ax.spines[:].set_visible(False)
        for (row, x), point in np.ndenumerate(points):
            ax.text(
                x,
                row,
                "—" if np.isnan(point) else str(int(point)),
                ha="center",
                va="center",
                color="white" if point >= 3 else "#143246",
                weight="bold",
            )
        for x, score in enumerate(sample.sofa_score):
            ax.text(
                x,
                -0.16,
                "—" if pd.isna(score) else str(int(score)),
                transform=ax.get_xaxis_transform(),
                ha="center",
                weight="bold",
                size=12,
            )
        if not col:
            ax.text(
                -0.06, -0.16, "Total", transform=ax.transAxes, ha="right", weight="bold"
            )
    fig.text(
        0.5,
        0.04,
        "—  Unavailable     ·     Partial totals sum observed components only.",
        ha="center",
        color="#41536A",
    )
    fig.savefig(path, format="png", dpi=160)


def plot_time_series(hourly: pd.DataFrame, landmark: int, path: Path) -> None:
    """Plot aligned multi-modal hourly trajectories for three de-identified stays.

    Args:
        hourly: Unified hourly features indexed by stay_id and icu_hour.
        landmark: Prediction hour closing the observation window.
        path: Staged private PNG destination.
    """
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    last = hourly.xs(landmark, level="icu_hour")
    starts = (landmark - last["time_since_treatment_hours"]).sort_values(kind="stable")
    examples = [
        (
            starts.index[round((len(starts) - 1) * q)],
            starts.iloc[round((len(starts) - 1) * q)],
        )
        for q in (0.2, 0.5, 0.8)
    ]

    ink = "#183344"
    observed_color = "#136F63"
    carried_color = "#2C73B8"
    accent = "#87438D"
    grid_color = "#E5EBF0"
    rows = [
        ("map", "MAP\n(mmHg)", "map_missing", 65.0),
        ("lactate", "Lactate\n(mmol/L)", "lactate_missing", None),
        ("sofa_score", "SOFA\n(points)", None, None),
        ("vasopressor_status", "Pressor &\nvent status", None, None),
    ]

    fig = Figure(figsize=(14, 8.6))
    fig.subplots_adjust(
        left=0.11, right=0.98, top=0.86, bottom=0.12, wspace=0.15, hspace=0.22
    )
    axes = fig.subplots(len(rows), len(examples), sharex=True, sharey="row")
    fig.suptitle(
        "Unified ICU hourly time series during observation",
        weight="bold",
        size=18,
        color=ink,
        y=0.96,
    )
    fig.text(
        0.5,
        0.915,
        "Aligned across vitals, labs, SOFA, ventilation, and treatment timing "
        "(relative hours only).",
        ha="center",
        color=ink,
        size=10.5,
    )
    xticks = sorted({round(landmark * i / 6) for i in range(7)})

    for col, (stay, start_hour) in enumerate(examples):
        sample = hourly.loc[stay]
        hours = sample.index
        axes[0, col].set_title(
            f"Stay {col + 1}  ·  first dose {start_hour:.1f} h",
            loc="left",
            weight="bold",
            color=ink,
            pad=10,
        )
        for row_idx, (field, label, miss_col, ref_line) in enumerate(rows):
            ax = axes[row_idx, col]
            if field == "vasopressor_status":
                active = sample["vasopressor_status"].eq(1)
                initiated = sample["vasopressor_initiated"].eq(1)
                invasive = sample["mechanical_ventilation"].eq(1)
                ax.step(
                    hours,
                    initiated.astype(float),
                    where="post",
                    color="#7FA6C9",
                    lw=1.6,
                    ls=":",
                )
                ax.bar(
                    hours[active],
                    0.75,
                    width=0.75,
                    bottom=0.0,
                    color=observed_color,
                    alpha=0.85,
                    align="center",
                )
                ax.bar(
                    hours[invasive],
                    0.22,
                    width=0.75,
                    bottom=1.08,
                    color="#C26A2D",
                    alpha=0.85,
                    align="center",
                )
                ax.set_yticks([0.38, 1.19])
                ax.set_yticklabels(["Pressor", "Invasive"] if col == 0 else [])
                ax.set_ylim(-0.08, 1.45)
            elif field == "sofa_score":
                vals = sample[field].astype(float)
                ax.step(hours, vals, where="post", color=ink, lw=1.8)
                ax.plot(hours, vals, "o", ms=3.5, color=ink)
                ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
                ax.margins(y=0.18)
            else:
                vals = sample[field].astype(float)
                missing = sample[miss_col].astype(bool)
                ax.plot(hours, vals, lw=1.2, color="#ABBCCB")
                ax.plot(hours, vals.where(~missing), "o", ms=4.2, color=observed_color)
                ax.plot(
                    hours,
                    vals.where(missing),
                    "s",
                    ms=3.8,
                    mfc="white",
                    mec=carried_color,
                )
                if ref_line is not None:
                    ax.axhline(ref_line, color="#B64E4E", lw=1.0, ls="--", alpha=0.8)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
                ax.margins(y=0.2)

            ax.axvline(start_hour, color=accent, ls="--", lw=1.2, alpha=0.85)
            ax.set_xlim(-0.6, landmark + 0.6)
            ax.set_xticks(xticks)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=grid_color)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(colors=ink, length=0, labelsize=9)
            if col == 0:
                ax.set_ylabel(label, color=ink, labelpad=10)
            if row_idx == len(rows) - 1:
                ax.set_xlabel("Hours since ICU admission", color=ink)

    handles = [
        Line2D([], [], ls="", marker="o", color=observed_color, label="Observed"),
        Line2D(
            [],
            [],
            ls="",
            marker="s",
            color=carried_color,
            mfc="white",
            label="Carried forward",
        ),
        Line2D([], [], color="#7FA6C9", lw=1.6, ls=":", label="Initiated"),
        Line2D([], [], color=observed_color, lw=6, label="Running pressor"),
        Line2D([], [], color="#C26A2D", lw=6, label="Invasive vent"),
        Line2D([], [], color=accent, ls="--", lw=1.4, label="First dose"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        frameon=False,
        bbox_to_anchor=(0.5, 0.015),
        labelcolor=ink,
    )
    fig.savefig(path, format="png", dpi=160)


def plot_calibration_curve(
    calibration: dict[str, Any],
    y_prob: pd.Series | Any,
    model_label: str,
    auroc: float,
    brier: float,
    path: Path,
) -> None:
    """Plot a reliability diagram and predicted-probability distribution.

    Args:
        calibration: Bin statistics dict returned by calibration_bins.
        y_prob: Predicted positive-class probabilities for the evaluated split.
        model_label: Display name for the model.
        auroc: Evaluated AUROC shown in the subtitle.
        brier: Evaluated Brier score shown in the subtitle.
        path: Staged private PNG destination.
    """
    from matplotlib.figure import Figure

    ink = "#183344"
    primary = "#136F63"
    grid_color = "#E5EBF0"
    bins = [row for row in calibration["bins"] if row["count"] > 0]
    preds = [row["mean_predicted"] for row in bins]
    obs = [row["observed_rate"] for row in bins]
    counts = [row["count"] for row in bins]

    fig = Figure(figsize=(8.0, 6.8))
    fig.subplots_adjust(left=0.13, right=0.96, top=0.84, bottom=0.11, hspace=0.22)
    top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=[2.4, 1.0])

    fig.suptitle(f"{model_label} calibration curve", weight="bold", size=16, color=ink)
    fig.text(
        0.5,
        0.895,
        f"Validation set  ·  AUROC {auroc:.3f}  ·  "
        f"Brier {brier:.4f}  ·  ECE {calibration['ece']:.4f}",
        ha="center",
        color=ink,
        size=10.5,
    )

    top.plot([0, 1], [0, 1], ls="--", color="#7F8C9B", lw=1.3, label="Perfect")
    top.plot(preds, obs, "-o", color=primary, lw=2.0, ms=6.5, label=model_label)
    for x, y, count in zip(preds, obs, counts):
        top.annotate(
            f"n={count}",
            (x, y),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=7.5,
            color="#41536A",
        )
    top.set_ylabel("Observed 28-day mortality", color=ink)
    top.set_ylim(-0.04, 1.05)
    top.set_xlim(-0.02, 1.02)
    top.grid(color=grid_color)
    top.spines[["top", "right"]].set_visible(False)
    top.legend(loc="upper left", frameon=False, labelcolor=ink)

    bottom.hist(y_prob, bins=20, range=(0, 1), color="#2C73B8", alpha=0.8, ec="white")
    bottom.set_ylabel("Stays", color=ink)
    bottom.set_xlabel("Predicted probability of 28-day mortality", color=ink)
    bottom.grid(axis="y", color=grid_color)
    bottom.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, format="png", dpi=160)


def plot_feature_importance(
    coef_df: pd.DataFrame,
    model_label: str,
    path: Path,
    top_k: int = 20,
) -> None:
    """Plot top standardized model coefficients with 95% bootstrap CIs.

    Args:
        coef_df: Coefficient table sorted by |coef| with ci_lower and ci_upper.
        model_label: Display name for the model.
        path: Staged private PNG destination.
        top_k: Number of top features by absolute coefficient to plot.
    """
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    subset = coef_df.head(top_k).iloc[::-1]
    ink = "#183344"
    risk_color = "#B64E4E"
    prot_color = "#136F63"
    colors = [risk_color if v >= 0 else prot_color for v in subset["coef"]]

    fig = Figure(figsize=(9.5, 0.36 * len(subset) + 2.1))
    ax = fig.subplots()
    fig.subplots_adjust(left=0.33, right=0.96, top=0.86, bottom=0.12)
    fig.suptitle(
        f"{model_label} top {len(subset)} coefficients",
        weight="bold",
        size=15,
        color=ink,
    )
    fig.text(
        0.5,
        0.905,
        "Standardized log-odds coefficients with 95% patient-level bootstrap CIs.",
        ha="center",
        color=ink,
        size=10,
    )

    y_pos = list(range(len(subset)))
    xerr_low = subset["coef"] - subset["ci_lower"]
    xerr_high = subset["ci_upper"] - subset["coef"]
    ax.axvline(0.0, ls="--", color="#7F8C9B", lw=1.2)
    for idx, (y, val, lo, hi, color) in enumerate(
        zip(y_pos, subset["coef"], xerr_low, xerr_high, colors)
    ):
        ax.errorbar(
            val,
            y,
            xerr=[[max(0.0, lo)], [max(0.0, hi)]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=1.6,
            capsize=3,
            ms=5.5,
        )
    ax.set_yticks(y_pos, subset["feature"])
    ax.set_xlabel("Log-odds coefficient per 1-SD change (binary: 0 -> 1)", color=ink)
    ax.grid(axis="x", color="#E5EBF0")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=ink, labelsize=9)
    handles = [
        Line2D([], [], ls="", marker="o", color=risk_color, label="Higher mortality"),
        Line2D([], [], ls="", marker="o", color=prot_color, label="Lower mortality"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=False, labelcolor=ink)
    fig.savefig(path, format="png", dpi=160)
