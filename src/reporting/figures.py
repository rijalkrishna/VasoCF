"""Aggregate study figures for local use."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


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
