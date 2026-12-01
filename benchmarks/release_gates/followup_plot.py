"""Manuscript figure for rare-slice label budgets."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.ticker import (  # noqa: E402
    FixedLocator,
    FuncFormatter,
    NullLocator,
    PercentFormatter,
)

STYLES = {
    "slice_v05": ("v0.5.0", "#175ca7", "-", "o"),
    "normal_mixture": ("Normal mixture", "#087a62", "--", "s"),
    "empirical_bernstein": ("Empirical Bernstein", "#ac4600", "-.", "^"),
    "multinomial_mixture": ("Multinomial mixture", "#742b73", ":", "d"),
}


def render(study: dict, output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), sharex=True, sharey=True)
    trials, budgets = study["trials_per_cell"], study["budgets"]
    for row, prevalence in enumerate((0.005, 0.02)):
        for col, discordance in enumerate((0.26, 0.80)):
            ax = axes[row, col]
            cell = next(
                c
                for c in study["cells"]
                if c["scenario"] == "strong_harm"
                and c["suite_checks"] == 1
                and c["prevalence"] == prevalence
                and c["discordance"] == discordance
            )
            for method, (label, color, linestyle, marker) in STYLES.items():
                points = cell["methods"][method]
                ax.plot(
                    budgets,
                    [p["correct"] / trials for p in points],
                    label=label,
                    color=color,
                    linestyle=linestyle,
                    marker=marker,
                    linewidth=1.65,
                    markersize=4,
                    clip_on=False,
                )
            ax.set_title(
                f"{prevalence:.1%} slice · {discordance:.0%} discordance",
                loc="left",
                fontsize=10,
                weight="bold",
            )
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator(budgets))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n / 1000:g}k"))
            ax.yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1]))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_ylim(-0.04, 1.04)
            ax.tick_params(axis="both", labelsize=9, length=0, pad=5)
            ax.grid(axis="y", linewidth=0.6, color="#d9dfe5")
            ax.set_axisbelow(True)
            ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
        axes[row, 0].set_ylabel("Correct block rate")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=4, frameon=False, fontsize=9)
    fig.text(0.54, 0.073, "Total fresh labels (not just matching rows)", ha="center", fontsize=10)
    fig.suptitle(
        "Sample efficiency depends on both slice size and discordance",
        x=0.08,
        ha="left",
        fontsize=15,
        weight="bold",
    )
    fig.text(
        0.08,
        0.92,
        f"12-point accuracy drop, 2-point tolerance, {trials:,} streams per panel",
        fontsize=10,
        color="#425469",
    )
    fig.subplots_adjust(top=0.84, bottom=0.15, left=0.09, right=0.98, hspace=0.27, wspace=0.12)
    fig.savefig(output / "rare-slice-power.png", dpi=180)
    with matplotlib.rc_context({"svg.hashsalt": "modeldiff-followup-v1"}):
        fig.savefig(output / "rare-slice-power.svg", metadata={"Date": None})
    plt.close(fig)
