"""Render the manuscript-style label-budget figure from aggregate results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, PercentFormatter  # noqa: E402

STYLES = {
    "global_v05": ("Global v0.5.0", "#702963", ":", "d"),
    "fixed_horizon": ("Fixed horizon", "#4b5563", "--", "s"),
    "repeated_fixed_time": ("Repeated fixed-time", "#bd5515", "-.", "^"),
    "slice_v05": ("Slice v0.5.0", "#175ca7", "-", "o"),
    "normal_mixture": ("Normal mixture", "#087a62", "--", "P"),
}


def render(study: dict, output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), sharex=True, sharey=True)
    cells = [cell for cell in study["cells"] if cell["scenario"] == "strong_harm"]
    trials = study["trials_per_cell"]
    for column, cell in enumerate(cells):
        axes[0, column].set_title(
            f"{'Common' if column == 0 else 'Rare'} slice · {cell['prevalence']:.0%} of rows",
            loc="left",
            fontsize=11,
            weight="bold",
        )
        for row, metric in enumerate(("correct", "false_pass")):
            ax = axes[row, column]
            for method, (label, color, linestyle, marker) in STYLES.items():
                points = cell["methods"][method]
                budgets = [point["budget"] for point in points]
                ax.plot(
                    budgets,
                    [point[metric] / trials for point in points],
                    label=label,
                    color=color,
                    linestyle=linestyle,
                    marker=marker,
                    linewidth=1.6,
                    markersize=4,
                    clip_on=False,
                )
            ax.yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1]))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_ylim(-0.045, 1.045)
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator(budgets))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n / 1000:g}k"))
            ax.tick_params(axis="both", labelsize=9, length=0, pad=5)
            ax.grid(axis="y", linewidth=0.6, color="#d9dfe5")
            ax.set_axisbelow(True)
            ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    axes[0, 0].set_ylabel("Correct block rate")
    axes[1, 0].set_ylabel("False pass rate")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=5, frameon=False, fontsize=9)
    fig.text(0.55, 0.092, "Total fresh labels (not just matching rows)", ha="center", fontsize=10)
    fig.suptitle(
        "Can release gates catch a harmful slice within budget?",
        x=0.08,
        ha="left",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.08,
        0.915,
        f"12-point slice accuracy loss · 2-point tolerance · {trials:,} streams per slice",
        fontsize=10,
        color="#425469",
    )
    fig.subplots_adjust(top=0.81, bottom=0.17, left=0.10, right=0.98, hspace=0.23, wspace=0.12)
    fig.savefig(output / "label-budget.png", dpi=180)
    with matplotlib.rc_context({"svg.hashsalt": "modeldiff-release-gates-v0.5.0"}):
        fig.savefig(output / "label-budget.svg", metadata={"Date": None})
    plt.close(fig)
