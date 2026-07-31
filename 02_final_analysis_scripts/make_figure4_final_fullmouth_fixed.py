#!/usr/bin/env python3
"""
Generate final full-mouth Figure 4 panels using fixed-grid conformational coverage.

Input
-----
/mnt/d/cypx/paper/figure4_fixed_grid_fullmouth/fixed_grid_cycle_coverage.csv

Outputs
-------
/mnt/d/cypx/paper/figure4_fixed_grid_fullmouth/final/
    Figure4A_fixedgrid_coverage.png/.svg/.pdf
    Figure4B_checkpoint_points.png/.svg/.pdf
    FigureS_fixedgrid_robust_coverage.png/.svg/.pdf
    Figure4B_checkpoint_summary.csv

Figure design
-------------
1. No automatic panel labels such as A, B, or C.
2. Only light horizontal grid lines are retained.
3. Figure 4A:
   - light lines: three individual replicates;
   - bold lines with symbols: replicate means;
   - no SD shading.
4. Figure 4B:
   - small semitransparent points: individual replicates;
   - large points and error bars: mean ± SD.
5. Supplementary figure:
   - robust fixed-grid coverage using >=3 frames per state.
"""

from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


# ============================================================
# Paths
# ============================================================

ROOT = Path("/mnt/d/cypx")

INPUT = (
    ROOT
    / "paper"
    / "figure4_fixed_grid_fullmouth"
    / "fixed_grid_cycle_coverage.csv"
)

OUTDIR = (
    ROOT
    / "paper"
    / "figure4_fixed_grid_fullmouth"
    / "final"
)

OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Global formatting settings
# ============================================================

LABEL_FS = 18
TICK_FS = 15
LEGEND_FS = 15
CATEGORY_FS = 15

MEAN_LINEWIDTH = 3.0
REPLICATE_LINEWIDTH = 1.15

MEAN_MARKER_SIZE = 6.5
RAW_POINT_SIZE = 7.0
SUMMARY_POINT_SIZE = 9.0

REPLICATE_ALPHA = 0.34
RAW_POINT_ALPHA = 0.65

GRID_ALPHA = 0.14
GRID_LINEWIDTH = 0.7

PNG_DPI = 600


plt.rcParams.update({
    "font.size": 14,
    "axes.labelsize": LABEL_FS,
    "xtick.labelsize": TICK_FS,
    "ytick.labelsize": TICK_FS,
    "legend.fontsize": LEGEND_FS,

    "axes.linewidth": 1.15,

    "xtick.major.width": 1.1,
    "ytick.major.width": 1.1,

    "xtick.major.size": 5.5,
    "ytick.major.size": 5.5,

    # Keep text editable in exported vector files.
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


# ============================================================
# Strategy formatting
# ============================================================

STRATEGIES = [
    "Random",
    "MSM–RMSD",
    "AL+RL",
    "Deep Adaptive",
]

LINESTYLES = {
    "Random": "-",
    "MSM–RMSD": "--",
    "AL+RL": "-.",
    "Deep Adaptive": ":",
}

MARKERS = {
    "Random": "o",
    "MSM–RMSD": "s",
    "AL+RL": "^",
    "Deep Adaptive": "D",
}


default_colors = (
    plt.rcParams["axes.prop_cycle"]
    .by_key()["color"]
)

COLORS = {
    strategy: default_colors[index]
    for index, strategy in enumerate(STRATEGIES)
}


# ============================================================
# Read input table
# ============================================================

if not INPUT.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT}"
    )


rows = []

with INPUT.open(
    newline="",
    encoding="utf-8",
) as handle:

    reader = csv.DictReader(handle)

    required_columns = {
        "strategy",
        "replicate",
        "cycle",
        "coverage_ge1_percent",
        "coverage_ge3_percent",
    }

    available_columns = set(
        reader.fieldnames or []
    )

    missing_columns = (
        required_columns
        - available_columns
    )

    if missing_columns:
        raise ValueError(
            "Input CSV is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    for row in reader:
        strategy = row["strategy"].strip()

        # Normalize possible ASCII hyphen to an en dash.
        if strategy == "MSM-RMSD":
            strategy = "MSM–RMSD"

        rows.append({
            "strategy": strategy,
            "replicate": int(row["replicate"]),
            "cycle": int(row["cycle"]),
            "visited": float(
                row["coverage_ge1_percent"]
            ),
            "robust": float(
                row["coverage_ge3_percent"]
            ),
        })


# ============================================================
# Data validation
# ============================================================

for strategy in STRATEGIES:
    for replicate in (1, 2, 3):

        subset = [
            row
            for row in rows
            if row["strategy"] == strategy
            and row["replicate"] == replicate
        ]

        subset.sort(
            key=lambda item: item["cycle"]
        )

        if len(subset) != 21:
            raise ValueError(
                f"{strategy}, replicate {replicate}: "
                f"expected 21 cycle entries, "
                f"found {len(subset)}"
            )

        cycles = [
            item["cycle"]
            for item in subset
        ]

        if cycles != list(range(21)):
            raise ValueError(
                f"{strategy}, replicate {replicate}: "
                "cycle indices are incomplete or unordered"
            )

        visited = np.asarray([
            item["visited"]
            for item in subset
        ])

        robust = np.asarray([
            item["robust"]
            for item in subset
        ])

        if np.any(
            np.diff(visited) < -1e-10
        ):
            raise ValueError(
                "Non-monotonic visited coverage: "
                f"{strategy}, replicate {replicate}"
            )

        if np.any(
            np.diff(robust) < -1e-10
        ):
            raise ValueError(
                "Non-monotonic robust coverage: "
                f"{strategy}, replicate {replicate}"
            )


# ============================================================
# Helper functions
# ============================================================

def get_values(
    strategy: str,
    replicate: int,
    metric: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return cycle numbers and coverage values for one replicate.
    """

    subset = [
        row
        for row in rows
        if row["strategy"] == strategy
        and row["replicate"] == replicate
    ]

    subset.sort(
        key=lambda item: item["cycle"]
    )

    cycles = np.asarray(
        [item["cycle"] for item in subset],
        dtype=int,
    )

    values = np.asarray(
        [item[metric] for item in subset],
        dtype=float,
    )

    return cycles, values


def save_figure(
    fig: plt.Figure,
    stem: str,
) -> None:
    """
    Save one figure as PNG, SVG, and PDF.
    """

    fig.savefig(
        OUTDIR / f"{stem}.png",
        dpi=PNG_DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        OUTDIR / f"{stem}.svg",
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        OUTDIR / f"{stem}.pdf",
        bbox_inches="tight",
        facecolor="white",
    )


def add_vertical_margin(
    ax: plt.Axes,
    lower_padding: float = 0.04,
    upper_padding: float = 0.06,
) -> None:
    """
    Add modest vertical padding without forcing the axis to zero.
    """

    ymin, ymax = ax.get_ylim()
    span = ymax - ymin

    ax.set_ylim(
        ymin - lower_padding * span,
        ymax + upper_padding * span,
    )


def apply_horizontal_grid(
    ax: plt.Axes,
) -> None:
    """
    Retain only light horizontal grid lines.
    """

    # Explicitly disable all grid lines first.
    ax.grid(False)

    # Add only horizontal grid lines.
    ax.yaxis.grid(
        True,
        which="major",
        alpha=GRID_ALPHA,
        linewidth=GRID_LINEWIDTH,
    )

    # Ensure grid lines remain behind data.
    ax.set_axisbelow(True)


# ============================================================
# Figure 4A
# Cycle-resolved cumulative fixed-grid coverage
# ============================================================

fig, ax = plt.subplots(
    figsize=(9.2, 6.3)
)


for strategy in STRATEGIES:

    color = COLORS[strategy]
    replicate_values = []

    for replicate in (1, 2, 3):

        cycles, values = get_values(
            strategy=strategy,
            replicate=replicate,
            metric="visited",
        )

        replicate_values.append(
            values
        )

        # Individual stochastic replicate.
        ax.plot(
            cycles,
            values,
            color=color,
            linestyle=LINESTYLES[strategy],
            linewidth=REPLICATE_LINEWIDTH,
            alpha=REPLICATE_ALPHA,
            zorder=1,
        )

    replicate_values = np.asarray(
        replicate_values
    )

    mean_values = np.mean(
        replicate_values,
        axis=0,
    )

    # Mean across three replicates.
    ax.plot(
        cycles,
        mean_values,
        color=color,
        linestyle=LINESTYLES[strategy],
        linewidth=MEAN_LINEWIDTH,
        marker=MARKERS[strategy],
        markevery=2,
        markersize=MEAN_MARKER_SIZE,
        markeredgewidth=0.8,
        markeredgecolor=color,
        markerfacecolor=color,
        label=strategy,
        zorder=3,
    )


ax.set_xlabel(
    "Completed restart cycle",
    fontsize=LABEL_FS,
    labelpad=9,
)

ax.set_ylabel(
    "Cumulative fixed-grid state coverage (%)",
    fontsize=LABEL_FS,
    labelpad=10,
)

ax.set_xlim(
    0,
    20,
)

ax.set_xticks(
    np.arange(0, 21, 2)
)

ax.tick_params(
    axis="both",
    which="major",
    labelsize=TICK_FS,
)

apply_horizontal_grid(ax)

ax.legend(
    frameon=False,
    loc="upper left",
    fontsize=LEGEND_FS,
    handlelength=2.5,
    handletextpad=0.7,
    borderaxespad=0.6,
)

add_vertical_margin(ax)

fig.tight_layout(
    pad=1.2
)

save_figure(
    fig,
    "Figure4A_fixedgrid_coverage",
)

plt.close(fig)


# ============================================================
# Figure 4B
# Raw replicate values at cycles 10 and 20
# ============================================================

checkpoints = [
    10,
    20,
]

checkpoint_offsets = {
    10: -0.21,
    20: 0.21,
}

checkpoint_markers = {
    10: "o",
    20: "s",
}

replicate_jitter = np.asarray([
    -0.055,
    0.0,
    0.055,
])


fig, ax = plt.subplots(
    figsize=(9.3, 6.3)
)

summary_rows = []


for strategy_index, strategy in enumerate(
    STRATEGIES
):

    color = COLORS[strategy]
    base_x = float(strategy_index)

    for checkpoint in checkpoints:

        values = []

        for replicate in (1, 2, 3):

            matching = [
                row["visited"]
                for row in rows
                if row["strategy"] == strategy
                and row["replicate"] == replicate
                and row["cycle"] == checkpoint
            ]

            if len(matching) != 1:
                raise ValueError(
                    "Missing or duplicated checkpoint value: "
                    f"{strategy}, replicate {replicate}, "
                    f"cycle {checkpoint}"
                )

            values.append(
                matching[0]
            )

        values = np.asarray(
            values,
            dtype=float,
        )

        x_center = (
            base_x
            + checkpoint_offsets[checkpoint]
        )

        # Individual replicate points.
        for replicate_index, value in enumerate(
            values
        ):

            ax.plot(
                x_center
                + replicate_jitter[replicate_index],
                value,
                marker=checkpoint_markers[checkpoint],
                markersize=RAW_POINT_SIZE,
                linestyle="none",
                color=color,
                markerfacecolor=color,
                markeredgecolor=color,
                alpha=RAW_POINT_ALPHA,
                zorder=3,
            )

        mean_value = float(
            np.mean(values)
        )

        sd_value = float(
            np.std(
                values,
                ddof=1,
            )
        )

        # Mean ± SD.
        ax.errorbar(
            x_center,
            mean_value,
            yerr=sd_value,
            marker=checkpoint_markers[checkpoint],
            markersize=SUMMARY_POINT_SIZE,
            linestyle="none",
            linewidth=1.8,
            elinewidth=1.8,
            capsize=5,
            capthick=1.6,
            color=color,
            markerfacecolor=color,
            markeredgecolor=color,
            zorder=5,
        )

        summary_rows.append({
            "strategy": strategy,
            "cycle": checkpoint,
            "replicate_1": values[0],
            "replicate_2": values[1],
            "replicate_3": values[2],
            "mean": mean_value,
            "sd": sd_value,
        })


ax.set_xticks(
    np.arange(
        len(STRATEGIES)
    )
)

ax.set_xticklabels(
    STRATEGIES,
    fontsize=CATEGORY_FS,
)

ax.set_ylabel(
    "Fixed-grid state coverage (%)",
    fontsize=LABEL_FS,
    labelpad=10,
)

ax.tick_params(
    axis="y",
    which="major",
    labelsize=TICK_FS,
)

ax.tick_params(
    axis="x",
    which="major",
    labelsize=CATEGORY_FS,
    pad=8,
)

apply_horizontal_grid(ax)


legend_handles = [
    Line2D(
        [0],
        [0],
        marker=checkpoint_markers[10],
        linestyle="none",
        markerfacecolor="black",
        markeredgecolor="black",
        markersize=8,
        label="Cycle 10",
    ),
    Line2D(
        [0],
        [0],
        marker=checkpoint_markers[20],
        linestyle="none",
        markerfacecolor="black",
        markeredgecolor="black",
        markersize=8,
        label="Cycle 20",
    ),
]

ax.legend(
    handles=legend_handles,
    frameon=False,
    loc="upper left",
    fontsize=LEGEND_FS,
    handletextpad=0.7,
    borderaxespad=0.6,
)

ax.set_xlim(
    -0.45,
    len(STRATEGIES) - 0.55,
)

add_vertical_margin(
    ax,
    lower_padding=0.05,
    upper_padding=0.07,
)

fig.tight_layout(
    pad=1.2
)

save_figure(
    fig,
    "Figure4B_checkpoint_points",
)

plt.close(fig)


# ============================================================
# Supplementary figure
# Robust fixed-grid coverage using >=3 frames per state
# ============================================================

fig, ax = plt.subplots(
    figsize=(9.2, 6.3)
)


for strategy in STRATEGIES:

    color = COLORS[strategy]
    replicate_values = []

    for replicate in (1, 2, 3):

        cycles, values = get_values(
            strategy=strategy,
            replicate=replicate,
            metric="robust",
        )

        replicate_values.append(
            values
        )

        # Individual stochastic replicate.
        ax.plot(
            cycles,
            values,
            color=color,
            linestyle=LINESTYLES[strategy],
            linewidth=REPLICATE_LINEWIDTH,
            alpha=REPLICATE_ALPHA,
            zorder=1,
        )

    replicate_values = np.asarray(
        replicate_values
    )

    mean_values = np.mean(
        replicate_values,
        axis=0,
    )

    # Mean across three replicates.
    ax.plot(
        cycles,
        mean_values,
        color=color,
        linestyle=LINESTYLES[strategy],
        linewidth=MEAN_LINEWIDTH,
        marker=MARKERS[strategy],
        markevery=2,
        markersize=MEAN_MARKER_SIZE,
        markeredgewidth=0.8,
        markeredgecolor=color,
        markerfacecolor=color,
        label=strategy,
        zorder=3,
    )


ax.set_xlabel(
    "Completed restart cycle",
    fontsize=LABEL_FS,
    labelpad=9,
)

ax.set_ylabel(
    "Cumulative robust fixed-grid coverage (%)",
    fontsize=LABEL_FS,
    labelpad=10,
)

ax.set_xlim(
    0,
    20,
)

ax.set_xticks(
    np.arange(0, 21, 2)
)

ax.tick_params(
    axis="both",
    which="major",
    labelsize=TICK_FS,
)

apply_horizontal_grid(ax)

ax.legend(
    frameon=False,
    loc="upper left",
    fontsize=LEGEND_FS,
    handlelength=2.5,
    handletextpad=0.7,
    borderaxespad=0.6,
)

add_vertical_margin(ax)

fig.tight_layout(
    pad=1.2
)

save_figure(
    fig,
    "FigureS_fixedgrid_robust_coverage",
)

plt.close(fig)


# ============================================================
# Export Figure 4B checkpoint summary
# ============================================================

summary_path = (
    OUTDIR
    / "Figure4B_checkpoint_summary.csv"
)

with summary_path.open(
    "w",
    newline="",
    encoding="utf-8",
) as handle:

    writer = csv.DictWriter(
        handle,
        fieldnames=[
            "strategy",
            "cycle",
            "replicate_1",
            "replicate_2",
            "replicate_3",
            "mean",
            "sd",
        ],
    )

    writer.writeheader()
    writer.writerows(
        summary_rows
    )


# ============================================================
# Terminal summary
# ============================================================

print()
print("Final full-mouth Figure 4 panels generated.")
print("=" * 72)

print(
    OUTDIR
    / "Figure4A_fixedgrid_coverage.png"
)

print(
    OUTDIR
    / "Figure4B_checkpoint_points.png"
)

print(
    OUTDIR
    / "FigureS_fixedgrid_robust_coverage.png"
)

print(
    summary_path
)

print()
print("Formatting settings:")
print(
    f"  Axis-title font size: {LABEL_FS}"
)
print(
    f"  Tick-label font size: {TICK_FS}"
)
print(
    f"  Legend font size: {LEGEND_FS}"
)
print(
    f"  Category font size: {CATEGORY_FS}"
)
print(
    "  Grid lines: horizontal only"
)
print(
    f"  Grid alpha: {GRID_ALPHA}"
)
print(
    "  Automatic panel letters: disabled"
)
