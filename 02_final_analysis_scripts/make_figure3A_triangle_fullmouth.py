#!/usr/bin/env python3
"""
Final full-mouth Figure 3A: joint exploration-metric scatter plot.

The plot contains:
- three individual replicate points for each sampling strategy;
- a thin, lightly shaded triangle connecting the three replicates;
- a large open symbol showing the strategy mean;
- no error bars;
- no automatic panel label.

The polygons are used only for visual grouping and do not represent
confidence intervals, probability regions, or statistical boundaries.

Inputs
------
paper/figure3_fixed_grid_fullmouth/figure3_fixedgrid_metrics.csv

paper/figure3_fixed_grid/recalculated_restart_rmsd/
    restart_rmsd_per_replicate.csv

Outputs
-------
paper/figure3_fixed_grid_fullmouth/final_v4/
    Figure3A_triangle_scatter.png
    Figure3A_triangle_scatter.svg
    Figure3A_triangle_scatter.pdf
    Figure3A_triangle_data.csv
    Figure3A_triangle_summary.txt
"""

from pathlib import Path
import csv

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.colors import to_rgba
import numpy as np
from scipy import stats


# ============================================================
# Paths
# ============================================================

ROOT = Path("/mnt/d/cypx")

SPARSE_FILE = (
    ROOT
    / "paper"
    / "figure3_fixed_grid_fullmouth"
    / "figure3_fixedgrid_metrics.csv"
)

RMSD_REPLICATE_FILE = (
    ROOT
    / "paper"
    / "figure3_fixed_grid"
    / "recalculated_restart_rmsd"
    / "restart_rmsd_per_replicate.csv"
)

OUTDIR = (
    ROOT
    / "paper"
    / "figure3_fixed_grid_fullmouth"
    / "final_v4"
)

OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Strategy definitions
# ============================================================

STRATEGIES = [
    "Random",
    "MSM–RMSD",
    "AL+RL",
    "Deep Adaptive",
]

REPLICATES = [
    1,
    2,
    3,
]

RUN_ORDER = [
    (strategy, replicate)
    for strategy in STRATEGIES
    for replicate in REPLICATES
]


# ============================================================
# Directory metadata
# ============================================================

DIRECTORY_METADATA = {
    "random": (
        "Random",
        1,
    ),
    "random1": (
        "Random",
        2,
    ),
    "random2": (
        "Random",
        3,
    ),

    "test1": (
        "MSM–RMSD",
        1,
    ),
    "test1_1": (
        "MSM–RMSD",
        2,
    ),
    "test1_2": (
        "MSM–RMSD",
        3,
    ),

    "test2_AL_RL": (
        "AL+RL",
        1,
    ),
    "test2_AL_RL_rep2": (
        "AL+RL",
        2,
    ),
    "test2_AL_RL_rep3": (
        "AL+RL",
        3,
    ),

    "test3_Deep_Adaptive": (
        "Deep Adaptive",
        1,
    ),
    "test3_Deep_Adaptive_1": (
        "Deep Adaptive",
        2,
    ),
    "test3_Deep_Adaptive_2": (
        "Deep Adaptive",
        3,
    ),
}


# ============================================================
# Colors and markers
# ============================================================

default_colors = (
    plt.rcParams[
        "axes.prop_cycle"
    ]
    .by_key()[
        "color"
    ]
)

COLORS = {
    strategy: default_colors[index]
    for index, strategy in enumerate(
        STRATEGIES
    )
}

MARKERS = {
    "Random": "o",
    "MSM–RMSD": "s",
    "AL+RL": "^",
    "Deep Adaptive": "D",
}


# ============================================================
# Figure formatting
# ============================================================

LABEL_FS = 18
TICK_FS = 14
LEGEND_FS = 13

RAW_POINT_SIZE = 78
MEAN_POINT_SIZE = 165

RAW_POINT_ALPHA = 0.88

POLYGON_FILL_ALPHA = 0.045
POLYGON_LINE_ALPHA = 0.68
POLYGON_LINEWIDTH = 1.25

MEAN_EDGE_LINEWIDTH = 2.0

GRID_ALPHA = 0.12
GRID_LINEWIDTH = 0.7

PNG_DPI = 600

plt.rcParams.update({
    "font.size": 13,

    "axes.labelsize": LABEL_FS,
    "xtick.labelsize": TICK_FS,
    "ytick.labelsize": TICK_FS,
    "legend.fontsize": LEGEND_FS,

    "axes.linewidth": 1.15,

    "xtick.major.width": 1.1,
    "ytick.major.width": 1.1,

    "xtick.major.size": 5.0,
    "ytick.major.size": 5.0,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


# ============================================================
# General helpers
# ============================================================

def read_csv(
    path: Path,
) -> list[dict]:
    """
    Read a CSV file into a list of dictionaries.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Missing input file: {path}"
        )

    with path.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        return list(
            csv.DictReader(
                handle
            )
        )


def write_csv(
    path: Path,
    rows: list[dict],
) -> None:
    """
    Write dictionary rows to CSV.
    """

    if not rows:
        raise ValueError(
            f"No rows available for {path}"
        )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(
            rows
        )


def save_figure(
    figure: plt.Figure,
    stem: str,
) -> None:
    """
    Save PNG, SVG, and PDF versions.
    """

    figure.savefig(
        OUTDIR / f"{stem}.png",
        dpi=PNG_DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    figure.savefig(
        OUTDIR / f"{stem}.svg",
        bbox_inches="tight",
        facecolor="white",
    )

    figure.savefig(
        OUTDIR / f"{stem}.pdf",
        bbox_inches="tight",
        facecolor="white",
    )


def normalize_strategy(
    value,
) -> str:
    """
    Normalize strategy names and dash variants.
    """

    if value is None:
        raise ValueError(
            "Strategy value is missing."
        )

    cleaned = str(
        value
    ).strip()

    mapping = {
        "Random":
            "Random",

        "MSM-RMSD":
            "MSM–RMSD",

        "MSM–RMSD":
            "MSM–RMSD",

        "MSM—RMSD":
            "MSM–RMSD",

        "AL+RL":
            "AL+RL",

        "Deep Adaptive":
            "Deep Adaptive",

        "Deep adaptive":
            "Deep Adaptive",
    }

    if cleaned not in mapping:
        raise ValueError(
            f"Unknown strategy name: {value!r}"
        )

    return mapping[
        cleaned
    ]


def infer_metadata(
    row: dict,
):
    """
    Infer strategy and replicate number from explicit columns
    or from the run-directory name.
    """

    directory = (
        row.get(
            "directory",
            "",
        )
        .strip()
    )

    if directory in DIRECTORY_METADATA:
        (
            directory_strategy,
            directory_replicate,
        ) = DIRECTORY_METADATA[
            directory
        ]

    else:
        directory_strategy = None
        directory_replicate = None

    strategy_value = row.get(
        "strategy"
    )

    if (
        strategy_value is not None
        and str(strategy_value).strip()
    ):
        strategy = normalize_strategy(
            strategy_value
        )

    elif directory_strategy is not None:
        strategy = directory_strategy

    else:
        raise ValueError(
            "Cannot infer strategy from row: "
            f"{row}"
        )

    replicate_value = row.get(
        "replicate"
    )

    if (
        replicate_value is not None
        and str(replicate_value).strip()
    ):
        replicate = int(
            float(
                replicate_value
            )
        )

    elif directory_replicate is not None:
        replicate = (
            directory_replicate
        )

    else:
        raise ValueError(
            "Cannot infer replicate from row: "
            f"{row}"
        )

    return (
        strategy,
        replicate,
        directory,
    )


def padded_limits(
    values,
    fraction=0.10,
):
    """
    Return axis limits with proportional padding.
    """

    values = np.asarray(
        values,
        dtype=float,
    )

    lower = float(
        np.min(
            values
        )
    )

    upper = float(
        np.max(
            values
        )
    )

    span = upper - lower

    if span <= 0:
        span = max(
            abs(lower),
            1.0,
        )

    return (
        lower - fraction * span,
        upper + fraction * span,
    )


# ============================================================
# Polygon helpers
# ============================================================

def polygon_vertex_order(
    points: np.ndarray,
) -> np.ndarray:
    """
    Order the three replicate points around their centroid.

    This avoids self-crossing outlines.
    """

    centroid = np.mean(
        points,
        axis=0,
    )

    angles = np.arctan2(
        points[:, 1] - centroid[1],
        points[:, 0] - centroid[0],
    )

    order = np.argsort(
        angles
    )

    return points[
        order
    ]


def polygon_area(
    points: np.ndarray,
) -> float:
    """
    Calculate polygon area using the shoelace formula.
    """

    ordered = polygon_vertex_order(
        points
    )

    x_values = ordered[
        :,
        0,
    ]

    y_values = ordered[
        :,
        1,
    ]

    area = 0.5 * abs(
        np.dot(
            x_values,
            np.roll(
                y_values,
                1,
            ),
        )
        -
        np.dot(
            y_values,
            np.roll(
                x_values,
                1,
            ),
        )
    )

    return float(
        area
    )


# ============================================================
# Read input files
# ============================================================

sparse_rows = read_csv(
    SPARSE_FILE
)

rmsd_rows = read_csv(
    RMSD_REPLICATE_FILE
)


# ============================================================
# Extract metrics
# ============================================================

SPARSE_COLUMN = (
    "robust_sparse_fill_common_support_percent"
)

RMSD_COLUMN = (
    "mean_min_ca_rmsd_nm"
)

sparse_by_run = {}
rmsd_by_run_A = {}


# ------------------------------------------------------------
# Sparse-state filling
# ------------------------------------------------------------

for row in sparse_rows:
    if SPARSE_COLUMN not in row:
        raise KeyError(
            f"Column {SPARSE_COLUMN!r} "
            f"not found in {SPARSE_FILE}"
        )

    (
        strategy,
        replicate,
        directory,
    ) = infer_metadata(
        row
    )

    key = (
        strategy,
        replicate,
    )

    value_text = (
        row[
            SPARSE_COLUMN
        ]
        .strip()
    )

    if not value_text:
        continue

    value = float(
        value_text
    )

    if key in sparse_by_run:
        previous_value = sparse_by_run[
            key
        ]

        if not np.isclose(
            previous_value,
            value,
        ):
            raise ValueError(
                "Conflicting sparse-state values "
                f"for {key}: "
                f"{previous_value} and {value}"
            )

    sparse_by_run[
        key
    ] = value


# ------------------------------------------------------------
# Restart RMSD, converted from nm to Å
# ------------------------------------------------------------

for row in rmsd_rows:
    if RMSD_COLUMN not in row:
        raise KeyError(
            f"Column {RMSD_COLUMN!r} "
            f"not found in {RMSD_REPLICATE_FILE}"
        )

    (
        strategy,
        replicate,
        directory,
    ) = infer_metadata(
        row
    )

    key = (
        strategy,
        replicate,
    )

    rmsd_nm = float(
        row[
            RMSD_COLUMN
        ]
    )

    rmsd_by_run_A[
        key
    ] = rmsd_nm * 10.0


# ============================================================
# Validate input completeness
# ============================================================

missing_sparse = [
    key
    for key in RUN_ORDER
    if key not in sparse_by_run
]

missing_rmsd = [
    key
    for key in RUN_ORDER
    if key not in rmsd_by_run_A
]

if missing_sparse:
    raise ValueError(
        "Missing sparse-state values for: "
        f"{missing_sparse}"
    )

if missing_rmsd:
    raise ValueError(
        "Missing RMSD values for: "
        f"{missing_rmsd}"
    )


# ============================================================
# Build joint dataset
# ============================================================

joint_rows = []

for (
    strategy,
    replicate,
) in RUN_ORDER:
    joint_rows.append({
        "strategy":
            strategy,

        "replicate":
            replicate,

        "robust_sparse_state_filling_percent":
            sparse_by_run[
                (
                    strategy,
                    replicate,
                )
            ],

        "mean_minimum_restart_ca_rmsd_A":
            rmsd_by_run_A[
                (
                    strategy,
                    replicate,
                )
            ],
    })

write_csv(
    OUTDIR
    / "Figure3A_triangle_data.csv",
    joint_rows,
)


# ============================================================
# Prepare plotting data
# ============================================================

strategy_plot_data = {}

for strategy in STRATEGIES:
    strategy_rows = [
        row
        for row in joint_rows
        if row[
            "strategy"
        ] == strategy
    ]

    strategy_rows.sort(
        key=lambda row: int(
            row[
                "replicate"
            ]
        )
    )

    x_values = np.asarray([
        row[
            "robust_sparse_state_filling_percent"
        ]
        for row in strategy_rows
    ])

    y_values = np.asarray([
        row[
            "mean_minimum_restart_ca_rmsd_A"
        ]
        for row in strategy_rows
    ])

    points = np.column_stack([
        x_values,
        y_values,
    ])

    ordered_points = polygon_vertex_order(
        points
    )

    strategy_plot_data[
        strategy
    ] = {
        "x_values":
            x_values,

        "y_values":
            y_values,

        "points":
            points,

        "ordered_points":
            ordered_points,

        "area":
            polygon_area(
                points
            ),

        "x_mean":
            float(
                np.mean(
                    x_values
                )
            ),

        "y_mean":
            float(
                np.mean(
                    y_values
                )
            ),
    }


all_sparse = np.asarray([
    row[
        "robust_sparse_state_filling_percent"
    ]
    for row in joint_rows
])

all_rmsd_A = np.asarray([
    row[
        "mean_minimum_restart_ca_rmsd_A"
    ]
    for row in joint_rows
])


# ============================================================
# Correlation analysis
# ============================================================

spearman_result = stats.spearmanr(
    all_sparse,
    all_rmsd_A,
)

pearson_result = stats.pearsonr(
    all_sparse,
    all_rmsd_A,
)


# ============================================================
# Plot Figure 3A
# ============================================================

figure, axis = plt.subplots(
    figsize=(
        8.2,
        6.6,
    ),
    constrained_layout=True,
)


# ------------------------------------------------------------
# Draw larger polygons first
#
# This keeps smaller group regions visible when polygons overlap.
# ------------------------------------------------------------

polygon_drawing_order = sorted(
    STRATEGIES,
    key=lambda strategy: (
        strategy_plot_data[
            strategy
        ][
            "area"
        ]
    ),
    reverse=True,
)


# ------------------------------------------------------------
# Polygon fills
# ------------------------------------------------------------

for strategy in polygon_drawing_order:
    color = COLORS[
        strategy
    ]

    ordered_points = strategy_plot_data[
        strategy
    ][
        "ordered_points"
    ]

    polygon = Polygon(
        ordered_points,
        closed=True,
        facecolor=to_rgba(
            color,
            POLYGON_FILL_ALPHA,
        ),
        edgecolor="none",
        linewidth=0,
        joinstyle="round",
        zorder=1,
    )

    axis.add_patch(
        polygon
    )


# ------------------------------------------------------------
# Polygon outlines
# ------------------------------------------------------------

for strategy in polygon_drawing_order:
    color = COLORS[
        strategy
    ]

    ordered_points = strategy_plot_data[
        strategy
    ][
        "ordered_points"
    ]

    closed_points = np.vstack([
        ordered_points,
        ordered_points[0],
    ])

    axis.plot(
        closed_points[
            :,
            0,
        ],
        closed_points[
            :,
            1,
        ],
        color=color,
        linewidth=POLYGON_LINEWIDTH,
        alpha=POLYGON_LINE_ALPHA,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=2,
    )


# ------------------------------------------------------------
# Individual replicate points
# ------------------------------------------------------------

for strategy in STRATEGIES:
    color = COLORS[
        strategy
    ]

    marker = MARKERS[
        strategy
    ]

    x_values = strategy_plot_data[
        strategy
    ][
        "x_values"
    ]

    y_values = strategy_plot_data[
        strategy
    ][
        "y_values"
    ]

    axis.scatter(
        x_values,
        y_values,
        s=RAW_POINT_SIZE,
        marker=marker,
        facecolor=color,
        edgecolor=color,
        linewidth=1.15,
        alpha=RAW_POINT_ALPHA,
        zorder=3,
    )


# ------------------------------------------------------------
# Open strategy-mean symbols
# ------------------------------------------------------------

for strategy in STRATEGIES:
    color = COLORS[
        strategy
    ]

    marker = MARKERS[
        strategy
    ]

    x_mean = strategy_plot_data[
        strategy
    ][
        "x_mean"
    ]

    y_mean = strategy_plot_data[
        strategy
    ][
        "y_mean"
    ]

    axis.scatter(
        [x_mean],
        [y_mean],
        s=MEAN_POINT_SIZE,
        marker=marker,
        facecolor="white",
        edgecolor=color,
        linewidth=MEAN_EDGE_LINEWIDTH,
        zorder=4,
    )


# ============================================================
# Axes formatting
# ============================================================

axis.set_xlabel(
    "Robust sparse-state filling (%)",
    fontsize=LABEL_FS,
    labelpad=9,
)

axis.set_ylabel(
    "Mean minimum restart Cα RMSD (Å)",
    fontsize=LABEL_FS,
    labelpad=10,
)

axis.set_xlim(
    padded_limits(
        all_sparse,
        fraction=0.12,
    )
)

axis.set_ylim(
    padded_limits(
        all_rmsd_A,
        fraction=0.14,
    )
)

axis.tick_params(
    axis="both",
    labelsize=TICK_FS,
)

axis.grid(
    True,
    axis="both",
    alpha=GRID_ALPHA,
    linewidth=GRID_LINEWIDTH,
)

axis.set_axisbelow(
    True
)


# ============================================================
# Legend
# ============================================================

legend_handles = [
    Line2D(
        [0],
        [0],
        marker=MARKERS[
            strategy
        ],
        linestyle="none",
        markersize=8,
        markerfacecolor=COLORS[
            strategy
        ],
        markeredgecolor=COLORS[
            strategy
        ],
        label=strategy,
    )
    for strategy in STRATEGIES
]

axis.legend(
    handles=legend_handles,
    frameon=False,
    loc="upper right",
    fontsize=LEGEND_FS,
    handletextpad=0.5,
    borderaxespad=0.4,
)


# ============================================================
# Save figure
# ============================================================

save_figure(
    figure,
    "Figure3A_triangle_scatter",
)

plt.close(
    figure
)


# ============================================================
# Write summary
# ============================================================

summary_lines = [
    "Final full-mouth Figure 3A triangle-scatter summary",
    "=" * 72,
    "",
    "Plot definition:",
    "Filled symbols represent independent replicates.",
    "Thin lightly shaded polygons connect the three replicates",
    "of each strategy for visual grouping only.",
    "Large open symbols represent strategy means.",
    "The polygons do not represent confidence regions.",
    "",
    "Across all 12 independent replicates:",
    (
        f"Spearman rho={spearman_result.statistic:.6f}, "
        f"p={spearman_result.pvalue:.6f}"
    ),
    (
        f"Pearson r={pearson_result.statistic:.6f}, "
        f"p={pearson_result.pvalue:.6f}"
    ),
    "",
    "Strategy summaries:",
]

for strategy in STRATEGIES:
    x_values = strategy_plot_data[
        strategy
    ][
        "x_values"
    ]

    y_values = strategy_plot_data[
        strategy
    ][
        "y_values"
    ]

    summary_lines.append(
        f"{strategy:14s} "
        f"sparse filling = "
        f"{np.mean(x_values):.2f} ± "
        f"{np.std(x_values, ddof=1):.2f}%; "
        f"restart RMSD = "
        f"{np.mean(y_values):.3f} ± "
        f"{np.std(y_values, ddof=1):.3f} Å; "
        f"polygon area = "
        f"{strategy_plot_data[strategy]['area']:.6f}"
    )


summary_path = (
    OUTDIR
    / "Figure3A_triangle_summary.txt"
)

summary_path.write_text(
    "\n".join(
        summary_lines
    ) + "\n",
    encoding="utf-8",
)


# ============================================================
# Terminal output
# ============================================================

print()
print(
    "Final full-mouth Figure 3A triangle-scatter generated."
)

print(
    "=" * 72
)

print(
    "Spearman relationship across 12 replicates: "
    f"rho={spearman_result.statistic:.4f}, "
    f"p={spearman_result.pvalue:.6f}"
)

print(
    "Pearson relationship across 12 replicates: "
    f"r={pearson_result.statistic:.4f}, "
    f"p={pearson_result.pvalue:.6f}"
)

print()
print(
    "Strategy summaries:"
)

for strategy in STRATEGIES:
    x_values = strategy_plot_data[
        strategy
    ][
        "x_values"
    ]

    y_values = strategy_plot_data[
        strategy
    ][
        "y_values"
    ]

    print(
        f"{strategy:14s} "
        f"{np.mean(x_values):6.2f} ± "
        f"{np.std(x_values, ddof=1):5.2f}%    "
        f"{np.mean(y_values):.3f} ± "
        f"{np.std(y_values, ddof=1):.3f} Å"
    )

print()
print(
    "Outputs:"
)

for filename in (
    "Figure3A_triangle_scatter.png",
    "Figure3A_triangle_scatter.svg",
    "Figure3A_triangle_scatter.pdf",
    "Figure3A_triangle_data.csv",
    "Figure3A_triangle_summary.txt",
):
    print(
        OUTDIR
        / filename
    )
