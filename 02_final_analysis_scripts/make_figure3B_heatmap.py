#!/usr/bin/env python3
"""
Final Figure 3B:
Cycle-resolved restart-structure novelty heatmap.

Definition
----------
For restart cycles 2-20, each restart structure was compared with all
previously selected restart structures after C-alpha least-squares
alignment. The minimum RMSD was retained.

Rows:
    4 strategies x 3 independent replicates

Columns:
    restart cycles 2-20

Right-hand strip:
    mean minimum restart C-alpha RMSD across cycles 2-20

Notes
-----
- RMSD is displayed in angstroms.
- A white x marks an exact zero-novelty event.
- No automatic panel label is added.

Input
-----
paper/figure3_fixed_grid/recalculated_restart_rmsd/
    restart_rmsd_per_cycle.csv

Outputs
-------
paper/figure3_fixed_grid/final_v3/
    Figure3B_restart_novelty_heatmap.png
    Figure3B_restart_novelty_heatmap.svg
    Figure3B_restart_novelty_heatmap.pdf
    Figure3B_heatmap_data.csv
    Figure3B_heatmap_summary.txt
"""

from pathlib import Path
import csv

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np


# ============================================================
# Paths
# ============================================================

ROOT = Path(".")

INPUT_FILE = (
    ROOT
    / "paper"
    / "figure3_fixed_grid"
    / "recalculated_restart_rmsd"
    / "restart_rmsd_per_cycle.csv"
)

OUTDIR = (
    ROOT
    / "paper"
    / "figure3_fixed_grid"
    / "final_v3"
)

OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Strategy and replicate order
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

CYCLES = list(
    range(
        2,
        21,
    )
)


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
# Figure formatting
# ============================================================

LABEL_FS = 18
TICK_FS = 14
ROW_LABEL_FS = 13
COLORBAR_LABEL_FS = 15
MEAN_TEXT_FS = 10

PNG_DPI = 600

plt.rcParams.update({
    "font.size": 13,

    "axes.labelsize": LABEL_FS,
    "xtick.labelsize": TICK_FS,
    "ytick.labelsize": ROW_LABEL_FS,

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
# Helpers
# ============================================================

def read_csv(
    path: Path,
) -> list[dict]:
    """
    Read CSV into a list of dictionaries.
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
    Write dictionaries to CSV.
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
    Normalize dash variants in strategy labels.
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
            f"Unknown strategy: {value!r}"
        )

    return mapping[
        cleaned
    ]


def infer_metadata(
    row: dict,
):
    """
    Infer strategy and replicate from CSV columns or directory name.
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
        replicate = directory_replicate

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


# ============================================================
# Read cycle-level RMSD data
# ============================================================

rows = read_csv(
    INPUT_FILE
)


# ============================================================
# Build heatmap matrix
# ============================================================

run_index = {
    key: index
    for index, key in enumerate(
        RUN_ORDER
    )
}

cycle_index = {
    cycle: index
    for index, cycle in enumerate(
        CYCLES
    )
}

heatmap_matrix = np.full(
    (
        len(RUN_ORDER),
        len(CYCLES),
    ),
    np.nan,
    dtype=float,
)

closest_prior_matrix = np.full(
    (
        len(RUN_ORDER),
        len(CYCLES),
    ),
    -1,
    dtype=int,
)


for row in rows:
    (
        strategy,
        replicate,
        directory,
    ) = infer_metadata(
        row
    )

    cycle = int(
        float(
            row[
                "cycle"
            ]
        )
    )

    if cycle not in cycle_index:
        continue

    rmsd_nm = float(
        row[
            "min_ca_rmsd_nm"
        ]
    )

    rmsd_A = rmsd_nm * 10.0

    closest_prior_cycle = int(
        float(
            row[
                "closest_prior_cycle"
            ]
        )
    )

    heatmap_matrix[
        run_index[
            (
                strategy,
                replicate,
            )
        ],
        cycle_index[
            cycle
        ],
    ] = rmsd_A

    closest_prior_matrix[
        run_index[
            (
                strategy,
                replicate,
            )
        ],
        cycle_index[
            cycle
        ],
    ] = closest_prior_cycle


# ============================================================
# Validate completeness
# ============================================================

if np.isnan(
    heatmap_matrix
).any():
    missing_positions = np.argwhere(
        np.isnan(
            heatmap_matrix
        )
    )

    missing_descriptions = []

    for row_number, column_number in missing_positions:
        strategy, replicate = RUN_ORDER[
            row_number
        ]

        cycle = CYCLES[
            column_number
        ]

        missing_descriptions.append(
            f"{strategy} replicate {replicate}, cycle {cycle}"
        )

    raise ValueError(
        "Missing heatmap values:\n"
        + "\n".join(
            missing_descriptions
        )
    )


# ============================================================
# Calculate summaries
# ============================================================

row_means_A = np.mean(
    heatmap_matrix,
    axis=1,
)

row_sds_A = np.std(
    heatmap_matrix,
    axis=1,
    ddof=1,
)

global_min_A = float(
    np.min(
        heatmap_matrix
    )
)

global_max_A = float(
    np.max(
        heatmap_matrix
    )
)

zero_positions = np.argwhere(
    heatmap_matrix <= 1e-8
)


# ============================================================
# Export heatmap data
# ============================================================

output_rows = []

for row_number, (
    strategy,
    replicate,
) in enumerate(
    RUN_ORDER
):
    output_row = {
        "strategy":
            strategy,

        "replicate":
            replicate,

        "mean_A":
            row_means_A[
                row_number
            ],

        "sd_A":
            row_sds_A[
                row_number
            ],
    }

    for column_number, cycle in enumerate(
        CYCLES
    ):
        output_row[
            f"cycle_{cycle:02d}_A"
        ] = heatmap_matrix[
            row_number,
            column_number,
        ]

        output_row[
            f"cycle_{cycle:02d}_closest_prior"
        ] = closest_prior_matrix[
            row_number,
            column_number,
        ]

    output_rows.append(
        output_row
    )


write_csv(
    OUTDIR
    / "Figure3B_heatmap_data.csv",
    output_rows,
)


# ============================================================
# Heatmap color scale
# ============================================================

vmin = 0.0

vmax = (
    np.ceil(
        global_max_A / 0.5
    )
    * 0.5
)

if vmax <= 0:
    vmax = 0.5

normalization = Normalize(
    vmin=vmin,
    vmax=vmax,
)

colormap = plt.get_cmap(
    "viridis"
)


# ============================================================
# Create figure layout
# ============================================================

figure = plt.figure(
    figsize=(
        11.2,
        6.6,
    ),
    constrained_layout=True,
)

grid = figure.add_gridspec(
    1,
    3,
    width_ratios=[
        1.0,
        0.095,
        0.05,
    ],
    wspace=0.08,
)

heatmap_axis = figure.add_subplot(
    grid[
        0,
        0,
    ]
)

mean_axis = figure.add_subplot(
    grid[
        0,
        1,
    ],
    sharey=heatmap_axis,
)

colorbar_axis = figure.add_subplot(
    grid[
        0,
        2,
    ]
)


# ============================================================
# Draw main heatmap
# ============================================================

heatmap_image = heatmap_axis.imshow(
    heatmap_matrix,
    aspect="auto",
    interpolation="nearest",
    cmap=colormap,
    norm=normalization,
    origin="upper",
)


# ============================================================
# X-axis
# ============================================================

tick_cycles = list(
    range(
        2,
        21,
        2,
    )
)

tick_positions = [
    cycle_index[
        cycle
    ]
    for cycle in tick_cycles
]

heatmap_axis.set_xticks(
    tick_positions
)

heatmap_axis.set_xticklabels(
    tick_cycles,
    fontsize=TICK_FS,
)

heatmap_axis.set_xlabel(
    "Restart cycle",
    fontsize=LABEL_FS,
    labelpad=9,
)


# ============================================================
# Y-axis
# ============================================================

row_labels = [
    f"{strategy} {replicate}"
    for strategy, replicate in RUN_ORDER
]

heatmap_axis.set_yticks(
    np.arange(
        len(RUN_ORDER)
    )
)

heatmap_axis.set_yticklabels(
    row_labels,
    fontsize=ROW_LABEL_FS,
)

heatmap_axis.tick_params(
    axis="y",
    length=0,
    pad=8,
)


# ============================================================
# Strategy separators
# ============================================================

strategy_boundaries = [
    2.5,
    5.5,
    8.5,
]

for boundary in strategy_boundaries:
    heatmap_axis.axhline(
        boundary,
        color="white",
        linewidth=2.6,
        zorder=4,
    )


# ============================================================
# Mark zero-novelty events
# ============================================================

for (
    row_number,
    column_number,
) in zero_positions:
    heatmap_axis.scatter(
        column_number,
        row_number,
        marker="x",
        s=52,
        linewidths=2.0,
        color="white",
        zorder=5,
    )


# ============================================================
# Draw mean strip
# ============================================================

mean_axis.imshow(
    row_means_A[:, None],
    aspect="auto",
    interpolation="nearest",
    cmap=colormap,
    norm=normalization,
    origin="upper",
)

mean_axis.set_xticks(
    [0]
)

mean_axis.set_xticklabels(
    [
        "Mean\n(Å)"
    ],
    fontsize=11,
)

mean_axis.tick_params(
    axis="x",
    length=0,
    pad=7,
)

mean_axis.tick_params(
    axis="y",
    left=False,
    labelleft=False,
)

for boundary in strategy_boundaries:
    mean_axis.axhline(
        boundary,
        color="white",
        linewidth=2.6,
        zorder=4,
    )


# ============================================================
# Annotate replicate means
# ============================================================

for row_number, value in enumerate(
    row_means_A
):
    normalized_value = normalization(
        value
    )

    text_color = (
        "white"
        if normalized_value < 0.55
        else "black"
    )

    mean_axis.text(
        0,
        row_number,
        f"{value:.2f}",
        ha="center",
        va="center",
        fontsize=MEAN_TEXT_FS,
        color=text_color,
        fontweight="medium",
    )


# ============================================================
# Colorbar
# ============================================================

colorbar = plt.colorbar(
    heatmap_image,
    cax=colorbar_axis,
)

colorbar.set_label(
    "Minimum Cα RMSD to prior restarts (Å)",
    fontsize=COLORBAR_LABEL_FS,
    labelpad=10,
)

colorbar.ax.tick_params(
    labelsize=12,
)


# ============================================================
# Save figure
# ============================================================

save_figure(
    figure,
    "Figure3B_restart_novelty_heatmap",
)

plt.close(
    figure
)


# ============================================================
# Write summary
# ============================================================

summary_lines = [
    "Final Figure 3B restart-novelty heatmap summary",
    "=" * 72,
    "",
    "Metric:",
    "Minimum C-alpha RMSD of each restart structure to all previously",
    "selected restart structures.",
    "",
    "Units: angstroms",
    "",
    f"Global range: {global_min_A:.6f}–{global_max_A:.6f} Å",
    f"Heatmap color scale: {vmin:.1f}–{vmax:.1f} Å",
    "",
    "Per-replicate means:",
]

for row_number, (
    strategy,
    replicate,
) in enumerate(
    RUN_ORDER
):
    summary_lines.append(
        f"{strategy:14s} replicate {replicate}: "
        f"{row_means_A[row_number]:.3f} ± "
        f"{row_sds_A[row_number]:.3f} Å"
    )


summary_lines.extend([
    "",
    "Exact zero-novelty events:",
])

if len(
    zero_positions
) == 0:
    summary_lines.append(
        "None"
    )

else:
    for row_number, column_number in zero_positions:
        strategy, replicate = RUN_ORDER[
            row_number
        ]

        cycle = CYCLES[
            column_number
        ]

        closest_prior = closest_prior_matrix[
            row_number,
            column_number
        ]

        summary_lines.append(
            f"{strategy} replicate {replicate}, "
            f"cycle {cycle}, "
            f"closest prior cycle {closest_prior}"
        )


summary_path = (
    OUTDIR
    / "Figure3B_heatmap_summary.txt"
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
    "Final Figure 3B heatmap generated."
)

print(
    "=" * 72
)

print(
    f"Global RMSD range: "
    f"{global_min_A:.4f}–{global_max_A:.4f} Å"
)

print(
    f"Color scale: "
    f"{vmin:.1f}–{vmax:.1f} Å"
)

print(
    f"Zero-novelty events: "
    f"{len(zero_positions)}"
)

print()
print(
    "Per-replicate means:"
)

for row_number, (
    strategy,
    replicate,
) in enumerate(
    RUN_ORDER
):
    print(
        f"{strategy:14s} replicate {replicate}: "
        f"{row_means_A[row_number]:.3f} ± "
        f"{row_sds_A[row_number]:.3f} Å"
    )

print()
print(
    "Outputs:"
)

for filename in (
    "Figure3B_restart_novelty_heatmap.png",
    "Figure3B_restart_novelty_heatmap.svg",
    "Figure3B_restart_novelty_heatmap.pdf",
    "Figure3B_heatmap_data.csv",
    "Figure3B_heatmap_summary.txt",
):
    print(
        OUTDIR
        / filename
    )
