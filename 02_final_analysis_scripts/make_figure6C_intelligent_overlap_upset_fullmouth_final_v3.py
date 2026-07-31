#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
make_figure6C_intelligent_overlap_upset_fullmouth_final_v3.py

Figure 6C
--------
Overlap and strategy specificity of intelligent-strategy discoveries that
were not replicate-supported by Random.

Discovery definition
--------------------
A fixed-grid cell belongs to the discovery set of an intelligent strategy
when all three conditions are satisfied:

    1. eligible_baseline_sparse == True
    2. Random support < 2 replicates
    3. intelligent-strategy support >= 2 replicates

This is the same relaxed definition used in the final Figure 6B:

    "Not replicate-supported by Random;
     supported by >=2 intelligent replicates"

Input
-----
/mnt/d/cypx/paper/figure6B_replicate_supported_discovery_fullmouth/
    Figure6B_cell_support_fullmouth.csv

Outputs
-------
/mnt/d/cypx/paper/figure6C_intelligent_overlap_fullmouth/

    Figure6C_intelligent_overlap_upset_fullmouth.png
    Figure6C_intelligent_overlap_upset_fullmouth.svg
    Figure6C_intelligent_overlap_upset_fullmouth.pdf

    Figure6C_intersection_cells_fullmouth.csv
    Figure6C_intersection_summary_fullmouth.csv
    Figure6C_set_summary_fullmouth.csv
    Figure6C_jaccard_matrix_fullmouth.csv
    Figure6C_summary_fullmouth.txt

Visual design
-------------
- Strategy-specific colors are used consistently in the set-size bars,
  active matrix dots, and strategy-specific intersection bars.
- Pairwise and three-way intersections use distinct blended/dark colors.
- Compact intersection labels are used to reduce crowding.
- Zero-size intersections are omitted from the plotted UpSet matrix but
  remain present in the exported CSV summary.
"""

from __future__ import annotations

import csv
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec


# ============================================================================
# Paths
# ============================================================================

ROOT = Path("/mnt/d/cypx")

INPUT_CSV = (
    ROOT
    / "paper"
    / "figure6B_replicate_supported_discovery_fullmouth"
    / "Figure6B_cell_support_fullmouth.csv"
)

OUTDIR = (
    ROOT
    / "paper"
    / "figure6C_intelligent_overlap_fullmouth"
)

OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================================
# Analysis definitions
# ============================================================================

RANDOM_SUPPORT_MAX_EXCLUSIVE = 2
INTELLIGENT_SUPPORT_MIN = 2

STRATEGIES = [
    "MSM–RMSD",
    "AL+RL",
    "Deep Adaptive",
]

SUPPORT_COLUMNS = {
    "MSM–RMSD": "msm_rmsd_support_replicates",
    "AL+RL": "al_rl_support_replicates",
    "Deep Adaptive": "deep_adaptive_support_replicates",
}

# Consistent strategy colors.
STRATEGY_COLORS = {
    "MSM–RMSD": "#F28E2B",
    "AL+RL": "#59A14F",
    "Deep Adaptive": "#E15759",
}

# Colors for exact intersections.
INTERSECTION_COLORS = {
    (True, False, False): STRATEGY_COLORS["MSM–RMSD"],
    (False, True, False): STRATEGY_COLORS["AL+RL"],
    (False, False, True): STRATEGY_COLORS["Deep Adaptive"],
    (True, True, False): "#A58A35",
    (True, False, True): "#B96A45",
    (False, True, True): "#8D6A73",
    (True, True, True): "#4C4C4C",
}

# Compact labels shown below the matrix.
COMPACT_LABELS = {
    (True, False, False): "MSM only",
    (False, True, False): "AL+RL only",
    (False, False, True): "Deep only",
    (True, True, False): "MSM + AL+RL",
    (True, False, True): "MSM + Deep",
    (False, True, True): "AL+RL + Deep",
    (True, True, True): "All three",
}


# ============================================================================
# Figure settings
# ============================================================================

FIGSIZE = (
    11.2,
    7.7,
)

PNG_DPI = 600

SHOW_TITLE = True

TITLE = (
    "Overlap of intelligent-strategy discoveries "
    "not replicate-supported by Random"
)

INACTIVE_DOT_COLOR = "#D7D7D7"
CONNECTOR_COLOR = "#333333"
ROW_SHADE_COLOR = "#F4F4F4"

TITLE_FS = 17
AXIS_LABEL_FS = 13
TICK_FS = 10.5
COUNT_FS = 9.5
SET_COUNT_FS = 13.0
ROW_LABEL_FS = 11
SUMMARY_FS = 9.5

plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": AXIS_LABEL_FS,
    "xtick.labelsize": TICK_FS,
    "ytick.labelsize": TICK_FS,
    "axes.linewidth": 1.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


# ============================================================================
# Generic helpers
# ============================================================================

def parse_bool(value) -> bool:
    cleaned = str(value).strip().lower()

    if cleaned in {
        "true",
        "1",
        "yes",
        "y",
        "t",
    }:
        return True

    if cleaned in {
        "false",
        "0",
        "no",
        "n",
        "f",
        "",
    }:
        return False

    raise ValueError(
        f"Cannot parse Boolean value: {value!r}"
    )


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing input CSV:\n{path}"
        )

    with path.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        rows = list(
            csv.DictReader(handle)
        )

    if not rows:
        raise ValueError(
            f"Input CSV contains no rows:\n{path}"
        )

    return rows


def write_csv(
    path: Path,
    rows: list[dict],
    fieldnames: list[str] | None = None,
) -> None:
    if not rows:
        raise ValueError(
            f"No rows supplied for output:\n{path}"
        )

    if fieldnames is None:
        fieldnames = list(
            rows[0].keys()
        )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================================
# Input validation and membership
# ============================================================================

def validate_input_columns(
    rows: list[dict],
) -> None:
    required = {
        "x_index",
        "y_index",
        "d_mouth_left_A",
        "d_mouth_right_A",
        "d_mouth_center_A",
        "d_cover_lower_A",
        "d_cover_upper_A",
        "d_cover_center_A",
        "baseline_count",
        "eligible_baseline_sparse",
        "random_support_replicates",
        "msm_rmsd_support_replicates",
        "al_rl_support_replicates",
        "deep_adaptive_support_replicates",
    }

    missing = (
        required
        - set(
            rows[0].keys()
        )
    )

    if missing:
        raise KeyError(
            "Missing required Figure 6B columns: "
            + ", ".join(
                sorted(missing)
            )
        )


def membership_tuple(
    row: dict,
) -> tuple[bool, bool, bool]:
    eligible = parse_bool(
        row[
            "eligible_baseline_sparse"
        ]
    )

    random_support = int(
        float(
            row[
                "random_support_replicates"
            ]
        )
    )

    random_not_replicate_supported = (
        random_support
        < RANDOM_SUPPORT_MAX_EXCLUSIVE
    )

    membership = []

    for strategy in STRATEGIES:
        strategy_support = int(
            float(
                row[
                    SUPPORT_COLUMNS[strategy]
                ]
            )
        )

        membership.append(
            bool(
                eligible
                and random_not_replicate_supported
                and (
                    strategy_support
                    >= INTELLIGENT_SUPPORT_MIN
                )
            )
        )

    return tuple(membership)


def membership_label(
    membership: tuple[bool, bool, bool],
) -> str:
    active = [
        strategy
        for strategy, included in zip(
            STRATEGIES,
            membership,
        )
        if included
    ]

    if not active:
        return "None"

    if len(active) == 3:
        return "All three"

    if len(active) == 1:
        return f"{active[0]} only"

    return " ∩ ".join(active)


def compact_membership_label(
    membership: tuple[bool, bool, bool],
) -> str:
    return COMPACT_LABELS[
        membership
    ]


def membership_code(
    membership: tuple[bool, bool, bool],
) -> str:
    return "".join(
        "1" if included else "0"
        for included in membership
    )


# ============================================================================
# Intersection analysis
# ============================================================================

def all_nonempty_memberships() -> list[tuple[bool, bool, bool]]:
    return [
        (
            bool(mask & 4),
            bool(mask & 2),
            bool(mask & 1),
        )
        for mask in range(1, 8)
    ]


def build_intersection_analysis(
    rows: list[dict],
):
    cell_rows = []

    intersection_members = {
        membership: []
        for membership in all_nonempty_memberships()
    }

    for row in rows:
        membership = membership_tuple(row)

        output_row = {
            "x_index":
                int(
                    float(
                        row["x_index"]
                    )
                ),

            "y_index":
                int(
                    float(
                        row["y_index"]
                    )
                ),

            "d_mouth_left_A":
                float(
                    row["d_mouth_left_A"]
                ),

            "d_mouth_right_A":
                float(
                    row["d_mouth_right_A"]
                ),

            "d_mouth_center_A":
                float(
                    row["d_mouth_center_A"]
                ),

            "d_cover_lower_A":
                float(
                    row["d_cover_lower_A"]
                ),

            "d_cover_upper_A":
                float(
                    row["d_cover_upper_A"]
                ),

            "d_cover_center_A":
                float(
                    row["d_cover_center_A"]
                ),

            "baseline_count":
                int(
                    float(
                        row["baseline_count"]
                    )
                ),

            "eligible_baseline_sparse":
                parse_bool(
                    row[
                        "eligible_baseline_sparse"
                    ]
                ),

            "random_support_replicates":
                int(
                    float(
                        row[
                            "random_support_replicates"
                        ]
                    )
                ),

            "msm_rmsd_support_replicates":
                int(
                    float(
                        row[
                            "msm_rmsd_support_replicates"
                        ]
                    )
                ),

            "al_rl_support_replicates":
                int(
                    float(
                        row[
                            "al_rl_support_replicates"
                        ]
                    )
                ),

            "deep_adaptive_support_replicates":
                int(
                    float(
                        row[
                            "deep_adaptive_support_replicates"
                        ]
                    )
                ),

            "msm_rmsd_member":
                membership[0],

            "al_rl_member":
                membership[1],

            "deep_adaptive_member":
                membership[2],

            "intersection_code":
                membership_code(
                    membership
                ),

            "intersection_label":
                membership_label(
                    membership
                ),
        }

        cell_rows.append(
            output_row
        )

        if any(membership):
            intersection_members[
                membership
            ].append(
                output_row
            )

    intersection_counts = {
        membership: len(
            intersection_members[
                membership
            ]
        )
        for membership in all_nonempty_memberships()
    }

    plot_memberships = [
        membership
        for membership in all_nonempty_memberships()
        if intersection_counts[
            membership
        ] > 0
    ]

    # Primary order: descending intersection size.
    # Secondary order: descending intersection degree.
    plot_memberships.sort(
        key=lambda membership: (
            -intersection_counts[
                membership
            ],
            -sum(
                membership
            ),
            membership_code(
                membership
            ),
        )
    )

    return (
        cell_rows,
        intersection_members,
        intersection_counts,
        plot_memberships,
    )


def calculate_set_sizes(
    cell_rows: list[dict],
) -> dict[str, int]:
    return {
        "MSM–RMSD":
            sum(
                bool(
                    row[
                        "msm_rmsd_member"
                    ]
                )
                for row in cell_rows
            ),

        "AL+RL":
            sum(
                bool(
                    row[
                        "al_rl_member"
                    ]
                )
                for row in cell_rows
            ),

        "Deep Adaptive":
            sum(
                bool(
                    row[
                        "deep_adaptive_member"
                    ]
                )
                for row in cell_rows
            ),
    }


def calculate_jaccard(
    cell_rows: list[dict],
) -> np.ndarray:
    membership_arrays = {
        "MSM–RMSD":
            np.asarray(
                [
                    bool(
                        row[
                            "msm_rmsd_member"
                        ]
                    )
                    for row in cell_rows
                ],
                dtype=bool,
            ),

        "AL+RL":
            np.asarray(
                [
                    bool(
                        row[
                            "al_rl_member"
                        ]
                    )
                    for row in cell_rows
                ],
                dtype=bool,
            ),

        "Deep Adaptive":
            np.asarray(
                [
                    bool(
                        row[
                            "deep_adaptive_member"
                        ]
                    )
                    for row in cell_rows
                ],
                dtype=bool,
            ),
    }

    matrix = np.zeros(
        (
            len(STRATEGIES),
            len(STRATEGIES),
        ),
        dtype=float,
    )

    for i, strategy_i in enumerate(
        STRATEGIES
    ):
        for j, strategy_j in enumerate(
            STRATEGIES
        ):
            set_i = membership_arrays[
                strategy_i
            ]

            set_j = membership_arrays[
                strategy_j
            ]

            union = np.count_nonzero(
                set_i
                | set_j
            )

            intersection = np.count_nonzero(
                set_i
                & set_j
            )

            matrix[
                i,
                j
            ] = (
                intersection / union
                if union > 0
                else np.nan
            )

    return matrix


# ============================================================================
# Figure construction
# ============================================================================

def add_row_shading(
    axis,
) -> None:
    for row_index in range(
        len(
            STRATEGIES
        )
    ):
        if row_index % 2 == 0:
            axis.axhspan(
                row_index - 0.45,
                row_index + 0.45,
                color=ROW_SHADE_COLOR,
                zorder=0,
            )


def make_figure(
    plot_memberships: list[tuple[bool, bool, bool]],
    intersection_counts: dict,
    set_sizes: dict[str, int],
) -> tuple[Path, Path, Path]:
    if not plot_memberships:
        raise RuntimeError(
            "No nonzero intelligent-strategy intersections were found."
        )

    figure = plt.figure(
        figsize=FIGSIZE
    )

    grid = GridSpec(
        nrows=2,
        ncols=2,
        figure=figure,
        width_ratios=[
            1.65,
            4.95,
        ],
        height_ratios=[
            3.15,
            1.62,
        ],
        left=0.095,
        right=0.975,
        bottom=0.135,
        top=(
            0.895
            if SHOW_TITLE
            else 0.965
        ),
        wspace=0.055,
        hspace=0.035,
    )

    summary_axis = figure.add_subplot(
        grid[
            0,
            0
        ]
    )

    bar_axis = figure.add_subplot(
        grid[
            0,
            1
        ]
    )

    set_axis = figure.add_subplot(
        grid[
            1,
            0
        ]
    )

    matrix_axis = figure.add_subplot(
        grid[
            1,
            1
        ]
    )

    x_positions = np.arange(
        len(
            plot_memberships
        )
    )

    intersection_heights = np.asarray(
        [
            intersection_counts[
                membership
            ]
            for membership in plot_memberships
        ],
        dtype=int,
    )

    intersection_bar_colors = [
        INTERSECTION_COLORS[
            membership
        ]
        for membership in plot_memberships
    ]

    bars = bar_axis.bar(
        x_positions,
        intersection_heights,
        width=0.68,
        color=intersection_bar_colors,
        edgecolor="white",
        linewidth=0.8,
    )

    # Numerical labels above the vertical intersection bars are
    # intentionally omitted to keep the upper panel visually cleaner.

    bar_axis.set_ylabel(
        "Intersection size\n(grid cells)",
        fontsize=AXIS_LABEL_FS,
    )

    bar_axis.set_xticks([])

    bar_axis.grid(
        axis="y",
        color="#E6E6E6",
        linewidth=0.8,
        zorder=0,
    )

    bar_axis.set_axisbelow(
        True
    )

    bar_axis.spines[
        "right"
    ].set_visible(
        False
    )

    bar_axis.spines[
        "top"
    ].set_visible(
        False
    )

    bar_axis.set_ylim(
        0,
        max(
            intersection_heights
        )
        * 1.22
        + 0.4,
    )

    row_positions = np.arange(
        len(
            STRATEGIES
        )
    )

    add_row_shading(
        matrix_axis
    )

    for x_position, membership in zip(
        x_positions,
        plot_memberships,
    ):
        active_rows = [
            index
            for index, included in enumerate(
                membership
            )
            if included
        ]

        if len(
            active_rows
        ) >= 2:
            matrix_axis.plot(
                [
                    x_position,
                    x_position,
                ],
                [
                    min(
                        active_rows
                    ),
                    max(
                        active_rows
                    ),
                ],
                color=CONNECTOR_COLOR,
                linewidth=1.9,
                zorder=2,
            )

        for row_index, strategy in enumerate(
            STRATEGIES
        ):
            included = membership[
                row_index
            ]

            matrix_axis.scatter(
                x_position,
                row_index,
                s=(
                    72
                    if included
                    else 38
                ),
                color=(
                    STRATEGY_COLORS[
                        strategy
                    ]
                    if included
                    else INACTIVE_DOT_COLOR
                ),
                edgecolor=(
                    "#333333"
                    if included
                    else "none"
                ),
                linewidth=(
                    0.45
                    if included
                    else 0.0
                ),
                zorder=3,
            )

    matrix_axis.set_xlim(
        -0.65,
        len(
            plot_memberships
        )
        - 0.35,
    )

    matrix_axis.set_ylim(
        len(
            STRATEGIES
        )
        - 0.5,
        -0.5,
    )

    matrix_axis.set_xticks(
        x_positions
    )

    matrix_axis.set_xticklabels(
        [
            compact_membership_label(
                membership
            )
            for membership in plot_memberships
        ],
        rotation=34,
        ha="right",
        fontsize=9.4,
    )

    # Strategy names are drawn inside the set-size bars instead of beside
    # the matrix. This avoids overlap between the set counts and row labels.
    matrix_axis.set_yticks(
        row_positions
    )

    matrix_axis.set_yticklabels(
        []
    )

    matrix_axis.tick_params(
        axis="y",
        length=0,
    )

    matrix_axis.spines[
        "right"
    ].set_visible(
        False
    )

    matrix_axis.spines[
        "top"
    ].set_visible(
        False
    )

    matrix_axis.spines[
        "left"
    ].set_visible(
        False
    )

    set_values = np.asarray(
        [
            set_sizes[
                strategy
            ]
            for strategy in STRATEGIES
        ],
        dtype=int,
    )

    set_colors = [
        STRATEGY_COLORS[
            strategy
        ]
        for strategy in STRATEGIES
    ]

    set_bars = set_axis.barh(
        row_positions,
        set_values,
        height=0.55,
        color=set_colors,
        edgecolor="white",
        linewidth=0.8,
    )

    # Draw both the set-size count and strategy name inside each bar.
    # The count is placed near the outer (left) end of the inverted bar,
    # while the strategy name is placed near the zero (right) end.
    # Because the x-axis is inverted, a smaller inset places each number
    # closer to the visually left (outer) edge of its horizontal bar.
    count_inset = max(
        0.18,
        0.010
        * max(
            set_values
        ),
    )

    name_inset = max(
        0.32,
        0.016
        * max(
            set_values
        ),
    )

    for bar, value, strategy in zip(
        set_bars,
        set_values,
        STRATEGIES,
    ):
        y_position = (
            bar.get_y()
            + bar.get_height() / 2.0
        )

        # Show only the strategy name inside each horizontal bar.
        set_axis.text(
            name_inset,
            y_position,
            strategy,
            va="center",
            ha="right",
            fontsize=ROW_LABEL_FS,
            color="#111111",
            zorder=4,
        )

    set_axis.set_ylim(
        len(
            STRATEGIES
        )
        - 0.5,
        -0.5,
    )

    set_axis.set_yticks([])

    set_axis.set_xlabel(
        "Set size",
        fontsize=AXIS_LABEL_FS,
    )

    set_axis.set_xlim(
        0,
        max(
            set_values
        )
        * 1.08,
    )

    set_axis.invert_xaxis()

    set_axis.grid(
        axis="x",
        color="#E6E6E6",
        linewidth=0.8,
    )

    set_axis.set_axisbelow(
        True
    )

    set_axis.spines[
        "right"
    ].set_visible(
        False
    )

    set_axis.spines[
        "top"
    ].set_visible(
        False
    )

    set_axis.spines[
        "left"
    ].set_visible(
        False
    )

    union_size = int(
        sum(
            intersection_heights
        )
    )

    unique_counts = {
        strategy: intersection_counts[
            tuple(
                candidate == strategy
                for candidate in STRATEGIES
            )
        ]
        for strategy in STRATEGIES
    }

    summary_text = (
        "Criteria\n"
        f"Random support <{RANDOM_SUPPORT_MAX_EXCLUSIVE}\n"
        f"Strategy support ≥{INTELLIGENT_SUPPORT_MIN}\n\n"
        f"Union: {union_size} cells\n\n"
        "Strategy-specific\n"
        f"MSM–RMSD: {unique_counts['MSM–RMSD']}\n"
        f"AL+RL: {unique_counts['AL+RL']}\n"
        f"Deep Adaptive: {unique_counts['Deep Adaptive']}"
    )

    summary_axis.text(
        0.03,
        0.97,
        summary_text,
        ha="left",
        va="top",
        transform=summary_axis.transAxes,
        fontsize=SUMMARY_FS,
        linespacing=1.25,
        bbox={
            "boxstyle": "round,pad=0.30",
            "facecolor": "#FAFAFA",
            "edgecolor": "#D0D0D0",
            "linewidth": 0.8,
        },
    )

    summary_axis.axis(
        "off"
    )

    if SHOW_TITLE:
        figure.suptitle(
            TITLE,
            fontsize=TITLE_FS,
            y=0.972,
        )

    output_stem = (
        OUTDIR
        / "Figure6C_intelligent_overlap_upset_fullmouth"
    )

    png_path = output_stem.with_suffix(
        ".png"
    )

    svg_path = output_stem.with_suffix(
        ".svg"
    )

    pdf_path = output_stem.with_suffix(
        ".pdf"
    )

    figure.savefig(
        png_path,
        dpi=PNG_DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    figure.savefig(
        svg_path,
        bbox_inches="tight",
        facecolor="white",
    )

    figure.savefig(
        pdf_path,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(
        figure
    )

    return (
        png_path,
        svg_path,
        pdf_path,
    )


# ============================================================================
# Output tables
# ============================================================================

def export_cell_table(
    cell_rows: list[dict],
) -> Path:
    output_path = (
        OUTDIR
        / "Figure6C_intersection_cells_fullmouth.csv"
    )

    write_csv(
        output_path,
        cell_rows,
    )

    return output_path


def export_intersection_summary(
    intersection_counts: dict,
) -> Path:
    rows = []

    for membership in all_nonempty_memberships():
        rows.append({
            "intersection_code":
                membership_code(
                    membership
                ),

            "intersection_label":
                membership_label(
                    membership
                ),

            "compact_label":
                compact_membership_label(
                    membership
                ),

            "msm_rmsd_member":
                membership[0],

            "al_rl_member":
                membership[1],

            "deep_adaptive_member":
                membership[2],

            "degree":
                int(
                    sum(
                        membership
                    )
                ),

            "grid_cell_count":
                int(
                    intersection_counts[
                        membership
                    ]
                ),
        })

    rows.sort(
        key=lambda row: (
            -row[
                "grid_cell_count"
            ],
            -row[
                "degree"
            ],
            row[
                "intersection_code"
            ],
        )
    )

    output_path = (
        OUTDIR
        / "Figure6C_intersection_summary_fullmouth.csv"
    )

    write_csv(
        output_path,
        rows,
    )

    return output_path


def export_set_summary(
    set_sizes: dict[str, int],
) -> Path:
    rows = [
        {
            "strategy":
                strategy,

            "discovery_set_size":
                int(
                    set_sizes[
                        strategy
                    ]
                ),

            "random_support_definition":
                (
                    f"<{RANDOM_SUPPORT_MAX_EXCLUSIVE} replicates"
                ),

            "strategy_support_definition":
                (
                    f">={INTELLIGENT_SUPPORT_MIN} replicates"
                ),
        }
        for strategy in STRATEGIES
    ]

    output_path = (
        OUTDIR
        / "Figure6C_set_summary_fullmouth.csv"
    )

    write_csv(
        output_path,
        rows,
    )

    return output_path


def export_jaccard(
    matrix: np.ndarray,
) -> Path:
    rows = []

    for i, strategy in enumerate(
        STRATEGIES
    ):
        row = {
            "strategy":
                strategy,
        }

        for j, other_strategy in enumerate(
            STRATEGIES
        ):
            column_name = (
                other_strategy
                .replace(
                    "–",
                    "_"
                )
                .replace(
                    "+",
                    "_"
                )
                .replace(
                    " ",
                    "_"
                )
            )

            row[
                f"jaccard_vs_{column_name}"
            ] = float(
                matrix[
                    i,
                    j
                ]
            )

        rows.append(
            row
        )

    output_path = (
        OUTDIR
        / "Figure6C_jaccard_matrix_fullmouth.csv"
    )

    write_csv(
        output_path,
        rows,
    )

    return output_path


def write_summary(
    cell_rows: list[dict],
    intersection_counts: dict,
    set_sizes: dict[str, int],
    jaccard_matrix: np.ndarray,
) -> Path:
    intelligent_union = sum(
        1
        for row in cell_rows
        if (
            row[
                "msm_rmsd_member"
            ]
            or row[
                "al_rl_member"
            ]
            or row[
                "deep_adaptive_member"
            ]
        )
    )

    eligible_count = sum(
        bool(
            row[
                "eligible_baseline_sparse"
            ]
        )
        for row in cell_rows
    )

    random_not_supported_count = sum(
        bool(
            row[
                "eligible_baseline_sparse"
            ]
        )
        and (
            int(
                row[
                    "random_support_replicates"
                ]
            )
            < RANDOM_SUPPORT_MAX_EXCLUSIVE
        )
        for row in cell_rows
    )

    lines = [
        "Figure 6C intelligent-strategy overlap summary",
        "=" * 82,
        "",
        (
            "Definition: eligible baseline-sparse cell with "
            f"Random support <{RANDOM_SUPPORT_MAX_EXCLUSIVE} and "
            f"strategy support >={INTELLIGENT_SUPPORT_MIN}."
        ),
        "",
        f"Eligible baseline-sparse cells: {eligible_count}",
        (
            "Eligible cells not replicate-supported by Random: "
            f"{random_not_supported_count}"
        ),
        (
            "Union of the three intelligent discovery sets: "
            f"{intelligent_union}"
        ),
        "",
        "Set sizes:",
    ]

    for strategy in STRATEGIES:
        lines.append(
            f"  {strategy}: {set_sizes[strategy]}"
        )

    lines.extend([
        "",
        "Exact intersections:",
    ])

    for membership in all_nonempty_memberships():
        lines.append(
            "  "
            + membership_label(
                membership
            )
            + ": "
            + str(
                intersection_counts[
                    membership
                ]
            )
        )

    lines.extend([
        "",
        "Pairwise Jaccard indices:",
    ])

    for i, j in combinations(
        range(
            len(
                STRATEGIES
            )
        ),
        2,
    ):
        lines.append(
            f"  {STRATEGIES[i]} vs {STRATEGIES[j]}: "
            f"{jaccard_matrix[i, j]:.4f}"
        )

    summary_path = (
        OUTDIR
        / "Figure6C_summary_fullmouth.txt"
    )

    summary_path.write_text(
        "\n".join(
            lines
        )
        + "\n",
        encoding="utf-8",
    )

    return summary_path


# ============================================================================
# Main
# ============================================================================

def main() -> int:
    print()
    print(
        "Building Figure 6C: intelligent-strategy overlap and specificity"
    )

    print(
        "=" * 82
    )

    rows = read_csv(
        INPUT_CSV
    )

    validate_input_columns(
        rows
    )

    (
        cell_rows,
        intersection_members,
        intersection_counts,
        plot_memberships,
    ) = build_intersection_analysis(
        rows
    )

    set_sizes = calculate_set_sizes(
        cell_rows
    )

    jaccard_matrix = calculate_jaccard(
        cell_rows
    )

    figure_paths = make_figure(
        plot_memberships,
        intersection_counts,
        set_sizes,
    )

    cell_table_path = export_cell_table(
        cell_rows
    )

    intersection_summary_path = export_intersection_summary(
        intersection_counts
    )

    set_summary_path = export_set_summary(
        set_sizes
    )

    jaccard_path = export_jaccard(
        jaccard_matrix
    )

    summary_path = write_summary(
        cell_rows,
        intersection_counts,
        set_sizes,
        jaccard_matrix,
    )

    union_count = sum(
        intersection_counts.values()
    )

    print(
        f"Union of intelligent discovery sets: {union_count} cells"
    )

    print()

    for strategy in STRATEGIES:
        print(
            f"{strategy} set size: {set_sizes[strategy]}"
        )

    print()
    print(
        "Nonzero exact intersections:"
    )

    for membership in plot_memberships:
        print(
            f"  {membership_label(membership)}: "
            f"{intersection_counts[membership]}"
        )

    print()
    print(
        "Outputs:"
    )

    for path in [
        *figure_paths,
        cell_table_path,
        intersection_summary_path,
        set_summary_path,
        jaccard_path,
        summary_path,
    ]:
        print(
            path
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
