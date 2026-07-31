#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
make_figure6A_pooled_robust_support_fullmouth.py

Final Figure 6A:
Baseline occupancy classification within the pooled robust support.

Definitions
-----------
Fixed grid:
    d_mouth = 24–34 Å
    d_cover = 21–29 Å
    18 × 18 bins

Pooled robust support:
    Union of fixed-grid cells containing >=3 frames in at least one of
    the 12 final trajectory pools.

Within the pooled robust support:
    baseline-sparse : baseline count <3 frames
    baseline-robust : baseline count >=3 frames

Displayed classes
-----------------
0. Outside pooled robust support
1. Baseline-sparse (<3 frames)
2. Baseline-robust (>=3 frames)

Input
-----
/mnt/d/cypx/paper/figure3_fixed_grid_fullmouth/
    baseline_and_common_support_grid.csv
    figure3_fixedgrid_metrics.csv

Optional contour overlay
------------------------
/mnt/d/cypx/paper/figure2_fixed_grid_occupancy_fel/baseline/
    Shared_baseline_FEL.npz

Outputs
-------
/mnt/d/cypx/paper/figure6_pooled_robust_support_fullmouth/

    Figure6A_pooled_robust_support_fullmouth.png
    Figure6A_pooled_robust_support_fullmouth.svg
    Figure6A_pooled_robust_support_fullmouth.pdf
    Figure6A_pooled_robust_support_fullmouth_grid.csv
    Figure6A_pooled_robust_support_fullmouth_summary.txt
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# ============================================================================
# Paths
# ============================================================================

ROOT = Path("/mnt/d/cypx")

GRID_INPUT = (
    ROOT
    / "paper"
    / "figure3_fixed_grid_fullmouth"
    / "baseline_and_common_support_grid.csv"
)

METRICS_INPUT = (
    ROOT
    / "paper"
    / "figure3_fixed_grid_fullmouth"
    / "figure3_fixedgrid_metrics.csv"
)

BASELINE_FEL_NPZ = (
    ROOT
    / "paper"
    / "figure2_fixed_grid_occupancy_fel"
    / "baseline"
    / "Shared_baseline_FEL.npz"
)

OUTDIR = (
    ROOT
    / "paper"
    / "figure6_pooled_robust_support_fullmouth"
)

OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================================
# Fixed-grid definition
# ============================================================================

X_MIN = 24.0
X_MAX = 34.0
Y_MIN = 21.0
Y_MAX = 29.0

N_X = 18
N_Y = 18

ROBUST_COUNT_MIN = 3

X_EDGES = np.linspace(
    X_MIN,
    X_MAX,
    N_X + 1,
)

Y_EDGES = np.linspace(
    Y_MIN,
    Y_MAX,
    N_Y + 1,
)


# ============================================================================
# Figure style
# ============================================================================

FIGSIZE = (
    8.2,
    6.6,
)

PNG_DPI = 600

# False is recommended for the final multi-panel Figure 6.
SHOW_TITLE = True

TITLE = (
    "Baseline occupancy within the pooled robust support"
)

SHOW_BASELINE_CONTOURS = True
SHOW_SUMMARY_BOX = True

BASELINE_CONTOUR_LEVELS = [
    2.0,
    4.0,
    6.0,
    8.0,
]

OUTSIDE_COLOR = "#D9D9D9"
SPARSE_COLOR = "#E9C07B"
ROBUST_COLOR = "#4575B4"

GRID_EDGE_COLOR = "#FFFFFF"
GRID_EDGE_WIDTH = 0.70

TITLE_FS = 17
LABEL_FS = 15
TICK_FS = 12
LEGEND_FS = 9.5
SUMMARY_FS = 9.5

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": TITLE_FS,
    "axes.labelsize": LABEL_FS,
    "xtick.labelsize": TICK_FS,
    "ytick.labelsize": TICK_FS,
    "axes.linewidth": 1.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


# ============================================================================
# Helpers
# ============================================================================

def parse_bool(
    value,
) -> bool:
    cleaned = str(
        value
    ).strip().lower()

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


def read_csv(
    path: Path,
) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing input file:\n{path}"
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
    if not rows:
        raise ValueError(
            f"No rows supplied for {path}"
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


# ============================================================================
# Load pooled robust support grid
# ============================================================================

def load_support_grid():
    rows = read_csv(
        GRID_INPUT
    )

    required_columns = {
        "x_index",
        "y_index",
        "d_mouth_left_A",
        "d_mouth_right_A",
        "d_mouth_center_A",
        "d_cover_lower_A",
        "d_cover_upper_A",
        "d_cover_center_A",
        "baseline_count",
        "baseline_sparse_lt3",
        "common_robust_support",
        "baseline_sparse_within_common_support",
    }

    missing_columns = (
        required_columns
        - set(
            rows[0].keys()
        )
    )

    if missing_columns:
        raise KeyError(
            "Missing required columns in support-grid CSV: "
            + ", ".join(
                sorted(
                    missing_columns
                )
            )
        )

    baseline_counts = np.zeros(
        (
            N_Y,
            N_X,
        ),
        dtype=int,
    )

    pooled_robust_support = np.zeros(
        (
            N_Y,
            N_X,
        ),
        dtype=bool,
    )

    exported_sparse_lt3 = np.zeros(
        (
            N_Y,
            N_X,
        ),
        dtype=bool,
    )

    exported_sparse_within_support = np.zeros(
        (
            N_Y,
            N_X,
        ),
        dtype=bool,
    )

    seen_cells = set()

    for row in rows:
        x_index = int(
            float(
                row[
                    "x_index"
                ]
            )
        )

        y_index = int(
            float(
                row[
                    "y_index"
                ]
            )
        )

        if not (
            0 <= x_index < N_X
            and 0 <= y_index < N_Y
        ):
            raise ValueError(
                "Grid index outside expected range: "
                f"x_index={x_index}, y_index={y_index}"
            )

        key = (
            x_index,
            y_index,
        )

        if key in seen_cells:
            raise ValueError(
                f"Duplicate grid cell in input CSV: {key}"
            )

        seen_cells.add(
            key
        )

        baseline_counts[
            y_index,
            x_index
        ] = int(
            float(
                row[
                    "baseline_count"
                ]
            )
        )

        pooled_robust_support[
            y_index,
            x_index
        ] = parse_bool(
            row[
                "common_robust_support"
            ]
        )

        exported_sparse_lt3[
            y_index,
            x_index
        ] = parse_bool(
            row[
                "baseline_sparse_lt3"
            ]
        )

        exported_sparse_within_support[
            y_index,
            x_index
        ] = parse_bool(
            row[
                "baseline_sparse_within_common_support"
            ]
        )

    expected_cells = (
        N_X
        * N_Y
    )

    if len(
        seen_cells
    ) != expected_cells:
        raise ValueError(
            f"Expected {expected_cells} grid cells, "
            f"but found {len(seen_cells)}."
        )

    recomputed_sparse_lt3 = (
        baseline_counts
        < ROBUST_COUNT_MIN
    )

    if not np.array_equal(
        exported_sparse_lt3,
        recomputed_sparse_lt3,
    ):
        mismatch_count = int(
            np.count_nonzero(
                exported_sparse_lt3
                != recomputed_sparse_lt3
            )
        )

        raise ValueError(
            "The exported baseline_sparse_lt3 mask does not match "
            f"baseline_count < {ROBUST_COUNT_MIN}; "
            f"mismatched cells={mismatch_count}."
        )

    recomputed_sparse_within_support = (
        recomputed_sparse_lt3
        & pooled_robust_support
    )

    if not np.array_equal(
        exported_sparse_within_support,
        recomputed_sparse_within_support,
    ):
        mismatch_count = int(
            np.count_nonzero(
                exported_sparse_within_support
                != recomputed_sparse_within_support
            )
        )

        raise ValueError(
            "The exported sparse-within-support mask does not match "
            f"the recomputed mask; mismatched cells={mismatch_count}."
        )

    return (
        rows,
        baseline_counts,
        pooled_robust_support,
        recomputed_sparse_within_support,
    )


# ============================================================================
# Classify cells
# ============================================================================

def classify_grid(
    baseline_counts: np.ndarray,
    pooled_robust_support: np.ndarray,
) -> np.ndarray:
    """
    Class IDs:
        0 = outside pooled robust support
        1 = baseline-sparse (<3) within pooled robust support
        2 = baseline-robust (>=3) within pooled robust support
    """

    classes = np.zeros_like(
        baseline_counts,
        dtype=int,
    )

    baseline_sparse = (
        pooled_robust_support
        & (
            baseline_counts
            < ROBUST_COUNT_MIN
        )
    )

    baseline_robust = (
        pooled_robust_support
        & (
            baseline_counts
            >= ROBUST_COUNT_MIN
        )
    )

    classes[
        baseline_sparse
    ] = 1

    classes[
        baseline_robust
    ] = 2

    return classes


# ============================================================================
# Cross-check against Figure 3 metrics
# ============================================================================

def crosscheck_metrics(
    pooled_robust_support: np.ndarray,
    sparse_within_support: np.ndarray,
) -> list[str]:
    lines = []

    if not METRICS_INPUT.is_file():
        lines.append(
            "Metrics cross-check skipped: metrics CSV was not found."
        )

        return lines

    rows = read_csv(
        METRICS_INPUT
    )

    required_columns = {
        "common_robust_support_bins",
        "baseline_sparse_common_support_bins",
    }

    missing_columns = (
        required_columns
        - set(
            rows[0].keys()
        )
    )

    if missing_columns:
        raise KeyError(
            "Missing cross-check columns in metrics CSV: "
            + ", ".join(
                sorted(
                    missing_columns
                )
            )
        )

    support_values = {
        int(
            float(
                row[
                    "common_robust_support_bins"
                ]
            )
        )
        for row in rows
    }

    sparse_values = {
        int(
            float(
                row[
                    "baseline_sparse_common_support_bins"
                ]
            )
        )
        for row in rows
    }

    if len(
        support_values
    ) != 1:
        raise ValueError(
            "Inconsistent pooled-support counts in metrics CSV: "
            f"{sorted(support_values)}"
        )

    if len(
        sparse_values
    ) != 1:
        raise ValueError(
            "Inconsistent baseline-sparse counts in metrics CSV: "
            f"{sorted(sparse_values)}"
        )

    expected_support = next(
        iter(
            support_values
        )
    )

    expected_sparse = next(
        iter(
            sparse_values
        )
    )

    observed_support = int(
        np.count_nonzero(
            pooled_robust_support
        )
    )

    observed_sparse = int(
        np.count_nonzero(
            sparse_within_support
        )
    )

    if expected_support != observed_support:
        raise ValueError(
            "Pooled robust support mismatch between grid and metrics CSV: "
            f"grid={observed_support}, metrics={expected_support}"
        )

    if expected_sparse != observed_sparse:
        raise ValueError(
            "Baseline-sparse count mismatch between grid and metrics CSV: "
            f"grid={observed_sparse}, metrics={expected_sparse}"
        )

    lines.extend([
        (
            "Metrics cross-check passed: "
            f"pooled robust support={observed_support} cells."
        ),
        (
            "Metrics cross-check passed: "
            f"baseline-sparse cells={observed_sparse}."
        ),
    ])

    return lines


# ============================================================================
# Shared baseline FEL
# ============================================================================

def load_baseline_fel():
    if (
        not SHOW_BASELINE_CONTOURS
        or not BASELINE_FEL_NPZ.is_file()
    ):
        return None

    data = np.load(
        BASELINE_FEL_NPZ,
        allow_pickle=False,
    )

    required_keys = {
        "X",
        "Y",
        "F",
    }

    if not required_keys.issubset(
        data.files
    ):
        print(
            "[WARN] Shared baseline FEL contour overlay skipped. "
            f"Available NPZ keys: {data.files}",
            flush=True,
        )

        return None

    x_values = np.asarray(
        data[
            "X"
        ],
        dtype=float,
    )

    y_values = np.asarray(
        data[
            "Y"
        ],
        dtype=float,
    )

    free_energy = np.asarray(
        data[
            "F"
        ],
        dtype=float,
    )

    if free_energy.shape == (
        x_values.size,
        y_values.size,
    ):
        free_energy = free_energy.T

    elif free_energy.shape != (
        y_values.size,
        x_values.size,
    ):
        print(
            "[WARN] Shared baseline FEL contour overlay skipped "
            "because array dimensions are inconsistent.",
            flush=True,
        )

        return None

    x_mesh, y_mesh = np.meshgrid(
        x_values,
        y_values,
        indexing="xy",
    )

    return (
        x_mesh,
        y_mesh,
        np.ma.masked_invalid(
            free_energy
        ),
    )


# ============================================================================
# Export classified grid
# ============================================================================

def export_classified_grid(
    input_rows: list[dict],
    classes: np.ndarray,
) -> Path:
    class_labels = {
        0: "outside_pooled_robust_support",
        1: "baseline_sparse_lt3_within_pooled_robust_support",
        2: "baseline_robust_ge3_within_pooled_robust_support",
    }

    output_rows = []

    for row in input_rows:
        x_index = int(
            float(
                row[
                    "x_index"
                ]
            )
        )

        y_index = int(
            float(
                row[
                    "y_index"
                ]
            )
        )

        class_id = int(
            classes[
                y_index,
                x_index
            ]
        )

        output_rows.append({
            "x_index":
                x_index,

            "y_index":
                y_index,

            "d_mouth_left_A":
                row[
                    "d_mouth_left_A"
                ],

            "d_mouth_right_A":
                row[
                    "d_mouth_right_A"
                ],

            "d_mouth_center_A":
                row[
                    "d_mouth_center_A"
                ],

            "d_cover_lower_A":
                row[
                    "d_cover_lower_A"
                ],

            "d_cover_upper_A":
                row[
                    "d_cover_upper_A"
                ],

            "d_cover_center_A":
                row[
                    "d_cover_center_A"
                ],

            "baseline_count":
                int(
                    float(
                        row[
                            "baseline_count"
                        ]
                    )
                ),

            "pooled_robust_support":
                parse_bool(
                    row[
                        "common_robust_support"
                    ]
                ),

            "figure6A_class_id":
                class_id,

            "figure6A_class_label":
                class_labels[
                    class_id
                ],
        })

    output_path = (
        OUTDIR
        / "Figure6A_pooled_robust_support_fullmouth_grid.csv"
    )

    write_csv(
        output_path,
        output_rows,
    )

    return output_path


# ============================================================================
# Draw figure
# ============================================================================

def make_figure(
    classes: np.ndarray,
    baseline_fel,
) -> tuple[Path, Path, Path]:
    color_map = ListedColormap([
        OUTSIDE_COLOR,
        SPARSE_COLOR,
        ROBUST_COLOR,
    ])

    color_norm = BoundaryNorm(
        [
            -0.5,
            0.5,
            1.5,
            2.5,
        ],
        color_map.N,
    )

    figure, axis = plt.subplots(
        figsize=FIGSIZE
    )

    axis.pcolormesh(
        X_EDGES,
        Y_EDGES,
        classes,
        cmap=color_map,
        norm=color_norm,
        edgecolors=GRID_EDGE_COLOR,
        linewidth=GRID_EDGE_WIDTH,
        shading="flat",
        zorder=1,
    )

    if baseline_fel is not None:
        baseline_x, baseline_y, baseline_energy = baseline_fel

        axis.contour(
            baseline_x,
            baseline_y,
            baseline_energy,
            levels=BASELINE_CONTOUR_LEVELS,
            colors="#555555",
            linewidths=0.90,
            linestyles="dashed",
            alpha=0.90,
            zorder=3,
        )

    axis.set_xlim(
        X_MIN,
        X_MAX,
    )

    axis.set_ylim(
        Y_MIN,
        Y_MAX,
    )

    axis.set_xticks([
        24,
        26,
        28,
        30,
        32,
        34,
    ])

    axis.set_yticks([
        21,
        23,
        25,
        27,
        29,
    ])

    axis.set_xlabel(
        r"$d_{\mathrm{mouth}}$ ($\AA$)",
        fontsize=LABEL_FS,
    )

    axis.set_ylabel(
        r"$d_{\mathrm{cover}}$ ($\AA$)",
        fontsize=LABEL_FS,
    )

    axis.tick_params(
        labelsize=TICK_FS,
    )

    if SHOW_TITLE:
        axis.set_title(
            TITLE,
            fontsize=TITLE_FS,
            pad=9,
        )

    support_count = int(
        np.count_nonzero(
            classes > 0
        )
    )

    sparse_count = int(
        np.count_nonzero(
            classes == 1
        )
    )

    robust_count = int(
        np.count_nonzero(
            classes == 2
        )
    )

    legend_handles = [
        Patch(
            facecolor=OUTSIDE_COLOR,
            edgecolor="#777777",
            linewidth=0.7,
            label="Outside pooled robust support",
        ),
        Patch(
            facecolor=SPARSE_COLOR,
            edgecolor="#777777",
            linewidth=0.7,
            label="Baseline-sparse (<3 frames)",
        ),
        Patch(
            facecolor=ROBUST_COLOR,
            edgecolor="#777777",
            linewidth=0.7,
            label="Baseline-robust (≥3 frames)",
        ),
    ]

    if baseline_fel is not None:
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color="#555555",
                linewidth=1.0,
                linestyle="dashed",
                label="Shared baseline FEL contours",
            )
        )

    axis.legend(
        handles=legend_handles,
        loc="upper right",
        frameon=True,
        fontsize=LEGEND_FS,
        borderpad=0.45,
        labelspacing=0.35,
        handlelength=1.7,
        handletextpad=0.55,
        borderaxespad=0.55,
    )

    if SHOW_SUMMARY_BOX:
        annotation = (
            f"Pooled robust support: {support_count} cells\n"
            f"Baseline-sparse (<3): {sparse_count} "
            f"({100.0 * sparse_count / support_count:.1f}%)\n"
            f"Baseline-robust (≥3): {robust_count} "
            f"({100.0 * robust_count / support_count:.1f}%)"
        )

        axis.text(
            0.025,
            0.975,
            annotation,
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=SUMMARY_FS,
            linespacing=1.15,
            bbox={
                "boxstyle": "round,pad=0.28",
                "facecolor": "white",
                "edgecolor": "#BBBBBB",
                "linewidth": 0.8,
                "alpha": 0.93,
            },
            zorder=4,
        )

    figure.tight_layout()

    output_stem = (
        OUTDIR
        / "Figure6A_pooled_robust_support_fullmouth"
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
# Summary
# ============================================================================

def write_summary(
    classes: np.ndarray,
    crosscheck_lines: list[str],
    baseline_fel_loaded: bool,
) -> Path:
    total_cells = int(
        classes.size
    )

    outside_count = int(
        np.count_nonzero(
            classes == 0
        )
    )

    sparse_count = int(
        np.count_nonzero(
            classes == 1
        )
    )

    robust_count = int(
        np.count_nonzero(
            classes == 2
        )
    )

    support_count = (
        sparse_count
        + robust_count
    )

    lines = [
        "Figure 6A pooled robust support summary",
        "=" * 80,
        "",
        (
            f"Grid: {N_X} x {N_Y}; "
            f"d_mouth={X_MIN:.1f}-{X_MAX:.1f} Å; "
            f"d_cover={Y_MIN:.1f}-{Y_MAX:.1f} Å"
        ),
        f"Robust threshold: >={ROBUST_COUNT_MIN} frames",
        "",
        (
            "Pooled robust support definition: union of fixed-grid cells "
            "containing >=3 frames in at least one of the 12 final pools."
        ),
        "",
        f"Total fixed-grid cells: {total_cells}",
        (
            f"Outside pooled robust support: {outside_count}/{total_cells} "
            f"({100.0 * outside_count / total_cells:.2f}%)"
        ),
        (
            f"Pooled robust support: {support_count}/{total_cells} "
            f"({100.0 * support_count / total_cells:.2f}%)"
        ),
        "",
        (
            f"Baseline-sparse (<3 frames): {sparse_count}/{support_count} "
            f"({100.0 * sparse_count / support_count:.2f}%)"
        ),
        (
            f"Baseline-robust (>=3 frames): {robust_count}/{support_count} "
            f"({100.0 * robust_count / support_count:.2f}%)"
        ),
        "",
        (
            "Shared baseline FEL contours loaded: "
            f"{baseline_fel_loaded}"
        ),
        "",
        *crosscheck_lines,
    ]

    summary_path = (
        OUTDIR
        / "Figure6A_pooled_robust_support_fullmouth_summary.txt"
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
        "Building final Figure 6A with pooled robust support terminology"
    )

    print(
        "=" * 80
    )

    (
        input_rows,
        baseline_counts,
        pooled_robust_support,
        sparse_within_support,
    ) = load_support_grid()

    crosscheck_lines = crosscheck_metrics(
        pooled_robust_support,
        sparse_within_support,
    )

    for line in crosscheck_lines:
        print(
            line
        )

    classes = classify_grid(
        baseline_counts,
        pooled_robust_support,
    )

    baseline_fel = load_baseline_fel()

    print(
        "Shared baseline FEL contours: "
        + (
            "loaded"
            if baseline_fel is not None
            else "not loaded"
        )
    )

    (
        png_path,
        svg_path,
        pdf_path,
    ) = make_figure(
        classes,
        baseline_fel,
    )

    grid_output = export_classified_grid(
        input_rows,
        classes,
    )

    summary_path = write_summary(
        classes,
        crosscheck_lines,
        baseline_fel is not None,
    )

    support_count = int(
        np.count_nonzero(
            classes > 0
        )
    )

    sparse_count = int(
        np.count_nonzero(
            classes == 1
        )
    )

    robust_count = int(
        np.count_nonzero(
            classes == 2
        )
    )

    print()
    print(
        "Final Figure 6A generated."
    )

    print(
        f"Pooled robust support: {support_count} cells"
    )

    print(
        f"Baseline-sparse (<3): {sparse_count}"
    )

    print(
        f"Baseline-robust (>=3): {robust_count}"
    )

    print()
    print(
        "Outputs:"
    )

    for path in [
        png_path,
        svg_path,
        pdf_path,
        grid_output,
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
