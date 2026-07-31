#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
build_figure3_fixedgrid_metrics_fullmouth.py

Generate the missing full-mouth fixed-grid metrics required by
make_figure3A_triangle_fullmouth.py.

Definition
----------
d_mouth:
    COG of CA atoms in residues 55-90
    to COG of CA atoms in residues 198-203

d_cover:
    COG of CA atoms in residues 198-203
    to heme Fe

Fixed grid:
    d_mouth = 24-34 Å
    d_cover = 21-29 Å
    18 x 18 bins

Metrics
-------
1. Final fixed-grid coverage:
       percentage of all 18 x 18 bins containing at least one frame in the
       final pool (p0 + c01-c20).

2. Robust sparse-state filling:
       baseline-sparse bins are bins with fewer than 3 baseline frames;
       common robust support is the union of bins containing at least 3 frames
       in at least one of the 12 final pools;
       the denominator is the intersection of these two masks;
       each run's filling is the fraction of denominator bins reaching at
       least 3 frames in that run's final pool.

Inputs
------
/mnt/d/cypx/_figure3_cv_cache_fullmouth_55_90/<run_name>/
    d_mouth_p0_1us.xvg
    d_cover_p0_1us.xvg
    d_mouth_c01_0p2us.xvg ... d_mouth_c20_0p2us.xvg
    d_cover_c01_0p2us.xvg ... d_cover_c20_0p2us.xvg

Outputs
-------
/mnt/d/cypx/paper/figure3_fixed_grid_fullmouth/
    figure3_fixedgrid_metrics.csv
    figure3_fixedgrid_summary.csv
    baseline_and_common_support_grid.csv
    figure3_fixedgrid_statistics.txt
    run_summary.txt
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


# ============================================================================
# Paths
# ============================================================================

ROOT = Path("/mnt/d/cypx")

CACHE_ROOT = (
    ROOT
    / "_figure3_cv_cache_fullmouth_55_90"
)

OUTDIR = (
    ROOT
    / "paper"
    / "figure3_fixed_grid_fullmouth"
)

OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================================
# Run metadata
# ============================================================================

RUNS = [
    ("Random", 1, "random"),
    ("Random", 2, "random1"),
    ("Random", 3, "random2"),

    ("MSM–RMSD", 1, "test1"),
    ("MSM–RMSD", 2, "test1_1"),
    ("MSM–RMSD", 3, "test1_2"),

    ("AL+RL", 1, "test2_AL_RL"),
    ("AL+RL", 2, "test2_AL_RL_rep2"),
    ("AL+RL", 3, "test2_AL_RL_rep3"),

    ("Deep Adaptive", 1, "test3_Deep_Adaptive"),
    ("Deep Adaptive", 2, "test3_Deep_Adaptive_1"),
    ("Deep Adaptive", 3, "test3_Deep_Adaptive_2"),
]

STRATEGIES = [
    "Random",
    "MSM–RMSD",
    "AL+RL",
    "Deep Adaptive",
]

SEGMENTS = [
    "p0_1us",
] + [
    f"c{cycle:02d}_0p2us"
    for cycle in range(1, 21)
]


# ============================================================================
# Grid and robustness definitions
# ============================================================================

X_MIN = 24.0
X_MAX = 34.0
Y_MIN = 21.0
Y_MAX = 29.0

GRID_BINS_X = 18
GRID_BINS_Y = 18

ROBUST_COUNT_MIN = 3

X_EDGES = np.linspace(
    X_MIN,
    X_MAX,
    GRID_BINS_X + 1,
)

Y_EDGES = np.linspace(
    Y_MIN,
    Y_MAX,
    GRID_BINS_Y + 1,
)

X_CENTERS = 0.5 * (
    X_EDGES[:-1]
    + X_EDGES[1:]
)

Y_CENTERS = 0.5 * (
    Y_EDGES[:-1]
    + Y_EDGES[1:]
)


# ============================================================================
# Helpers
# ============================================================================

def read_xvg_last_column(
    path: Path,
) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing XVG file: {path}"
        )

    values = []

    with path.open(
        "r",
        encoding="utf-8",
        errors="ignore",
    ) as handle:
        for line in handle:
            stripped = line.strip()

            if (
                not stripped
                or stripped.startswith(("#", "@"))
            ):
                continue

            fields = stripped.split()

            try:
                value = float(
                    fields[-1]
                )
            except (ValueError, IndexError):
                continue

            values.append(
                value
            )

    array = np.asarray(
        values,
        dtype=float,
    )

    if array.size == 0:
        raise ValueError(
            f"No numeric values found in {path}"
        )

    finite = array[
        np.isfinite(array)
    ]

    if finite.size == 0:
        raise ValueError(
            f"No finite values found in {path}"
        )

    # GROMACS distances are normally in nm.
    if float(np.median(finite)) < 10.0:
        array = array * 10.0

    return array


def load_segment(
    directory: str,
    segment: str,
) -> tuple[np.ndarray, np.ndarray]:
    run_cache = (
        CACHE_ROOT
        / directory
    )

    mouth_path = (
        run_cache
        / f"d_mouth_{segment}.xvg"
    )

    cover_path = (
        run_cache
        / f"d_cover_{segment}.xvg"
    )

    mouth = read_xvg_last_column(
        mouth_path
    )

    cover = read_xvg_last_column(
        cover_path
    )

    frame_count = min(
        mouth.size,
        cover.size,
    )

    mouth = mouth[
        :frame_count
    ]

    cover = cover[
        :frame_count
    ]

    finite = (
        np.isfinite(mouth)
        & np.isfinite(cover)
    )

    return (
        mouth[finite],
        cover[finite],
    )


def load_pool(
    directory: str,
    segments: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    mouth_parts = []
    cover_parts = []

    for segment in segments:
        mouth, cover = load_segment(
            directory,
            segment,
        )

        mouth_parts.append(
            mouth
        )

        cover_parts.append(
            cover
        )

    return (
        np.concatenate(
            mouth_parts
        ),
        np.concatenate(
            cover_parts
        ),
    )


def histogram2d(
    mouth: np.ndarray,
    cover: np.ndarray,
) -> tuple[np.ndarray, int]:
    in_grid = (
        (mouth >= X_MIN)
        & (mouth <= X_MAX)
        & (cover >= Y_MIN)
        & (cover <= Y_MAX)
    )

    histogram, _, _ = np.histogram2d(
        mouth[in_grid],
        cover[in_grid],
        bins=[
            X_EDGES,
            Y_EDGES,
        ],
    )

    return (
        histogram.astype(
            int
        ),
        int(
            np.count_nonzero(
                in_grid
            )
        ),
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


def sample_sd(
    values,
) -> float:
    array = np.asarray(
        values,
        dtype=float,
    )

    if array.size < 2:
        return 0.0

    return float(
        np.std(
            array,
            ddof=1,
        )
    )


# ============================================================================
# Main calculation
# ============================================================================

def main() -> int:
    if not CACHE_ROOT.is_dir():
        raise FileNotFoundError(
            f"Missing full-mouth cache directory:\n{CACHE_ROOT}"
        )

    # ------------------------------------------------------------------------
    # Shared baseline
    # ------------------------------------------------------------------------

    baseline_directory = "random"

    baseline_mouth, baseline_cover = load_pool(
        baseline_directory,
        [
            "p0_1us",
        ],
    )

    baseline_histogram, baseline_in_grid_frames = histogram2d(
        baseline_mouth,
        baseline_cover,
    )

    baseline_sparse_mask = (
        baseline_histogram
        < ROBUST_COUNT_MIN
    )

    # ------------------------------------------------------------------------
    # Final pools for all 12 runs
    # ------------------------------------------------------------------------

    run_data = []

    for strategy, replicate, directory in RUNS:
        print(
            f"[LOAD] {strategy:14s} "
            f"rep{replicate}: {directory}",
            flush=True,
        )

        mouth, cover = load_pool(
            directory,
            SEGMENTS,
        )

        histogram, in_grid_frames = histogram2d(
            mouth,
            cover,
        )

        run_data.append({
            "strategy":
                strategy,

            "replicate":
                replicate,

            "directory":
                directory,

            "total_frames":
                int(
                    mouth.size
                ),

            "in_grid_frames":
                in_grid_frames,

            "histogram":
                histogram,
        })

    # Union of bins robustly supported by at least one final pool.
    common_robust_support_mask = np.logical_or.reduce(
        [
            row["histogram"]
            >= ROBUST_COUNT_MIN
            for row in run_data
        ]
    )

    eligible_sparse_mask = (
        baseline_sparse_mask
        & common_robust_support_mask
    )

    total_grid_bins = int(
        GRID_BINS_X
        * GRID_BINS_Y
    )

    baseline_sparse_bins = int(
        np.count_nonzero(
            baseline_sparse_mask
        )
    )

    common_robust_support_bins = int(
        np.count_nonzero(
            common_robust_support_mask
        )
    )

    eligible_sparse_bins = int(
        np.count_nonzero(
            eligible_sparse_mask
        )
    )

    if eligible_sparse_bins == 0:
        raise RuntimeError(
            "No baseline-sparse bins remain inside common robust support."
        )

    # ------------------------------------------------------------------------
    # Per-run metrics
    # ------------------------------------------------------------------------

    metric_rows = []

    for row in run_data:
        histogram = row[
            "histogram"
        ]

        visited_bins_ge1 = int(
            np.count_nonzero(
                histogram >= 1
            )
        )

        robust_bins_ge3 = int(
            np.count_nonzero(
                histogram
                >= ROBUST_COUNT_MIN
            )
        )

        sparse_filled_bins = int(
            np.count_nonzero(
                (
                    histogram
                    >= ROBUST_COUNT_MIN
                )
                & eligible_sparse_mask
            )
        )

        final_coverage_ge1_percent = (
            100.0
            * visited_bins_ge1
            / total_grid_bins
        )

        final_coverage_ge3_percent = (
            100.0
            * robust_bins_ge3
            / total_grid_bins
        )

        robust_sparse_fill_percent = (
            100.0
            * sparse_filled_bins
            / eligible_sparse_bins
        )

        out_grid_percent = (
            100.0
            * (
                row["total_frames"]
                - row["in_grid_frames"]
            )
            / row["total_frames"]
        )

        metric_rows.append({
            "strategy":
                row["strategy"],

            "replicate":
                row["replicate"],

            "directory":
                row["directory"],

            "total_frames":
                row["total_frames"],

            "in_grid_frames":
                row["in_grid_frames"],

            "out_grid_percent":
                out_grid_percent,

            "grid_bins_x":
                GRID_BINS_X,

            "grid_bins_y":
                GRID_BINS_Y,

            "total_grid_bins":
                total_grid_bins,

            "robust_count_min":
                ROBUST_COUNT_MIN,

            "baseline_sparse_bins_lt3":
                baseline_sparse_bins,

            "common_robust_support_bins":
                common_robust_support_bins,

            "baseline_sparse_common_support_bins":
                eligible_sparse_bins,

            "final_visited_bins_ge1":
                visited_bins_ge1,

            "final_robust_bins_ge3":
                robust_bins_ge3,

            "final_coverage_ge1_percent":
                final_coverage_ge1_percent,

            "final_coverage_ge3_percent":
                final_coverage_ge3_percent,

            "robust_sparse_filled_bins":
                sparse_filled_bins,

            "robust_sparse_fill_common_support_percent":
                robust_sparse_fill_percent,
        })

    metrics_path = (
        OUTDIR
        / "figure3_fixedgrid_metrics.csv"
    )

    write_csv(
        metrics_path,
        metric_rows,
    )

    # ------------------------------------------------------------------------
    # Strategy summaries
    # ------------------------------------------------------------------------

    summary_rows = []

    for strategy in STRATEGIES:
        rows = [
            row
            for row in metric_rows
            if row["strategy"]
            == strategy
        ]

        coverage = [
            float(
                row[
                    "final_coverage_ge1_percent"
                ]
            )
            for row in rows
        ]

        sparse_fill = [
            float(
                row[
                    "robust_sparse_fill_common_support_percent"
                ]
            )
            for row in rows
        ]

        summary_rows.append({
            "strategy":
                strategy,

            "n_replicates":
                len(rows),

            "final_coverage_mean_percent":
                float(
                    np.mean(
                        coverage
                    )
                ),

            "final_coverage_sd_percent":
                sample_sd(
                    coverage
                ),

            "robust_sparse_fill_mean_percent":
                float(
                    np.mean(
                        sparse_fill
                    )
                ),

            "robust_sparse_fill_sd_percent":
                sample_sd(
                    sparse_fill
                ),
        })

    summary_csv_path = (
        OUTDIR
        / "figure3_fixedgrid_summary.csv"
    )

    write_csv(
        summary_csv_path,
        summary_rows,
    )

    # ------------------------------------------------------------------------
    # Export grid masks
    # ------------------------------------------------------------------------

    grid_rows = []

    for x_index in range(
        GRID_BINS_X
    ):
        for y_index in range(
            GRID_BINS_Y
        ):
            grid_rows.append({
                "x_index":
                    x_index,

                "y_index":
                    y_index,

                "d_mouth_left_A":
                    float(
                        X_EDGES[
                            x_index
                        ]
                    ),

                "d_mouth_right_A":
                    float(
                        X_EDGES[
                            x_index + 1
                        ]
                    ),

                "d_mouth_center_A":
                    float(
                        X_CENTERS[
                            x_index
                        ]
                    ),

                "d_cover_lower_A":
                    float(
                        Y_EDGES[
                            y_index
                        ]
                    ),

                "d_cover_upper_A":
                    float(
                        Y_EDGES[
                            y_index + 1
                        ]
                    ),

                "d_cover_center_A":
                    float(
                        Y_CENTERS[
                            y_index
                        ]
                    ),

                "baseline_count":
                    int(
                        baseline_histogram[
                            x_index,
                            y_index,
                        ]
                    ),

                "baseline_sparse_lt3":
                    bool(
                        baseline_sparse_mask[
                            x_index,
                            y_index,
                        ]
                    ),

                "common_robust_support":
                    bool(
                        common_robust_support_mask[
                            x_index,
                            y_index,
                        ]
                    ),

                "baseline_sparse_within_common_support":
                    bool(
                        eligible_sparse_mask[
                            x_index,
                            y_index,
                        ]
                    ),
            })

    grid_csv_path = (
        OUTDIR
        / "baseline_and_common_support_grid.csv"
    )

    write_csv(
        grid_csv_path,
        grid_rows,
    )

    # ------------------------------------------------------------------------
    # Text summaries
    # ------------------------------------------------------------------------

    statistics_lines = [
        "Full-mouth Figure 3 fixed-grid definitions",
        "=" * 76,
        "",
        "d_mouth:",
        "COG(CA residues 55-90) to COG(CA residues 198-203)",
        "",
        "d_cover:",
        "COG(CA residues 198-203) to heme Fe",
        "",
        (
            f"Grid: {GRID_BINS_X} x {GRID_BINS_Y}; "
            f"d_mouth={X_MIN:.1f}-{X_MAX:.1f} Å; "
            f"d_cover={Y_MIN:.1f}-{Y_MAX:.1f} Å"
        ),
        f"Robust count threshold: >= {ROBUST_COUNT_MIN} frames",
        "",
        (
            f"Baseline frames: total={baseline_mouth.size}; "
            f"in-grid={baseline_in_grid_frames}"
        ),
        f"Baseline-sparse bins (<3 frames): {baseline_sparse_bins}",
        (
            "Common robust-support bins "
            f"(>=3 frames in at least one final pool): "
            f"{common_robust_support_bins}"
        ),
        (
            "Baseline-sparse bins within common support: "
            f"{eligible_sparse_bins}"
        ),
        "",
        "Per-strategy mean ± SD:",
    ]

    for row in summary_rows:
        statistics_lines.append(
            f"{row['strategy']:14s} "
            f"coverage="
            f"{row['final_coverage_mean_percent']:.2f} ± "
            f"{row['final_coverage_sd_percent']:.2f}%   "
            f"sparse fill="
            f"{row['robust_sparse_fill_mean_percent']:.2f} ± "
            f"{row['robust_sparse_fill_sd_percent']:.2f}%"
        )

    statistics_path = (
        OUTDIR
        / "figure3_fixedgrid_statistics.txt"
    )

    statistics_path.write_text(
        "\n".join(
            statistics_lines
        )
        + "\n",
        encoding="utf-8",
    )

    run_summary_lines = [
        "Full-mouth Figure 3 fixed-grid metrics completed.",
        "=" * 76,
        (
            f"Baseline-sparse states (<3 frames): "
            f"{baseline_sparse_bins}"
        ),
        (
            f"Common robust-support states: "
            f"{common_robust_support_bins}"
        ),
        (
            "Baseline-sparse states within common support: "
            f"{eligible_sparse_bins}"
        ),
        "",
        "Main metrics, mean ± SD:",
    ]

    for row in summary_rows:
        run_summary_lines.append(
            f"{row['strategy']:14s} "
            f"coverage="
            f"{row['final_coverage_mean_percent']:6.2f} ± "
            f"{row['final_coverage_sd_percent']:5.2f}%   "
            f"sparse fill="
            f"{row['robust_sparse_fill_mean_percent']:6.2f} ± "
            f"{row['robust_sparse_fill_sd_percent']:5.2f}%"
        )

    run_summary_lines.extend([
        "",
        "Outputs:",
        str(
            metrics_path
        ),
        str(
            summary_csv_path
        ),
        str(
            grid_csv_path
        ),
        str(
            statistics_path
        ),
    ])

    run_summary_text = "\n".join(
        run_summary_lines
    )

    run_summary_path = (
        OUTDIR
        / "run_summary.txt"
    )

    run_summary_path.write_text(
        run_summary_text
        + "\n",
        encoding="utf-8",
    )

    print()
    print(
        run_summary_text
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
