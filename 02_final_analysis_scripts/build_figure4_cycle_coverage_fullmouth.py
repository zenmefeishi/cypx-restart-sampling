#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
build_figure4_cycle_coverage_fullmouth.py

Build cumulative fixed-grid coverage for Figure 4 using the continuous
full-mouth definition.

Definitions
-----------
d_mouth:
    COG of CA atoms in residues 55-90
    to COG of CA atoms in residues 198-203

d_cover:
    COG of CA atoms in residues 198-203
    to heme Fe

Grid:
    d_mouth = 24-34 Å
    d_cover = 21-29 Å
    18 x 18 bins

Cycle definition:
    cycle 0  = shared p0_1us baseline only
    cycle n  = p0_1us + c01 + ... + cNN

Metrics:
    coverage_ge1_percent:
        percentage of grid cells containing at least 1 frame

    coverage_ge3_percent:
        percentage of grid cells containing at least 3 frames

Input:
    /mnt/d/cypx/_figure3_cv_cache_fullmouth_55_90/<run_name>/

Output:
    /mnt/d/cypx/paper/figure4_fixed_grid_fullmouth/
        fixed_grid_cycle_coverage.csv
        fixed_grid_cycle_coverage_summary.csv
        run_summary.txt
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


ROOT = Path("/mnt/d/cypx")

CACHE_ROOT = (
    ROOT
    / "_figure3_cv_cache_fullmouth_55_90"
)

OUTDIR = (
    ROOT
    / "paper"
    / "figure4_fixed_grid_fullmouth"
)

OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)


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


X_MIN = 24.0
X_MAX = 34.0
Y_MIN = 21.0
Y_MAX = 29.0

GRID_BINS_X = 18
GRID_BINS_Y = 18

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

TOTAL_GRID_BINS = (
    GRID_BINS_X
    * GRID_BINS_Y
)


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

            try:
                values.append(
                    float(
                        stripped.split()[-1]
                    )
                )
            except (ValueError, IndexError):
                continue

    array = np.asarray(
        values,
        dtype=float,
    )

    if array.size == 0:
        raise ValueError(
            f"No numeric values in {path}"
        )

    finite = array[
        np.isfinite(array)
    ]

    if finite.size == 0:
        raise ValueError(
            f"No finite values in {path}"
        )

    if float(np.median(finite)) < 10.0:
        array *= 10.0

    return array


def load_segment(
    directory: str,
    segment: str,
) -> tuple[np.ndarray, np.ndarray]:
    cache_dir = (
        CACHE_ROOT
        / directory
    )

    mouth = read_xvg_last_column(
        cache_dir
        / f"d_mouth_{segment}.xvg"
    )

    cover = read_xvg_last_column(
        cache_dir
        / f"d_cover_{segment}.xvg"
    )

    n = min(
        mouth.size,
        cover.size,
    )

    mouth = mouth[:n]
    cover = cover[:n]

    finite = (
        np.isfinite(mouth)
        & np.isfinite(cover)
    )

    return (
        mouth[finite],
        cover[finite],
    )


def add_to_histogram(
    histogram: np.ndarray,
    mouth: np.ndarray,
    cover: np.ndarray,
) -> tuple[np.ndarray, int]:
    in_grid = (
        (mouth >= X_MIN)
        & (mouth <= X_MAX)
        & (cover >= Y_MIN)
        & (cover <= Y_MAX)
    )

    increment, _, _ = np.histogram2d(
        mouth[in_grid],
        cover[in_grid],
        bins=[
            X_EDGES,
            Y_EDGES,
        ],
    )

    histogram += increment.astype(
        int
    )

    return (
        histogram,
        int(
            np.count_nonzero(in_grid)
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


def main() -> int:
    if not CACHE_ROOT.is_dir():
        raise FileNotFoundError(
            f"Missing full-mouth CV cache:\n{CACHE_ROOT}"
        )

    rows = []

    for strategy, replicate, directory in RUNS:
        print(
            f"[RUN] {strategy:14s} "
            f"rep{replicate}: {directory}",
            flush=True,
        )

        histogram = np.zeros(
            (
                GRID_BINS_X,
                GRID_BINS_Y,
            ),
            dtype=int,
        )

        cumulative_total_frames = 0
        cumulative_in_grid_frames = 0

        # Cycle 0: p0 only.
        mouth, cover = load_segment(
            directory,
            "p0_1us",
        )

        cumulative_total_frames += int(
            mouth.size
        )

        histogram, in_grid_frames = add_to_histogram(
            histogram,
            mouth,
            cover,
        )

        cumulative_in_grid_frames += (
            in_grid_frames
        )

        visited_bins = int(
            np.count_nonzero(
                histogram >= 1
            )
        )

        robust_bins = int(
            np.count_nonzero(
                histogram >= 3
            )
        )

        rows.append({
            "strategy":
                strategy,

            "replicate":
                replicate,

            "directory":
                directory,

            "cycle":
                0,

            "cumulative_total_frames":
                cumulative_total_frames,

            "cumulative_in_grid_frames":
                cumulative_in_grid_frames,

            "out_grid_percent":
                (
                    100.0
                    * (
                        cumulative_total_frames
                        - cumulative_in_grid_frames
                    )
                    / cumulative_total_frames
                ),

            "visited_bins_ge1":
                visited_bins,

            "robust_bins_ge3":
                robust_bins,

            "coverage_ge1_percent":
                (
                    100.0
                    * visited_bins
                    / TOTAL_GRID_BINS
                ),

            "coverage_ge3_percent":
                (
                    100.0
                    * robust_bins
                    / TOTAL_GRID_BINS
                ),
        })

        # Cycles 1-20: add one trajectory at a time.
        for cycle in range(
            1,
            21,
        ):
            segment = (
                f"c{cycle:02d}_0p2us"
            )

            mouth, cover = load_segment(
                directory,
                segment,
            )

            cumulative_total_frames += int(
                mouth.size
            )

            histogram, in_grid_frames = add_to_histogram(
                histogram,
                mouth,
                cover,
            )

            cumulative_in_grid_frames += (
                in_grid_frames
            )

            visited_bins = int(
                np.count_nonzero(
                    histogram >= 1
                )
            )

            robust_bins = int(
                np.count_nonzero(
                    histogram >= 3
                )
            )

            rows.append({
                "strategy":
                    strategy,

                "replicate":
                    replicate,

                "directory":
                    directory,

                "cycle":
                    cycle,

                "cumulative_total_frames":
                    cumulative_total_frames,

                "cumulative_in_grid_frames":
                    cumulative_in_grid_frames,

                "out_grid_percent":
                    (
                        100.0
                        * (
                            cumulative_total_frames
                            - cumulative_in_grid_frames
                        )
                        / cumulative_total_frames
                    ),

                "visited_bins_ge1":
                    visited_bins,

                "robust_bins_ge3":
                    robust_bins,

                "coverage_ge1_percent":
                    (
                        100.0
                        * visited_bins
                        / TOTAL_GRID_BINS
                    ),

                "coverage_ge3_percent":
                    (
                        100.0
                        * robust_bins
                        / TOTAL_GRID_BINS
                    ),
            })

    output_path = (
        OUTDIR
        / "fixed_grid_cycle_coverage.csv"
    )

    write_csv(
        output_path,
        rows,
    )

    summary_rows = []

    for strategy in STRATEGIES:
        for cycle in (
            0,
            10,
            20,
        ):
            subset = [
                row
                for row in rows
                if (
                    row["strategy"] == strategy
                    and row["cycle"] == cycle
                )
            ]

            visited = [
                float(
                    row[
                        "coverage_ge1_percent"
                    ]
                )
                for row in subset
            ]

            robust = [
                float(
                    row[
                        "coverage_ge3_percent"
                    ]
                )
                for row in subset
            ]

            summary_rows.append({
                "strategy":
                    strategy,

                "cycle":
                    cycle,

                "n_replicates":
                    len(subset),

                "coverage_ge1_mean_percent":
                    float(
                        np.mean(visited)
                    ),

                "coverage_ge1_sd_percent":
                    sample_sd(
                        visited
                    ),

                "coverage_ge3_mean_percent":
                    float(
                        np.mean(robust)
                    ),

                "coverage_ge3_sd_percent":
                    sample_sd(
                        robust
                    ),
            })

    summary_path = (
        OUTDIR
        / "fixed_grid_cycle_coverage_summary.csv"
    )

    write_csv(
        summary_path,
        summary_rows,
    )

    report_lines = [
        "Full-mouth Figure 4 cumulative coverage completed.",
        "=" * 76,
        (
            f"Grid: {GRID_BINS_X} x {GRID_BINS_Y}; "
            f"d_mouth={X_MIN:.1f}-{X_MAX:.1f} Å; "
            f"d_cover={Y_MIN:.1f}-{Y_MAX:.1f} Å"
        ),
        "",
        "Cycle 20 visited coverage, mean ± SD:",
    ]

    for strategy in STRATEGIES:
        subset = [
            row
            for row in summary_rows
            if (
                row["strategy"] == strategy
                and row["cycle"] == 20
            )
        ][0]

        report_lines.append(
            f"{strategy:14s} "
            f"{subset['coverage_ge1_mean_percent']:.2f} ± "
            f"{subset['coverage_ge1_sd_percent']:.2f}%"
        )

    report_lines.extend([
        "",
        "Outputs:",
        str(output_path),
        str(summary_path),
    ])

    report_text = "\n".join(
        report_lines
    )

    (
        OUTDIR
        / "run_summary.txt"
    ).write_text(
        report_text
        + "\n",
        encoding="utf-8",
    )

    print()
    print(
        report_text
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
