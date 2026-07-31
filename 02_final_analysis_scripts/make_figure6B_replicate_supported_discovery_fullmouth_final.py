#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
make_figure6B_replicate_supported_discovery_fullmouth_relaxed.py

Figure 6B
--------
Replicate-supported discovery of baseline-sparse states by four
restart-selection strategies.

Definitions
-----------
Eligible baseline-sparse state:
    A cell within the pooled robust support that contains <3 frames in the
    shared 1 μs baseline.

Robust restart-only discovery in one replicate:
    A cell containing >=3 restart-only frames after pooling cycles 1–20
    of that replicate. Shared baseline frames are excluded.

Replicate-supported discovery:
    A cell robustly discovered by >=2 of the three stochastic replicates
    for that strategy.

Relaxed Random-unseen intelligent discovery:
    An eligible cell satisfying BOTH:
      1. Random support count <2, meaning the cell was not
         replicate-supported by Random;
      2. the intelligent strategy support count >=2.

These relaxed Random-unseen states are shown with black outlines. Their
numerical counts are saved to CSV/TXT outputs, but are intentionally omitted
from the panel annotation boxes to reduce visual clutter.

Inputs
------
/mnt/d/cypx/paper/figure3_fixed_grid_fullmouth/
    baseline_and_common_support_grid.csv

/mnt/d/cypx/_figure3_cv_cache_fullmouth_55_90/<run_name>/
    d_mouth_c01_0p2us.xvg ... d_mouth_c20_0p2us.xvg
    d_cover_c01_0p2us.xvg ... d_cover_c20_0p2us.xvg

Optional:
/mnt/d/cypx/paper/figure2_fixed_grid_occupancy_fel/baseline/
    Shared_baseline_FEL.npz

Outputs
-------
/mnt/d/cypx/paper/figure6B_replicate_supported_discovery_fullmouth/

    Figure6B_replicate_supported_discovery_fullmouth.png
    Figure6B_replicate_supported_discovery_fullmouth.svg
    Figure6B_replicate_supported_discovery_fullmouth.pdf
    Figure6B_cell_support_fullmouth.csv
    Figure6B_strategy_summary_fullmouth.csv
    Figure6B_summary_fullmouth.txt
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle


# ============================================================================
# Paths
# ============================================================================

ROOT = Path("/mnt/d/cypx")

SUPPORT_GRID_CSV = (
    ROOT
    / "paper"
    / "figure3_fixed_grid_fullmouth"
    / "baseline_and_common_support_grid.csv"
)

CACHE_ROOT = (
    ROOT
    / "_figure3_cv_cache_fullmouth_55_90"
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
    / "figure6B_replicate_supported_discovery_fullmouth"
)

OUTDIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# Strategy/run definitions
# ============================================================================

STRATEGIES = [
    "Random",
    "MSM–RMSD",
    "AL+RL",
    "Deep Adaptive",
]

RUNS = {
    "Random": [
        "random",
        "random1",
        "random2",
    ],
    "MSM–RMSD": [
        "test1",
        "test1_1",
        "test1_2",
    ],
    "AL+RL": [
        "test2_AL_RL",
        "test2_AL_RL_rep2",
        "test2_AL_RL_rep3",
    ],
    "Deep Adaptive": [
        "test3_Deep_Adaptive",
        "test3_Deep_Adaptive_1",
        "test3_Deep_Adaptive_2",
    ],
}


# ============================================================================
# Grid/discovery definitions
# ============================================================================

X_MIN = 24.0
X_MAX = 34.0
Y_MIN = 21.0
Y_MAX = 29.0

N_X = 18
N_Y = 18

ROBUST_FRAME_THRESHOLD = 3
REPLICATE_SUPPORTED_MIN = 2

X_EDGES = np.linspace(X_MIN, X_MAX, N_X + 1)
Y_EDGES = np.linspace(Y_MIN, Y_MAX, N_Y + 1)


# ============================================================================
# Figure settings
# ============================================================================

FIGSIZE = (12.2, 9.4)
PNG_DPI = 600

# Set False when this plot is assembled as one panel of a larger composite.
SHOW_TITLE = True

TITLE = "Replicate-supported discovery of baseline-sparse states"

SHOW_BASELINE_CONTOURS = True

BASELINE_CONTOUR_LEVELS = [
    2.0,
    4.0,
    6.0,
    8.0,
]

OUTSIDE_ELIGIBLE_COLOR = "#E3E3E3"

# Support by 0, 1, 2, or 3 replicates.
SUPPORT_COLORS = [
    "#FFF7EC",
    "#C6DBEF",
    "#6BAED6",
    "#08519C",
]

STRICT_OUTLINE_COLOR = "#111111"
STRICT_OUTLINE_WIDTH = 1.45

GRID_EDGE_COLOR = "#FFFFFF"
GRID_EDGE_WIDTH = 0.55

TITLE_FS = 18
PANEL_TITLE_FS = 16
LABEL_FS = 15
TICK_FS = 11
ANNOTATION_FS = 9.2
COLORBAR_LABEL_FS = 13
COLORBAR_TICK_FS = 11
LEGEND_FS = 8.5

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": PANEL_TITLE_FS,
    "axes.labelsize": LABEL_FS,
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

    if cleaned in {"true", "1", "yes", "y", "t"}:
        return True

    if cleaned in {"false", "0", "no", "n", "f", ""}:
        return False

    raise ValueError(f"Cannot parse Boolean value: {value!r}")


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing input file:\n{path}")

    with path.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError(f"Input CSV contains no rows:\n{path}")

    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows supplied for output:\n{path}")

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


# ============================================================================
# Eligible baseline-sparse mask
# ============================================================================

def load_eligible_mask():
    rows = read_csv(SUPPORT_GRID_CSV)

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
        "common_robust_support",
        "baseline_sparse_within_common_support",
    }

    missing_columns = required_columns - set(rows[0].keys())

    if missing_columns:
        raise KeyError(
            "Missing required columns in support-grid CSV: "
            + ", ".join(sorted(missing_columns))
        )

    baseline_counts = np.zeros((N_Y, N_X), dtype=int)
    pooled_robust_support = np.zeros((N_Y, N_X), dtype=bool)
    eligible_mask = np.zeros((N_Y, N_X), dtype=bool)

    seen_cells = set()

    for row in rows:
        x_index = int(float(row["x_index"]))
        y_index = int(float(row["y_index"]))

        if not (0 <= x_index < N_X and 0 <= y_index < N_Y):
            raise ValueError(
                "Grid index outside expected range: "
                f"x_index={x_index}, y_index={y_index}"
            )

        key = (x_index, y_index)

        if key in seen_cells:
            raise ValueError(f"Duplicate grid cell in input CSV: {key}")

        seen_cells.add(key)

        baseline_counts[y_index, x_index] = int(
            float(row["baseline_count"])
        )

        pooled_robust_support[y_index, x_index] = parse_bool(
            row["common_robust_support"]
        )

        eligible_mask[y_index, x_index] = parse_bool(
            row["baseline_sparse_within_common_support"]
        )

    expected_cells = N_X * N_Y

    if len(seen_cells) != expected_cells:
        raise ValueError(
            f"Expected {expected_cells} grid cells, "
            f"but found {len(seen_cells)}."
        )

    recomputed_eligible = (
        pooled_robust_support
        & (baseline_counts < ROBUST_FRAME_THRESHOLD)
    )

    if not np.array_equal(eligible_mask, recomputed_eligible):
        mismatch_count = int(
            np.count_nonzero(eligible_mask != recomputed_eligible)
        )
        raise ValueError(
            "Eligible baseline-sparse mask mismatch; "
            f"mismatched cells={mismatch_count}."
        )

    return (
        rows,
        baseline_counts,
        pooled_robust_support,
        eligible_mask,
    )


# ============================================================================
# Full-mouth cache readers
# ============================================================================

def read_xvg_last_column(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Missing XVG file:\n{path}")

    values = []

    with path.open(
        "r",
        encoding="utf-8",
        errors="ignore",
    ) as handle:
        for line in handle:
            stripped = line.strip()

            if not stripped or stripped.startswith(("#", "@")):
                continue

            fields = stripped.split()

            try:
                values.append(float(fields[-1]))
            except (ValueError, IndexError):
                continue

    array = np.asarray(values, dtype=float)

    if array.size == 0:
        raise ValueError(f"No numeric data found in:\n{path}")

    finite_values = array[np.isfinite(array)]

    if finite_values.size == 0:
        raise ValueError(f"No finite data found in:\n{path}")

    # GROMACS distance output is usually in nm.
    if float(np.median(finite_values)) < 10.0:
        array *= 10.0

    return array


def discover_restart_segments(run_cache_dir: Path) -> list[str]:
    pattern = re.compile(r"^d_mouth_(c\d{2}_0p2us)\.xvg$")
    segments = []

    for path in sorted(
        run_cache_dir.glob("d_mouth_c*_0p2us.xvg")
    ):
        match = pattern.match(path.name)

        if match is None:
            continue

        segment = match.group(1)
        cover_path = run_cache_dir / f"d_cover_{segment}.xvg"

        if cover_path.is_file():
            segments.append(segment)

    expected_segments = [
        f"c{cycle:02d}_0p2us"
        for cycle in range(1, 21)
    ]

    if segments != expected_segments:
        missing = [
            segment
            for segment in expected_segments
            if segment not in segments
        ]

        unexpected = [
            segment
            for segment in segments
            if segment not in expected_segments
        ]

        raise RuntimeError(
            f"Restart-segment mismatch in {run_cache_dir}\n"
            f"Missing: {missing}\n"
            f"Unexpected: {unexpected}"
        )

    return segments


def load_restart_only_pool(
    run_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    run_cache_dir = CACHE_ROOT / run_name

    if not run_cache_dir.is_dir():
        raise FileNotFoundError(
            f"Missing run cache directory:\n{run_cache_dir}"
        )

    mouth_parts = []
    cover_parts = []

    for segment in discover_restart_segments(run_cache_dir):
        mouth = read_xvg_last_column(
            run_cache_dir / f"d_mouth_{segment}.xvg"
        )

        cover = read_xvg_last_column(
            run_cache_dir / f"d_cover_{segment}.xvg"
        )

        frame_count = min(mouth.size, cover.size)

        mouth = mouth[:frame_count]
        cover = cover[:frame_count]

        finite = np.isfinite(mouth) & np.isfinite(cover)

        mouth_parts.append(mouth[finite])
        cover_parts.append(cover[finite])

    if not mouth_parts:
        raise RuntimeError(
            f"No restart-only CV data were loaded for {run_name}"
        )

    return (
        np.concatenate(mouth_parts),
        np.concatenate(cover_parts),
    )


def fixed_grid_counts(
    mouth: np.ndarray,
    cover: np.ndarray,
) -> np.ndarray:
    finite = np.isfinite(mouth) & np.isfinite(cover)

    histogram, _, _ = np.histogram2d(
        mouth[finite],
        cover[finite],
        bins=[X_EDGES, Y_EDGES],
    )

    # np.histogram2d returns [x, y]; transpose to [y, x].
    return histogram.T.astype(int)


# ============================================================================
# Strategy replicate support
# ============================================================================

def calculate_strategy_support():
    replicate_counts = {}
    strategy_support_counts = {}

    for strategy in STRATEGIES:
        replicate_counts[strategy] = []
        robust_masks = []

        print(f"[STRATEGY] {strategy}", flush=True)

        for replicate_index, run_name in enumerate(
            RUNS[strategy],
            start=1,
        ):
            mouth, cover = load_restart_only_pool(run_name)

            counts = fixed_grid_counts(mouth, cover)
            robust_mask = counts >= ROBUST_FRAME_THRESHOLD

            replicate_counts[strategy].append(counts)
            robust_masks.append(robust_mask)

            print(
                f"  rep{replicate_index}: {run_name}; "
                f"restart frames={mouth.size}; "
                f"robust cells={np.count_nonzero(robust_mask)}",
                flush=True,
            )

        strategy_support_counts[strategy] = np.sum(
            np.stack(robust_masks, axis=0),
            axis=0,
        ).astype(int)

    return replicate_counts, strategy_support_counts


# ============================================================================
# Shared baseline FEL contours
# ============================================================================

def load_baseline_fel():
    if (
        not SHOW_BASELINE_CONTOURS
        or not BASELINE_FEL_NPZ.is_file()
    ):
        return None

    data = np.load(BASELINE_FEL_NPZ, allow_pickle=False)

    required_keys = {"X", "Y", "F"}

    if not required_keys.issubset(data.files):
        print(
            "[WARN] Shared baseline FEL overlay skipped. "
            f"Available NPZ keys: {data.files}",
            flush=True,
        )
        return None

    x_values = np.asarray(data["X"], dtype=float)
    y_values = np.asarray(data["Y"], dtype=float)
    free_energy = np.asarray(data["F"], dtype=float)

    if free_energy.shape == (x_values.size, y_values.size):
        free_energy = free_energy.T

    elif free_energy.shape != (y_values.size, x_values.size):
        print(
            "[WARN] Shared baseline FEL overlay skipped because "
            "the array dimensions are inconsistent.",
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
        np.ma.masked_invalid(free_energy),
    )


# ============================================================================
# Plotting helpers
# ============================================================================

def draw_strict_outlines(
    axis,
    strict_mask: np.ndarray,
) -> None:
    for y_index in range(N_Y):
        for x_index in range(N_X):
            if not strict_mask[y_index, x_index]:
                continue

            rectangle = Rectangle(
                (
                    X_EDGES[x_index],
                    Y_EDGES[y_index],
                ),
                X_EDGES[x_index + 1] - X_EDGES[x_index],
                Y_EDGES[y_index + 1] - Y_EDGES[y_index],
                fill=False,
                edgecolor=STRICT_OUTLINE_COLOR,
                linewidth=STRICT_OUTLINE_WIDTH,
                zorder=5,
            )

            axis.add_patch(rectangle)


def make_figure(
    eligible_mask: np.ndarray,
    strategy_support_counts: dict[str, np.ndarray],
    strict_masks: dict[str, np.ndarray],
    baseline_fel,
) -> tuple[Path, Path, Path]:
    figure, axes = plt.subplots(
        2,
        2,
        figsize=FIGSIZE,
        sharex=True,
        sharey=True,
    )

    axes_flat = axes.ravel()

    support_cmap = ListedColormap(SUPPORT_COLORS)

    support_norm = BoundaryNorm(
        [-0.5, 0.5, 1.5, 2.5, 3.5],
        support_cmap.N,
    )

    last_mappable = None
    eligible_count = int(np.count_nonzero(eligible_mask))

    for panel_index, strategy in enumerate(STRATEGIES):
        axis = axes_flat[panel_index]

        # Gray background: outside the eligible baseline-sparse set.
        outside_grid = np.zeros((N_Y, N_X), dtype=int)

        axis.pcolormesh(
            X_EDGES,
            Y_EDGES,
            outside_grid,
            cmap=ListedColormap([OUTSIDE_ELIGIBLE_COLOR]),
            shading="flat",
            edgecolors=GRID_EDGE_COLOR,
            linewidth=GRID_EDGE_WIDTH,
            zorder=0,
        )

        support_grid = np.ma.masked_where(
            ~eligible_mask,
            strategy_support_counts[strategy],
        )

        last_mappable = axis.pcolormesh(
            X_EDGES,
            Y_EDGES,
            support_grid,
            cmap=support_cmap,
            norm=support_norm,
            shading="flat",
            edgecolors=GRID_EDGE_COLOR,
            linewidth=GRID_EDGE_WIDTH,
            zorder=1,
        )

        if baseline_fel is not None:
            baseline_x, baseline_y, baseline_energy = baseline_fel

            axis.contour(
                baseline_x,
                baseline_y,
                baseline_energy,
                levels=BASELINE_CONTOUR_LEVELS,
                colors="#666666",
                linewidths=0.75,
                linestyles="dashed",
                alpha=0.70,
                zorder=3,
            )

        if strategy != "Random":
            draw_strict_outlines(
                axis,
                strict_masks[strategy],
            )

        any_count = int(
            np.count_nonzero(
                eligible_mask
                & (strategy_support_counts[strategy] >= 1)
            )
        )

        supported_count = int(
            np.count_nonzero(
                eligible_mask
                & (
                    strategy_support_counts[strategy]
                    >= REPLICATE_SUPPORTED_MIN
                )
            )
        )

        # Intentionally show only these two lines.
        # Strict Random-unseen counts remain available in CSV/TXT outputs.
        annotation_lines = [
            f"Any replicate: {any_count}/{eligible_count}",
            (
                f"≥{REPLICATE_SUPPORTED_MIN} replicates: "
                f"{supported_count}/{eligible_count}"
            ),
        ]

        axis.text(
            0.025,
            0.975,
            "\n".join(annotation_lines),
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=ANNOTATION_FS,
            linespacing=1.12,
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "edgecolor": "#BBBBBB",
                "linewidth": 0.7,
                "alpha": 0.91,
            },
            zorder=6,
        )

        axis.set_title(
            strategy,
            fontsize=PANEL_TITLE_FS,
            pad=7,
        )

        axis.set_xlim(X_MIN, X_MAX)
        axis.set_ylim(Y_MIN, Y_MAX)

        axis.set_xticks([24, 26, 28, 30, 32, 34])
        axis.set_yticks([21, 23, 25, 27, 29])

        axis.tick_params(labelsize=TICK_FS)

    axes[1, 0].set_xlabel(
        r"$d_{\mathrm{mouth}}$ ($\AA$)",
        fontsize=LABEL_FS,
    )

    axes[1, 1].set_xlabel(
        r"$d_{\mathrm{mouth}}$ ($\AA$)",
        fontsize=LABEL_FS,
    )

    axes[0, 0].set_ylabel(
        r"$d_{\mathrm{cover}}$ ($\AA$)",
        fontsize=LABEL_FS,
    )

    axes[1, 0].set_ylabel(
        r"$d_{\mathrm{cover}}$ ($\AA$)",
        fontsize=LABEL_FS,
    )

    if SHOW_TITLE:
        figure.suptitle(
            TITLE,
            fontsize=TITLE_FS,
            y=0.985,
        )

    figure.subplots_adjust(
        left=0.085,
        right=0.875,
        bottom=0.15,
        top=(0.925 if SHOW_TITLE else 0.955),
        wspace=0.10,
        hspace=0.16,
    )

    colorbar_axis = figure.add_axes([
        0.900,
        0.195,
        0.020,
        0.61,
    ])

    colorbar = figure.colorbar(
        last_mappable,
        cax=colorbar_axis,
        ticks=[0, 1, 2, 3],
    )

    colorbar.set_label(
        "Replicates with robust restart-only discovery",
        fontsize=COLORBAR_LABEL_FS,
        labelpad=9,
    )

    colorbar.ax.tick_params(
        labelsize=COLORBAR_TICK_FS,
    )

    legend_handles = [
        Patch(
            facecolor=OUTSIDE_ELIGIBLE_COLOR,
            edgecolor="#777777",
            linewidth=0.7,
            label="Outside eligible baseline-sparse set",
        ),
        Patch(
            facecolor="none",
            edgecolor=STRICT_OUTLINE_COLOR,
            linewidth=STRICT_OUTLINE_WIDTH,
            label=(
                "Not replicate-supported by Random; supported by ≥2 intelligent replicates"
            ),
        ),
    ]

    if baseline_fel is not None:
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color="#666666",
                linewidth=0.9,
                linestyle="dashed",
                label="Shared baseline FEL contours",
            )
        )

    figure.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.49, 0.025),
        ncol=1,
        frameon=False,
        fontsize=LEGEND_FS,
    )

    output_stem = (
        OUTDIR
        / "Figure6B_replicate_supported_discovery_fullmouth"
    )

    png_path = output_stem.with_suffix(".png")
    svg_path = output_stem.with_suffix(".svg")
    pdf_path = output_stem.with_suffix(".pdf")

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

    plt.close(figure)

    return png_path, svg_path, pdf_path


# ============================================================================
# Output tables
# ============================================================================

def export_cell_table(
    support_rows: list[dict],
    eligible_mask: np.ndarray,
    strategy_support_counts: dict[str, np.ndarray],
    strict_masks: dict[str, np.ndarray],
) -> Path:
    output_rows = []

    for row in support_rows:
        x_index = int(float(row["x_index"]))
        y_index = int(float(row["y_index"]))

        output_rows.append({
            "x_index": x_index,
            "y_index": y_index,
            "d_mouth_left_A": row["d_mouth_left_A"],
            "d_mouth_right_A": row["d_mouth_right_A"],
            "d_mouth_center_A": row["d_mouth_center_A"],
            "d_cover_lower_A": row["d_cover_lower_A"],
            "d_cover_upper_A": row["d_cover_upper_A"],
            "d_cover_center_A": row["d_cover_center_A"],
            "baseline_count": int(float(row["baseline_count"])),
            "eligible_baseline_sparse": bool(
                eligible_mask[y_index, x_index]
            ),
            "random_support_replicates": int(
                strategy_support_counts["Random"][y_index, x_index]
            ),
            "msm_rmsd_support_replicates": int(
                strategy_support_counts["MSM–RMSD"][y_index, x_index]
            ),
            "al_rl_support_replicates": int(
                strategy_support_counts["AL+RL"][y_index, x_index]
            ),
            "deep_adaptive_support_replicates": int(
                strategy_support_counts["Deep Adaptive"][y_index, x_index]
            ),
            "msm_rmsd_relaxed_random_unseen_supported": bool(
                strict_masks["MSM–RMSD"][y_index, x_index]
            ),
            "al_rl_relaxed_random_unseen_supported": bool(
                strict_masks["AL+RL"][y_index, x_index]
            ),
            "deep_adaptive_relaxed_random_unseen_supported": bool(
                strict_masks["Deep Adaptive"][y_index, x_index]
            ),
        })

    output_path = (
        OUTDIR
        / "Figure6B_cell_support_fullmouth.csv"
    )

    write_csv(output_path, output_rows)
    return output_path


def export_strategy_summary(
    eligible_mask: np.ndarray,
    strategy_support_counts: dict[str, np.ndarray],
    strict_masks: dict[str, np.ndarray],
) -> Path:
    eligible_count = int(np.count_nonzero(eligible_mask))
    output_rows = []

    for strategy in STRATEGIES:
        support = strategy_support_counts[strategy]

        zero_count = int(
            np.count_nonzero(
                eligible_mask & (support == 0)
            )
        )

        any_count = int(
            np.count_nonzero(
                eligible_mask & (support >= 1)
            )
        )

        two_or_more_count = int(
            np.count_nonzero(
                eligible_mask & (support >= 2)
            )
        )

        all_three_count = int(
            np.count_nonzero(
                eligible_mask & (support == 3)
            )
        )

        strict_count = int(
            np.count_nonzero(strict_masks[strategy])
        )

        output_rows.append({
            "Sampling strategy": strategy,
            "Eligible baseline-sparse cells": eligible_count,
            "Support by 0 replicates": zero_count,
            "Support by >=1 replicate": any_count,
            "Support by >=2 replicates": two_or_more_count,
            "Support by all 3 replicates": all_three_count,
            (
                "Random-unseen and supported by "
                ">=2 strategy replicates"
            ): strict_count,
        })

    output_path = (
        OUTDIR
        / "Figure6B_strategy_summary_fullmouth.csv"
    )

    write_csv(output_path, output_rows)
    return output_path


def write_summary(
    eligible_mask: np.ndarray,
    strategy_support_counts: dict[str, np.ndarray],
    strict_masks: dict[str, np.ndarray],
    baseline_fel_loaded: bool,
) -> Path:
    eligible_count = int(np.count_nonzero(eligible_mask))

    random_unseen_mask = (
        eligible_mask
        & (
            strategy_support_counts["Random"] < REPLICATE_SUPPORTED_MIN
        )
    )

    lines = [
        "Figure 6B replicate-supported discovery summary",
        "=" * 84,
        "",
        (
            f"Grid: {N_X} x {N_Y}; "
            f"d_mouth={X_MIN:.1f}-{X_MAX:.1f} Å; "
            f"d_cover={Y_MIN:.1f}-{Y_MAX:.1f} Å"
        ),
        (
            "Eligible state definition: pooled-robust-support cells "
            f"with <{ROBUST_FRAME_THRESHOLD} baseline frames."
        ),
        (
            "Replicate robust discovery: >=3 restart-only frames "
            "pooled across cycles 1–20 of that replicate."
        ),
        (
            "Replicate-supported discovery: robustly discovered by "
            f">={REPLICATE_SUPPORTED_MIN} of three replicates."
        ),
        (
            "Strict intelligent discovery: no Random replicate robustly "
            "discovered the cell, while >=2 intelligent-strategy "
            "replicates did."
        ),
        "",
        f"Eligible baseline-sparse cells: {eligible_count}",
        (
            "Random-unseen eligible cells: "
            f"{np.count_nonzero(random_unseen_mask)}/{eligible_count}"
        ),
        "",
    ]

    for strategy in STRATEGIES:
        support = strategy_support_counts[strategy]

        zero_count = int(
            np.count_nonzero(
                eligible_mask & (support == 0)
            )
        )

        any_count = int(
            np.count_nonzero(
                eligible_mask & (support >= 1)
            )
        )

        two_count = int(
            np.count_nonzero(
                eligible_mask & (support >= 2)
            )
        )

        three_count = int(
            np.count_nonzero(
                eligible_mask & (support == 3)
            )
        )

        strict_count = int(
            np.count_nonzero(strict_masks[strategy])
        )

        lines.extend([
            strategy,
            f"  Support by 0 replicates: {zero_count}",
            f"  Support by >=1 replicate: {any_count}",
            f"  Support by >=2 replicates: {two_count}",
            f"  Support by all 3 replicates: {three_count}",
            (
                "  Random-unseen and supported by >=2 strategy "
                f"replicates: {strict_count}"
            ),
            "",
        ])

    lines.append(
        "Shared baseline FEL contours loaded: "
        f"{baseline_fel_loaded}"
    )

    summary_path = (
        OUTDIR
        / "Figure6B_summary_fullmouth.txt"
    )

    summary_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    return summary_path


# ============================================================================
# Main
# ============================================================================

def main() -> int:
    print()
    print(
        "Building Figure 6B: replicate-supported discovery "
        "of baseline-sparse states"
    )
    print("=" * 84)

    (
        support_rows,
        baseline_counts,
        pooled_robust_support,
        eligible_mask,
    ) = load_eligible_mask()

    eligible_count = int(np.count_nonzero(eligible_mask))

    print(
        f"Eligible baseline-sparse cells: {eligible_count}"
    )

    if eligible_count == 0:
        raise RuntimeError(
            "No eligible baseline-sparse cells were found."
        )

    (
        replicate_counts,
        strategy_support_counts,
    ) = calculate_strategy_support()

    #     # Relaxed Random-unseen means Random support count <2:
    # not replicate-supported by Random.
    random_unseen_mask = (
        eligible_mask
        & (
            strategy_support_counts["Random"] < REPLICATE_SUPPORTED_MIN
        )
    )

    strict_masks = {
        "Random": np.zeros_like(
            eligible_mask,
            dtype=bool,
        )
    }

    for strategy in [
        "MSM–RMSD",
        "AL+RL",
        "Deep Adaptive",
    ]:
        strict_masks[strategy] = (
            random_unseen_mask
            & (
                strategy_support_counts[strategy]
                >= REPLICATE_SUPPORTED_MIN
            )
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

    figure_paths = make_figure(
        eligible_mask,
        strategy_support_counts,
        strict_masks,
        baseline_fel,
    )

    cell_table_path = export_cell_table(
        support_rows,
        eligible_mask,
        strategy_support_counts,
        strict_masks,
    )

    strategy_summary_path = export_strategy_summary(
        eligible_mask,
        strategy_support_counts,
        strict_masks,
    )

    summary_path = write_summary(
        eligible_mask,
        strategy_support_counts,
        strict_masks,
        baseline_fel is not None,
    )

    print()
    print("Figure 6B generated.")
    print(
        "Random-unseen eligible cells: "
        f"{np.count_nonzero(random_unseen_mask)}"
    )

    for strategy in [
        "MSM–RMSD",
        "AL+RL",
        "Deep Adaptive",
    ]:
        print(
            f"{strategy} strict Random-unseen supported cells: "
            f"{np.count_nonzero(strict_masks[strategy])}"
        )

    print()
    print("Outputs:")

    for path in [
        *figure_paths,
        cell_table_path,
        strategy_summary_path,
        summary_path,
    ]:
        print(path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
