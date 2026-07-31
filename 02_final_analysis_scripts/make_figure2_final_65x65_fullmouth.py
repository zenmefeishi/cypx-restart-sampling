#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
make_figure2_final_65x65.py

Final Figure 2 workflow:
    1. Read pooled d_mouth/d_cover CV series for 12 stochastic replicate runs.
    2. Build one 65 x 65 probability map per replicate on a common physical grid.
    3. Normalize each replicate independently.
    4. Average the three replicate probability maps with equal replicate weight.
    5. Convert the strategy-mean probability map to:

           L(x,y) = -kB*T*ln(P_mean / P_mean,max)

    6. Plot smooth contourf sampling landscapes.
    7. Overlay the same shared 1.0 us baseline FEL contours on every panel.
    8. Save four separate panels and one 2 x 2 composite figure.

Scientific interpretation:
    The colored fields are replicate-averaged relative sampling landscapes,
    not equilibrium free-energy landscapes. Only the dashed gray contours are
    derived from the continuous shared baseline FEL.

This script does not call GROMACS. It reads existing XVG files from:
    /mnt/d/cypx/_figure3_cv_cache_fullmouth_55_90/<run_name>/

Required cache files for each run:
    d_mouth_p0_1us.xvg
    d_cover_p0_1us.xvg
    d_mouth_c01_0p2us.xvg ... d_mouth_c20_0p2us.xvg
    d_cover_c01_0p2us.xvg ... d_cover_c20_0p2us.xvg
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from scipy.ndimage import gaussian_filter


# ============================================================================
# Paths
# ============================================================================

ROOT = Path("/mnt/d/cypx")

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

OUT_DIR = (
    ROOT
    / "paper"
    / "figure2_final_65x65"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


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

PANEL_CODES = {
    "Random": "A",
    "MSM–RMSD": "B",
    "AL+RL": "C",
    "Deep Adaptive": "D",
}

OUTPUT_NAMES = {
    "Random": "Figure2A_Random",
    "MSM–RMSD": "Figure2B_MSM_RMSD",
    "AL+RL": "Figure2C_AL_RL",
    "Deep Adaptive": "Figure2D_Deep_Adaptive",
}

SEGMENTS = [
    "p0_1us",
] + [
    f"c{cycle:02d}_0p2us"
    for cycle in range(1, 21)
]


# ============================================================================
# Common physical grid and landscape parameters
# ============================================================================

X_MIN = 24.0
X_MAX = 34.0
Y_MIN = 21.0
Y_MAX = 29.0

BINS = 65

X_EDGES = np.linspace(
    X_MIN,
    X_MAX,
    BINS + 1,
)

Y_EDGES = np.linspace(
    Y_MIN,
    Y_MAX,
    BINS + 1,
)

X_CENTERS = (
    0.5
    * (
        X_EDGES[:-1]
        + X_EDGES[1:]
    )
)

Y_CENTERS = (
    0.5
    * (
        Y_EDGES[:-1]
        + Y_EDGES[1:]
    )
)

TEMPERATURE_K = 310.15
KB_KJ_MOL_K = 0.0083144621

# Match the previous FEL-style rendering.
COUNT_MIN = 2
SMOOTH_SIGMA_BINS = 1.6
MASK_THRESHOLD = 0.04

VMAX_KJ_MOL = 10.0

BASELINE_LEVELS_KJ_MOL = [
    2.0,
    4.0,
    6.0,
    8.0,
]


# ============================================================================
# Plot controls
# ============================================================================

DRAW_STRATEGY_CONTOURS = True
DRAW_BASELINE_CONTOURS = True
DRAW_BASELINE_LEGEND_ON_SEPARATE_PANELS = False
DRAW_BASELINE_LEGEND_ON_COMPOSITE = True

FIGSIZE_SINGLE = (
    6.8,
    5.9,
)

FIGSIZE_COMPOSITE = (
    11.7,
    9.2,
)

PNG_DPI = 600

TITLE_FS = 18
LABEL_FS = 18
TICK_FS = 15
COLORBAR_LABEL_FS = 15
COLORBAR_TICK_FS = 13

plt.rcParams.update({
    "font.size": 13,
    "axes.titlesize": TITLE_FS,
    "axes.labelsize": LABEL_FS,
    "xtick.labelsize": TICK_FS,
    "ytick.labelsize": TICK_FS,
    "axes.linewidth": 1.1,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


# ============================================================================
# XVG loading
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

            if not stripped:
                continue

            if stripped.startswith((
                "#",
                "@",
            )):
                continue

            fields = stripped.split()

            try:
                numeric = [
                    float(field)
                    for field in fields
                ]
            except ValueError:
                continue

            if numeric:
                values.append(
                    numeric[-1]
                )

    array = np.asarray(
        values,
        dtype=float,
    )

    if array.size == 0:
        raise ValueError(
            f"No numeric data found in {path}"
        )

    return array


def convert_to_angstrom(
    values: np.ndarray,
) -> np.ndarray:
    finite = values[
        np.isfinite(
            values
        )
    ]

    if finite.size == 0:
        return values.copy()

    # GROMACS distance output is normally in nm.
    if float(
        np.median(
            finite
        )
    ) < 10.0:
        return (
            values
            * 10.0
        )

    return values.copy()


def locate_xvg_pair(
    run_name: str,
    segment: str,
) -> tuple[Path, Path]:
    cache_dir = (
        CACHE_ROOT
        / run_name
    )

    mouth_path = (
        cache_dir
        / f"d_mouth_{segment}.xvg"
    )

    cover_path = (
        cache_dir
        / f"d_cover_{segment}.xvg"
    )

    if (
        mouth_path.is_file()
        and cover_path.is_file()
    ):
        return (
            mouth_path,
            cover_path,
        )

    if segment == "p0_1us":
        fallback_pairs = [
            (
                cache_dir / "d_mouth.xvg",
                cache_dir / "d_cover.xvg",
            ),
            (
                ROOT
                / run_name
                / "d_mouth_p0_1us.xvg",
                ROOT
                / run_name
                / "d_cover_p0_1us.xvg",
            ),
            (
                ROOT
                / run_name
                / "d_mouth.xvg",
                ROOT
                / run_name
                / "d_cover.xvg",
            ),
        ]

        for (
            fallback_mouth,
            fallback_cover,
        ) in fallback_pairs:
            if (
                fallback_mouth.is_file()
                and fallback_cover.is_file()
            ):
                return (
                    fallback_mouth,
                    fallback_cover,
                )

    original_mouth = (
        ROOT
        / run_name
        / f"d_mouth_{segment}.xvg"
    )

    original_cover = (
        ROOT
        / run_name
        / f"d_cover_{segment}.xvg"
    )

    if (
        original_mouth.is_file()
        and original_cover.is_file()
    ):
        return (
            original_mouth,
            original_cover,
        )

    raise FileNotFoundError(
        f"Cannot find CV pair for {run_name}/{segment}"
    )


def load_segment_cv(
    run_name: str,
    segment: str,
) -> tuple[np.ndarray, np.ndarray]:
    mouth_path, cover_path = locate_xvg_pair(
        run_name,
        segment,
    )

    mouth = convert_to_angstrom(
        read_xvg_last_column(
            mouth_path
        )
    )

    cover = convert_to_angstrom(
        read_xvg_last_column(
            cover_path
        )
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
        np.isfinite(
            mouth
        )
        & np.isfinite(
            cover
        )
    )

    return (
        mouth[
            finite
        ],
        cover[
            finite
        ],
    )


def load_run_pool(
    run_name: str,
) -> tuple[np.ndarray, np.ndarray, list[tuple[str, int]]]:
    mouth_parts = []
    cover_parts = []
    segment_counts = []

    for segment in SEGMENTS:
        mouth, cover = load_segment_cv(
            run_name,
            segment,
        )

        mouth_parts.append(
            mouth
        )

        cover_parts.append(
            cover
        )

        segment_counts.append(
            (
                segment,
                int(
                    mouth.size
                ),
            )
        )

    return (
        np.concatenate(
            mouth_parts
        ),
        np.concatenate(
            cover_parts
        ),
        segment_counts,
    )


# ============================================================================
# Replicate probability maps
# ============================================================================

def build_replicate_probability(
    mouth: np.ndarray,
    cover: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    total_frames = int(
        mouth.size
    )

    in_grid = (
        (mouth >= X_MIN)
        & (mouth <= X_MAX)
        & (cover >= Y_MIN)
        & (cover <= Y_MAX)
    )

    in_grid_frames = int(
        np.count_nonzero(
            in_grid
        )
    )

    if in_grid_frames < 2:
        raise RuntimeError(
            "Fewer than two frames fall inside the common grid."
        )

    histogram, _, _ = np.histogram2d(
        mouth[
            in_grid
        ],
        cover[
            in_grid
        ],
        bins=[
            X_EDGES,
            Y_EDGES,
        ],
    )

    thresholded = histogram.copy()

    thresholded[
        thresholded < COUNT_MIN
    ] = 0.0

    smoothed_counts = gaussian_filter(
        thresholded,
        sigma=SMOOTH_SIGMA_BINS,
        mode="constant",
        cval=0.0,
    )

    smoothed_total = float(
        np.sum(
            smoothed_counts
        )
    )

    if smoothed_total <= 0:
        raise RuntimeError(
            "Smoothed replicate histogram is empty."
        )

    probability = (
        smoothed_counts
        / smoothed_total
    )

    raw_support = (
        histogram >= COUNT_MIN
    ).astype(float)

    support = gaussian_filter(
        raw_support,
        sigma=SMOOTH_SIGMA_BINS,
        mode="constant",
        cval=0.0,
    )

    metadata = {
        "total_frames":
            total_frames,

        "in_grid_frames":
            in_grid_frames,

        "out_grid_percent":
            (
                100.0
                * (
                    total_frames
                    - in_grid_frames
                )
                / total_frames
            ),

        "raw_visited_bins_ge1":
            int(
                np.count_nonzero(
                    histogram >= 1
                )
            ),

        "raw_supported_bins_ge2":
            int(
                np.count_nonzero(
                    histogram >= COUNT_MIN
                )
            ),
    }

    return (
        probability,
        support,
        metadata,
    )


def build_strategy_landscape(
    replicate_probabilities: list[np.ndarray],
    replicate_supports: list[np.ndarray],
) -> tuple[np.ma.MaskedArray, np.ndarray, np.ndarray]:
    mean_probability = np.mean(
        np.stack(
            replicate_probabilities,
            axis=0,
        ),
        axis=0,
    )

    probability_total = float(
        np.sum(
            mean_probability
        )
    )

    if probability_total <= 0:
        raise RuntimeError(
            "Strategy-mean probability map is empty."
        )

    mean_probability /= probability_total

    mean_support = np.mean(
        np.stack(
            replicate_supports,
            axis=0,
        ),
        axis=0,
    )

    valid = (
        (mean_support >= MASK_THRESHOLD)
        & np.isfinite(
            mean_probability
        )
        & (
            mean_probability > 0
        )
    )

    if not np.any(
        valid
    ):
        raise RuntimeError(
            "No supported strategy region remains after masking."
        )

    probability_max = float(
        np.max(
            mean_probability[
                valid
            ]
        )
    )

    with np.errstate(
        divide="ignore",
        invalid="ignore",
    ):
        landscape = (
            -KB_KJ_MOL_K
            * TEMPERATURE_K
            * np.log(
                mean_probability
                / probability_max
            )
        )

    landscape[
        ~valid
    ] = np.nan

    landscape[
        np.isfinite(
            landscape
        )
        & (
            landscape > VMAX_KJ_MOL
        )
    ] = np.nan

    return (
        np.ma.masked_invalid(
            landscape.T
        ),
        mean_probability,
        mean_support,
    )


# ============================================================================
# Shared baseline FEL
# ============================================================================

def load_baseline_fel():
    if not BASELINE_FEL_NPZ.is_file():
        raise FileNotFoundError(
            f"Missing baseline FEL NPZ: {BASELINE_FEL_NPZ}"
        )

    data = np.load(
        BASELINE_FEL_NPZ,
        allow_pickle=False,
    )

    for key in (
        "X",
        "Y",
        "F",
    ):
        if key not in data.files:
            raise KeyError(
                f"Missing '{key}'. Available keys: {data.files}"
            )

    baseline_x = np.asarray(
        data["X"],
        dtype=float,
    )

    baseline_y = np.asarray(
        data["Y"],
        dtype=float,
    )

    baseline_f = np.asarray(
        data["F"],
        dtype=float,
    )

    expected_shape = (
        baseline_x.size,
        baseline_y.size,
    )

    if baseline_f.shape != expected_shape:
        raise ValueError(
            f"Baseline FEL shape={baseline_f.shape}; "
            f"expected={expected_shape}"
        )

    baseline_x_mesh, baseline_y_mesh = np.meshgrid(
        baseline_x,
        baseline_y,
        indexing="xy",
    )

    baseline_f_plot = np.ma.masked_invalid(
        baseline_f.T
    )

    return (
        baseline_x_mesh,
        baseline_y_mesh,
        baseline_f_plot,
    )


# ============================================================================
# Plotting
# ============================================================================

def draw_landscape(
    axis,
    strategy: str,
    landscape: np.ma.MaskedArray,
    baseline_x_mesh: np.ndarray,
    baseline_y_mesh: np.ndarray,
    baseline_f_plot: np.ma.MaskedArray,
):
    x_mesh, y_mesh = np.meshgrid(
        X_CENTERS,
        Y_CENTERS,
        indexing="xy",
    )

    colormap = cm.get_cmap(
        "turbo"
    ).copy()

    colormap.set_bad(
        "white"
    )

    filled = axis.contourf(
        x_mesh,
        y_mesh,
        landscape,
        levels=np.linspace(
            0.0,
            VMAX_KJ_MOL,
            30,
        ),
        cmap=colormap,
        vmin=0.0,
        vmax=VMAX_KJ_MOL,
        zorder=1,
    )

    if DRAW_STRATEGY_CONTOURS:
        axis.contour(
            x_mesh,
            y_mesh,
            landscape,
            levels=np.linspace(
                0.0,
                VMAX_KJ_MOL,
                10,
            ),
            colors="black",
            linewidths=0.35,
            alpha=0.55,
            zorder=3,
        )

    finite_baseline = np.asarray(
        baseline_f_plot.compressed(),
        dtype=float,
    )

    valid_baseline_levels = [
        level
        for level in BASELINE_LEVELS_KJ_MOL
        if (
            finite_baseline.size > 0
            and level
            <= np.max(
                finite_baseline
            )
        )
    ]

    if (
        DRAW_BASELINE_CONTOURS
        and valid_baseline_levels
    ):
        axis.contour(
            baseline_x_mesh,
            baseline_y_mesh,
            baseline_f_plot,
            levels=valid_baseline_levels,
            colors="#555555",
            linewidths=1.15,
            linestyles="dashed",
            alpha=0.95,
            zorder=5,
        )

    axis.set_title(
        strategy,
        fontsize=TITLE_FS,
        pad=8,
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

    axis.xaxis.set_major_formatter(
        FormatStrFormatter("%d")
    )

    axis.yaxis.set_major_formatter(
        FormatStrFormatter("%d")
    )

    axis.tick_params(
        labelsize=TICK_FS,
    )

    axis.set_facecolor(
        "white"
    )

    return filled


def add_colorbar(
    figure,
    axis,
    filled,
):
    colorbar = figure.colorbar(
        filled,
        ax=axis,
        pad=0.035,
    )

    colorbar.set_label(
        r"Relative $-k_BT\ln(P/P_{\max})$ (kJ/mol)",
        fontsize=COLORBAR_LABEL_FS,
    )

    colorbar.set_ticks([
        0,
        2,
        4,
        6,
        8,
        10,
    ])

    colorbar.ax.yaxis.set_major_formatter(
        FormatStrFormatter("%.0f")
    )

    colorbar.ax.tick_params(
        labelsize=COLORBAR_TICK_FS,
    )


def save_all_formats(
    figure,
    output_stem: Path,
):
    figure.savefig(
        output_stem.with_suffix(
            ".png"
        ),
        dpi=PNG_DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    figure.savefig(
        output_stem.with_suffix(
            ".svg"
        ),
        bbox_inches="tight",
        facecolor="white",
    )

    figure.savefig(
        output_stem.with_suffix(
            ".pdf"
        ),
        bbox_inches="tight",
        facecolor="white",
    )


def save_separate_panel(
    strategy: str,
    landscape: np.ma.MaskedArray,
    baseline_x_mesh: np.ndarray,
    baseline_y_mesh: np.ndarray,
    baseline_f_plot: np.ma.MaskedArray,
):
    figure, axis = plt.subplots(
        figsize=FIGSIZE_SINGLE,
    )

    filled = draw_landscape(
        axis=axis,
        strategy=strategy,
        landscape=landscape,
        baseline_x_mesh=baseline_x_mesh,
        baseline_y_mesh=baseline_y_mesh,
        baseline_f_plot=baseline_f_plot,
    )

    axis.set_xlabel(
        r"$d_{\mathrm{mouth}}$ ($\AA$)",
        fontsize=LABEL_FS,
    )

    axis.set_ylabel(
        r"$d_{\mathrm{cover}}$ ($\AA$)",
        fontsize=LABEL_FS,
    )

    add_colorbar(
        figure,
        axis,
        filled,
    )

    if (
        DRAW_BASELINE_CONTOURS
        and DRAW_BASELINE_LEGEND_ON_SEPARATE_PANELS
    ):
        legend_handle = Line2D(
            [0],
            [0],
            color="#555555",
            linewidth=1.15,
            linestyle="dashed",
            label="Shared baseline FEL contours",
        )

        axis.legend(
            handles=[
                legend_handle
            ],
            loc="upper left",
            frameon=False,
            fontsize=10,
        )

    figure.tight_layout()

    output_stem = (
        OUT_DIR
        / OUTPUT_NAMES[
            strategy
        ]
    )

    save_all_formats(
        figure,
        output_stem,
    )

    plt.close(
        figure
    )

    return output_stem


def save_composite(
    landscapes: dict[str, np.ma.MaskedArray],
    baseline_x_mesh: np.ndarray,
    baseline_y_mesh: np.ndarray,
    baseline_f_plot: np.ma.MaskedArray,
):
    figure, axes = plt.subplots(
        2,
        2,
        figsize=FIGSIZE_COMPOSITE,
        sharex=True,
        sharey=True,
    )

    filled = None

    for panel_index, (
        axis,
        strategy,
    ) in enumerate(
        zip(
            axes.ravel(),
            STRATEGIES,
        )
    ):
        filled = draw_landscape(
            axis=axis,
            strategy=strategy,
            landscape=landscapes[
                strategy
            ],
            baseline_x_mesh=baseline_x_mesh,
            baseline_y_mesh=baseline_y_mesh,
            baseline_f_plot=baseline_f_plot,
        )

        if panel_index >= 2:
            axis.set_xlabel(
                r"$d_{\mathrm{mouth}}$ ($\AA$)",
                fontsize=LABEL_FS,
            )

        if panel_index % 2 == 0:
            axis.set_ylabel(
                r"$d_{\mathrm{cover}}$ ($\AA$)",
                fontsize=LABEL_FS,
            )

    if (
        DRAW_BASELINE_CONTOURS
        and DRAW_BASELINE_LEGEND_ON_COMPOSITE
    ):
        legend_handle = Line2D(
            [0],
            [0],
            color="#555555",
            linewidth=1.15,
            linestyle="dashed",
            label="Shared baseline FEL contours",
        )

        figure.legend(
            handles=[
                legend_handle
            ],
            loc="lower center",
            bbox_to_anchor=(
                0.48,
                0.015,
            ),
            frameon=False,
            fontsize=12,
        )

    figure.subplots_adjust(
        left=0.10,
        right=0.86,
        bottom=(
            0.14
            if (
                DRAW_BASELINE_CONTOURS
                and DRAW_BASELINE_LEGEND_ON_COMPOSITE
            )
            else 0.10
        ),
        top=0.94,
        wspace=0.10,
        hspace=0.18,
    )

    colorbar_axis = figure.add_axes([
        0.89,
        0.19,
        0.025,
        0.64,
    ])

    colorbar = figure.colorbar(
        filled,
        cax=colorbar_axis,
    )

    colorbar.set_label(
        r"Relative $-k_BT\ln(P/P_{\max})$ (kJ/mol)",
        fontsize=COLORBAR_LABEL_FS,
        labelpad=10,
    )

    colorbar.set_ticks([
        0,
        2,
        4,
        6,
        8,
        10,
    ])

    colorbar.ax.yaxis.set_major_formatter(
        FormatStrFormatter("%.0f")
    )

    colorbar.ax.tick_params(
        labelsize=COLORBAR_TICK_FS,
    )

    output_stem = (
        OUT_DIR
        / "Figure2_final_65x65_composite"
    )

    save_all_formats(
        figure,
        output_stem,
    )

    plt.close(
        figure
    )

    return output_stem


# ============================================================================
# Main
# ============================================================================

def main():
    (
        baseline_x_mesh,
        baseline_y_mesh,
        baseline_f_plot,
    ) = load_baseline_fel()

    landscapes = {}
    strategy_probabilities = {}
    strategy_supports = {}
    run_metadata_rows = []

    for strategy in STRATEGIES:
        replicate_probabilities = []
        replicate_supports = []

        for replicate_index, run_name in enumerate(
            RUNS[
                strategy
            ],
            start=1,
        ):
            (
                mouth,
                cover,
                segment_counts,
            ) = load_run_pool(
                run_name
            )

            (
                probability,
                support,
                metadata,
            ) = build_replicate_probability(
                mouth,
                cover,
            )

            replicate_probabilities.append(
                probability
            )

            replicate_supports.append(
                support
            )

            run_metadata_rows.append({
                "strategy":
                    strategy,

                "replicate":
                    replicate_index,

                "run_name":
                    run_name,

                "total_frames":
                    metadata[
                        "total_frames"
                    ],

                "in_grid_frames":
                    metadata[
                        "in_grid_frames"
                    ],

                "out_grid_percent":
                    metadata[
                        "out_grid_percent"
                    ],

                "raw_visited_bins_ge1":
                    metadata[
                        "raw_visited_bins_ge1"
                    ],

                "raw_supported_bins_ge2":
                    metadata[
                        "raw_supported_bins_ge2"
                    ],
            })

            print(
                f"[OK] {strategy:14s} "
                f"rep{replicate_index}: "
                f"frames={metadata['total_frames']}, "
                f"out-grid={metadata['out_grid_percent']:.4f}%"
            )

        (
            landscape,
            mean_probability,
            mean_support,
        ) = build_strategy_landscape(
            replicate_probabilities,
            replicate_supports,
        )

        landscapes[
            strategy
        ] = landscape

        strategy_probabilities[
            strategy
        ] = mean_probability

        strategy_supports[
            strategy
        ] = mean_support

    # Save exact numeric grids.
    npz_payload = {
        "x_edges_A":
            X_EDGES,

        "y_edges_A":
            Y_EDGES,

        "x_centers_A":
            X_CENTERS,

        "y_centers_A":
            Y_CENTERS,

        "bins":
            np.asarray(
                BINS
            ),

        "count_min":
            np.asarray(
                COUNT_MIN
            ),

        "smooth_sigma_bins":
            np.asarray(
                SMOOTH_SIGMA_BINS
            ),

        "mask_threshold":
            np.asarray(
                MASK_THRESHOLD
            ),

        "temperature_K":
            np.asarray(
                TEMPERATURE_K
            ),

        "vmax_kJ_mol":
            np.asarray(
                VMAX_KJ_MOL
            ),
    }

    for strategy in STRATEGIES:
        token = (
            strategy
            .replace(
                "–",
                "_"
            )
            .replace(
                "+",
                "plus"
            )
            .replace(
                " ",
                "_"
            )
            .replace(
                "-",
                "_"
            )
        )

        npz_payload[
            f"{token}_mean_probability"
        ] = strategy_probabilities[
            strategy
        ]

        npz_payload[
            f"{token}_mean_support"
        ] = strategy_supports[
            strategy
        ]

        npz_payload[
            f"{token}_relative_landscape_kJ_mol"
        ] = np.asarray(
            landscapes[
                strategy
            ].filled(
                np.nan
            )
        ).T

    numeric_npz = (
        OUT_DIR
        / "Figure2_final_65x65_numeric_grids.npz"
    )

    np.savez_compressed(
        numeric_npz,
        **npz_payload,
    )

    # Save replicate metadata.
    metadata_csv = (
        OUT_DIR
        / "Figure2_final_65x65_run_metadata.csv"
    )

    with metadata_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(
                run_metadata_rows[0].keys()
            ),
        )

        writer.writeheader()

        writer.writerows(
            run_metadata_rows
        )

    # Save four separate panels.
    separate_outputs = {}

    for strategy in STRATEGIES:
        separate_outputs[
            strategy
        ] = save_separate_panel(
            strategy=strategy,
            landscape=landscapes[
                strategy
            ],
            baseline_x_mesh=baseline_x_mesh,
            baseline_y_mesh=baseline_y_mesh,
            baseline_f_plot=baseline_f_plot,
        )

    # Save combined figure.
    composite_output = save_composite(
        landscapes=landscapes,
        baseline_x_mesh=baseline_x_mesh,
        baseline_y_mesh=baseline_y_mesh,
        baseline_f_plot=baseline_f_plot,
    )

    summary_lines = [
        "Final Figure 2: three-replicate mean 65 x 65 sampling landscapes",
        "=" * 80,
        f"CV source: {CACHE_ROOT}",
        f"Shared baseline FEL: {BASELINE_FEL_NPZ}",
        (
            f"Common physical range: "
            f"d_mouth={X_MIN:.1f}-{X_MAX:.1f} Å; "
            f"d_cover={Y_MIN:.1f}-{Y_MAX:.1f} Å"
        ),
        f"Histogram grid: {BINS} x {BINS}",
        f"Minimum raw bin count: {COUNT_MIN}",
        f"Gaussian smoothing sigma: {SMOOTH_SIGMA_BINS} bins",
        f"Support mask threshold: {MASK_THRESHOLD}",
        (
            "Replicate handling: each replicate was normalized independently; "
            "three replicate probability maps were then averaged with equal weight."
        ),
        (
            "Colored field: relative -kBT ln(Pmean/Pmean,max), "
            "not an equilibrium free-energy estimate."
        ),
        (
            "Dashed gray contours: shared continuous-baseline FEL "
            "at 2, 4, 6, and 8 kJ/mol."
        ),
        "",
        "Separate panel outputs:",
    ]

    for strategy in STRATEGIES:
        output_stem = separate_outputs[
            strategy
        ]

        summary_lines.extend([
            f"  {strategy}:",
            f"    {output_stem.with_suffix('.png')}",
            f"    {output_stem.with_suffix('.svg')}",
            f"    {output_stem.with_suffix('.pdf')}",
        ])

    summary_lines.extend([
        "",
        "Composite output:",
        f"  {composite_output.with_suffix('.png')}",
        f"  {composite_output.with_suffix('.svg')}",
        f"  {composite_output.with_suffix('.pdf')}",
        "",
        f"Numeric grids: {numeric_npz}",
        f"Run metadata: {metadata_csv}",
    ])

    summary_text = "\n".join(
        summary_lines
    )

    summary_path = (
        OUT_DIR
        / "run_summary.txt"
    )

    summary_path.write_text(
        summary_text + "\n",
        encoding="utf-8",
    )

    print()
    print(
        summary_text
    )


if __name__ == "__main__":
    main()
