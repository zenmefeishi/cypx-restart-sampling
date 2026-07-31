#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
make_figureS1_individual_landscapes_fullmouth.py

Build a 12-panel supplementary figure (3 replicates × 4 strategies)
showing individual full-mouth sampling landscapes.

Inputs
------
1. Full-mouth CV cache:
   /mnt/d/cypx/_figure3_cv_cache_fullmouth_55_90/<run_name>/
       d_mouth_p0_1us.xvg
       d_cover_p0_1us.xvg
       d_mouth_c01_0p2us.xvg ... d_mouth_c20_0p2us.xvg
       d_cover_c01_0p2us.xvg ... d_cover_c20_0p2us.xvg

2. Shared baseline FEL:
   /mnt/d/cypx/paper/figure2_fixed_grid_occupancy_fel/baseline/
       Shared_baseline_FEL.npz

Outputs
-------
/mnt/d/cypx/paper/figureS1_individual_landscapes_fullmouth/

    FigureS1_individual_landscapes_fullmouth.png
    FigureS1_individual_landscapes_fullmouth.svg
    FigureS1_individual_landscapes_fullmouth.pdf
    FigureS1_individual_landscapes_fullmouth_report.txt

Definitions
-----------
d_mouth:
    COG of Cα atoms in residues 55–90
    to COG of Cα atoms in residues 198–203

d_cover:
    COG of Cα atoms in residues 198–203
    to heme Fe
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

try:
    from scipy.ndimage import gaussian_filter
except ImportError as exc:
    raise ImportError(
        "This script requires scipy. Install it with: pip install scipy"
    ) from exc


# ============================================================================
# Paths
# ============================================================================

ROOT = Path("/mnt/d/cypx")

CACHE_ROOT = (
    ROOT
    / "_figure3_cv_cache_fullmouth_55_90"
)

BASELINE_NPZ = (
    ROOT
    / "paper"
    / "figure2_fixed_grid_occupancy_fel"
    / "baseline"
    / "Shared_baseline_FEL.npz"
)

OUTDIR = (
    ROOT
    / "paper"
    / "figureS1_individual_landscapes_fullmouth"
)

OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================================
# Run definitions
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

SEGMENTS = [
    "p0_1us",
] + [
    f"c{cycle:02d}_0p2us"
    for cycle in range(1, 21)
]


# ============================================================================
# Landscape parameters
# ============================================================================

X_MIN = 24.0
X_MAX = 34.0
Y_MIN = 21.0
Y_MAX = 29.0

NBINS = 65
SIGMA = 1.6
MASK_RELATIVE_THRESHOLD = 0.04

TEMPERATURE_K = 310.0
GAS_CONSTANT_KJ_MOL_K = 0.008314462618
KBT_KJ_MOL = (
    GAS_CONSTANT_KJ_MOL_K
    * TEMPERATURE_K
)

ENERGY_MAX = 10.0

FILL_LEVELS = np.linspace(
    0.0,
    ENERGY_MAX,
    31,
)

CONTOUR_LEVELS = np.arange(
    0.0,
    ENERGY_MAX + 0.001,
    1.0,
)

BASELINE_LEVELS = [
    2.0,
    4.0,
    6.0,
    8.0,
]


# ============================================================================
# Figure style
# ============================================================================

FIGSIZE = (
    15.2,
    11.2,
)

PNG_DPI = 600

TITLE_FS = 17
LABEL_FS = 15
ROW_LABEL_FS = 15
TICK_FS = 12
COLORBAR_LABEL_FS = 14
COLORBAR_TICK_FS = 11

plt.rcParams.update({
    "font.size": 12,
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
# XVG and CV loading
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
                values.append(
                    float(
                        fields[-1]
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
            f"No numeric values found in {path}"
        )

    finite = array[
        np.isfinite(
            array
        )
    ]

    if finite.size == 0:
        raise ValueError(
            f"No finite values found in {path}"
        )

    # GROMACS distance output is usually nm.
    if float(
        np.median(
            finite
        )
    ) < 10.0:
        array *= 10.0

    return array


def load_segment(
    run_name: str,
    segment: str,
) -> tuple[np.ndarray, np.ndarray]:
    run_cache = (
        CACHE_ROOT
        / run_name
    )

    mouth = read_xvg_last_column(
        run_cache
        / f"d_mouth_{segment}.xvg"
    )

    cover = read_xvg_last_column(
        run_cache
        / f"d_cover_{segment}.xvg"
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
) -> tuple[np.ndarray, np.ndarray]:
    mouth_parts = []
    cover_parts = []

    for segment in SEGMENTS:
        mouth, cover = load_segment(
            run_name,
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


# ============================================================================
# Landscape construction
# ============================================================================

def build_relative_landscape(
    mouth: np.ndarray,
    cover: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
    int,
]:
    finite = (
        np.isfinite(
            mouth
        )
        & np.isfinite(
            cover
        )
    )

    total_finite_frames = int(
        np.count_nonzero(
            finite
        )
    )

    mouth = mouth[
        finite
    ]

    cover = cover[
        finite
    ]

    in_range = (
        (mouth >= X_MIN)
        & (mouth <= X_MAX)
        & (cover >= Y_MIN)
        & (cover <= Y_MAX)
    )

    in_range_frames = int(
        np.count_nonzero(
            in_range
        )
    )

    histogram, x_edges, y_edges = np.histogram2d(
        mouth[
            in_range
        ],
        cover[
            in_range
        ],
        bins=[
            NBINS,
            NBINS,
        ],
        range=[
            [
                X_MIN,
                X_MAX,
            ],
            [
                Y_MIN,
                Y_MAX,
            ],
        ],
    )

    probability = histogram.astype(
        float
    )

    probability_sum = float(
        np.sum(
            probability
        )
    )

    if probability_sum <= 0.0:
        raise RuntimeError(
            "No in-range frames were available for landscape construction."
        )

    probability /= probability_sum

    smoothed_probability = gaussian_filter(
        probability,
        sigma=SIGMA,
        mode="nearest",
    )

    maximum_probability = float(
        np.max(
            smoothed_probability
        )
    )

    if maximum_probability <= 0.0:
        raise RuntimeError(
            "Smoothed probability maximum is zero."
        )

    support_mask = (
        smoothed_probability
        >= (
            MASK_RELATIVE_THRESHOLD
            * maximum_probability
        )
    )

    landscape = np.full_like(
        smoothed_probability,
        np.nan,
        dtype=float,
    )

    valid = (
        support_mask
        & (
            smoothed_probability
            > 0.0
        )
    )

    landscape[
        valid
    ] = (
        -KBT_KJ_MOL
        * np.log(
            smoothed_probability[
                valid
            ]
            / maximum_probability
        )
    )

    landscape[
        valid
    ] = np.clip(
        landscape[
            valid
        ],
        0.0,
        ENERGY_MAX,
    )

    x_centers = 0.5 * (
        x_edges[:-1]
        + x_edges[1:]
    )

    y_centers = 0.5 * (
        y_edges[:-1]
        + y_edges[1:]
    )

    return (
        x_centers,
        y_centers,
        landscape,
        total_finite_frames,
        in_range_frames,
    )


# ============================================================================
# Shared baseline loading
# ============================================================================

def load_shared_baseline():
    if not BASELINE_NPZ.is_file():
        raise FileNotFoundError(
            f"Missing shared baseline FEL NPZ:\n{BASELINE_NPZ}"
        )

    data = np.load(
        BASELINE_NPZ,
        allow_pickle=False,
    )

    required_keys = [
        "X",
        "Y",
        "F",
    ]

    for key in required_keys:
        if key not in data.files:
            raise KeyError(
                f"Missing '{key}' in {BASELINE_NPZ}. "
                f"Available keys: {data.files}"
            )

    x = np.asarray(
        data["X"],
        dtype=float,
    )

    y = np.asarray(
        data["Y"],
        dtype=float,
    )

    free_energy = np.asarray(
        data["F"],
        dtype=float,
    )

    if free_energy.shape != (
        x.size,
        y.size,
    ):
        raise ValueError(
            "Shared baseline array shape is inconsistent: "
            f"F.shape={free_energy.shape}, "
            f"len(X)={x.size}, len(Y)={y.size}"
        )

    x_mesh, y_mesh = np.meshgrid(
        x,
        y,
        indexing="xy",
    )

    return (
        x_mesh,
        y_mesh,
        np.ma.masked_invalid(
            free_energy.T
        ),
    )


# ============================================================================
# Figure construction
# ============================================================================

def main() -> int:
    if not CACHE_ROOT.is_dir():
        raise FileNotFoundError(
            f"Missing full-mouth cache directory:\n{CACHE_ROOT}"
        )

    baseline_x, baseline_y, baseline_energy = load_shared_baseline()

    figure, axes = plt.subplots(
        3,
        4,
        figsize=FIGSIZE,
        sharex=True,
        sharey=True,
    )

    report_lines = [
        "Figure S1 full-mouth individual landscapes",
        "=" * 82,
        (
            f"Grid: {NBINS} x {NBINS}; "
            f"d_mouth={X_MIN:.1f}-{X_MAX:.1f} Å; "
            f"d_cover={Y_MIN:.1f}-{Y_MAX:.1f} Å"
        ),
        f"Gaussian smoothing sigma: {SIGMA}",
        (
            "Mask threshold: "
            f"{MASK_RELATIVE_THRESHOLD:.3f} of smoothed Pmax"
        ),
        f"Temperature: {TEMPERATURE_K:.1f} K",
        "",
    ]

    filled_contour = None

    for column_index, strategy in enumerate(
        STRATEGIES
    ):
        for row_index, run_name in enumerate(
            RUNS[
                strategy
            ]
        ):
            axis = axes[
                row_index,
                column_index
            ]

            print(
                f"[LOAD] {strategy:14s} "
                f"rep{row_index + 1}: {run_name}",
                flush=True,
            )

            mouth, cover = load_run_pool(
                run_name
            )

            (
                x_centers,
                y_centers,
                landscape,
                total_frames,
                in_range_frames,
            ) = build_relative_landscape(
                mouth,
                cover,
            )

            x_mesh, y_mesh = np.meshgrid(
                x_centers,
                y_centers,
                indexing="xy",
            )

            landscape_plot = np.ma.masked_invalid(
                landscape.T
            )

            filled_contour = axis.contourf(
                x_mesh,
                y_mesh,
                landscape_plot,
                levels=FILL_LEVELS,
                cmap="turbo",
                vmin=0.0,
                vmax=ENERGY_MAX,
                antialiased=False,
                zorder=1,
            )

            axis.contour(
                x_mesh,
                y_mesh,
                landscape_plot,
                levels=CONTOUR_LEVELS,
                colors="black",
                linewidths=0.35,
                alpha=0.42,
                zorder=2,
            )

            axis.contour(
                baseline_x,
                baseline_y,
                baseline_energy,
                levels=BASELINE_LEVELS,
                colors="#555555",
                linewidths=0.95,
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

            axis.tick_params(
                labelsize=TICK_FS,
            )

            if row_index == 0:
                axis.set_title(
                    strategy,
                    fontsize=TITLE_FS,
                    pad=8,
                )

            if column_index == 0:
                axis.set_ylabel(
                    r"$d_{\mathrm{cover}}$ ($\AA$)",
                    fontsize=LABEL_FS,
                )

            if row_index == 2:
                axis.set_xlabel(
                    r"$d_{\mathrm{mouth}}$ ($\AA$)",
                    fontsize=LABEL_FS,
                )

            if column_index == 0:
                axis.text(
                    -0.28,
                    0.50,
                    f"Replicate {row_index + 1}",
                    transform=axis.transAxes,
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=ROW_LABEL_FS,
                )

            out_grid_percent = (
                100.0
                * (
                    total_frames
                    - in_range_frames
                )
                / total_frames
            )

            report_lines.append(
                f"{strategy:14s} "
                f"rep{row_index + 1}: "
                f"run={run_name}; "
                f"frames={total_frames}; "
                f"in-grid={in_range_frames}; "
                f"out-grid={out_grid_percent:.4f}%"
            )

    if filled_contour is None:
        raise RuntimeError(
            "No landscape panels were generated."
        )

    figure.subplots_adjust(
        left=0.105,
        right=0.875,
        bottom=0.105,
        top=0.93,
        wspace=0.10,
        hspace=0.16,
    )

    colorbar_axis = figure.add_axes([
        0.900,
        0.18,
        0.020,
        0.64,
    ])

    colorbar = figure.colorbar(
        filled_contour,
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

    colorbar.ax.tick_params(
        labelsize=COLORBAR_TICK_FS,
    )

    legend_handle = Line2D(
        [0],
        [0],
        color="#555555",
        linestyle="dashed",
        linewidth=1.2,
        label="Shared baseline FEL contours",
    )

    figure.legend(
        handles=[
            legend_handle
        ],
        loc="lower center",
        bbox_to_anchor=(
            0.49,
            0.018,
        ),
        frameon=False,
        fontsize=12,
    )

    output_stem = (
        OUTDIR
        / "FigureS1_individual_landscapes_fullmouth"
    )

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

    plt.close(
        figure
    )

    report_path = (
        OUTDIR
        / "FigureS1_individual_landscapes_fullmouth_report.txt"
    )

    report_path.write_text(
        "\n".join(
            report_lines
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print(
        "Figure S1 full-mouth individual landscapes generated."
    )

    print(
        "=" * 82
    )

    print(
        output_stem.with_suffix(
            ".png"
        )
    )

    print(
        output_stem.with_suffix(
            ".svg"
        )
    )

    print(
        output_stem.with_suffix(
            ".pdf"
        )
    )

    print(
        report_path
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
