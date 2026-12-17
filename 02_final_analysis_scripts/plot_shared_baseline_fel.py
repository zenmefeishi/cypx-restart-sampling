#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build the shared baseline FEL only.

Input
-----
/mnt/d/cypx/random/FES_fullmouth_55_90/cv_p0_1us.csv

The CSV must contain:
    d_mouth_A
    d_cover_A

Output
------
/mnt/d/cypx/paper/figure2_fixed_grid_occupancy_fel/baseline/
    Shared_baseline_FEL.png
    Shared_baseline_FEL.svg
    Shared_baseline_FEL.pdf
    Shared_baseline_FEL.npz

This script does NOT build a pooled adaptive FEL.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter


# ============================================================================
# Configuration
# ============================================================================

CSV_FILE = Path(
    "/mnt/d/cypx/random/FES_fullmouth_55_90/cv_p0_1us.csv"
)

OUT_DIR = Path(
    "/mnt/d/cypx/paper/figure2_fixed_grid_occupancy_fel/baseline"
)

OUT_STEM = "Shared_baseline_FEL"

X_MIN = 24.0
X_MAX = 34.0
Y_MIN = 21.0
Y_MAX = 29.0

BINS = 65
COUNT_MIN = 2
SIGMA = 1.6
MASK_THR = 0.04
TEMPERATURE_K = 310.15
VMAX = 10.0

FIGSIZE = (6.8, 5.9)
PNG_DPI = 600

TITLE_FS = 18
LABEL_FS = 18
TICK_FS = 15
CBAR_TICK_FS = 14


# ============================================================================
# Data loading
# ============================================================================

def read_cv_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(
            f"CSV file not found: {path}"
        )

    mouth_values = []
    cover_values = []

    with path.open(
        "r",
        encoding="utf-8",
        errors="ignore",
        newline="",
    ) as handle:
        reader = csv.DictReader(handle)

        required = {
            "d_mouth_A",
            "d_cover_A",
        }

        if reader.fieldnames is None:
            raise ValueError(
                f"No CSV header found in {path}"
            )

        missing = required.difference(
            reader.fieldnames
        )

        if missing:
            raise ValueError(
                f"Missing CSV columns {sorted(missing)}; "
                f"found {reader.fieldnames}"
            )

        for row in reader:
            try:
                mouth = float(
                    row["d_mouth_A"]
                )
                cover = float(
                    row["d_cover_A"]
                )
            except (TypeError, ValueError):
                continue

            if np.isfinite(mouth) and np.isfinite(cover):
                mouth_values.append(mouth)
                cover_values.append(cover)

    mouth_array = np.asarray(
        mouth_values,
        dtype=float,
    )

    cover_array = np.asarray(
        cover_values,
        dtype=float,
    )

    if mouth_array.size == 0:
        raise ValueError(
            f"No finite CV values found in {path}"
        )

    return mouth_array, cover_array


# ============================================================================
# Smoothing and FEL construction
# ============================================================================

def gaussian_kernel_2d(
    sigma_pixels: float,
) -> np.ndarray:
    if sigma_pixels <= 0:
        return np.ones(
            (1, 1),
            dtype=float,
        )

    radius = int(
        max(
            1,
            np.ceil(
                3.0 * sigma_pixels
            ),
        )
    )

    axis = np.arange(
        -radius,
        radius + 1,
    )

    x_grid, y_grid = np.meshgrid(
        axis,
        axis,
        indexing="xy",
    )

    kernel = np.exp(
        -(
            x_grid**2
            + y_grid**2
        )
        / (
            2.0
            * sigma_pixels**2
        )
    )

    kernel /= np.sum(
        kernel
    )

    return kernel


def smooth_2d(
    histogram: np.ndarray,
    sigma_pixels: float,
) -> np.ndarray:
    if sigma_pixels <= 0:
        return histogram.astype(
            float,
            copy=True,
        )

    kernel = gaussian_kernel_2d(
        sigma_pixels
    )

    radius_x = (
        kernel.shape[0]
        // 2
    )

    radius_y = (
        kernel.shape[1]
        // 2
    )

    padded = np.pad(
        histogram,
        (
            (radius_x, radius_x),
            (radius_y, radius_y),
        ),
        mode="constant",
        constant_values=0.0,
    )

    output = np.zeros_like(
        histogram,
        dtype=float,
    )

    for index_x in range(
        output.shape[0]
    ):
        for index_y in range(
            output.shape[1]
        ):
            output[
                index_x,
                index_y,
            ] = np.sum(
                padded[
                    index_x:
                    index_x
                    + kernel.shape[0],
                    index_y:
                    index_y
                    + kernel.shape[1],
                ]
                * kernel
            )

    return output


def make_fel(
    mouth: np.ndarray,
    cover: np.ndarray,
):
    in_range = (
        (mouth >= X_MIN)
        & (mouth <= X_MAX)
        & (cover >= Y_MIN)
        & (cover <= Y_MAX)
    )

    mouth_in = mouth[
        in_range
    ]

    cover_in = cover[
        in_range
    ]

    if mouth_in.size < 2:
        raise ValueError(
            "Fewer than two baseline points fall inside "
            "the fixed Figure 2 range."
        )

    histogram, mouth_edges, cover_edges = np.histogram2d(
        mouth_in,
        cover_in,
        bins=BINS,
        range=[
            [X_MIN, X_MAX],
            [Y_MIN, Y_MAX],
        ],
    )

    thresholded = histogram.copy()

    thresholded[
        thresholded < COUNT_MIN
    ] = 0.0

    smoothed = smooth_2d(
        thresholded,
        SIGMA,
    )

    total = float(
        np.sum(
            smoothed
        )
    )

    if total <= 0:
        raise RuntimeError(
            "Smoothed baseline histogram is empty."
        )

    probability = (
        smoothed
        / total
    )

    boltzmann_kj = 0.0083144621

    with np.errstate(
        divide="ignore",
        invalid="ignore",
    ):
        free_energy = (
            -boltzmann_kj
            * TEMPERATURE_K
            * np.log(
                probability
            )
        )

    support = (
        histogram >= COUNT_MIN
    ).astype(float)

    support_smoothed = smooth_2d(
        support,
        SIGMA,
    )

    valid = (
        (support_smoothed >= MASK_THR)
        & np.isfinite(
            free_energy
        )
    )

    if not np.any(valid):
        raise RuntimeError(
            "No supported baseline FEL region remains "
            "after masking."
        )

    free_energy -= np.nanmin(
        free_energy[
            valid
        ]
    )

    free_energy[
        ~valid
    ] = np.nan

    mouth_centers = (
        0.5
        * (
            mouth_edges[:-1]
            + mouth_edges[1:]
        )
    )

    cover_centers = (
        0.5
        * (
            cover_edges[:-1]
            + cover_edges[1:]
        )
    )

    return (
        mouth_centers,
        cover_centers,
        free_energy,
        histogram,
        int(mouth.size),
        int(mouth_in.size),
    )


# ============================================================================
# Plotting
# ============================================================================

def save_figure(
    figure: plt.Figure,
    output_stem: Path,
) -> None:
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


def main() -> int:
    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    mouth, cover = read_cv_csv(
        CSV_FILE
    )

    (
        mouth_centers,
        cover_centers,
        free_energy,
        histogram,
        total_frames,
        in_range_frames,
    ) = make_fel(
        mouth,
        cover,
    )

    finite_free_energy = free_energy[
        np.isfinite(
            free_energy
        )
    ]

    if finite_free_energy.size == 0:
        raise RuntimeError(
            "No finite FEL values were generated."
        )

    # F is indexed [mouth_bin, cover_bin].
    minimum_flat_index = np.nanargmin(
        free_energy
    )

    minimum_mouth_index, minimum_cover_index = np.unravel_index(
        minimum_flat_index,
        free_energy.shape,
    )

    minimum_mouth = mouth_centers[
        minimum_mouth_index
    ]

    minimum_cover = cover_centers[
        minimum_cover_index
    ]

    x_mesh, y_mesh = np.meshgrid(
        mouth_centers,
        cover_centers,
        indexing="xy",
    )

    free_energy_plot = np.ma.masked_invalid(
        free_energy.T
    )

    truncated = np.array(
        free_energy,
        copy=True,
    )

    truncated[
        np.isfinite(truncated)
        & (truncated > VMAX)
    ] = np.nan

    truncated_plot = np.ma.masked_invalid(
        truncated.T
    )

    figure, axis = plt.subplots(
        figsize=FIGSIZE,
    )

    colormap = cm.get_cmap(
        "turbo"
    ).copy()

    colormap.set_bad(
        "white"
    )

    filled_levels = np.linspace(
        0.0,
        VMAX,
        31,
    )

    filled = axis.contourf(
        x_mesh,
        y_mesh,
        truncated_plot,
        levels=filled_levels,
        cmap=colormap,
        vmin=0.0,
        vmax=VMAX,
    )

    axis.contour(
        x_mesh,
        y_mesh,
        free_energy_plot,
        levels=[
            2.0,
            4.0,
            6.0,
            8.0,
        ],
        colors="black",
        linewidths=0.55,
        alpha=0.70,
    )

    colorbar = figure.colorbar(
        filled,
        ax=axis,
    )

    colorbar.set_label(
        "Free energy (kJ/mol)",
        fontsize=LABEL_FS,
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
        labelsize=CBAR_TICK_FS,
    )

    axis.set_xlabel(
        r"$d_{\mathrm{mouth}}$ ($\AA$)",
        fontsize=LABEL_FS,
    )

    axis.set_ylabel(
        r"$d_{\mathrm{cover}}$ ($\AA$)",
        fontsize=LABEL_FS,
    )

    axis.set_title(
        "Shared baseline FEL",
        fontsize=TITLE_FS,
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

    figure.tight_layout()

    output_stem = (
        OUT_DIR
        / OUT_STEM
    )

    save_figure(
        figure,
        output_stem,
    )

    plt.close(
        figure
    )

    np.savez_compressed(
        output_stem.with_suffix(
            ".npz"
        ),
        X=mouth_centers,
        Y=cover_centers,
        F=free_energy,
        H=histogram,
        x_min=X_MIN,
        x_max=X_MAX,
        y_min=Y_MIN,
        y_max=Y_MAX,
        bins=BINS,
        count_min=COUNT_MIN,
        sigma=SIGMA,
        mask_thr=MASK_THR,
        temperature_K=TEMPERATURE_K,
        vmax=VMAX,
        total_frames=total_frames,
        in_range_frames=in_range_frames,
        minimum_mouth_A=minimum_mouth,
        minimum_cover_A=minimum_cover,
    )

    print()
    print(
        "Shared baseline FEL generated."
    )
    print(
        "=" * 72
    )
    print(
        f"Input: {CSV_FILE}"
    )
    print(
        f"Frames: total={total_frames}, "
        f"in fixed range={in_range_frames}"
    )
    print(
        f"Fixed range: mouth={X_MIN:.1f}-{X_MAX:.1f} Å; "
        f"cover={Y_MIN:.1f}-{Y_MAX:.1f} Å"
    )
    print(
        f"FEL minimum: "
        f"d_mouth={minimum_mouth:.3f} Å, "
        f"d_cover={minimum_cover:.3f} Å"
    )
    print()
    print(
        f"PNG: {output_stem.with_suffix('.png')}"
    )
    print(
        f"SVG: {output_stem.with_suffix('.svg')}"
    )
    print(
        f"PDF: {output_stem.with_suffix('.pdf')}"
    )
    print(
        f"NPZ: {output_stem.with_suffix('.npz')}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
