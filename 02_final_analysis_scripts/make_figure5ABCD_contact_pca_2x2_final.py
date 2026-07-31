#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Final Figure 5A-D: combined 2 x 2 non-gating contact-PCA landscapes.

Panels
------
A  Random
B  MSM-RMSD
C  AL+RL
D  Deep Adaptive

Methodological notes
--------------------
1. The original 25 x 25 grid remains the basis of quantitative coverage analysis.
2. The 65 x 65 grid and Gaussian smoothing are used only for visualization.
3. Each replicate is normalized and smoothed separately.
4. The three replicate maps are then averaged with equal weight.
5. No 2/3-replicate support mask is applied to panels A-D.
6. All panels use identical PC limits, contour levels, threshold, and color scale.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
from scipy.ndimage import gaussian_filter


# ============================================================
# Paths
# ============================================================

ROOT = Path("/mnt/d/cypx")
DATA_DIR = ROOT / "contact_pca_nongating"
OUT_DIR = ROOT / "figure" / "Figure5_contact_PCA"

SCORES_FILE = DATA_DIR / "contact_pca_scores.csv.gz"
VAR_FILE = DATA_DIR / "contact_pca_explained_variance.csv"

OUT_PNG = OUT_DIR / "Figure5ABCD_contact_PCA_2x2_final.png"
OUT_PDF = OUT_DIR / "Figure5ABCD_contact_PCA_2x2_final.pdf"
OUT_SVG = OUT_DIR / "Figure5ABCD_contact_PCA_2x2_final.svg"
OUT_SCALE = OUT_DIR / "Figure5ABCD_contact_PCA_2x2_final_scale.txt"


# ============================================================
# Strategy definitions
# ============================================================

PANELS = [
    ("A", "Random"),
    ("B", "MSM-RMSD"),
    ("C", "AL+RL"),
    ("D", "Deep Adaptive"),
]

RUNS = {
    "Random": [
        "random",
        "random1",
        "random2",
    ],
    "MSM-RMSD": [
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


# ============================================================
# Plot settings
# ============================================================

# Visualization grid only; quantitative analysis remains 25 x 25.
PLOT_BINS = 65
SMOOTH_SIGMA = 1.0
DISPLAY_THRESHOLD_FRACTION = 0.01
N_CONTOUR_LEVELS = 16
PADDING_FRACTION = 0.02

FIGSIZE = (11.6, 8.7)
DPI = 600

CMAP_NAME = "YlOrRd"
CMAP_MIN = 0.15
CMAP_MAX = 1.00

TITLE_FONTSIZE = 19
AXIS_LABEL_FONTSIZE = 17
TICK_FONTSIZE = 14
PANEL_LABEL_FONTSIZE = 25
COLORBAR_LABEL_FONTSIZE = 17
COLORBAR_TICK_FONTSIZE = 13

COLORBAR_LABEL = "Replicate-averaged probability"


# ============================================================
# Helper functions
# ============================================================

def padded_bounds(
    values: np.ndarray,
    fraction: float,
) -> tuple[float, float]:
    """Return pooled minimum and maximum with symmetric padding."""

    values = np.asarray(values, dtype=float)
    lower = float(np.nanmin(values))
    upper = float(np.nanmax(values))

    width = upper - lower
    if width <= 0:
        width = 1.0

    padding = fraction * width
    return lower - padding, upper + padding


def normalized_histogram(
    dataframe: pd.DataFrame,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    bins: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct a normalized two-dimensional PC1-PC2 histogram."""

    histogram, x_edges, y_edges = np.histogram2d(
        dataframe["PC1"].to_numpy(dtype=float),
        dataframe["PC2"].to_numpy(dtype=float),
        bins=bins,
        range=[[x_min, x_max], [y_min, y_max]],
    )

    total = float(histogram.sum())
    if total <= 0:
        raise ValueError("The selected run produced an empty histogram.")

    return histogram / total, x_edges, y_edges


def smooth_probability(
    probability: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """Smooth one probability map and restore unit normalization."""

    smoothed = gaussian_filter(
        probability,
        sigma=sigma,
        mode="constant",
        cval=0.0,
    )

    total = float(smoothed.sum())
    if total <= 0:
        raise ValueError("The smoothed probability map has zero mass.")

    return smoothed / total


def build_strategy_map(
    scores: pd.DataFrame,
    run_names: list[str],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> dict[str, np.ndarray]:
    """Build an equal-weight, replicate-averaged probability map."""

    replicate_maps: list[np.ndarray] = []
    common_x_edges = None
    common_y_edges = None

    for run_name in run_names:
        run_data = scores.loc[scores["run"] == run_name].copy()

        if run_data.empty:
            raise ValueError(f"No contact-PCA rows were found for run: {run_name}")

        raw_map, x_edges, y_edges = normalized_histogram(
            dataframe=run_data,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            bins=PLOT_BINS,
        )

        smoothed_map = smooth_probability(
            probability=raw_map,
            sigma=SMOOTH_SIGMA,
        )

        replicate_maps.append(smoothed_map)

        if common_x_edges is None:
            common_x_edges = x_edges
            common_y_edges = y_edges

        print(
            f"{run_name}: {len(run_data):,} frames; "
            f"{np.count_nonzero(raw_map)} raw occupied cells; "
            f"raw maximum = {raw_map.max():.8f}; "
            f"smoothed maximum = {smoothed_map.max():.8f}"
        )

    mean_probability = np.mean(
        np.stack(replicate_maps, axis=0),
        axis=0,
    )
    mean_probability /= mean_probability.sum()

    if common_x_edges is None or common_y_edges is None:
        raise RuntimeError("Histogram edges were not initialized.")

    x_centers = 0.5 * (common_x_edges[:-1] + common_x_edges[1:])
    y_centers = 0.5 * (common_y_edges[:-1] + common_y_edges[1:])

    return {
        "probability": mean_probability,
        "x_centers": x_centers,
        "y_centers": y_centers,
    }


def get_explained_variance(
    table: pd.DataFrame,
    pc_number: int,
) -> float:
    """Return explained variance as a percentage."""

    selected = table.loc[
        table["PC"] == pc_number,
        "explained_variance_ratio",
    ]

    if selected.empty:
        raise ValueError(
            f"PC{pc_number} is missing from the explained-variance table."
        )

    return float(selected.iloc[0]) * 100.0


def make_truncated_colormap() -> LinearSegmentedColormap:
    """Create a light-yellow to orange to red plotting colormap."""

    base_cmap = plt.get_cmap(CMAP_NAME)
    sampled_colors = base_cmap(np.linspace(CMAP_MIN, CMAP_MAX, 256))

    plot_cmap = LinearSegmentedColormap.from_list(
        f"truncated_{CMAP_NAME}",
        sampled_colors,
    )
    plot_cmap.set_bad(color="white", alpha=1.0)

    return plot_cmap


def colorbar_tick_formatter(value: float, position: int) -> str:
    """Display colorbar values after multiplication by 10^3."""

    scaled = value * 1.0e3

    if scaled < 0.1:
        return f"{scaled:.2f}"
    if scaled < 1.0:
        return f"{scaled:.1f}"

    return f"{scaled:.2f}".rstrip("0").rstrip(".")


# ============================================================
# Main
# ============================================================

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not SCORES_FILE.is_file():
        raise FileNotFoundError(f"Contact-PCA score file not found:\n{SCORES_FILE}")

    if not VAR_FILE.is_file():
        raise FileNotFoundError(f"Explained-variance file not found:\n{VAR_FILE}")

    print("Loading contact-PCA data...")

    scores = pd.read_csv(SCORES_FILE)
    explained_variance = pd.read_csv(VAR_FILE)

    required_score_columns = {"run", "PC1", "PC2"}
    missing_score_columns = required_score_columns.difference(scores.columns)

    if missing_score_columns:
        raise ValueError(
            "Missing score columns: "
            + ", ".join(sorted(missing_score_columns))
        )

    required_variance_columns = {"PC", "explained_variance_ratio"}
    missing_variance_columns = required_variance_columns.difference(
        explained_variance.columns
    )

    if missing_variance_columns:
        raise ValueError(
            "Missing explained-variance columns: "
            + ", ".join(sorted(missing_variance_columns))
        )

    scores = scores.dropna(subset=["run", "PC1", "PC2"]).copy()
    scores["run"] = scores["run"].astype(str)

    print(f"Total contact-PCA rows: {len(scores):,}")

    expected_runs = {
        run_name
        for strategy_runs in RUNS.values()
        for run_name in strategy_runs
    }
    available_runs = set(scores["run"].unique())
    missing_runs = sorted(expected_runs.difference(available_runs))

    if missing_runs:
        raise ValueError(
            "The following expected runs are missing:\n"
            + "\n".join(missing_runs)
        )

    x_min, x_max = padded_bounds(
        scores["PC1"].to_numpy(dtype=float),
        fraction=PADDING_FRACTION,
    )
    y_min, y_max = padded_bounds(
        scores["PC2"].to_numpy(dtype=float),
        fraction=PADDING_FRACTION,
    )

    print(f"Common PC1 range: {x_min:.6f} to {x_max:.6f}")
    print(f"Common PC2 range: {y_min:.6f} to {y_max:.6f}")

    strategy_maps: dict[str, dict[str, np.ndarray]] = {}

    for _, strategy in PANELS:
        print(f"\nStrategy: {strategy}")

        strategy_result = build_strategy_map(
            scores=scores,
            run_names=RUNS[strategy],
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
        )

        strategy_maps[strategy] = strategy_result

        print(
            f"{strategy}: mean smoothed probability sum = "
            f"{strategy_result['probability'].sum():.8f}"
        )
        print(
            f"{strategy}: mean smoothed maximum = "
            f"{strategy_result['probability'].max():.8f}"
        )

    common_vmax = max(
        float(strategy_result["probability"].max())
        for strategy_result in strategy_maps.values()
    )

    if common_vmax <= 0:
        raise ValueError("All strategy probability maps are empty.")

    display_threshold = common_vmax * DISPLAY_THRESHOLD_FRACTION

    print(
        "\nCommon Figure 5A-D maximum probability: "
        f"{common_vmax:.8f}"
    )
    print(
        "Common display threshold: "
        f"{display_threshold:.8f} "
        f"({DISPLAY_THRESHOLD_FRACTION * 100:.2f}% of the common maximum)"
    )

    pc1_variance = get_explained_variance(
        explained_variance,
        pc_number=1,
    )
    pc2_variance = get_explained_variance(
        explained_variance,
        pc_number=2,
    )

    contour_levels = np.linspace(
        display_threshold,
        common_vmax,
        N_CONTOUR_LEVELS + 1,
    )
    plot_cmap = make_truncated_colormap()

    # --------------------------------------------------------
    # Figure layout
    # --------------------------------------------------------

    fig = plt.figure(figsize=FIGSIZE, facecolor="white")

    grid = fig.add_gridspec(
        nrows=2,
        ncols=3,
        width_ratios=[1.0, 1.0, 0.075],
        left=0.095,
        right=0.905,
        bottom=0.105,
        top=0.94,
        wspace=0.12,
        hspace=0.18,
    )

    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1], sharex=ax_a, sharey=ax_a)
    ax_c = fig.add_subplot(grid[1, 0], sharex=ax_a, sharey=ax_a)
    ax_d = fig.add_subplot(grid[1, 1], sharex=ax_a, sharey=ax_a)
    colorbar_axis = fig.add_subplot(grid[:, 2])

    axes = {
        "A": ax_a,
        "B": ax_b,
        "C": ax_c,
        "D": ax_d,
    }

    last_contour = None

    for panel_letter, strategy in PANELS:
        axis = axes[panel_letter]
        strategy_result = strategy_maps[strategy]

        plot_map = strategy_result["probability"].T.copy()
        plot_map[plot_map < display_threshold] = np.nan

        if not np.any(np.isfinite(plot_map)):
            raise ValueError(
                f"No finite values remain after thresholding for {strategy}."
            )

        axis.set_facecolor("white")

        last_contour = axis.contourf(
            strategy_result["x_centers"],
            strategy_result["y_centers"],
            plot_map,
            levels=contour_levels,
            cmap=plot_cmap,
            vmin=display_threshold,
            vmax=common_vmax,
            antialiased=True,
            corner_mask=True,
        )

        axis.set_xlim(x_min, x_max)
        axis.set_ylim(y_min, y_max)

        axis.set_title(
            strategy,
            fontsize=TITLE_FONTSIZE,
            fontweight="normal",
            pad=10,
        )

        axis.tick_params(
            axis="both",
            which="major",
            direction="out",
            length=5.5,
            width=1.15,
            labelsize=TICK_FONTSIZE,
            pad=5,
        )

        for spine in axis.spines.values():
            spine.set_linewidth(1.2)

        axis.grid(False)

    # Bottom-row x labels only
    ax_c.set_xlabel(
        f"Contact PC1 ({pc1_variance:.1f}%)",
        fontsize=AXIS_LABEL_FONTSIZE,
        labelpad=7,
    )
    ax_d.set_xlabel(
        f"Contact PC1 ({pc1_variance:.1f}%)",
        fontsize=AXIS_LABEL_FONTSIZE,
        labelpad=7,
    )

    # Left-column y labels only
    ax_a.set_ylabel(
        f"Contact PC2 ({pc2_variance:.1f}%)",
        fontsize=AXIS_LABEL_FONTSIZE,
        labelpad=8,
    )
    ax_c.set_ylabel(
        f"Contact PC2 ({pc2_variance:.1f}%)",
        fontsize=AXIS_LABEL_FONTSIZE,
        labelpad=8,
    )

    # Hide redundant tick labels
    ax_a.tick_params(labelbottom=False)
    ax_b.tick_params(labelbottom=False, labelleft=False)
    ax_d.tick_params(labelleft=False)

    if last_contour is None:
        raise RuntimeError("No contour object was generated.")

    # --------------------------------------------------------
    # Shared colorbar
    # --------------------------------------------------------

    colorbar = fig.colorbar(
        last_contour,
        cax=colorbar_axis,
    )

    candidate_ticks = np.array(
        [
            display_threshold,
            0.001,
            0.002,
            0.003,
            0.004,
            common_vmax,
        ],
        dtype=float,
    )

    colorbar_ticks = np.unique(
        candidate_ticks[
            (candidate_ticks >= display_threshold)
            & (candidate_ticks <= common_vmax)
        ]
    )

    colorbar.set_ticks(colorbar_ticks)
    colorbar.ax.yaxis.set_major_formatter(
        FuncFormatter(colorbar_tick_formatter)
    )

    colorbar.ax.set_title(
        r"$\times 10^{-3}$",
        fontsize=13,
        pad=8,
    )

    colorbar.set_label(
        COLORBAR_LABEL,
        fontsize=COLORBAR_LABEL_FONTSIZE,
        rotation=90,
        labelpad=16,
    )

    colorbar.ax.tick_params(
        labelsize=COLORBAR_TICK_FONTSIZE,
        width=1.0,
        length=4.5,
        pad=5,
    )
    colorbar.outline.set_linewidth(1.1)

    # --------------------------------------------------------
    # Panel labels placed in figure coordinates
    # --------------------------------------------------------

    fig.canvas.draw()

    for panel_letter, _ in PANELS:
        axis = axes[panel_letter]
        position = axis.get_position()

        # Left-column labels remain outside the figure panels.
        # Right-column labels are shifted into their own panel area
        # so that B and D do not appear above A and C.
        if panel_letter in {"B", "D"}:
            label_x = position.x0 + 0.004
            label_ha = "left"
        else:
            label_x = position.x0 - 0.026
            label_ha = "right"

        fig.text(
            label_x,
            position.y1 + 0.004,
            panel_letter,
            fontsize=PANEL_LABEL_FONTSIZE,
            fontweight="bold",
            ha=label_ha,
            va="bottom",
        )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    fig.savefig(
        OUT_PNG,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(
        OUT_PDF,
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(
        OUT_SVG,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    OUT_SCALE.write_text(
        "\n".join(
            [
                "Figure 5A-D final combined contact-PCA plotting parameters",
                "===========================================================",
                "Quantitative coverage grid: 25 x 25",
                f"Visualization grid: {PLOT_BINS} x {PLOT_BINS}",
                f"Gaussian smoothing sigma: {SMOOTH_SIGMA}",
                "Replicate support mask: not applied to panels A-D",
                (
                    "Display threshold fraction: "
                    f"{DISPLAY_THRESHOLD_FRACTION:.6f}"
                ),
                (
                    "Display threshold probability: "
                    f"{display_threshold:.10f}"
                ),
                f"Number of contour intervals: {N_CONTOUR_LEVELS}",
                f"Colormap: {CMAP_NAME}",
                f"Colormap minimum fraction: {CMAP_MIN}",
                f"Colormap maximum fraction: {CMAP_MAX}",
                f"PC1 minimum: {x_min:.10f}",
                f"PC1 maximum: {x_max:.10f}",
                f"PC2 minimum: {y_min:.10f}",
                f"PC2 maximum: {y_max:.10f}",
                f"Common probability maximum: {common_vmax:.10f}",
                f"PC1 explained variance: {pc1_variance:.6f}%",
                f"PC2 explained variance: {pc2_variance:.6f}%",
                "Colorbar tick display multiplier: x 10^-3",
            ]
        ),
        encoding="utf-8",
    )

    print("\nFinal Figure 5A-D completed successfully.")
    print(f"PNG: {OUT_PNG}")
    print(f"PDF: {OUT_PDF}")
    print(f"SVG: {OUT_SVG}")
    print(f"Scale file: {OUT_SCALE}")


if __name__ == "__main__":
    main()
