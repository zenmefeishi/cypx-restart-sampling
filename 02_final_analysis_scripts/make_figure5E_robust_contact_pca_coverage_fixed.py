#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Figure 5E
Robust non-gating contact-PC1/PC2 coverage across three independent replicates.

Definition
----------
- Fixed quantitative grid: 25 x 25
- Robust occupied cell: at least 3 frames in that cell
- One value is calculated for each independent run
- Three points are shown for each sampling strategy
- Black horizontal segment: mean
- Colored error bar: mean ± sample SD

Input
-----
/mnt/d/cypx/contact_pca_nongating/contact_pca_scores.csv.gz

Output
------
/mnt/d/cypx/figure/Figure5_contact_PCA/
    Figure5E_robust_contact_PCA_coverage.png
    Figure5E_robust_contact_PCA_coverage.pdf
    Figure5E_robust_contact_PCA_coverage.svg
    Figure5E_robust_contact_PCA_by_run.csv
    Figure5E_robust_contact_PCA_summary.csv
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator


ROOT = Path("/mnt/d/cypx")
DATA_DIR = ROOT / "contact_pca_nongating"
OUT_DIR = ROOT / "figure" / "Figure5_contact_PCA"

SCORES_FILE = DATA_DIR / "contact_pca_scores.csv.gz"

OUT_PNG = OUT_DIR / "Figure5E_robust_contact_PCA_coverage.png"
OUT_PDF = OUT_DIR / "Figure5E_robust_contact_PCA_coverage.pdf"
OUT_SVG = OUT_DIR / "Figure5E_robust_contact_PCA_coverage.svg"
OUT_BY_RUN = OUT_DIR / "Figure5E_robust_contact_PCA_by_run.csv"
OUT_SUMMARY = OUT_DIR / "Figure5E_robust_contact_PCA_summary.csv"

GRID_BINS = 25
ROBUST_MIN_FRAMES = 3

STRATEGY_ORDER = [
    "Random",
    "MSM-RMSD",
    "AL+RL",
    "Deep Adaptive",
]

RUNS_BY_STRATEGY = {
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

RUN_TO_STRATEGY = {
    run: strategy
    for strategy, runs in RUNS_BY_STRATEGY.items()
    for run in runs
}

STRATEGY_COLORS = {
    "Random": "#4C78A8",
    "MSM-RMSD": "#F58518",
    "AL+RL": "#54A24B",
    "Deep Adaptive": "#E45756",
}

FIGSIZE = (5.8, 5.0)
DPI = 600

POINT_SIZE = 62
POINT_EDGE_WIDTH = 0.65
JITTER = np.array([-0.10, 0.00, 0.10], dtype=float)

MEAN_LINE_HALF_WIDTH = 0.17
MEAN_LINE_WIDTH = 2.0

ERROR_LINE_WIDTH = 1.8
ERROR_CAP_SIZE = 5
ERROR_CAP_THICKNESS = 1.8


def validate_input_table(scores: pd.DataFrame) -> pd.DataFrame:
    """Validate required columns and retain the 12 expected runs."""

    required_columns = {"run", "PC1", "PC2"}
    missing_columns = required_columns.difference(scores.columns)

    if missing_columns:
        raise ValueError(
            "Missing required columns in the score table: "
            + ", ".join(sorted(missing_columns))
        )

    scores = scores.dropna(
        subset=["run", "PC1", "PC2"]
    ).copy()

    scores["run"] = scores["run"].astype(str)

    expected_runs = set(RUN_TO_STRATEGY)
    available_runs = set(scores["run"].unique())

    missing_runs = sorted(expected_runs.difference(available_runs))
    if missing_runs:
        raise ValueError(
            "The following expected runs are missing:\n"
            + "\n".join(missing_runs)
        )

    unexpected_runs = sorted(available_runs.difference(expected_runs))
    if unexpected_runs:
        print(
            "Ignoring runs not included in Figure 5E:\n"
            + "\n".join(unexpected_runs)
        )

    scores = scores.loc[
        scores["run"].isin(expected_runs)
    ].copy()

    scores["strategy"] = scores["run"].map(RUN_TO_STRATEGY)

    return scores


def calculate_fixed_grid_bounds(
    scores: pd.DataFrame,
) -> tuple[float, float, float, float]:
    """
    Calculate one pooled PC1-PC2 range shared by all 12 runs.

    No display padding is used because this is a quantitative 25 x 25 grid.
    """

    x_min = float(scores["PC1"].min())
    x_max = float(scores["PC1"].max())
    y_min = float(scores["PC2"].min())
    y_max = float(scores["PC2"].max())

    if not x_max > x_min:
        raise ValueError("PC1 has a zero or invalid range.")

    if not y_max > y_min:
        raise ValueError("PC2 has a zero or invalid range.")

    return x_min, x_max, y_min, y_max


def calculate_run_coverage(
    scores: pd.DataFrame,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> pd.DataFrame:
    """Calculate occupied and robust occupied cells once for each run."""

    rows = []
    total_grid_cells = GRID_BINS * GRID_BINS

    for strategy in STRATEGY_ORDER:
        expected_runs = RUNS_BY_STRATEGY[strategy]

        for replicate_number, run in enumerate(
            expected_runs,
            start=1,
        ):
            run_scores = scores.loc[
                scores["run"] == run
            ].copy()

            if run_scores.empty:
                raise ValueError(f"No score rows found for run: {run}")

            histogram, _, _ = np.histogram2d(
                run_scores["PC1"].to_numpy(dtype=float),
                run_scores["PC2"].to_numpy(dtype=float),
                bins=GRID_BINS,
                range=[
                    [x_min, x_max],
                    [y_min, y_max],
                ],
            )

            occupied_cells = int(
                np.count_nonzero(histogram >= 1)
            )

            robust_cells = int(
                np.count_nonzero(
                    histogram >= ROBUST_MIN_FRAMES
                )
            )

            occupied_coverage_pct = (
                occupied_cells / total_grid_cells * 100.0
            )

            robust_coverage_pct = (
                robust_cells / total_grid_cells * 100.0
            )

            rows.append(
                {
                    "strategy": strategy,
                    "replicate": replicate_number,
                    "run": run,
                    "frames": len(run_scores),
                    "grid_bins_x": GRID_BINS,
                    "grid_bins_y": GRID_BINS,
                    "total_grid_cells": total_grid_cells,
                    "robust_min_frames": ROBUST_MIN_FRAMES,
                    "occupied_cells": occupied_cells,
                    "occupied_coverage_pct": occupied_coverage_pct,
                    "robust_cells": robust_cells,
                    "robust_coverage_pct": robust_coverage_pct,
                }
            )

            print(
                f"{strategy:14s}  replicate {replicate_number}  "
                f"{run:28s}  frames={len(run_scores):,}  "
                f"robust={robust_cells:3d}/{total_grid_cells}  "
                f"coverage={robust_coverage_pct:.4f}%"
            )

    result = pd.DataFrame(rows)

    counts = result.groupby("strategy")["run"].nunique()
    for strategy in STRATEGY_ORDER:
        count = int(counts.get(strategy, 0))
        if count != 3:
            raise ValueError(
                f"{strategy} has {count} independent runs; expected 3."
            )

    return result


def make_summary(by_run: pd.DataFrame) -> pd.DataFrame:
    """Summarize the three independent replicate values per strategy."""

    summary = (
        by_run.groupby("strategy", sort=False)
        .agg(
            n_replicates=("run", "nunique"),
            mean_robust_cells=("robust_cells", "mean"),
            sd_robust_cells=("robust_cells", "std"),
            mean_robust_coverage_pct=(
                "robust_coverage_pct",
                "mean",
            ),
            sd_robust_coverage_pct=(
                "robust_coverage_pct",
                "std",
            ),
            min_robust_coverage_pct=(
                "robust_coverage_pct",
                "min",
            ),
            max_robust_coverage_pct=(
                "robust_coverage_pct",
                "max",
            ),
        )
        .reindex(STRATEGY_ORDER)
        .reset_index()
    )

    return summary


def plot_figure(
    by_run: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    """Draw Figure 5E with exactly three replicate points per strategy."""

    fig, ax = plt.subplots(figsize=FIGSIZE)

    x_positions = np.arange(
        len(STRATEGY_ORDER),
        dtype=float,
    )

    for strategy_index, strategy in enumerate(
        STRATEGY_ORDER
    ):
        strategy_rows = (
            by_run.loc[by_run["strategy"] == strategy]
            .sort_values("replicate")
            .reset_index(drop=True)
        )

        if len(strategy_rows) != 3:
            raise ValueError(
                f"{strategy} must contain exactly 3 points, "
                f"but {len(strategy_rows)} were found."
            )

        y_values = strategy_rows[
            "robust_coverage_pct"
        ].to_numpy(dtype=float)

        point_x = (
            np.full(3, x_positions[strategy_index])
            + JITTER
        )

        color = STRATEGY_COLORS[strategy]

        ax.scatter(
            point_x,
            y_values,
            s=POINT_SIZE,
            facecolor=color,
            edgecolor="black",
            linewidth=POINT_EDGE_WIDTH,
            alpha=0.95,
            zorder=4,
        )

        mean_value = float(
            summary.loc[
                summary["strategy"] == strategy,
                "mean_robust_coverage_pct",
            ].iloc[0]
        )

        sd_value = float(
            summary.loc[
                summary["strategy"] == strategy,
                "sd_robust_coverage_pct",
            ].iloc[0]
        )

        ax.errorbar(
            x_positions[strategy_index],
            mean_value,
            yerr=sd_value,
            fmt="none",
            ecolor=color,
            elinewidth=ERROR_LINE_WIDTH,
            capsize=ERROR_CAP_SIZE,
            capthick=ERROR_CAP_THICKNESS,
            zorder=2,
        )

        ax.hlines(
            mean_value,
            x_positions[strategy_index]
            - MEAN_LINE_HALF_WIDTH,
            x_positions[strategy_index]
            + MEAN_LINE_HALF_WIDTH,
            color="black",
            linewidth=MEAN_LINE_WIDTH,
            zorder=5,
        )

    ax.set_xticks(x_positions)

    ax.set_xticklabels(
        STRATEGY_ORDER,
        rotation=12,
        ha="right",
        rotation_mode="anchor",
        fontsize=11.5,
    )

    ax.set_ylabel(
        "Robust PC1-PC2 coverage (%)",
        fontsize=13.5,
    )

    y_values_all = by_run[
        "robust_coverage_pct"
    ].to_numpy(dtype=float)

    y_max = float(np.nanmax(y_values_all))
    upper_limit = max(
        10.0,
        np.ceil((y_max + 1.5) / 5.0) * 5.0,
    )

    ax.set_ylim(
        0.0,
        upper_limit,
    )

    ax.yaxis.set_major_locator(
        MultipleLocator(5)
    )

    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        length=5,
        width=1.1,
        labelsize=11.5,
        pad=5,
    )

    for spine in ax.spines.values():
        spine.set_linewidth(1.15)

    ax.grid(False)

    ax.text(
        -0.145,
        1.055,
        "E",
        transform=ax.transAxes,
        fontsize=23,
        fontweight="bold",
        ha="left",
        va="top",
        clip_on=False,
    )

    fig.tight_layout()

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


def main() -> None:
    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not SCORES_FILE.is_file():
        raise FileNotFoundError(
            f"Contact-PCA score file not found:\n{SCORES_FILE}"
        )

    print("Loading contact-PCA scores...")
    scores = pd.read_csv(SCORES_FILE)

    scores = validate_input_table(scores)

    print(f"Retained score rows: {len(scores):,}")

    x_min, x_max, y_min, y_max = (
        calculate_fixed_grid_bounds(scores)
    )

    print(
        f"Fixed PC1 range: {x_min:.8f} to {x_max:.8f}"
    )
    print(
        f"Fixed PC2 range: {y_min:.8f} to {y_max:.8f}"
    )
    print(
        f"Quantitative grid: {GRID_BINS} x {GRID_BINS}"
    )
    print(
        "Robust occupied cell definition: "
        f"at least {ROBUST_MIN_FRAMES} frames"
    )
    print()

    by_run = calculate_run_coverage(
        scores=scores,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
    )

    summary = make_summary(by_run)

    by_run.to_csv(
        OUT_BY_RUN,
        index=False,
    )

    summary.to_csv(
        OUT_SUMMARY,
        index=False,
    )

    print("\nFigure 5E summary:")
    print(
        summary[
            [
                "strategy",
                "n_replicates",
                "mean_robust_coverage_pct",
                "sd_robust_coverage_pct",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    plot_figure(
        by_run=by_run,
        summary=summary,
    )

    print("\nFigure 5E completed successfully.")
    print(f"PNG: {OUT_PNG}")
    print(f"PDF: {OUT_PDF}")
    print(f"SVG: {OUT_SVG}")
    print(f"Run table: {OUT_BY_RUN}")
    print(f"Summary table: {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
