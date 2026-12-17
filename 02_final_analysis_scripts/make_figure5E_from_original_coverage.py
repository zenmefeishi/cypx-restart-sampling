#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Figure 5E
Robust non-gating contact-PC1/PC2 coverage across three independent replicates.

This plotting script reads the authoritative quantitative output produced by
contact_pca_coverage.py. It does not recalculate grid boundaries.

Input
-----
/mnt/d/cypx/contact_pca_nongating/contact_pca_coverage_by_run.csv

Required selection
------------------
space == "PC1-PC2"

Output
------
/mnt/d/cypx/figure/Figure5_contact_PCA/
    Figure5E_robust_contact_PCA_coverage.png
    Figure5E_robust_contact_PCA_coverage.pdf
    Figure5E_robust_contact_PCA_coverage.svg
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

INPUT_CSV = DATA_DIR / "contact_pca_coverage_by_run.csv"

OUT_PNG = OUT_DIR / "Figure5E_robust_contact_PCA_coverage.png"
OUT_PDF = OUT_DIR / "Figure5E_robust_contact_PCA_coverage.pdf"
OUT_SVG = OUT_DIR / "Figure5E_robust_contact_PCA_coverage.svg"
OUT_SUMMARY = OUT_DIR / "Figure5E_robust_contact_PCA_summary.csv"

SPACE_NAME = "PC1-PC2"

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

EXPECTED_RUNS = {
    run
    for runs in RUNS_BY_STRATEGY.values()
    for run in runs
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


def load_authoritative_pc12_table() -> pd.DataFrame:
    """Read and validate the original PC1-PC2 run-level coverage table."""

    if not INPUT_CSV.is_file():
        raise FileNotFoundError(
            f"Coverage table not found:\n{INPUT_CSV}"
        )

    table = pd.read_csv(INPUT_CSV)

    required_columns = {
        "space",
        "strategy",
        "run",
        "replicate",
        "n_frames",
        "robust_cells",
        "robust_coverage_pct",
    }

    missing_columns = required_columns.difference(table.columns)

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    table = table.loc[
        table["space"].astype(str).str.strip() == SPACE_NAME
    ].copy()

    table = table.loc[
        table["run"].astype(str).isin(EXPECTED_RUNS)
    ].copy()

    if table.empty:
        raise ValueError(
            f"No rows remained after selecting space == {SPACE_NAME!r}."
        )

    duplicated_runs = table.loc[
        table["run"].duplicated(keep=False),
        "run",
    ].astype(str).unique()

    if len(duplicated_runs) > 0:
        raise ValueError(
            "Duplicate PC1-PC2 rows were found for these runs:\n"
            + "\n".join(sorted(duplicated_runs))
        )

    missing_runs = sorted(
        EXPECTED_RUNS.difference(
            set(table["run"].astype(str))
        )
    )

    if missing_runs:
        raise ValueError(
            "The following expected runs are missing:\n"
            + "\n".join(missing_runs)
        )

    for strategy, expected_strategy_runs in RUNS_BY_STRATEGY.items():
        selected = table.loc[
            table["strategy"] == strategy,
            "run",
        ].astype(str)

        if set(selected) != set(expected_strategy_runs):
            raise ValueError(
                f"Run membership is inconsistent for {strategy}."
            )

    table["strategy"] = pd.Categorical(
        table["strategy"],
        categories=STRATEGY_ORDER,
        ordered=True,
    )

    table = table.sort_values(
        ["strategy", "replicate"]
    ).reset_index(drop=True)

    counts = table.groupby(
        "strategy",
        observed=True,
    )["run"].nunique()

    for strategy in STRATEGY_ORDER:
        if int(counts.get(strategy, 0)) != 3:
            raise ValueError(
                f"{strategy} does not contain exactly 3 independent runs."
            )

    return table


def make_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Calculate mean and sample SD from the three independent runs."""

    summary = (
        table.groupby(
            "strategy",
            observed=True,
            sort=False,
        )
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
        )
        .reindex(STRATEGY_ORDER)
        .reset_index()
    )

    return summary


def draw_figure(
    table: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    """Draw one point per independent run with mean ± sample SD."""

    fig, ax = plt.subplots(figsize=FIGSIZE)

    x_positions = np.arange(
        len(STRATEGY_ORDER),
        dtype=float,
    )

    default_colors = plt.rcParams[
        "axes.prop_cycle"
    ].by_key()["color"]

    for index, strategy in enumerate(STRATEGY_ORDER):
        selected = (
            table.loc[table["strategy"] == strategy]
            .sort_values("replicate")
            .reset_index(drop=True)
        )

        y_values = selected[
            "robust_coverage_pct"
        ].to_numpy(dtype=float)

        if len(y_values) != 3:
            raise ValueError(
                f"{strategy} produced {len(y_values)} points instead of 3."
            )

        point_x = (
            np.full(3, x_positions[index])
            + JITTER
        )

        color = default_colors[index]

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
            x_positions[index],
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
            x_positions[index] - MEAN_LINE_HALF_WIDTH,
            x_positions[index] + MEAN_LINE_HALF_WIDTH,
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

    all_values = table[
        "robust_coverage_pct"
    ].to_numpy(dtype=float)

    upper_limit = max(
        25.0,
        np.ceil(
            (float(np.nanmax(all_values)) + 1.0) / 5.0
        ) * 5.0,
    )

    ax.set_ylim(0.0, upper_limit)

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

    table = load_authoritative_pc12_table()
    summary = make_summary(table)

    summary.to_csv(
        OUT_SUMMARY,
        index=False,
    )

    print("Authoritative PC1-PC2 values:")
    print(
        table[
            [
                "strategy",
                "run",
                "robust_cells",
                "robust_coverage_pct",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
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

    draw_figure(
        table=table,
        summary=summary,
    )

    print("\nFigure 5E completed successfully.")
    print(f"PNG: {OUT_PNG}")
    print(f"PDF: {OUT_PDF}")
    print(f"SVG: {OUT_SVG}")
    print(f"Summary: {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
