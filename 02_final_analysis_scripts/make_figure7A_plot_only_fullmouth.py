#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Plot-only Figure 7A script (full-mouth version)

Purpose
-------
This script only redraws Figure 7A from already computed CSV files.
It does NOT recompute RMSD, frame extraction, alignment, or any other
upstream analysis.

Required existing input files
-----------------------------
1) paper/figure7A_all_exact_cells_cell_level_rmsd_fullmouth/Figure7A_cell_level_summary.csv
2) paper/figure7A_all_exact_cells_cell_level_rmsd_fullmouth/Figure7A_baseline_internal_control.csv

Output
------
- Figure7A_all_exact_cells_cell_level_rmsd_fullmouth_plot_only.png
- Figure7A_all_exact_cells_cell_level_rmsd_fullmouth_plot_only.svg
- Figure7A_all_exact_cells_cell_level_rmsd_fullmouth_plot_only.pdf
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# =============================================================================
# Paths
# =============================================================================

ROOT = Path("/mnt/d/cypx")

INDIR = ROOT / "paper" / "figure7A_all_exact_cells_cell_level_rmsd_fullmouth"
OUTDIR = INDIR
OUTDIR.mkdir(parents=True, exist_ok=True)

CELL_SUMMARY_CSV = INDIR / "Figure7A_cell_level_summary.csv"
BASELINE_CONTROL_CSV = INDIR / "Figure7A_baseline_internal_control.csv"

OUTPUT_STEM = OUTDIR / "Figure7A_all_exact_cells_cell_level_rmsd_fullmouth_plot_only"


# =============================================================================
# Figure settings
# =============================================================================

SHOW_TITLE = False
TITLE = "Figure 7A — cell-level structural novelty of exact Figure 6C classes"

FIGSIZE = (11.6, 7.4)
PNG_DPI = 600
RANDOM_SEED = 20260722

CATEGORY_ORDER = [
    "MSM–RMSD only",
    "AL+RL only",
    "Deep Adaptive only",
    "MSM–RMSD + AL+RL only",
    "AL+RL + Deep Adaptive only",
    "All three",
]

CATEGORY_COLORS = {
    "MSM–RMSD only": "#F28E2B",
    "AL+RL only": "#59A14F",
    "Deep Adaptive only": "#E15759",
    "MSM–RMSD + AL+RL only": "#AD9133",
    "AL+RL + Deep Adaptive only": "#92717C",
    "All three": "#4C4C4C",
}

CATEGORY_TICK_LABELS = {
    "MSM–RMSD only": "MSM–RMSD\nonly",
    "AL+RL only": "AL+RL\nonly",
    "Deep Adaptive only": "Deep Adaptive\nonly",
    "MSM–RMSD + AL+RL only": "MSM–RMSD +\nAL+RL only",
    "AL+RL + Deep Adaptive only": "AL+RL +\nDeep Adaptive only",
    "All three": "All three",
}


# =============================================================================
# Helpers
# =============================================================================

def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing input file:\n{path}")
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def parse_bool(value) -> bool:
    text = str(value).strip().lower()
    return text in {"true", "1", "yes", "y"}


def percentile_summary(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("Cannot summarize an empty baseline-control array.")
    return {
        "median": float(np.median(arr)),
        "q1": float(np.percentile(arr, 25)),
        "q3": float(np.percentile(arr, 75)),
        "p95": float(np.percentile(arr, 95)),
    }


def load_cell_rows() -> list[dict]:
    rows = read_csv(CELL_SUMMARY_CSV)
    parsed = []
    for row in rows:
        parsed.append({
            "cell_id": row.get("cell_id", ""),
            "x_index": int(row["x_index"]),
            "y_index": int(row["y_index"]),
            "exact_category": row["exact_category"],
            "n_supporting_strategies": int(row["n_supporting_strategies"]),
            "n_supporting_runs": int(row["n_supporting_runs"]),
            "n_selected_frames": int(row["n_selected_frames"]),
            "cell_median_of_strategy_medians_rmsd_A": float(
                row["cell_median_of_strategy_medians_rmsd_A"]
            ),
            "cell_min_strategy_median_rmsd_A": float(
                row["cell_min_strategy_median_rmsd_A"]
            ),
            "cell_max_strategy_median_rmsd_A": float(
                row["cell_max_strategy_median_rmsd_A"]
            ),
            "figure6d_representative_cell": parse_bool(
                row["figure6d_representative_cell"]
            ),
        })
    return parsed


def load_baseline_summary() -> dict[str, float]:
    rows = read_csv(BASELINE_CONTROL_CSV)
    values = np.asarray(
        [float(r["baseline_internal_nearest_global_ca_rmsd_A"]) for r in rows],
        dtype=float,
    )
    return percentile_summary(values)


# =============================================================================
# Plot
# =============================================================================

def make_figure(
    cell_rows: list[dict],
    baseline_summary: dict[str, float],
) -> tuple[Path, Path, Path]:
    rows_by_category = defaultdict(list)
    for row in cell_rows:
        rows_by_category[row["exact_category"]].append(row)

    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=PNG_DPI)

    # -------------------------------------------------------------------------
    # Baseline reference band + lines
    # -------------------------------------------------------------------------
    ax.axhspan(
        baseline_summary["q1"],
        baseline_summary["q3"],
        color="#BDBDBD",
        alpha=0.22,
        zorder=0,
    )

    ax.axhline(
        baseline_summary["median"],
        color="#666666",
        linestyle="--",
        linewidth=1.4,
        zorder=1,
    )

    ax.axhline(
        baseline_summary["p95"],
        color="#666666",
        linestyle="-.",
        linewidth=1.3,
        zorder=1,
    )

    # -------------------------------------------------------------------------
    # Scatter points + median bars
    # -------------------------------------------------------------------------
    rng = np.random.default_rng(RANDOM_SEED)
    all_values = []

    for ix, category in enumerate(CATEGORY_ORDER):
        category_rows = sorted(
            rows_by_category.get(category, []),
            key=lambda r: (r["x_index"], r["y_index"])
        )

        values = np.asarray(
            [r["cell_median_of_strategy_medians_rmsd_A"] for r in category_rows],
            dtype=float,
        )
        all_values.extend(values.tolist())

        if values.size == 0:
            continue

        jitter = np.asarray([0.0]) if values.size == 1 else rng.uniform(
            -0.16, 0.16, size=values.size
        )
        x = ix + jitter
        color = CATEGORY_COLORS[category]

        representative_mask = np.asarray(
            [r["figure6d_representative_cell"] for r in category_rows],
            dtype=bool,
        )
        regular_mask = ~representative_mask

        if np.any(regular_mask):
            ax.scatter(
                x[regular_mask],
                values[regular_mask],
                s=78,
                facecolor=color,
                edgecolor="black",
                linewidth=0.8,
                alpha=0.88,
                zorder=4,
            )

        if np.any(representative_mask):
            ax.scatter(
                x[representative_mask],
                values[representative_mask],
                marker="*",
                s=340,
                facecolor=color,
                edgecolor="black",
                linewidth=1.15,
                zorder=6,
            )

        if values.size >= 2:
            med = float(np.median(values))
            ax.plot(
                [ix - 0.24, ix + 0.24],
                [med, med],
                color="black",
                linewidth=2.4,
                solid_capstyle="round",
                zorder=5,
            )

    # -------------------------------------------------------------------------
    # Axes labels and ticks
    # -------------------------------------------------------------------------
    xticklabels = []
    for category in CATEGORY_ORDER:
        n_cells = len(rows_by_category.get(category, []))
        xticklabels.append(
            f"{CATEGORY_TICK_LABELS[category]}\n"
            f"$n$={n_cells} cell{'s' if n_cells != 1 else ''}"
        )

    ax.set_xticks(np.arange(len(CATEGORY_ORDER)))
    ax.set_xticklabels(xticklabels)
    ax.set_ylabel(
        "Cell-level median nearest-baseline Cα RMSD\n"
        "after core alignment (Å)",
        fontsize=14,
    )

    if SHOW_TITLE:
        ax.set_title(TITLE, fontsize=16, pad=10)

    # -------------------------------------------------------------------------
    # Closed frame
    # -------------------------------------------------------------------------
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.1)

    ax.tick_params(
        axis="both",
        labelsize=11,
        width=1.0,
        length=5,
        direction="out",
        top=False,
        right=False,
    )

    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.6, alpha=0.30)

    # -------------------------------------------------------------------------
    # Limits and margins
    # Keep the legend INSIDE the plotting frame but avoid overlap with data
    # by explicitly reserving headroom above the highest point.
    # -------------------------------------------------------------------------
    maximum = max(all_values + [baseline_summary["p95"]])
    minimum = min(all_values + [baseline_summary["q1"]])
    spread = maximum - minimum
    padding = max(0.18, 0.12 * spread)

    y_lower = max(0.0, minimum - padding)
    y_upper = maximum + 1.55 * padding   # extra headroom for legend inside frame
    ax.set_ylim(y_lower, y_upper)
    ax.margins(x=0.06)

    # -------------------------------------------------------------------------
    # Legend
    # Put legend INSIDE the frame, high enough not to cover the data.
    # -------------------------------------------------------------------------
    legend_handles = [
        Line2D(
            [0], [0],
            marker="*",
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=1.0,
            markersize=14,
            label="Figure 6D representative cell",
        ),
        Line2D(
            [0], [0],
            color="black",
            linewidth=2.4,
            label="Exact-class median",
        ),
        Line2D(
            [0], [0],
            color="#666666",
            linestyle="--",
            linewidth=1.4,
            label="Baseline internal-control median",
        ),
        Patch(
            facecolor="#BDBDBD",
            edgecolor="none",
            alpha=0.22,
            label="Baseline internal-control IQR",
        ),
        Line2D(
            [0], [0],
            color="#666666",
            linestyle="-.",
            linewidth=1.3,
            label="Baseline internal-control 95th percentile",
        ),
    ]

    legend = ax.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.012, 0.992),   # inside the frame
        borderaxespad=0.0,
        frameon=False,
        fontsize=10.6,
        ncol=2,
        columnspacing=1.5,
        handlelength=2.5,
        handletextpad=0.7,
        labelspacing=0.6,
    )

    # -------------------------------------------------------------------------
    # Layout
    # -------------------------------------------------------------------------
    fig.subplots_adjust(
        left=0.12,
        right=0.985,
        bottom=0.19,
        top=0.96,
    )

    png_path = OUTPUT_STEM.with_suffix(".png")
    svg_path = OUTPUT_STEM.with_suffix(".svg")
    pdf_path = OUTPUT_STEM.with_suffix(".pdf")

    fig.savefig(png_path, dpi=PNG_DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return png_path, svg_path, pdf_path


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    print("[INFO] Plot-only Figure 7A workflow started.")
    print(f"[INFO] Reading cell summary: {CELL_SUMMARY_CSV}")
    print(f"[INFO] Reading baseline control: {BASELINE_CONTROL_CSV}")

    cell_rows = load_cell_rows()
    baseline_summary = load_baseline_summary()

    outputs = make_figure(cell_rows, baseline_summary)

    rows_by_category = defaultdict(list)
    for row in cell_rows:
        rows_by_category[row["exact_category"]].append(row)

    print()
    print("Figure 7A plot-only completed.")
    print("=" * 88)
    print(
        f"Baseline internal control: median={baseline_summary['median']:.4f} Å; "
        f"IQR={baseline_summary['q1']:.4f}–{baseline_summary['q3']:.4f} Å; "
        f"p95={baseline_summary['p95']:.4f} Å"
    )
    for category in CATEGORY_ORDER:
        values = np.asarray(
            [
                r["cell_median_of_strategy_medians_rmsd_A"]
                for r in rows_by_category.get(category, [])
            ],
            dtype=float,
        )
        if values.size:
            print(
                f"{category}: n_cells={values.size}; "
                f"median={np.median(values):.4f} Å; "
                f"range={np.min(values):.4f}–{np.max(values):.4f} Å"
            )

    print()
    print("Outputs:")
    for path in outputs:
        print(path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())