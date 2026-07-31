#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Figure S7: complete spatial distribution of the 32 Random-excluded,
replicate-supported baseline-sparse gating cells.

The figure displays every fixed-grid cell that satisfies:

    eligible_baseline_sparse == True
    Random support < 2 replicates
    at least one directed strategy support >= 2 replicates

Each cell is assigned to one mutually exclusive exact-intersection class:

    MSM–RMSD only
    AL+RL only
    Deep Adaptive only
    MSM–RMSD + AL+RL only
    AL+RL + Deep Adaptive only
    All three

The script reads the authoritative Figure 6C cell table, overlays the shared
baseline free-energy contours when available, marks the four representative
cells selected for structural analysis, and exports a numbered audit table.

Inputs
------
1. Exact cell table:
   /mnt/d/cypx/paper/figure6C_intelligent_overlap_fullmouth/
       Figure6C_intersection_cells_fullmouth.csv

2. Optional representative-cell table:
   /mnt/d/cypx/paper/figure6D_representative_rare_states_fullmouth/
       Figure6D_selected_states_fullmouth.csv

3. Optional shared baseline FEL:
   /mnt/d/cypx/paper/figure2_fixed_grid_occupancy_fel/baseline/
       Shared_baseline_FEL.npz

Outputs
-------
/mnt/d/cypx/figure/FigureS7_random_excluded_cells/

    FigureS7_all_random_excluded_cells.png
    FigureS7_all_random_excluded_cells.pdf
    FigureS7_all_random_excluded_cells.svg
    FigureS7_all_random_excluded_cells.csv
    FigureS7_all_random_excluded_cells_summary.txt

Run
---
cd /mnt/d/cypx
python3 make_figureS7_all_random_excluded_cells.py

Optional custom paths
---------------------
python3 make_figureS7_all_random_excluded_cells.py \
    --root /mnt/d/cypx \
    --out-dir /mnt/d/cypx/figure/FigureS7_random_excluded_cells
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle


# =============================================================================
# Grid and discovery definitions
# =============================================================================

X_MIN = 24.0
X_MAX = 34.0
Y_MIN = 21.0
Y_MAX = 29.0

N_X = 18
N_Y = 18

RANDOM_SUPPORT_MAX_EXCLUSIVE = 2
DIRECTED_SUPPORT_MIN = 2

EXPECTED_TOTAL_CELLS = 32

MEMBER_COLUMNS = {
    "MSM–RMSD": "msm_rmsd_member",
    "AL+RL": "al_rl_member",
    "Deep Adaptive": "deep_adaptive_member",
}

SUPPORT_COLUMNS = {
    "Random": "random_support_replicates",
    "MSM–RMSD": "msm_rmsd_support_replicates",
    "AL+RL": "al_rl_support_replicates",
    "Deep Adaptive": "deep_adaptive_support_replicates",
}

MEMBERSHIP_TO_CATEGORY = {
    (True, False, False): "MSM–RMSD only",
    (False, True, False): "AL+RL only",
    (False, False, True): "Deep Adaptive only",
    (True, True, False): "MSM–RMSD + AL+RL only",
    (False, True, True): "AL+RL + Deep Adaptive only",
    (True, True, True): "All three",
}

CATEGORY_ORDER = [
    "MSM–RMSD only",
    "AL+RL only",
    "Deep Adaptive only",
    "MSM–RMSD + AL+RL only",
    "AL+RL + Deep Adaptive only",
    "All three",
]

EXPECTED_CATEGORY_COUNTS = {
    "MSM–RMSD only": 9,
    "AL+RL only": 1,
    "Deep Adaptive only": 8,
    "MSM–RMSD + AL+RL only": 11,
    "AL+RL + Deep Adaptive only": 1,
    "All three": 2,
}

CATEGORY_COLORS = {
    "MSM–RMSD only": "#F28E2B",
    "AL+RL only": "#59A14F",
    "Deep Adaptive only": "#E15759",
    "MSM–RMSD + AL+RL only": "#AD9133",
    "AL+RL + Deep Adaptive only": "#92717C",
    "All three": "#4C4C4C",
}

CATEGORY_LEGEND_LABELS = {
    "MSM–RMSD only": "MSM–RMSD only",
    "AL+RL only": "AL+RL only",
    "Deep Adaptive only": "Deep Adaptive only",
    "MSM–RMSD + AL+RL only": "MSM–RMSD + AL+RL",
    "AL+RL + Deep Adaptive only": "AL+RL + Deep Adaptive",
    "All three": "All three",
}

# Representative-category labels used in Figure6D_selected_states_fullmouth.csv.
REPRESENTATIVE_CATEGORY_MAP = {
    "MSM–RMSD-specific": "MSM–RMSD only",
    "AL+RL-specific": "AL+RL only",
    "Deep-Adaptive-specific": "Deep Adaptive only",
    "Shared by all three": "All three",
}

# Fallback representative cells, used only if the Figure 6D table is absent.
FALLBACK_REPRESENTATIVES = {
    "MSM–RMSD only": (4, 2),
    "AL+RL only": (12, 15),
    "Deep Adaptive only": (14, 10),
    "All three": (13, 11),
}


# =============================================================================
# Plot settings
# =============================================================================

SHOW_CELL_IDS = True
SHOW_REPRESENTATIVE_STARS = True
SHOW_BASELINE_CONTOURS = True

BASELINE_CONTOUR_LEVELS = [2.0, 4.0, 6.0, 8.0]
BASELINE_CONTOUR_COLOR = "#6E6E6E"
BASELINE_CONTOUR_WIDTH = 1.15
BASELINE_CONTOUR_ALPHA = 0.90

GRID_COLOR = "#D9D9D9"
GRID_LINEWIDTH = 0.45
CELL_EDGE_COLOR = "#222222"
CELL_EDGE_WIDTH = 0.85
CELL_ALPHA = 0.92

CELL_ID_FONTSIZE = 7.2
CELL_ID_COLOR = "white"
CELL_ID_DARK_COLOR = "#202020"

AXIS_LABEL_FONTSIZE = 15
TICK_FONTSIZE = 11.5
LEGEND_FONTSIZE = 10.5

FIGSIZE = (12.4, 8.7)
PNG_DPI = 600

plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": AXIS_LABEL_FONTSIZE,
    "xtick.labelsize": TICK_FONTSIZE,
    "ytick.labelsize": TICK_FONTSIZE,
    "axes.linewidth": 1.1,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


# =============================================================================
# CLI
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot all 32 Random-excluded replicate-supported "
            "baseline-sparse cells in the CypX gating space."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/mnt/d/cypx"),
        help="Project root. Default: /mnt/d/cypx",
    )
    parser.add_argument(
        "--cells-csv",
        type=Path,
        default=None,
        help=(
            "Figure 6C exact-cell table. Default: "
            "ROOT/paper/figure6C_intelligent_overlap_fullmouth/"
            "Figure6C_intersection_cells_fullmouth.csv"
        ),
    )
    parser.add_argument(
        "--selected-csv",
        type=Path,
        default=None,
        help=(
            "Optional Figure 6D representative-cell table. Default: "
            "ROOT/paper/figure6D_representative_rare_states_fullmouth/"
            "Figure6D_selected_states_fullmouth.csv"
        ),
    )
    parser.add_argument(
        "--baseline-fel",
        type=Path,
        default=None,
        help=(
            "Optional shared baseline FEL NPZ. Default: "
            "ROOT/paper/figure2_fixed_grid_occupancy_fel/baseline/"
            "Shared_baseline_FEL.npz"
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=(
            "Output directory. Default: "
            "ROOT/figure/FigureS7_random_excluded_cells"
        ),
    )
    parser.add_argument(
        "--no-cell-ids",
        action="store_true",
        help="Do not print numbered cell identifiers inside rectangles.",
    )
    parser.add_argument(
        "--no-stars",
        action="store_true",
        help="Do not mark Figure 6D representative cells.",
    )
    return parser.parse_args()


# =============================================================================
# Generic helpers
# =============================================================================

def parse_bool(value) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    if pd.isna(value):
        return False

    cleaned = str(value).strip().lower()

    if cleaned in {"true", "1", "yes", "y", "t"}:
        return True

    if cleaned in {"false", "0", "no", "n", "f", ""}:
        return False

    raise ValueError(f"Cannot parse Boolean value: {value!r}")


def required_columns() -> set[str]:
    return {
        "x_index",
        "y_index",
        "d_mouth_left_A",
        "d_mouth_right_A",
        "d_mouth_center_A",
        "d_cover_lower_A",
        "d_cover_upper_A",
        "d_cover_center_A",
        "baseline_count",
        "eligible_baseline_sparse",
        *MEMBER_COLUMNS.values(),
        *SUPPORT_COLUMNS.values(),
    }


def validate_columns(dataframe: pd.DataFrame) -> None:
    missing = required_columns().difference(dataframe.columns)

    if missing:
        raise KeyError(
            "The Figure 6C cell table is missing required columns:\n"
            + "\n".join(sorted(missing))
        )


def normalize_cells(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Normalize column types, reapply the final eligibility definition, and classify."""

    validate_columns(dataframe)

    normalized = dataframe.copy()

    integer_columns = [
        "x_index",
        "y_index",
        "baseline_count",
        *SUPPORT_COLUMNS.values(),
    ]

    float_columns = [
        "d_mouth_left_A",
        "d_mouth_right_A",
        "d_mouth_center_A",
        "d_cover_lower_A",
        "d_cover_upper_A",
        "d_cover_center_A",
    ]

    boolean_columns = [
        "eligible_baseline_sparse",
        *MEMBER_COLUMNS.values(),
    ]

    for column in integer_columns:
        normalized[column] = pd.to_numeric(
            normalized[column],
            errors="raise",
        ).astype(int)

    for column in float_columns:
        normalized[column] = pd.to_numeric(
            normalized[column],
            errors="raise",
        ).astype(float)

    for column in boolean_columns:
        normalized[column] = normalized[column].map(parse_bool)

    # Reapply the operational definition rather than trusting row inclusion.
    random_excluded = (
        normalized[SUPPORT_COLUMNS["Random"]]
        < RANDOM_SUPPORT_MAX_EXCLUSIVE
    )

    directed_supported = (
        (
            normalized[SUPPORT_COLUMNS["MSM–RMSD"]]
            >= DIRECTED_SUPPORT_MIN
        )
        | (
            normalized[SUPPORT_COLUMNS["AL+RL"]]
            >= DIRECTED_SUPPORT_MIN
        )
        | (
            normalized[SUPPORT_COLUMNS["Deep Adaptive"]]
            >= DIRECTED_SUPPORT_MIN
        )
    )

    membership_nonempty = (
        normalized[list(MEMBER_COLUMNS.values())]
        .any(axis=1)
    )

    selected = normalized.loc[
        normalized["eligible_baseline_sparse"]
        & random_excluded
        & directed_supported
        & membership_nonempty
    ].copy()

    memberships = []

    for row in selected.itertuples(index=False):
        membership = (
            bool(getattr(row, MEMBER_COLUMNS["MSM–RMSD"])),
            bool(getattr(row, MEMBER_COLUMNS["AL+RL"])),
            bool(getattr(row, MEMBER_COLUMNS["Deep Adaptive"])),
        )

        if membership not in MEMBERSHIP_TO_CATEGORY:
            raise ValueError(
                "Unsupported exact membership pattern found for cell "
                f"x={row.x_index}, y={row.y_index}: {membership}"
            )

        memberships.append(membership)

    selected["membership"] = memberships
    selected["exact_category"] = [
        MEMBERSHIP_TO_CATEGORY[membership]
        for membership in memberships
    ]

    # Stable numbering: bottom-to-top, then left-to-right.
    selected = selected.sort_values(
        by=["y_index", "x_index"],
        kind="stable",
    ).reset_index(drop=True)

    selected.insert(
        0,
        "display_id",
        np.arange(1, len(selected) + 1, dtype=int),
    )

    selected.insert(
        1,
        "cell_id",
        [
            f"x{int(x):02d}_y{int(y):02d}"
            for x, y in zip(
                selected["x_index"],
                selected["y_index"],
            )
        ],
    )

    return selected


def validate_expected_counts(cells: pd.DataFrame) -> Counter:
    counts = Counter(cells["exact_category"])

    if len(cells) != EXPECTED_TOTAL_CELLS:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL_CELLS} Random-excluded cells, "
            f"but found {len(cells)}."
        )

    mismatches = []

    for category in CATEGORY_ORDER:
        observed = int(counts.get(category, 0))
        expected = int(EXPECTED_CATEGORY_COUNTS[category])

        if observed != expected:
            mismatches.append(
                f"{category}: observed {observed}, expected {expected}"
            )

    if mismatches:
        raise ValueError(
            "Exact-intersection counts do not match the final analysis:\n"
            + "\n".join(mismatches)
        )

    return counts


# =============================================================================
# Baseline FEL
# =============================================================================

def load_baseline_fel(path: Path):
    if not path.is_file():
        print(
            "[WARN] Shared baseline FEL was not found. "
            "The figure will be generated without contours:\n"
            f"{path}",
            flush=True,
        )
        return None

    data = np.load(path, allow_pickle=False)

    required = {"X", "Y", "F"}
    if not required.issubset(data.files):
        print(
            "[WARN] Baseline FEL NPZ lacks X, Y, or F. "
            f"Available keys: {data.files}",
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
            "[WARN] Baseline FEL shape is inconsistent with X and Y. "
            f"F shape={free_energy.shape}, X={x_values.size}, Y={y_values.size}",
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


# =============================================================================
# Representative cells
# =============================================================================

def load_representatives(
    selected_csv: Path,
    cells: pd.DataFrame,
) -> dict[str, tuple[int, int]]:
    """Read representative cells or use the final known cell indices as fallback."""

    representatives: dict[str, tuple[int, int]] = {}

    if selected_csv.is_file():
        table = pd.read_csv(selected_csv)

        required = {"category", "x_index", "y_index"}
        missing = required.difference(table.columns)

        if missing:
            print(
                "[WARN] Representative table lacks required columns; "
                "falling back to the final selected indices.",
                flush=True,
            )
        else:
            for row in table.itertuples(index=False):
                source_category = str(row.category)
                exact_category = REPRESENTATIVE_CATEGORY_MAP.get(
                    source_category,
                    source_category,
                )

                if exact_category in CATEGORY_ORDER:
                    representatives[exact_category] = (
                        int(row.x_index),
                        int(row.y_index),
                    )

    if not representatives:
        representatives = dict(FALLBACK_REPRESENTATIVES)

    available = {
        (int(row.x_index), int(row.y_index))
        for row in cells.itertuples(index=False)
    }

    invalid = {
        category: indices
        for category, indices in representatives.items()
        if indices not in available
    }

    if invalid:
        details = "\n".join(
            f"{category}: x={indices[0]}, y={indices[1]}"
            for category, indices in invalid.items()
        )
        raise ValueError(
            "Representative cells are not present in the 32-cell set:\n"
            + details
        )

    return representatives


# =============================================================================
# Figure construction
# =============================================================================

def choose_id_color(category: str) -> str:
    """Use dark text on the lightest fills and white text elsewhere."""

    if category in {
        "AL+RL only",
    }:
        return CELL_ID_DARK_COLOR

    return CELL_ID_COLOR


def draw_grid(axis: plt.Axes) -> None:
    x_edges = np.linspace(X_MIN, X_MAX, N_X + 1)
    y_edges = np.linspace(Y_MIN, Y_MAX, N_Y + 1)

    for x_value in x_edges:
        axis.axvline(
            x_value,
            color=GRID_COLOR,
            linewidth=GRID_LINEWIDTH,
            zorder=0,
        )

    for y_value in y_edges:
        axis.axhline(
            y_value,
            color=GRID_COLOR,
            linewidth=GRID_LINEWIDTH,
            zorder=0,
        )


def make_figure(
    cells: pd.DataFrame,
    counts: Counter,
    representatives: dict[str, tuple[int, int]],
    baseline_fel,
    out_stem: Path,
    show_cell_ids: bool,
    show_stars: bool,
) -> tuple[Path, Path, Path]:
    figure, axis = plt.subplots(
        figsize=FIGSIZE,
        facecolor="white",
    )

    draw_grid(axis)

    # Filled exact-intersection cells.
    for row in cells.itertuples(index=False):
        category = str(row.exact_category)

        rectangle = Rectangle(
            (
                float(row.d_mouth_left_A),
                float(row.d_cover_lower_A),
            ),
            width=(
                float(row.d_mouth_right_A)
                - float(row.d_mouth_left_A)
            ),
            height=(
                float(row.d_cover_upper_A)
                - float(row.d_cover_lower_A)
            ),
            facecolor=CATEGORY_COLORS[category],
            edgecolor=CELL_EDGE_COLOR,
            linewidth=CELL_EDGE_WIDTH,
            alpha=CELL_ALPHA,
            zorder=3,
        )
        axis.add_patch(rectangle)

        if show_cell_ids:
            axis.text(
                float(row.d_mouth_center_A),
                float(row.d_cover_center_A),
                str(int(row.display_id)),
                ha="center",
                va="center",
                fontsize=CELL_ID_FONTSIZE,
                fontweight="bold",
                color=choose_id_color(category),
                zorder=5,
            )

    # Shared baseline FEL contours.
    contour_handle = None

    if SHOW_BASELINE_CONTOURS and baseline_fel is not None:
        x_mesh, y_mesh, energy = baseline_fel

        axis.contour(
            x_mesh,
            y_mesh,
            energy,
            levels=BASELINE_CONTOUR_LEVELS,
            colors=BASELINE_CONTOUR_COLOR,
            linewidths=BASELINE_CONTOUR_WIDTH,
            linestyles="--",
            alpha=BASELINE_CONTOUR_ALPHA,
            zorder=6,
        )

        contour_handle = Line2D(
            [0],
            [0],
            color=BASELINE_CONTOUR_COLOR,
            linestyle="--",
            linewidth=BASELINE_CONTOUR_WIDTH,
            label="Shared baseline FEL contours",
        )

    # Representative cells.
    representative_handle = None

    if show_stars:
        lookup = {
            (int(row.x_index), int(row.y_index)): row
            for row in cells.itertuples(index=False)
        }

        for category, indices in representatives.items():
            row = lookup[indices]

            axis.scatter(
                [float(row.d_mouth_center_A)],
                [float(row.d_cover_center_A)],
                marker="*",
                s=185,
                facecolor="white",
                edgecolor="black",
                linewidth=1.15,
                zorder=8,
            )

        representative_handle = Line2D(
            [0],
            [0],
            marker="*",
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=1.0,
            markersize=12,
            label="Representative cell",
        )

    axis.set_xlim(X_MIN, X_MAX)
    axis.set_ylim(Y_MIN, Y_MAX)
    axis.set_aspect("equal", adjustable="box")

    axis.set_xlabel(
        r"$d_{\mathrm{mouth}}$ ($\AA$)",
        fontsize=AXIS_LABEL_FONTSIZE,
    )
    axis.set_ylabel(
        r"$d_{\mathrm{cover}}$ ($\AA$)",
        fontsize=AXIS_LABEL_FONTSIZE,
    )

    axis.set_xticks(np.arange(24, 35, 2))
    axis.set_yticks(np.arange(21, 30, 2))
    axis.tick_params(
        direction="out",
        length=5,
        width=1.05,
        labelsize=TICK_FONTSIZE,
    )

    for spine in axis.spines.values():
        spine.set_linewidth(1.1)

    # Legend with exact counts.
    legend_handles = []

    for category in CATEGORY_ORDER:
        count = int(counts.get(category, 0))

        if count == 0:
            continue

        legend_handles.append(
            Patch(
                facecolor=CATEGORY_COLORS[category],
                edgecolor=CELL_EDGE_COLOR,
                linewidth=0.8,
                label=(
                    f"{CATEGORY_LEGEND_LABELS[category]} "
                    f"($n$={count})"
                ),
            )
        )

    if representative_handle is not None:
        legend_handles.append(representative_handle)

    if contour_handle is not None:
        legend_handles.append(contour_handle)

    axis.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(1.025, 1.0),
        borderaxespad=0.0,
        frameon=False,
        fontsize=LEGEND_FONTSIZE,
        handlelength=1.65,
        labelspacing=0.75,
    )

    figure.subplots_adjust(
        left=0.09,
        right=0.76,
        bottom=0.11,
        top=0.97,
    )

    png_path = out_stem.with_suffix(".png")
    pdf_path = out_stem.with_suffix(".pdf")
    svg_path = out_stem.with_suffix(".svg")

    figure.savefig(
        png_path,
        dpi=PNG_DPI,
        bbox_inches="tight",
        facecolor="white",
    )
    figure.savefig(
        pdf_path,
        bbox_inches="tight",
        facecolor="white",
    )
    figure.savefig(
        svg_path,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(figure)

    return png_path, pdf_path, svg_path


# =============================================================================
# Outputs
# =============================================================================

def export_audit_table(
    cells: pd.DataFrame,
    representatives: dict[str, tuple[int, int]],
    output_path: Path,
) -> None:
    representative_indices = set(representatives.values())

    output_columns = [
        "display_id",
        "cell_id",
        "x_index",
        "y_index",
        "d_mouth_left_A",
        "d_mouth_right_A",
        "d_mouth_center_A",
        "d_cover_lower_A",
        "d_cover_upper_A",
        "d_cover_center_A",
        "baseline_count",
        "random_support_replicates",
        "msm_rmsd_support_replicates",
        "al_rl_support_replicates",
        "deep_adaptive_support_replicates",
        "msm_rmsd_member",
        "al_rl_member",
        "deep_adaptive_member",
        "exact_category",
        "representative_cell",
    ]

    output = cells.copy()
    output["representative_cell"] = [
        (
            int(x_index),
            int(y_index),
        ) in representative_indices
        for x_index, y_index in zip(
            output["x_index"],
            output["y_index"],
        )
    ]

    output[output_columns].to_csv(
        output_path,
        index=False,
        encoding="utf-8",
    )


def write_summary(
    cells_csv: Path,
    selected_csv: Path,
    baseline_fel_path: Path,
    outputs: tuple[Path, Path, Path],
    audit_csv: Path,
    summary_path: Path,
    counts: Counter,
    representatives: dict[str, tuple[int, int]],
) -> None:
    lines = [
        "Figure S7 complete Random-excluded cell map",
        "=" * 72,
        "",
        "Operational definition:",
        "  eligible baseline-sparse cell",
        f"  Random support < {RANDOM_SUPPORT_MAX_EXCLUSIVE} replicates",
        (
            "  at least one directed strategy support >= "
            f"{DIRECTED_SUPPORT_MIN} replicates"
        ),
        "",
        f"Total cells: {sum(counts.values())}",
        "",
        "Exact-intersection counts:",
    ]

    for category in CATEGORY_ORDER:
        lines.append(
            f"  {category}: {int(counts.get(category, 0))}"
        )

    lines.extend([
        "",
        "Representative cells:",
    ])

    for category, (x_index, y_index) in representatives.items():
        lines.append(
            f"  {category}: x_index={x_index}, y_index={y_index}"
        )

    lines.extend([
        "",
        f"Input cell table: {cells_csv}",
        f"Representative table: {selected_csv}",
        f"Baseline FEL: {baseline_fel_path}",
        f"Audit CSV: {audit_csv}",
        f"PNG: {outputs[0]}",
        f"PDF: {outputs[1]}",
        f"SVG: {outputs[2]}",
        "",
        "Numbering order:",
        "  bottom-to-top by y_index, then left-to-right by x_index",
    ])

    summary_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    args = parse_args()

    root = args.root.resolve()

    cells_csv = (
        args.cells_csv.resolve()
        if args.cells_csv is not None
        else (
            root
            / "paper"
            / "figure6C_intelligent_overlap_fullmouth"
            / "Figure6C_intersection_cells_fullmouth.csv"
        )
    )

    selected_csv = (
        args.selected_csv.resolve()
        if args.selected_csv is not None
        else (
            root
            / "paper"
            / "figure6D_representative_rare_states_fullmouth"
            / "Figure6D_selected_states_fullmouth.csv"
        )
    )

    baseline_fel_path = (
        args.baseline_fel.resolve()
        if args.baseline_fel is not None
        else (
            root
            / "paper"
            / "figure2_fixed_grid_occupancy_fel"
            / "baseline"
            / "Shared_baseline_FEL.npz"
        )
    )

    out_dir = (
        args.out_dir.resolve()
        if args.out_dir is not None
        else (
            root
            / "figure"
            / "FigureS7_random_excluded_cells"
        )
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    if not cells_csv.is_file():
        raise FileNotFoundError(
            f"Figure 6C exact-cell table was not found:\n{cells_csv}"
        )

    print("Loading exact-intersection cell table...")
    raw_table = pd.read_csv(cells_csv)
    cells = normalize_cells(raw_table)
    counts = validate_expected_counts(cells)

    print(f"Validated Random-excluded cells: {len(cells)}")
    for category in CATEGORY_ORDER:
        print(f"  {category}: {int(counts.get(category, 0))}")

    representatives = load_representatives(
        selected_csv=selected_csv,
        cells=cells,
    )

    baseline_fel = load_baseline_fel(
        baseline_fel_path,
    )

    out_stem = (
        out_dir
        / "FigureS7_all_random_excluded_cells"
    )

    outputs = make_figure(
        cells=cells,
        counts=counts,
        representatives=representatives,
        baseline_fel=baseline_fel,
        out_stem=out_stem,
        show_cell_ids=(
            SHOW_CELL_IDS
            and not args.no_cell_ids
        ),
        show_stars=(
            SHOW_REPRESENTATIVE_STARS
            and not args.no_stars
        ),
    )

    audit_csv = out_stem.with_suffix(".csv")
    export_audit_table(
        cells=cells,
        representatives=representatives,
        output_path=audit_csv,
    )

    summary_path = (
        out_dir
        / "FigureS7_all_random_excluded_cells_summary.txt"
    )

    write_summary(
        cells_csv=cells_csv,
        selected_csv=selected_csv,
        baseline_fel_path=baseline_fel_path,
        outputs=outputs,
        audit_csv=audit_csv,
        summary_path=summary_path,
        counts=counts,
        representatives=representatives,
    )

    print("\nFinished.")
    print(f"PNG: {outputs[0]}")
    print(f"PDF: {outputs[1]}")
    print(f"SVG: {outputs[2]}")
    print(f"CSV: {audit_csv}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
