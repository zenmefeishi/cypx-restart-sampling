#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Figure 7C — CAVER-based heme-access tunnel bottleneck analysis for all exact
Figure 6C cells.

Purpose
-------
Figure 7A established that all 32 intelligent-discovery cells are distinct in
the full Cα coordinate space. Figure 7B localized the structural differences
to the mouth and FG-cover gating regions. Figure 7C evaluates whether those
structural changes alter a functional geometric property of the access route:
the bottleneck radius of the widest CAVER tunnel connecting the heme-proximal
starting point to bulk solvent.

For every selected trajectory frame:
    1. repair PBC fragmentation;
    2. align the structure using the same stable Cα core as Figures 7A/7B;
    3. write protein + heme heavy atoms to an aligned PDB snapshot;
    4. run CAVER from the mean aligned heme-Fe position;
    5. select the tunnel with the largest bottleneck radius in that snapshot;
    6. assign 0 Å when CAVER detects no tunnel at the configured probe radius.

Rare-state aggregation follows the same hierarchy as Figures 7A/7B:
    frame -> supporting-run median -> strategy median -> cell median

Thus, every Figure 6C cell contributes one equally weighted point.

Important interpretation
------------------------
The plotted quantity is:
    "widest detected heme-access tunnel bottleneck radius"

It should not be described as a thermodynamic free energy or a direct substrate
transport rate. CAVER is a geometric pathway analysis.

External dependency
-------------------
CAVER 3.0 command-line package and Java are required.

Set CAVER_HOME to the directory containing:
    caver.jar
    lib/

Example:
    export CAVER_HOME=/home/ly/caver_3.0/caver

The script searches:
    $CAVER_HOME/caver.jar
    /home/ly/caver/caver.jar
    /home/ly/caver_3.0/caver/caver.jar
    /opt/caver/caver.jar
    /mnt/d/cypx/caver/caver.jar

Inputs
------
Figure 7A selected frames:
    /mnt/d/cypx/paper/figure7A_all_exact_cells_cell_level_rmsd_fullmouth/
    Figure7A_selected_decorrelated_frames_all_exact_cells.csv

Figure 7A cell metadata:
    /mnt/d/cypx/paper/figure7A_all_exact_cells_cell_level_rmsd_fullmouth/
    Figure7A_cell_level_summary.csv

Figure 7A baseline internal-control query frames:
    /mnt/d/cypx/paper/figure7A_all_exact_cells_cell_level_rmsd_fullmouth/
    Figure7A_baseline_internal_control.csv

Figure 7A aligned baseline cache:
    /mnt/d/cypx/paper/figure7A_all_exact_cells_cell_level_rmsd_fullmouth/
    Figure7A_aligned_baseline_cache_pbc_fixed_fullmouth.npz

Outputs
-------
/mnt/d/cypx/paper/figure7C_caver_bottleneck_all_exact_cells_fullmouth/

    Figure7C_caver_bottleneck_all_exact_cells_fullmouth.png
    Figure7C_caver_bottleneck_all_exact_cells_fullmouth.svg
    Figure7C_caver_bottleneck_all_exact_cells_fullmouth.pdf

    Figure7C_snapshot_mapping.csv
    Figure7C_caver_snapshot_metrics.csv
    Figure7C_frame_level_bottleneck.csv
    Figure7C_run_level_bottleneck.csv
    Figure7C_strategy_level_bottleneck.csv
    Figure7C_cell_level_bottleneck.csv
    Figure7C_baseline_bottleneck_control.csv
    Figure7C_summary_fullmouth.txt

Workflow modes
--------------
Default:
    prepare snapshots if needed -> run CAVER if needed -> parse -> plot

Prepare only:
    python3 make_figure7C_caver_bottleneck_all_exact_cells_fullmouth.py \
        --prepare-only

Run CAVER after preparation:
    python3 make_figure7C_caver_bottleneck_all_exact_cells_fullmouth.py \
        --run-caver-only

Parse existing CAVER output and redraw:
    python3 make_figure7C_caver_bottleneck_all_exact_cells_fullmouth.py \
        --parse-only

Full run
--------
cd /mnt/d/cypx

mkdir -p \
paper/figure7C_caver_bottleneck_all_exact_cells_fullmouth

python3 -m py_compile \
make_figure7C_caver_bottleneck_all_exact_cells_fullmouth.py

CAVER_HOME=/path/to/caver \
python3 -u \
make_figure7C_caver_bottleneck_all_exact_cells_fullmouth.py \
2>&1 | tee \
paper/figure7C_caver_bottleneck_all_exact_cells_fullmouth/run_summary_stdout.txt

Python dependencies
-------------------
numpy, matplotlib, MDAnalysis
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

try:
    import MDAnalysis as mda
    from MDAnalysis.lib.mdamath import make_whole
    from MDAnalysis.lib.distances import minimize_vectors
except ImportError as exc:
    raise SystemExit(
        "ERROR: MDAnalysis is required. Install it with:\n"
        "    pip install MDAnalysis\n"
    ) from exc


# =============================================================================
# Paths
# =============================================================================

ROOT = Path("/mnt/d/cypx")

FIGURE7A_DIR = (
    ROOT
    / "paper"
    / "figure7A_all_exact_cells_cell_level_rmsd_fullmouth"
)

SELECTED_FRAMES_CSV = (
    FIGURE7A_DIR
    / "Figure7A_selected_decorrelated_frames_all_exact_cells.csv"
)

FIGURE7A_CELL_SUMMARY_CSV = (
    FIGURE7A_DIR
    / "Figure7A_cell_level_summary.csv"
)

FIGURE7A_BASELINE_CONTROL_CSV = (
    FIGURE7A_DIR
    / "Figure7A_baseline_internal_control.csv"
)

FIGURE7A_BASELINE_CACHE = (
    FIGURE7A_DIR
    / "Figure7A_aligned_baseline_cache_pbc_fixed_fullmouth.npz"
)

OUTDIR = (
    ROOT
    / "paper"
    / "figure7C_caver_bottleneck_all_exact_cells_fullmouth"
)
OUTDIR.mkdir(parents=True, exist_ok=True)

WORKDIR = OUTDIR / "caver_work"
PDB_INPUT_DIR = WORKDIR / "aligned_pdb_snapshots"
CAVER_CONFIG = WORKDIR / "config.txt"
CAVER_OUTPUT_DIR = WORKDIR / "caver_out"

SNAPSHOT_MAPPING_CSV = OUTDIR / "Figure7C_snapshot_mapping.csv"
CAVER_SNAPSHOT_METRICS_CSV = (
    OUTDIR / "Figure7C_caver_snapshot_metrics.csv"
)

BASELINE_TPR_CANDIDATES = [
    ROOT / "random" / "p0_1us.tpr",
    ROOT / "test1" / "p0_1us.tpr",
    ROOT / "test2_AL_RL" / "p0_1us.tpr",
    ROOT / "test3_Deep_Adaptive" / "p0_1us.tpr",
    ROOT / "p0_1us.tpr",
]

BASELINE_TRAJECTORY_CANDIDATES = [
    ROOT / "random" / "p0_1us.trr",
    ROOT / "random" / "p0_1us.xtc",
    ROOT / "test1" / "p0_1us.trr",
    ROOT / "test1" / "p0_1us.xtc",
    ROOT / "p0_1us.trr",
    ROOT / "p0_1us.xtc",
]


# =============================================================================
# Region, CAVER, and plot parameters
# =============================================================================

MOUTH_RESID_START = 55
MOUTH_RESID_END = 90

COVER_RESID_START = 198
COVER_RESID_END = 203

HEME_RESNAMES = [
    "HEM",
    "HEME",
    "HEC",
    "HEA",
    "HEB",
    "HEM1",
]

CAVER_PROBE_RADIUS_A = 0.9
CAVER_SHELL_RADIUS_A = 3.0
CAVER_SHELL_DEPTH_A = 4.0
CAVER_CLUSTERING_THRESHOLD = 3.5
CAVER_MAX_OUTPUT_CLUSTERS = 999
CAVER_JAVA_MEMORY_MB = 4000
CAVER_BATCH_SIZE = 50
CAVER_MURTAGH_MATRIX_SIZE = 10000
CAVER_SEED = 20260722

SHOW_TITLE = False
TITLE = "Heme-access tunnel bottleneck radii of exact Figure 6C classes"

FIGSIZE = (11.8, 7.5)
PNG_DPI = 600
RANDOM_SEED = 20260722

PREPARATION_VERSION = "figure7C_caver_preparation_v2_heme_pbc_fixed"


# =============================================================================
# Exact categories and colors
# =============================================================================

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
# Matplotlib style
# =============================================================================

plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 14,
    "axes.titlesize": 15,
    "xtick.labelsize": 10.2,
    "ytick.labelsize": 11,
    "axes.linewidth": 1.05,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


# =============================================================================
# Generic helpers
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare aligned PDB snapshots, run CAVER, parse bottleneck "
            "radii, aggregate at cell level, and draw Figure 7C."
        )
    )

    mode = parser.add_mutually_exclusive_group()

    mode.add_argument(
        "--prepare-only",
        action="store_true",
        help="Prepare aligned PDB snapshots and CAVER config, then stop.",
    )

    mode.add_argument(
        "--run-caver-only",
        action="store_true",
        help="Run CAVER using an already prepared snapshot directory.",
    )

    mode.add_argument(
        "--parse-only",
        action="store_true",
        help="Parse existing CAVER output and redraw without preparation.",
    )

    parser.add_argument(
        "--force-prepare",
        action="store_true",
        help="Rebuild aligned PDB snapshots even if a valid cache exists.",
    )

    parser.add_argument(
        "--force-caver",
        action="store_true",
        help="Delete existing CAVER output and rerun CAVER.",
    )

    return parser.parse_args()


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing input CSV:\n{path}")

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError(f"Input CSV contains no rows:\n{path}")

    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows supplied for output:\n{path}")

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def parse_bool(value) -> bool:
    return str(value).strip().lower() in {
        "true",
        "1",
        "yes",
        "y",
        "t",
    }


def first_existing(paths: list[Path]) -> Path:
    for path in paths:
        if path.is_file():
            return path

    raise FileNotFoundError(
        "Could not find any usable file among:\n"
        + "\n".join(str(path) for path in paths)
    )


def percentile_summary(values: np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=float)

    if array.size == 0:
        raise ValueError("Cannot summarize an empty array.")

    return {
        "median": float(np.median(array)),
        "q1": float(np.percentile(array, 25)),
        "q3": float(np.percentile(array, 75)),
        "p95": float(np.percentile(array, 95)),
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
    }


def normalize_header(text: str) -> str:
    return re.sub(
        r"[^a-z0-9]+",
        "",
        str(text).strip().lower(),
    )


def record_signature(
    selected_rows: list[dict],
    baseline_rows: list[dict],
) -> str:
    payload = {
        "version": PREPARATION_VERSION,
        "selected": [
            {
                "cell_id": row["cell_id"],
                "strategy": row["strategy"],
                "run_name": row["run_name"],
                "segment": row["segment"],
                "frame_index": row["frame_index"],
            }
            for row in selected_rows
        ],
        "baseline": [
            {
                "query_baseline_frame": row["query_baseline_frame"],
                "query_baseline_time_ns": row["query_baseline_time_ns"],
            }
            for row in baseline_rows
        ],
    }

    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


# =============================================================================
# Input metadata
# =============================================================================

def load_selected_frame_records() -> list[dict]:
    rows = read_csv(SELECTED_FRAMES_CSV)

    required = {
        "cell_id",
        "x_index",
        "y_index",
        "exact_category",
        "strategy",
        "run_name",
        "segment",
        "frame_index",
        "time_ps",
    }

    missing = required - set(rows[0].keys())

    if missing:
        raise KeyError(
            "Selected-frame CSV is missing required columns: "
            + ", ".join(sorted(missing))
        )

    parsed = []

    for row_index, row in enumerate(rows):
        parsed.append({
            "record_index": row_index,
            "cell_id": row["cell_id"],
            "x_index": int(float(row["x_index"])),
            "y_index": int(float(row["y_index"])),
            "exact_category": row["exact_category"],
            "strategy": row["strategy"],
            "replicate": int(float(row.get("replicate", 0))),
            "run_name": row["run_name"],
            "segment": row["segment"],
            "frame_index": int(float(row["frame_index"])),
            "time_ps": float(row["time_ps"]),
        })

    unknown = sorted({
        row["exact_category"]
        for row in parsed
        if row["exact_category"] not in CATEGORY_ORDER
    })

    if unknown:
        raise ValueError(
            "Unsupported categories in selected-frame table: "
            + ", ".join(unknown)
        )

    print(
        f"[INFO] Loaded {len(parsed)} decorrelated rare-state frames."
    )

    return parsed


def load_cell_metadata() -> list[dict]:
    rows = read_csv(FIGURE7A_CELL_SUMMARY_CSV)
    parsed = []

    for row in rows:
        parsed.append({
            "cell_id": row["cell_id"],
            "x_index": int(float(row["x_index"])),
            "y_index": int(float(row["y_index"])),
            "exact_category": row["exact_category"],
            "figure6d_representative_cell": parse_bool(
                row["figure6d_representative_cell"]
            ),
        })

    if len(parsed) != 32:
        raise ValueError(
            f"Expected 32 Figure 6C cells, found {len(parsed)}."
        )

    return parsed


def load_baseline_control_records() -> list[dict]:
    rows = read_csv(FIGURE7A_BASELINE_CONTROL_CSV)

    required = {
        "query_baseline_frame",
        "query_baseline_time_ns",
    }

    missing = required - set(rows[0].keys())

    if missing:
        raise KeyError(
            "Baseline-control CSV is missing required columns: "
            + ", ".join(sorted(missing))
        )

    parsed = []

    for row_index, row in enumerate(rows):
        parsed.append({
            "baseline_record_index": row_index,
            "query_baseline_frame": int(
                float(row["query_baseline_frame"])
            ),
            "query_baseline_time_ns": float(
                row["query_baseline_time_ns"]
            ),
        })

    print(
        f"[INFO] Loaded {len(parsed)} baseline-control query frames."
    )

    return parsed


# =============================================================================
# Atom masks and alignment
# =============================================================================

def make_core_mask(resids: np.ndarray) -> np.ndarray:
    resids = np.asarray(resids, dtype=int)

    mouth_mask = (
        (resids >= MOUTH_RESID_START)
        & (resids <= MOUTH_RESID_END)
    )

    cover_mask = (
        (resids >= COVER_RESID_START)
        & (resids <= COVER_RESID_END)
    )

    core_mask = ~(mouth_mask | cover_mask)

    if np.count_nonzero(core_mask) < 3:
        raise ValueError(
            "The stable Cα core contains fewer than three atoms."
        )

    return core_mask


def calculate_rigid_transform(
    mobile_core: np.ndarray,
    reference_core: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mobile = np.asarray(mobile_core, dtype=np.float64)
    reference = np.asarray(reference_core, dtype=np.float64)

    if mobile.shape != reference.shape:
        raise ValueError(
            f"Core-coordinate mismatch: {mobile.shape} vs {reference.shape}"
        )

    mobile_center = mobile.mean(axis=0)
    reference_center = reference.mean(axis=0)

    mobile_centered = mobile - mobile_center
    reference_centered = reference - reference_center

    covariance = mobile_centered.T @ reference_centered
    v_matrix, _singular_values, wt_matrix = np.linalg.svd(covariance)

    correction = np.eye(3)
    correction[2, 2] = np.sign(
        np.linalg.det(v_matrix @ wt_matrix)
    )

    rotation = v_matrix @ correction @ wt_matrix

    return rotation, mobile_center, reference_center


def apply_transform(
    coordinates: np.ndarray,
    rotation: np.ndarray,
    mobile_center: np.ndarray,
    reference_center: np.ndarray,
) -> np.ndarray:
    return (
        (np.asarray(coordinates, dtype=np.float64) - mobile_center)
        @ rotation
        + reference_center
    ).astype(np.float32)


def safely_make_whole(atom_group, label: str) -> None:
    try:
        make_whole(atom_group)
    except Exception as exc:
        raise RuntimeError(
            f"PBC make_whole failed for {label}: {exc}"
        ) from exc


def assert_ca_compatibility(
    ca_atoms,
    expected_resnames: np.ndarray,
    expected_count: int,
    label: str,
) -> None:
    observed_names = np.asarray(ca_atoms.resnames, dtype=str)

    if ca_atoms.n_atoms != expected_count:
        raise ValueError(
            f"Cα count mismatch for {label}: "
            f"{ca_atoms.n_atoms} vs {expected_count}"
        )

    if not np.array_equal(
        observed_names,
        expected_resnames,
    ):
        raise ValueError(
            f"Cα residue-name ordering mismatch for {label}"
        )


def select_structure_atoms(universe):
    heme_query = " ".join(HEME_RESNAMES)

    selection = universe.select_atoms(
        f"(protein or resname {heme_query}) and not name H*"
    )

    if selection.n_atoms == 0:
        raise ValueError(
            "Protein/heme heavy-atom selection is empty."
        )

    fe_atoms = universe.select_atoms(
        f"resname {heme_query} and name FE"
    )

    if fe_atoms.n_atoms == 0:
        # Fallback for unusual residue naming.
        fe_atoms = universe.select_atoms("name FE")

    if fe_atoms.n_atoms != 1:
        raise ValueError(
            f"Expected exactly one heme Fe atom, found {fe_atoms.n_atoms}."
        )

    return selection, fe_atoms


# =============================================================================
# Baseline reference
# =============================================================================

def load_baseline_reference() -> dict:
    baseline_tpr = first_existing(BASELINE_TPR_CANDIDATES)
    baseline_trajectory = first_existing(
        BASELINE_TRAJECTORY_CANDIDATES
    )

    universe = mda.Universe(
        str(baseline_tpr),
        str(baseline_trajectory),
    )

    protein_atoms = universe.select_atoms("protein")
    ca_atoms = universe.select_atoms("protein and name CA")

    if ca_atoms.n_atoms == 0:
        raise ValueError(
            "No protein Cα atoms found in baseline trajectory."
        )

    resids = np.asarray(ca_atoms.resids, dtype=int)
    resnames = np.asarray(ca_atoms.resnames, dtype=str)
    core_mask = make_core_mask(resids)

    universe.trajectory[0]
    safely_make_whole(
        protein_atoms,
        "baseline reference frame",
    )

    # Place the reference heme in the nearest periodic image relative to the
    # protein core before defining the common Fe-centered CAVER frame.
    _reference_structure, reference_fe_atoms = select_structure_atoms(
        universe
    )

    place_heme_near_protein_core(
        universe,
        ca_atoms,
        core_mask,
        reference_fe_atoms,
        "baseline reference frame",
    )

    reference_ca = np.asarray(
        ca_atoms.positions,
        dtype=np.float32,
    ).copy()

    reference_fe = np.asarray(
        reference_fe_atoms.positions[0],
        dtype=np.float32,
    ).copy()

    return {
        "tpr": baseline_tpr,
        "trajectory": baseline_trajectory,
        "resids": resids,
        "resnames": resnames,
        "core_mask": core_mask,
        "reference_ca": reference_ca,
        "reference_fe": reference_fe,
    }


# =============================================================================
# File discovery
# =============================================================================

def find_trajectory_file(
    run_name: str,
    segment: str,
) -> Path:
    run_directory = ROOT / run_name

    direct_candidates = [
        run_directory / f"{segment}.xtc",
        run_directory / f"{segment}.trr",
    ]

    for candidate in direct_candidates:
        if candidate.is_file():
            return candidate

    for extension in ["xtc", "trr"]:
        matches = sorted(
            run_directory.rglob(f"{segment}.{extension}")
        )
        if matches:
            return matches[0]

    raise FileNotFoundError(
        f"Could not locate trajectory for {run_name}/{segment}"
    )


def find_topology_file(
    run_name: str,
    segment: str,
) -> Path:
    run_directory = ROOT / run_name

    direct_candidates = [
        run_directory / f"{segment}.tpr",
        run_directory / "p0_1us.tpr",
        run_directory / "topol.tpr",
    ]

    for candidate in direct_candidates:
        if candidate.is_file():
            return candidate

    matches = sorted(run_directory.rglob("*.tpr"))

    if matches:
        return matches[0]

    raise FileNotFoundError(
        f"Could not locate topology for {run_name}/{segment}"
    )


# =============================================================================
# PDB snapshot preparation
# =============================================================================

def place_heme_near_protein_core(
    universe,
    ca_atoms,
    core_mask: np.ndarray,
    fe_atoms,
    label: str,
) -> np.ndarray:
    """
    Translate the complete heme residue by an integer box vector so that the
    heme Fe lies in the nearest periodic image relative to the protein core.

    `make_whole(protein_atoms)` repairs the protein but does not necessarily
    place a separately defined heme residue in the same periodic image. Without
    this correction, the aligned Fe coordinates can differ by whole box lengths,
    producing an invalid common CAVER starting point.

    Returns
    -------
    np.ndarray
        The translation vector applied to all atoms of the heme residue.
    """
    dimensions = np.asarray(
        universe.dimensions,
        dtype=float,
    )

    if dimensions.size < 6 or not np.all(np.isfinite(dimensions[:3])):
        raise RuntimeError(
            f"Missing or invalid periodic box dimensions for {label}."
        )

    if np.any(dimensions[:3] <= 0.0):
        raise RuntimeError(
            f"Non-positive periodic box lengths for {label}: "
            f"{dimensions[:3]}"
        )

    core_center = np.asarray(
        ca_atoms.positions[core_mask],
        dtype=float,
    ).mean(axis=0)

    original_fe = np.asarray(
        fe_atoms.positions[0],
        dtype=float,
    )

    minimum_image_vector = minimize_vectors(
        np.asarray(
            [original_fe - core_center],
            dtype=float,
        ),
        dimensions,
    )[0]

    corrected_fe = core_center + minimum_image_vector
    translation = corrected_fe - original_fe

    heme_atoms = fe_atoms.residues.atoms
    heme_atoms.positions = (
        np.asarray(heme_atoms.positions, dtype=float)
        + translation
    )

    return np.asarray(translation, dtype=float)


def write_transformed_snapshot(
    universe,
    structure_atoms,
    fe_atoms,
    ca_atoms,
    frame_index: int,
    reference_ca: np.ndarray,
    reference_fe: np.ndarray,
    core_mask: np.ndarray,
    output_path: Path,
    label: str,
) -> np.ndarray:
    universe.trajectory[frame_index]

    protein_atoms = universe.select_atoms("protein")

    safely_make_whole(
        protein_atoms,
        f"{label} frame {frame_index}",
    )

    heme_translation = place_heme_near_protein_core(
        universe,
        ca_atoms,
        core_mask,
        fe_atoms,
        f"{label} frame {frame_index}",
    )

    if np.linalg.norm(heme_translation) > 1.0e-6:
        print(
            f"[PBC] Shifted heme by "
            f"({heme_translation[0]:.3f}, "
            f"{heme_translation[1]:.3f}, "
            f"{heme_translation[2]:.3f}) Å for "
            f"{label} frame {frame_index}"
        )

    rotation, mobile_center, reference_center = (
        calculate_rigid_transform(
            ca_atoms.positions[core_mask],
            reference_ca[core_mask],
        )
    )

    transformed_structure = apply_transform(
        structure_atoms.positions,
        rotation,
        mobile_center,
        reference_center,
    )

    transformed_fe = apply_transform(
        fe_atoms.positions,
        rotation,
        mobile_center,
        reference_center,
    )[0]

    # CAVER uses one common Cartesian starting point for all snapshots. After
    # the core rotation, translate the *entire* snapshot so that its heme Fe
    # exactly coincides with the reference Fe. A rigid translation preserves
    # every internal distance, tunnel geometry, bottleneck radius, and the
    # core-aligned orientation, while eliminating residual fixed-start-point
    # uncertainty caused by physical/core-alignment translation differences.
    fe_centering_translation = (
        np.asarray(reference_fe, dtype=np.float64)
        - np.asarray(transformed_fe, dtype=np.float64)
    )

    transformed_structure = (
        np.asarray(transformed_structure, dtype=np.float64)
        + fe_centering_translation
    ).astype(np.float32)

    transformed_fe = (
        np.asarray(transformed_fe, dtype=np.float64)
        + fe_centering_translation
    ).astype(np.float32)

    original_positions = np.asarray(
        structure_atoms.positions,
        dtype=np.float32,
    ).copy()

    structure_atoms.positions = transformed_structure

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with mda.Writer(
        str(output_path),
        multiframe=False,
    ) as writer:
        writer.write(structure_atoms)

    structure_atoms.positions = original_positions

    return np.asarray(
        transformed_fe,
        dtype=float,
    )


def prepare_snapshots(
    selected_rows: list[dict],
    baseline_rows: list[dict],
    baseline_reference: dict,
    force: bool,
) -> tuple[list[dict], np.ndarray]:
    signature = record_signature(
        selected_rows,
        baseline_rows,
    )

    signature_path = WORKDIR / "preparation_signature.txt"

    if (
        not force
        and SNAPSHOT_MAPPING_CSV.is_file()
        and signature_path.is_file()
        and signature_path.read_text(
            encoding="utf-8"
        ).strip()
        == signature
        and PDB_INPUT_DIR.is_dir()
    ):
        mapping = read_csv(SNAPSHOT_MAPPING_CSV)

        expected_files = [
            PDB_INPUT_DIR / row["snapshot_filename"]
            for row in mapping
        ]

        if all(path.is_file() for path in expected_files):
            fe_coordinates = np.asarray(
                [
                    [
                        float(row["aligned_fe_x_A"]),
                        float(row["aligned_fe_y_A"]),
                        float(row["aligned_fe_z_A"]),
                    ]
                    for row in mapping
                ],
                dtype=float,
            )

            print(
                "[INFO] Existing aligned PDB preparation is valid; "
                "skipping extraction."
            )

            return mapping, fe_coordinates

    if PDB_INPUT_DIR.is_dir():
        shutil.rmtree(PDB_INPUT_DIR)

    PDB_INPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    mapping_rows: list[dict] = []
    fe_coordinates: list[np.ndarray] = []

    expected_resnames = baseline_reference["resnames"]
    expected_count = expected_resnames.size
    reference_ca = baseline_reference["reference_ca"]
    reference_fe = baseline_reference["reference_fe"]
    core_mask = baseline_reference["core_mask"]

    # -------------------------------------------------------------------------
    # Rare-state snapshots
    # -------------------------------------------------------------------------
    grouped = defaultdict(list)

    for row_index, row in enumerate(selected_rows):
        grouped[
            (
                row["run_name"],
                row["segment"],
            )
        ].append(
            (
                row_index,
                row,
            )
        )

    rare_counter = 0

    for (
        run_name,
        segment,
    ), items in sorted(grouped.items()):
        topology_path = find_topology_file(
            run_name,
            segment,
        )

        trajectory_path = find_trajectory_file(
            run_name,
            segment,
        )

        universe = mda.Universe(
            str(topology_path),
            str(trajectory_path),
        )

        ca_atoms = universe.select_atoms(
            "protein and name CA"
        )

        assert_ca_compatibility(
            ca_atoms,
            expected_resnames,
            expected_count,
            f"{run_name}/{segment}",
        )

        structure_atoms, fe_atoms = select_structure_atoms(
            universe
        )

        for _row_index, row in sorted(
            items,
            key=lambda item: item[1]["frame_index"],
        ):
            snapshot_filename = (
                f"rare_{rare_counter:06d}.pdb"
            )

            fe_coordinate = write_transformed_snapshot(
                universe,
                structure_atoms,
                fe_atoms,
                ca_atoms,
                row["frame_index"],
                reference_ca,
                reference_fe,
                core_mask,
                PDB_INPUT_DIR / snapshot_filename,
                f"{run_name}/{segment}",
            )

            mapping_rows.append({
                "snapshot_filename": snapshot_filename,
                "snapshot_stem": Path(
                    snapshot_filename
                ).stem,
                "source_type": "rare",
                "cell_id": row["cell_id"],
                "x_index": row["x_index"],
                "y_index": row["y_index"],
                "exact_category": row["exact_category"],
                "strategy": row["strategy"],
                "run_name": row["run_name"],
                "segment": row["segment"],
                "trajectory_frame_index": row["frame_index"],
                "trajectory_time_ps": row["time_ps"],
                "baseline_query_frame": "",
                "baseline_query_time_ns": "",
                "aligned_fe_x_A": float(fe_coordinate[0]),
                "aligned_fe_y_A": float(fe_coordinate[1]),
                "aligned_fe_z_A": float(fe_coordinate[2]),
            })

            fe_coordinates.append(fe_coordinate)
            rare_counter += 1

        print(
            f"[INFO] Prepared {run_name}/{segment}: "
            f"{len(items)} rare-state snapshots."
        )

    # -------------------------------------------------------------------------
    # Baseline-control snapshots
    # -------------------------------------------------------------------------
    baseline_universe = mda.Universe(
        str(baseline_reference["tpr"]),
        str(baseline_reference["trajectory"]),
    )

    baseline_ca = baseline_universe.select_atoms(
        "protein and name CA"
    )

    assert_ca_compatibility(
        baseline_ca,
        expected_resnames,
        expected_count,
        "baseline trajectory",
    )

    baseline_structure, baseline_fe = select_structure_atoms(
        baseline_universe
    )

    for baseline_counter, row in enumerate(baseline_rows):
        snapshot_filename = (
            f"baseline_{baseline_counter:06d}.pdb"
        )

        frame_index = row["query_baseline_frame"]

        fe_coordinate = write_transformed_snapshot(
            baseline_universe,
            baseline_structure,
            baseline_fe,
            baseline_ca,
            frame_index,
            reference_ca,
            reference_fe,
            core_mask,
            PDB_INPUT_DIR / snapshot_filename,
            "baseline",
        )

        mapping_rows.append({
            "snapshot_filename": snapshot_filename,
            "snapshot_stem": Path(
                snapshot_filename
            ).stem,
            "source_type": "baseline",
            "cell_id": "",
            "x_index": "",
            "y_index": "",
            "exact_category": "Baseline internal control",
            "strategy": "Baseline",
            "run_name": "baseline",
            "segment": "p0_1us",
            "trajectory_frame_index": frame_index,
            "trajectory_time_ps": (
                row["query_baseline_time_ns"] * 1000.0
            ),
            "baseline_query_frame": frame_index,
            "baseline_query_time_ns": (
                row["query_baseline_time_ns"]
            ),
            "aligned_fe_x_A": float(fe_coordinate[0]),
            "aligned_fe_y_A": float(fe_coordinate[1]),
            "aligned_fe_z_A": float(fe_coordinate[2]),
        })

        fe_coordinates.append(fe_coordinate)

        if (baseline_counter + 1) % 50 == 0:
            print(
                f"[INFO] Prepared baseline-control snapshots: "
                f"{baseline_counter + 1}/{len(baseline_rows)}"
            )

    write_csv(
        SNAPSHOT_MAPPING_CSV,
        mapping_rows,
    )

    signature_path.write_text(
        signature + "\n",
        encoding="utf-8",
    )

    fe_array = np.asarray(
        fe_coordinates,
        dtype=float,
    )

    return mapping_rows, fe_array


# =============================================================================
# CAVER setup and execution
# =============================================================================

def find_caver_home() -> Path:
    candidates = []

    env_value = os.environ.get("CAVER_HOME")

    if env_value:
        candidates.append(Path(env_value))

    candidates.extend([
        Path("/home/ly/caver"),
        Path("/home/ly/caver_3.0/caver"),
        Path("/home/ly/caver_3.0"),
        Path("/opt/caver"),
        ROOT / "caver",
    ])

    for candidate in candidates:
        if (
            (candidate / "caver.jar").is_file()
            and (candidate / "lib").is_dir()
        ):
            return candidate

    raise FileNotFoundError(
        "CAVER home was not found. Set it explicitly, for example:\n"
        "    export CAVER_HOME=/home/ly/caver_3.0/caver\n"
        "The directory must contain caver.jar and lib/."
    )


def write_caver_config(
    start_coordinate: np.ndarray,
) -> None:
    x, y, z = [
        float(value)
        for value in start_coordinate
    ]

    config_text = f"""# Figure 7C CAVER configuration
# Automatically generated by:
# make_figure7C_caver_bottleneck_all_exact_cells_fullmouth.py

first_frame 1
last_frame 1000000
time_sparsity 1

include *

starting_point_coordinates {x:.6f} {y:.6f} {z:.6f}
starting_point_protection_radius 4

probe_radius {CAVER_PROBE_RADIUS_A:.3f}
shell_radius {CAVER_SHELL_RADIUS_A:.3f}
shell_depth {CAVER_SHELL_DEPTH_A:.3f}

clustering average_link
clustering_threshold {CAVER_CLUSTERING_THRESHOLD:.3f}
murtagh_matrix_size {CAVER_MURTAGH_MATRIX_SIZE}
one_tunnel_in_snapshot cheapest
max_output_clusters {CAVER_MAX_OUTPUT_CLUSTERS}

generate_summary yes
generate_tunnel_characteristics yes
generate_tunnel_profiles no
generate_histograms no
generate_profile_heat_map no
generate_bottleneck_heat_map no
compute_tunnel_residues no
compute_bottleneck_residues no
save_dynamics_visualization no
generate_trajectory no
compute_errors no

seed {CAVER_SEED}
swap yes
"""

    CAVER_CONFIG.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    CAVER_CONFIG.write_text(
        config_text,
        encoding="utf-8",
    )


def natural_snapshot_key(path: Path) -> tuple:
    """
    Sort baseline_0.pdb ... baseline_299.pdb and
    rare_0.pdb ... rare_1133.pdb numerically.
    """
    match = re.match(
        r"^(baseline|rare)_(\d+)$",
        path.stem,
    )

    if match:
        prefix_order = (
            0
            if match.group(1) == "baseline"
            else 1
        )
        return (
            prefix_order,
            int(match.group(2)),
        )

    return (
        2,
        path.name,
    )


def run_caver(
    force: bool,
) -> None:
    """
    Run CAVER in small snapshot batches.

    CAVER's average-link clustering constructs a tunnel-to-tunnel distance
    matrix. Running all 1434 snapshots together can create more than 60,000
    tunnels and exhaust an 8-GB Java heap during the final clustering stage.
    The Figure 7C metric is evaluated per snapshot and does not compare global
    tunnel-cluster identities, so the snapshots are processed in independent
    batches and their tunnel_characteristics.csv tables are concatenated.

    Per-tunnel geometry and bottleneck radii are calculated by CAVER within
    each snapshot exactly as before. Batch-specific cluster numbers are kept
    only as metadata and are not compared across batches.
    """
    characteristics = (
        CAVER_OUTPUT_DIR
        / "analysis"
        / "tunnel_characteristics.csv"
    )

    if characteristics.is_file() and not force:
        print(
            "[INFO] Existing combined CAVER "
            "tunnel_characteristics.csv found; "
            "skipping CAVER execution."
        )
        return

    caver_home = find_caver_home()

    if shutil.which("java") is None:
        raise FileNotFoundError(
            "Java executable was not found in PATH."
        )

    pdb_files = sorted(
        PDB_INPUT_DIR.glob("*.pdb"),
        key=natural_snapshot_key,
    )

    if not pdb_files:
        raise FileNotFoundError(
            "No prepared PDB snapshots were found in:\n"
            f"{PDB_INPUT_DIR}"
        )

    if force and CAVER_OUTPUT_DIR.is_dir():
        shutil.rmtree(CAVER_OUTPUT_DIR)

    batch_root = WORKDIR / "caver_batches"

    if force and batch_root.is_dir():
        shutil.rmtree(batch_root)

    batch_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    CAVER_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    n_batches = math.ceil(
        len(pdb_files) / CAVER_BATCH_SIZE
    )

    print(
        f"[INFO] Running CAVER in {n_batches} batches "
        f"of at most {CAVER_BATCH_SIZE} snapshots."
    )
    print(
        f"[INFO] Java heap per batch: "
        f"{CAVER_JAVA_MEMORY_MB} MB."
    )

    combined_rows: list[dict] = []
    combined_fieldnames: list[str] = []
    command_lines: list[str] = []
    summary_lines: list[str] = []

    for batch_index in range(n_batches):
        start_index = (
            batch_index
            * CAVER_BATCH_SIZE
        )
        end_index = min(
            len(pdb_files),
            start_index
            + CAVER_BATCH_SIZE,
        )

        batch_files = pdb_files[
            start_index:end_index
        ]

        batch_name = (
            f"batch_{batch_index:03d}"
        )
        batch_dir = (
            batch_root
            / batch_name
        )
        batch_pdb_dir = (
            batch_dir
            / "pdb"
        )
        batch_out_dir = (
            batch_dir
            / "out"
        )
        batch_log = (
            batch_dir
            / "caver_stdout_stderr.txt"
        )
        batch_characteristics = (
            batch_out_dir
            / "analysis"
            / "tunnel_characteristics.csv"
        )

        batch_pdb_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Remove stale links/files from an interrupted earlier attempt.
        expected_names = {
            path.name
            for path in batch_files
        }

        for old_path in batch_pdb_dir.iterdir():
            if old_path.name not in expected_names:
                old_path.unlink()

        for source_path in batch_files:
            destination = (
                batch_pdb_dir
                / source_path.name
            )

            if destination.exists() or destination.is_symlink():
                destination.unlink()

            try:
                destination.symlink_to(
                    source_path.resolve()
                )
            except OSError:
                shutil.copy2(
                    source_path,
                    destination,
                )

        if (
            batch_characteristics.is_file()
            and not force
        ):
            print(
                f"[INFO] Reusing {batch_name}: "
                f"{len(batch_files)} snapshots."
            )
        else:
            if batch_out_dir.is_dir():
                shutil.rmtree(
                    batch_out_dir
                )

            command = [
                "java",
                f"-Xmx{CAVER_JAVA_MEMORY_MB}m",
                "-cp",
                str(caver_home / "lib"),
                "-jar",
                str(caver_home / "caver.jar"),
                "-home",
                str(caver_home),
                "-pdb",
                str(batch_pdb_dir),
                "-conf",
                str(CAVER_CONFIG),
                "-out",
                str(batch_out_dir),
            ]

            command_lines.append(
                " ".join(command)
            )

            print(
                f"[INFO] CAVER {batch_name} "
                f"({batch_index + 1}/{n_batches}): "
                f"{len(batch_files)} snapshots "
                f"[{batch_files[0].name} ... "
                f"{batch_files[-1].name}]"
            )

            completed = subprocess.run(
                command,
                cwd=str(batch_dir),
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )

            batch_log.write_text(
                completed.stdout,
                encoding="utf-8",
            )

            if completed.returncode != 0:
                tail = "\n".join(
                    completed.stdout.splitlines()[
                        -100:
                    ]
                )
                print(tail)

                raise RuntimeError(
                    f"CAVER {batch_name} exited "
                    f"with code "
                    f"{completed.returncode}. "
                    f"See:\n{batch_log}"
                )

        if batch_characteristics.is_file():
            batch_rows = read_delimited_table(
                batch_characteristics
            )

            if batch_rows:
                if not combined_fieldnames:
                    combined_fieldnames = list(
                        batch_rows[0].keys()
                    )

                for row in batch_rows:
                    for field in row.keys():
                        if (
                            field
                            not in combined_fieldnames
                        ):
                            combined_fieldnames.append(
                                field
                            )

                combined_rows.extend(
                    batch_rows
                )

            n_rows = len(batch_rows)
        else:
            # A batch containing no detected tunnels may not produce the
            # analysis table. Those snapshots are treated as no-tunnel cases
            # by parse_caver_metrics through the mapping table.
            n_rows = 0

        summary_line = (
            f"{batch_name}\t"
            f"snapshots={len(batch_files)}\t"
            f"reported_tunnel_rows={n_rows}\t"
            f"log={batch_log}"
        )
        summary_lines.append(
            summary_line
        )

        print(
            f"[INFO] Completed {batch_name}: "
            f"{n_rows} reported tunnel rows."
        )

    if not combined_rows:
        raise RuntimeError(
            "CAVER batching completed, but no tunnel rows were "
            "reported in any batch."
        )

    characteristics.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with characteristics.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=combined_fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(
            combined_rows
        )

    command_log = (
        WORKDIR
        / "caver_batch_commands.txt"
    )
    command_log.write_text(
        "\n".join(command_lines)
        + "\n",
        encoding="utf-8",
    )

    batch_summary = (
        WORKDIR
        / "caver_batch_summary.txt"
    )
    batch_summary.write_text(
        "\n".join(summary_lines)
        + "\n",
        encoding="utf-8",
    )

    combined_log = (
        WORKDIR
        / "caver_stdout_stderr.txt"
    )
    combined_log.write_text(
        "CAVER was run in independent batches to avoid "
        "global-clustering memory exhaustion.\n"
        f"Snapshots: {len(pdb_files)}\n"
        f"Batch size: {CAVER_BATCH_SIZE}\n"
        f"Batches: {n_batches}\n"
        f"Combined reported tunnel rows: "
        f"{len(combined_rows)}\n"
        f"Combined table: {characteristics}\n"
        f"Batch summary: {batch_summary}\n",
        encoding="utf-8",
    )

    print()
    print(
        "[INFO] Combined CAVER table written:"
    )
    print(characteristics)
    print(
        f"[INFO] Combined tunnel rows: "
        f"{len(combined_rows)}"
    )


# =============================================================================
# CAVER output parsing
# =============================================================================

def read_delimited_table(path: Path) -> list[dict]:
    text = path.read_text(
        encoding="utf-8-sig",
        errors="replace",
    )

    sample = text[:8192]

    try:
        dialect = csv.Sniffer().sniff(
            sample,
            delimiters=",;\t",
        )
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ","

    with path.open(
        "r",
        encoding="utf-8-sig",
        errors="replace",
        newline="",
    ) as handle:
        rows = list(
            csv.DictReader(
                handle,
                delimiter=delimiter,
            )
        )

    if not rows:
        raise ValueError(
            f"CAVER output table contains no rows:\n{path}"
        )

    return rows


def identify_column(
    fieldnames: list[str],
    candidate_normalized_names: list[str],
) -> str:
    normalized = {
        normalize_header(field): field
        for field in fieldnames
    }

    for candidate in candidate_normalized_names:
        if candidate in normalized:
            return normalized[candidate]

    for normalized_name, original in normalized.items():
        if any(
            candidate in normalized_name
            for candidate in candidate_normalized_names
        ):
            return original

    raise KeyError(
        "Could not identify a required column. Available columns:\n"
        + "\n".join(fieldnames)
    )


def normalize_snapshot_name(value: str) -> str:
    """
    Canonicalize CAVER snapshot identifiers.

    Prepared PDB files are named with zero padding, for example
    ``baseline_000023.pdb`` and ``rare_000760.pdb``. CAVER rewrites these
    names in ``tunnel_characteristics.csv`` as ``baseline_23.pdb`` and
    ``rare_760.pdb``. Canonicalizing the numeric suffix prevents a silent
    mismatch that would otherwise classify every snapshot as no-tunnel.
    """
    text = str(value).strip()
    text = Path(text).name
    stem = Path(text).stem

    match = re.fullmatch(r"(baseline|rare)_(\d+)", stem)
    if match:
        return f"{match.group(1)}_{int(match.group(2))}"

    return stem


def parse_float(value) -> float:
    text = str(value).strip().replace(",", ".")

    if text == "":
        return math.nan

    return float(text)


def parse_caver_metrics(
    mapping_rows: list[dict],
) -> list[dict]:
    characteristics = (
        CAVER_OUTPUT_DIR
        / "analysis"
        / "tunnel_characteristics.csv"
    )

    raw_rows = read_delimited_table(
        characteristics
    )

    fieldnames = list(raw_rows[0].keys())

    snapshot_column = identify_column(
        fieldnames,
        ["snapshot"],
    )

    bottleneck_column = identify_column(
        fieldnames,
        [
            "bottleneckradius",
            "bottleneckr",
        ],
    )

    throughput_column = identify_column(
        fieldnames,
        ["throughput"],
    )

    cluster_column = identify_column(
        fieldnames,
        [
            "tunnelcluster",
            "cluster",
        ],
    )

    tunnel_column = identify_column(
        fieldnames,
        ["tunnel"],
    )

    length_column = identify_column(
        fieldnames,
        ["length"],
    )

    curvature_column = identify_column(
        fieldnames,
        ["curvature"],
    )

    rows_by_snapshot = defaultdict(list)

    for row in raw_rows:
        snapshot_stem = normalize_snapshot_name(
            row[snapshot_column]
        )

        rows_by_snapshot[snapshot_stem].append({
            "bottleneck_radius_A": parse_float(
                row[bottleneck_column]
            ),
            "throughput": parse_float(
                row[throughput_column]
            ),
            "tunnel_cluster": row[cluster_column],
            "tunnel_id": row[tunnel_column],
            "length_A": parse_float(
                row[length_column]
            ),
            "curvature": parse_float(
                row[curvature_column]
            ),
        })

    metric_rows = []

    matched_snapshot_count = 0

    for mapping in mapping_rows:
        snapshot_stem = normalize_snapshot_name(
            mapping["snapshot_stem"]
        )
        tunnels = rows_by_snapshot.get(
            snapshot_stem,
            [],
        )

        if tunnels:
            matched_snapshot_count += 1

        finite_tunnels = [
            tunnel
            for tunnel in tunnels
            if np.isfinite(
                tunnel["bottleneck_radius_A"]
            )
        ]

        if finite_tunnels:
            selected = max(
                finite_tunnels,
                key=lambda tunnel: (
                    tunnel["bottleneck_radius_A"],
                    (
                        tunnel["throughput"]
                        if np.isfinite(
                            tunnel["throughput"]
                        )
                        else -math.inf
                    ),
                ),
            )

            metric_rows.append({
                **mapping,
                "tunnel_detected": True,
                "n_reported_tunnels": len(
                    finite_tunnels
                ),
                "widest_bottleneck_radius_A": float(
                    selected[
                        "bottleneck_radius_A"
                    ]
                ),
                "selected_tunnel_throughput": float(
                    selected["throughput"]
                ),
                "selected_tunnel_cluster": selected[
                    "tunnel_cluster"
                ],
                "selected_tunnel_id": selected[
                    "tunnel_id"
                ],
                "selected_tunnel_length_A": float(
                    selected["length_A"]
                ),
                "selected_tunnel_curvature": float(
                    selected["curvature"]
                ),
            })

        else:
            metric_rows.append({
                **mapping,
                "tunnel_detected": False,
                "n_reported_tunnels": 0,
                "widest_bottleneck_radius_A": 0.0,
                "selected_tunnel_throughput": 0.0,
                "selected_tunnel_cluster": "",
                "selected_tunnel_id": "",
                "selected_tunnel_length_A": "",
                "selected_tunnel_curvature": "",
            })

    if raw_rows and matched_snapshot_count == 0:
        raw_examples = sorted(rows_by_snapshot)[:5]
        mapping_examples = [
            normalize_snapshot_name(row["snapshot_stem"])
            for row in mapping_rows[:5]
        ]
        raise RuntimeError(
            "CAVER reported tunnel rows, but none matched the snapshot "
            "mapping. This usually indicates a snapshot-name formatting "
            "mismatch.\n"
            f"CAVER examples: {raw_examples}\n"
            f"Mapping examples: {mapping_examples}"
        )

    print(
        f"[INFO] Matched CAVER tunnels for "
        f"{matched_snapshot_count}/{len(mapping_rows)} snapshots."
    )

    write_csv(
        CAVER_SNAPSHOT_METRICS_CSV,
        metric_rows,
    )

    return metric_rows


# =============================================================================
# Hierarchical aggregation
# =============================================================================

def aggregate_rare_metrics(
    snapshot_metric_rows: list[dict],
    cell_metadata: list[dict],
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    representative_keys = {
        (
            row["x_index"],
            row["y_index"],
        )
        for row in cell_metadata
        if row["figure6d_representative_cell"]
    }

    frame_rows = []

    for row in snapshot_metric_rows:
        if row["source_type"] != "rare":
            continue

        frame_rows.append({
            "cell_id": row["cell_id"],
            "x_index": int(float(row["x_index"])),
            "y_index": int(float(row["y_index"])),
            "exact_category": row["exact_category"],
            "strategy": row["strategy"],
            "run_name": row["run_name"],
            "segment": row["segment"],
            "trajectory_frame_index": int(
                float(row["trajectory_frame_index"])
            ),
            "trajectory_time_ps": float(
                row["trajectory_time_ps"]
            ),
            "tunnel_detected": parse_bool(
                row["tunnel_detected"]
            ),
            "widest_bottleneck_radius_A": float(
                row["widest_bottleneck_radius_A"]
            ),
            "selected_tunnel_throughput": float(
                row["selected_tunnel_throughput"]
            ),
            "n_reported_tunnels": int(
                float(row["n_reported_tunnels"])
            ),
        })

    run_groups = defaultdict(list)

    for row in frame_rows:
        key = (
            row["cell_id"],
            row["x_index"],
            row["y_index"],
            row["exact_category"],
            row["strategy"],
            row["run_name"],
        )

        run_groups[key].append(row)

    run_rows = []

    for key, rows in sorted(run_groups.items()):
        (
            cell_id,
            x_index,
            y_index,
            category,
            strategy,
            run_name,
        ) = key

        radii = np.asarray(
            [
                float(
                    row["widest_bottleneck_radius_A"]
                )
                for row in rows
            ],
            dtype=float,
        )

        throughputs = np.asarray(
            [
                float(
                    row["selected_tunnel_throughput"]
                )
                for row in rows
            ],
            dtype=float,
        )

        detections = np.asarray(
            [
                bool(
                    row["tunnel_detected"]
                )
                for row in rows
            ],
            dtype=bool,
        )

        run_rows.append({
            "cell_id": cell_id,
            "x_index": x_index,
            "y_index": y_index,
            "exact_category": category,
            "strategy": strategy,
            "run_name": run_name,
            "n_selected_frames": len(rows),
            "run_tunnel_detection_fraction": float(
                np.mean(detections)
            ),
            "run_median_widest_bottleneck_radius_A": float(
                np.median(radii)
            ),
            "run_q1_widest_bottleneck_radius_A": float(
                np.percentile(radii, 25)
            ),
            "run_q3_widest_bottleneck_radius_A": float(
                np.percentile(radii, 75)
            ),
            "run_median_selected_throughput": float(
                np.median(throughputs)
            ),
        })

    strategy_groups = defaultdict(list)

    for row in run_rows:
        key = (
            row["cell_id"],
            row["x_index"],
            row["y_index"],
            row["exact_category"],
            row["strategy"],
        )

        strategy_groups[key].append(row)

    strategy_rows = []

    for key, rows in sorted(strategy_groups.items()):
        (
            cell_id,
            x_index,
            y_index,
            category,
            strategy,
        ) = key

        radius_values = np.asarray(
            [
                float(
                    row[
                        "run_median_widest_bottleneck_radius_A"
                    ]
                )
                for row in rows
            ],
            dtype=float,
        )

        detection_values = np.asarray(
            [
                float(
                    row[
                        "run_tunnel_detection_fraction"
                    ]
                )
                for row in rows
            ],
            dtype=float,
        )

        throughput_values = np.asarray(
            [
                float(
                    row[
                        "run_median_selected_throughput"
                    ]
                )
                for row in rows
            ],
            dtype=float,
        )

        strategy_rows.append({
            "cell_id": cell_id,
            "x_index": x_index,
            "y_index": y_index,
            "exact_category": category,
            "strategy": strategy,
            "n_supporting_runs": len(rows),
            "strategy_median_of_run_medians_bottleneck_A": float(
                np.median(radius_values)
            ),
            "strategy_median_detection_fraction": float(
                np.median(detection_values)
            ),
            "strategy_median_throughput": float(
                np.median(throughput_values)
            ),
        })

    cell_groups = defaultdict(list)

    for row in strategy_rows:
        key = (
            row["cell_id"],
            row["x_index"],
            row["y_index"],
            row["exact_category"],
        )

        cell_groups[key].append(row)

    frame_counts = defaultdict(int)
    run_counts = defaultdict(set)

    for row in frame_rows:
        frame_counts[row["cell_id"]] += 1
        run_counts[row["cell_id"]].add(
            (
                row["strategy"],
                row["run_name"],
            )
        )

    cell_rows = []

    for key, rows in sorted(cell_groups.items()):
        (
            cell_id,
            x_index,
            y_index,
            category,
        ) = key

        radius_values = np.asarray(
            [
                float(
                    row[
                        "strategy_median_of_run_medians_bottleneck_A"
                    ]
                )
                for row in rows
            ],
            dtype=float,
        )

        detection_values = np.asarray(
            [
                float(
                    row[
                        "strategy_median_detection_fraction"
                    ]
                )
                for row in rows
            ],
            dtype=float,
        )

        throughput_values = np.asarray(
            [
                float(
                    row[
                        "strategy_median_throughput"
                    ]
                )
                for row in rows
            ],
            dtype=float,
        )

        cell_rows.append({
            "cell_id": cell_id,
            "x_index": x_index,
            "y_index": y_index,
            "exact_category": category,
            "n_supporting_strategies": len(rows),
            "n_supporting_runs": len(
                run_counts[cell_id]
            ),
            "n_selected_frames": frame_counts[cell_id],
            "cell_median_widest_bottleneck_radius_A": float(
                np.median(radius_values)
            ),
            "cell_median_tunnel_detection_fraction": float(
                np.median(detection_values)
            ),
            "cell_median_selected_throughput": float(
                np.median(throughput_values)
            ),
            "cell_min_strategy_bottleneck_A": float(
                np.min(radius_values)
            ),
            "cell_max_strategy_bottleneck_A": float(
                np.max(radius_values)
            ),
            "figure6d_representative_cell": (
                (
                    int(x_index),
                    int(y_index),
                )
                in representative_keys
            ),
        })

    return (
        frame_rows,
        run_rows,
        strategy_rows,
        cell_rows,
    )


def build_baseline_rows(
    snapshot_metric_rows: list[dict],
) -> list[dict]:
    rows = []

    for row in snapshot_metric_rows:
        if row["source_type"] != "baseline":
            continue

        rows.append({
            "baseline_query_frame": int(
                float(row["baseline_query_frame"])
            ),
            "baseline_query_time_ns": float(
                row["baseline_query_time_ns"]
            ),
            "tunnel_detected": parse_bool(
                row["tunnel_detected"]
            ),
            "widest_bottleneck_radius_A": float(
                row["widest_bottleneck_radius_A"]
            ),
            "selected_tunnel_throughput": float(
                row["selected_tunnel_throughput"]
            ),
            "n_reported_tunnels": int(
                float(row["n_reported_tunnels"])
            ),
        })

    return rows


# =============================================================================
# Plot
# =============================================================================

def make_figure(
    cell_rows: list[dict],
    baseline_summary: dict[str, float],
) -> tuple[Path, Path, Path]:
    rows_by_category = defaultdict(list)

    for row in cell_rows:
        rows_by_category[
            row["exact_category"]
        ].append(row)

    figure, axis = plt.subplots(
        figsize=FIGSIZE,
        dpi=PNG_DPI,
    )

    axis.axhspan(
        baseline_summary["q1"],
        baseline_summary["q3"],
        color="#BDBDBD",
        alpha=0.22,
        zorder=0,
    )

    axis.axhline(
        baseline_summary["median"],
        color="#666666",
        linestyle="--",
        linewidth=1.35,
        zorder=1,
    )

    axis.axhline(
        baseline_summary["p95"],
        color="#666666",
        linestyle="-.",
        linewidth=1.25,
        zorder=1,
    )

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    all_values = []

    for category_index, category in enumerate(
        CATEGORY_ORDER
    ):
        category_rows = sorted(
            rows_by_category.get(
                category,
                [],
            ),
            key=lambda row: (
                row["x_index"],
                row["y_index"],
            ),
        )

        values = np.asarray(
            [
                float(
                    row[
                        "cell_median_widest_bottleneck_radius_A"
                    ]
                )
                for row in category_rows
            ],
            dtype=float,
        )

        all_values.extend(
            values.tolist()
        )

        if values.size == 0:
            continue

        if values.size == 1:
            jitter = np.zeros(
                1,
                dtype=float,
            )
        else:
            jitter = rng.uniform(
                -0.16,
                0.16,
                size=values.size,
            )

        x_values = category_index + jitter
        color = CATEGORY_COLORS[
            category
        ]

        representative_mask = np.asarray(
            [
                bool(
                    row[
                        "figure6d_representative_cell"
                    ]
                )
                for row in category_rows
            ],
            dtype=bool,
        )

        regular_mask = ~representative_mask

        if np.any(regular_mask):
            axis.scatter(
                x_values[regular_mask],
                values[regular_mask],
                s=78,
                facecolor=color,
                edgecolor="black",
                linewidth=0.8,
                alpha=0.88,
                zorder=4,
            )

        if np.any(representative_mask):
            axis.scatter(
                x_values[representative_mask],
                values[representative_mask],
                marker="*",
                s=340,
                facecolor=color,
                edgecolor="black",
                linewidth=1.15,
                zorder=6,
            )

        if values.size >= 2:
            category_median = float(
                np.median(values)
            )

            axis.plot(
                [
                    category_index - 0.24,
                    category_index + 0.24,
                ],
                [
                    category_median,
                    category_median,
                ],
                color="black",
                linewidth=2.4,
                solid_capstyle="round",
                zorder=5,
            )

    x_labels = []

    for category in CATEGORY_ORDER:
        n_cells = len(
            rows_by_category.get(
                category,
                [],
            )
        )

        x_labels.append(
            f"{CATEGORY_TICK_LABELS[category]}\n"
            f"$n$={n_cells} "
            f"cell{'s' if n_cells != 1 else ''}"
        )

    axis.set_xticks(
        np.arange(
            len(CATEGORY_ORDER)
        )
    )

    axis.set_xticklabels(
        x_labels
    )

    axis.set_ylabel(
        "Cell-level median widest heme-access tunnel\n"
        "bottleneck radius (Å)"
    )

    if SHOW_TITLE:
        axis.set_title(
            TITLE,
            pad=10,
        )

    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.1)

    axis.tick_params(
        direction="out",
        top=False,
        right=False,
    )

    axis.set_axisbelow(True)

    axis.yaxis.grid(
        True,
        linestyle="--",
        linewidth=0.6,
        alpha=0.30,
    )

    maximum = max(
        all_values
        + [
            baseline_summary["p95"],
            CAVER_PROBE_RADIUS_A,
        ]
    )

    minimum = min(
        all_values
        + [
            baseline_summary["q1"],
            0.0,
        ]
    )

    spread = maximum - minimum
    padding = max(
        0.14,
        0.12 * spread,
    )

    y_lower = max(
        0.0,
        minimum - padding,
    )

    y_upper = maximum + 1.60 * padding

    axis.set_ylim(
        y_lower,
        y_upper,
    )

    axis.margins(
        x=0.06
    )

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
            linewidth=1.35,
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
            linewidth=1.25,
            label="Baseline internal-control 95th percentile",
        ),
    ]

    axis.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(
            0.012,
            0.992,
        ),
        borderaxespad=0.0,
        frameon=False,
        fontsize=10.4,
        ncol=2,
        columnspacing=1.5,
        handlelength=2.5,
        handletextpad=0.7,
        labelspacing=0.58,
    )

    figure.subplots_adjust(
        left=0.12,
        right=0.985,
        bottom=0.19,
        top=0.96,
    )

    output_stem = (
        OUTDIR
        / "Figure7C_caver_bottleneck_all_exact_cells_fullmouth"
    )

    output_paths = (
        output_stem.with_suffix(".png"),
        output_stem.with_suffix(".svg"),
        output_stem.with_suffix(".pdf"),
    )

    figure.savefig(
        output_paths[0],
        dpi=PNG_DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    figure.savefig(
        output_paths[1],
        bbox_inches="tight",
        facecolor="white",
    )

    figure.savefig(
        output_paths[2],
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(figure)

    return output_paths


# =============================================================================
# Summary report
# =============================================================================

def write_summary_report(
    frame_rows: list[dict],
    run_rows: list[dict],
    strategy_rows: list[dict],
    cell_rows: list[dict],
    baseline_rows: list[dict],
    baseline_summary: dict[str, float],
    fe_coordinates: np.ndarray,
    output_paths: tuple[Path, Path, Path],
) -> Path:
    rows_by_category = defaultdict(list)

    for row in cell_rows:
        rows_by_category[
            row["exact_category"]
        ].append(row)

    baseline_detection_fraction = float(
        np.mean(
            [
                bool(row["tunnel_detected"])
                for row in baseline_rows
            ]
        )
    )

    rare_detection_fraction = float(
        np.mean(
            [
                bool(row["tunnel_detected"])
                for row in frame_rows
            ]
        )
    )

    cells_above_baseline_p95 = sum(
        float(
            row[
                "cell_median_widest_bottleneck_radius_A"
            ]
        )
        > baseline_summary["p95"]
        for row in cell_rows
    )

    fe_mean = np.mean(
        fe_coordinates,
        axis=0,
    )

    fe_std = np.std(
        fe_coordinates,
        axis=0,
    )

    lines = [
        (
            "Figure 7C — CAVER heme-access bottleneck analysis "
            "of all exact Figure 6C cells"
        ),
        "=" * 100,
        "",
        "Metric:",
        (
            "  widest bottleneck radius among all CAVER tunnels "
            "reported for each snapshot"
        ),
        (
            "  snapshots with no detected tunnel were assigned "
            "a bottleneck radius of 0 Å"
        ),
        "",
        f"CAVER probe radius = {CAVER_PROBE_RADIUS_A:.3f} Å",
        f"CAVER shell radius = {CAVER_SHELL_RADIUS_A:.3f} Å",
        f"CAVER shell depth = {CAVER_SHELL_DEPTH_A:.3f} Å",
        (
            "Mean aligned heme-Fe starting point = "
            f"({fe_mean[0]:.4f}, {fe_mean[1]:.4f}, "
            f"{fe_mean[2]:.4f}) Å"
        ),
        (
            "Aligned heme-Fe coordinate SD = "
            f"({fe_std[0]:.4f}, {fe_std[1]:.4f}, "
            f"{fe_std[2]:.4f}) Å"
        ),
        "",
        "Analysis hierarchy:",
        (
            "  frame bottleneck -> supporting-run median "
            "-> strategy median -> cell median"
        ),
        "",
        f"Rare-state frames analyzed = {len(frame_rows)}",
        f"Supporting run×cell observations = {len(run_rows)}",
        (
            "Supporting strategy×cell observations = "
            f"{len(strategy_rows)}"
        ),
        f"Cell-level observations = {len(cell_rows)}",
        f"Baseline-control snapshots = {len(baseline_rows)}",
        "",
        "Baseline internal control:",
        f"  median = {baseline_summary['median']:.4f} Å",
        (
            f"  IQR = {baseline_summary['q1']:.4f}–"
            f"{baseline_summary['q3']:.4f} Å"
        ),
        f"  95th percentile = {baseline_summary['p95']:.4f} Å",
        (
            f"  tunnel detection fraction = "
            f"{baseline_detection_fraction:.4f}"
        ),
        "",
        (
            f"Overall rare-state tunnel detection fraction = "
            f"{rare_detection_fraction:.4f}"
        ),
        (
            f"Cells above baseline bottleneck p95 = "
            f"{cells_above_baseline_p95}/{len(cell_rows)}"
        ),
        "",
    ]

    for category in CATEGORY_ORDER:
        category_rows = rows_by_category.get(
            category,
            [],
        )

        values = np.asarray(
            [
                float(
                    row[
                        "cell_median_widest_bottleneck_radius_A"
                    ]
                )
                for row in category_rows
            ],
            dtype=float,
        )

        detections = np.asarray(
            [
                float(
                    row[
                        "cell_median_tunnel_detection_fraction"
                    ]
                )
                for row in category_rows
            ],
            dtype=float,
        )

        lines.extend([
            category,
            "-" * len(category),
            f"  n_cells = {len(category_rows)}",
        ])

        if values.size:
            lines.append(
                f"  median cell bottleneck = "
                f"{np.median(values):.4f} Å"
            )

            lines.append(
                f"  bottleneck range = "
                f"{np.min(values):.4f}–"
                f"{np.max(values):.4f} Å"
            )

            lines.append(
                f"  median cell detection fraction = "
                f"{np.median(detections):.4f}"
            )

        lines.append("")

    lines.extend([
        "Figure outputs:",
        *[
            f"  {path}"
            for path in output_paths
        ],
        "",
        "Interpretation note:",
        (
            "  CAVER reports geometric tunnels from the heme-proximal "
            "starting point to bulk solvent."
        ),
        (
            "  A larger bottleneck radius indicates a geometrically wider "
            "detected route, not a direct transport rate."
        ),
        (
            "  Every Figure 6C cell contributes one equally weighted point "
            "after equal run and strategy weighting."
        ),
    ])

    summary_path = OUTDIR / "Figure7C_summary_fullmouth.txt"

    summary_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    return summary_path


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    args = parse_args()

    print(
        "[INFO] Starting Figure 7C CAVER bottleneck workflow."
    )

    selected_rows = load_selected_frame_records()
    cell_metadata = load_cell_metadata()
    baseline_control_rows = load_baseline_control_records()
    baseline_reference = load_baseline_reference()

    mapping_rows = None
    fe_coordinates = None

    if not args.parse_only:
        mapping_rows, fe_coordinates = prepare_snapshots(
            selected_rows,
            baseline_control_rows,
            baseline_reference,
            force=args.force_prepare,
        )

        fe_mean = np.mean(
            fe_coordinates,
            axis=0,
        )

        fe_std = np.std(
            fe_coordinates,
            axis=0,
        )

        print(
            "[INFO] Mean aligned Fe starting point: "
            f"({fe_mean[0]:.4f}, {fe_mean[1]:.4f}, "
            f"{fe_mean[2]:.4f}) Å"
        )

        print(
            "[INFO] Fe coordinate SD: "
            f"({fe_std[0]:.4f}, {fe_std[1]:.4f}, "
            f"{fe_std[2]:.4f}) Å"
        )

        if np.max(fe_std) > 0.05:
            raise RuntimeError(
                "Aligned heme-Fe coordinate SD remains above 0.05 Å after the "
                "heme PBC correction. Do not run CAVER until the alignment "
                "and heme placement are inspected. "
                f"Observed SD = ({fe_std[0]:.4f}, {fe_std[1]:.4f}, "
                f"{fe_std[2]:.4f}) Å."
            )

        if np.max(fe_std) > 0.01:
            print(
                "[WARNING] Aligned heme-Fe coordinate SD is between 1 and "
                "2 Å. Inspect several aligned snapshots before running "
                "CAVER."
            )

        write_caver_config(
            fe_mean
        )

        if args.prepare_only:
            print()
            print("Preparation completed.")
            print(f"PDB snapshots: {PDB_INPUT_DIR}")
            print(f"CAVER config: {CAVER_CONFIG}")
            print(f"Snapshot mapping: {SNAPSHOT_MAPPING_CSV}")
            return 0

    if args.parse_only:
        mapping_rows = read_csv(
            SNAPSHOT_MAPPING_CSV
        )

        fe_coordinates = np.asarray(
            [
                [
                    float(row["aligned_fe_x_A"]),
                    float(row["aligned_fe_y_A"]),
                    float(row["aligned_fe_z_A"]),
                ]
                for row in mapping_rows
            ],
            dtype=float,
        )

    if args.run_caver_only:
        run_caver(
            force=args.force_caver,
        )
        print()
        print(
            "CAVER execution completed. Run with --parse-only "
            "to parse and draw."
        )
        return 0

    if not args.parse_only:
        run_caver(
            force=args.force_caver,
        )

    snapshot_metric_rows = parse_caver_metrics(
        mapping_rows
    )

    (
        frame_rows,
        run_rows,
        strategy_rows,
        cell_rows,
    ) = aggregate_rare_metrics(
        snapshot_metric_rows,
        cell_metadata,
    )

    if len(cell_rows) != 32:
        raise RuntimeError(
            f"Expected 32 cell-level observations, "
            f"found {len(cell_rows)}."
        )

    baseline_rows = build_baseline_rows(
        snapshot_metric_rows
    )

    baseline_values = np.asarray(
        [
            float(
                row[
                    "widest_bottleneck_radius_A"
                ]
            )
            for row in baseline_rows
        ],
        dtype=float,
    )

    baseline_summary = percentile_summary(
        baseline_values
    )

    frame_csv = OUTDIR / "Figure7C_frame_level_bottleneck.csv"
    run_csv = OUTDIR / "Figure7C_run_level_bottleneck.csv"
    strategy_csv = (
        OUTDIR / "Figure7C_strategy_level_bottleneck.csv"
    )
    cell_csv = OUTDIR / "Figure7C_cell_level_bottleneck.csv"
    baseline_csv = (
        OUTDIR / "Figure7C_baseline_bottleneck_control.csv"
    )

    write_csv(
        frame_csv,
        frame_rows,
    )

    write_csv(
        run_csv,
        run_rows,
    )

    write_csv(
        strategy_csv,
        strategy_rows,
    )

    write_csv(
        cell_csv,
        cell_rows,
    )

    write_csv(
        baseline_csv,
        baseline_rows,
    )

    output_paths = make_figure(
        cell_rows,
        baseline_summary,
    )

    summary_path = write_summary_report(
        frame_rows,
        run_rows,
        strategy_rows,
        cell_rows,
        baseline_rows,
        baseline_summary,
        fe_coordinates,
        output_paths,
    )

    baseline_detection_fraction = float(
        np.mean(
            [
                bool(row["tunnel_detected"])
                for row in baseline_rows
            ]
        )
    )

    rare_detection_fraction = float(
        np.mean(
            [
                bool(row["tunnel_detected"])
                for row in frame_rows
            ]
        )
    )

    cells_above_p95 = sum(
        float(
            row[
                "cell_median_widest_bottleneck_radius_A"
            ]
        )
        > baseline_summary["p95"]
        for row in cell_rows
    )

    print()
    print("Figure 7C completed.")
    print("=" * 96)

    print(
        f"Baseline bottleneck: "
        f"median={baseline_summary['median']:.4f} Å; "
        f"IQR={baseline_summary['q1']:.4f}–"
        f"{baseline_summary['q3']:.4f} Å; "
        f"p95={baseline_summary['p95']:.4f} Å"
    )

    print(
        f"Baseline tunnel detection fraction: "
        f"{baseline_detection_fraction:.4f}"
    )

    print(
        f"Rare-state tunnel detection fraction: "
        f"{rare_detection_fraction:.4f}"
    )

    print(
        f"Cells above baseline bottleneck p95: "
        f"{cells_above_p95}/{len(cell_rows)}"
    )

    rows_by_category = defaultdict(list)

    for row in cell_rows:
        rows_by_category[
            row["exact_category"]
        ].append(row)

    print()

    for category in CATEGORY_ORDER:
        category_rows = rows_by_category.get(
            category,
            [],
        )

        values = np.asarray(
            [
                float(
                    row[
                        "cell_median_widest_bottleneck_radius_A"
                    ]
                )
                for row in category_rows
            ],
            dtype=float,
        )

        detections = np.asarray(
            [
                float(
                    row[
                        "cell_median_tunnel_detection_fraction"
                    ]
                )
                for row in category_rows
            ],
            dtype=float,
        )

        if values.size:
            print(
                f"{category}: n_cells={values.size}; "
                f"median bottleneck={np.median(values):.4f} Å; "
                f"median detection fraction="
                f"{np.median(detections):.4f}"
            )

    print()
    print("Outputs:")

    for path in [
        SNAPSHOT_MAPPING_CSV,
        CAVER_SNAPSHOT_METRICS_CSV,
        frame_csv,
        run_csv,
        strategy_csv,
        cell_csv,
        baseline_csv,
        summary_path,
        *output_paths,
        PDB_INPUT_DIR,
        CAVER_CONFIG,
        CAVER_OUTPUT_DIR,
    ]:
        print(path)

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
