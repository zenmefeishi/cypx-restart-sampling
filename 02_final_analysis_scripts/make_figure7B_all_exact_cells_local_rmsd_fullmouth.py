#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Figure 7B — core-aligned local gating-region RMSD for all exact Figure 6C cells.

Scientific purpose
------------------
Figure 7A validates all 32 replicate-supported intelligent-discovery cells in
the full Cα coordinate space. Figure 7B uses exactly the same decorrelated
trajectory frames and the same hierarchical weighting, but asks whether the
structural differences are expressed specifically in the two gating regions:

    mouth:    residues 55–90
    FG cover: residues 198–203

All structures are first aligned using the stable protein Cα core, defined as
all protein Cα atoms excluding the mouth and FG-cover regions. Local RMSDs are
then calculated without refitting either local segment. This preserves the
displacement of each gating region relative to the protein core.

Analysis hierarchy
------------------
    selected decorrelated frames
        -> supporting-run median
        -> equal-weight strategy median
        -> equal-weight cell median

Thus, every Figure 6C grid cell contributes one point to each panel.

Inputs
------
1. Figure 7A selected decorrelated frame table:
   /mnt/d/cypx/paper/figure7A_all_exact_cells_cell_level_rmsd_fullmouth/
       Figure7A_selected_decorrelated_frames_all_exact_cells.csv

2. Figure 7A cell-level summary:
   /mnt/d/cypx/paper/figure7A_all_exact_cells_cell_level_rmsd_fullmouth/
       Figure7A_cell_level_summary.csv

3. Figure 7A PBC-fixed aligned baseline cache, when available:
   /mnt/d/cypx/paper/figure7A_all_exact_cells_cell_level_rmsd_fullmouth/
       Figure7A_aligned_baseline_cache_pbc_fixed_fullmouth.npz

4. Original restart trajectories and TPR files under:
   /mnt/d/cypx/<run_name>/

Outputs
-------
/mnt/d/cypx/paper/figure7B_all_exact_cells_local_rmsd_fullmouth/

    Figure7B_all_exact_cells_local_rmsd_fullmouth.png
    Figure7B_all_exact_cells_local_rmsd_fullmouth.svg
    Figure7B_all_exact_cells_local_rmsd_fullmouth.pdf

    Figure7B_frame_level_local_rmsd.csv
    Figure7B_run_level_local_rmsd.csv
    Figure7B_strategy_level_local_rmsd.csv
    Figure7B_cell_level_local_rmsd.csv
    Figure7B_baseline_internal_control_local_rmsd.csv
    Figure7B_summary_all_exact_cells_fullmouth.txt

    Figure7B_aligned_local_coordinates_cache_fullmouth.npz

Run
---
cd /mnt/d/cypx

python3 -m py_compile \
make_figure7B_all_exact_cells_local_rmsd_fullmouth.py

python3 -u \
make_figure7B_all_exact_cells_local_rmsd_fullmouth.py \
2>&1 | tee \
paper/figure7B_all_exact_cells_local_rmsd_fullmouth/run_summary_stdout.txt

Dependencies
------------
numpy, matplotlib, MDAnalysis

Install MDAnalysis when needed:
    pip install MDAnalysis
"""

from __future__ import annotations

import csv
import hashlib
import json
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

FIGURE7A_BASELINE_CACHE = (
    FIGURE7A_DIR
    / "Figure7A_aligned_baseline_cache_pbc_fixed_fullmouth.npz"
)

OUTDIR = (
    ROOT
    / "paper"
    / "figure7B_all_exact_cells_local_rmsd_fullmouth"
)
OUTDIR.mkdir(parents=True, exist_ok=True)

LOCAL_COORDINATE_CACHE = (
    OUTDIR
    / "Figure7B_aligned_local_coordinates_cache_fullmouth.npz"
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
# Region definitions and analysis parameters
# =============================================================================

MOUTH_RESID_START = 55
MOUTH_RESID_END = 90

COVER_RESID_START = 198
COVER_RESID_END = 203

BASELINE_STRIDE = 1
BASELINE_CONTROL_QUERY_COUNT = 300
BASELINE_CONTROL_MIN_TIME_SEPARATION_PS = 5000.0

PAIRWISE_BATCH_SIZE = 64

SHOW_TITLE = False
TITLE = "Core-aligned local gating-region novelty of all exact Figure 6C cells"

FIGSIZE = (16.0, 7.6)
PNG_DPI = 600
RANDOM_SEED = 20260722

CACHE_VERSION = "figure7B_exact_cells_local_v1"


# =============================================================================
# Exact intersection categories and colors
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
    "axes.labelsize": 13.5,
    "axes.titlesize": 14.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 10.5,
    "axes.linewidth": 1.05,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


# =============================================================================
# Generic helpers
# =============================================================================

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


# =============================================================================
# Input tables
# =============================================================================

def load_selected_frame_records() -> list[dict]:
    rows = read_csv(SELECTED_FRAMES_CSV)
    parsed = []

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
            "d_mouth_A": float(row.get("d_mouth_A", "nan")),
            "d_cover_A": float(row.get("d_cover_A", "nan")),
        })

    unknown = sorted({
        row["exact_category"]
        for row in parsed
        if row["exact_category"] not in CATEGORY_ORDER
    })

    if unknown:
        raise ValueError(
            "Unsupported exact categories in selected-frame table: "
            + ", ".join(unknown)
        )

    print(
        f"[INFO] Loaded {len(parsed)} selected decorrelated frames "
        f"from Figure 7A."
    )

    return parsed


def load_figure7a_cell_rows() -> list[dict]:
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
            f"Expected 32 Figure 6C cells, found {len(parsed)} in:\n"
            f"{FIGURE7A_CELL_SUMMARY_CSV}"
        )

    return parsed


# =============================================================================
# Atom masks, PBC repair, and core alignment
# =============================================================================

def make_alignment_masks(
    resids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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

    if np.count_nonzero(mouth_mask) == 0:
        raise ValueError("The mouth Cα selection is empty.")

    if np.count_nonzero(cover_mask) == 0:
        raise ValueError("The FG-cover Cα selection is empty.")

    if np.count_nonzero(core_mask) < 3:
        raise ValueError(
            "The stable-core Cα selection contains fewer than three atoms."
        )

    return core_mask, mouth_mask, cover_mask


def align_coordinates_to_reference(
    mobile_coordinates: np.ndarray,
    reference_coordinates: np.ndarray,
    core_mask: np.ndarray,
) -> np.ndarray:
    mobile = np.asarray(mobile_coordinates, dtype=np.float64)
    reference = np.asarray(reference_coordinates, dtype=np.float64)

    if mobile.shape != reference.shape:
        raise ValueError(
            f"Coordinate shape mismatch: {mobile.shape} vs {reference.shape}"
        )

    mobile_core = mobile[core_mask]
    reference_core = reference[core_mask]

    mobile_center = mobile_core.mean(axis=0)
    reference_center = reference_core.mean(axis=0)

    mobile_centered = mobile_core - mobile_center
    reference_centered = reference_core - reference_center

    covariance = mobile_centered.T @ reference_centered
    v_matrix, _singular_values, wt_matrix = np.linalg.svd(covariance)

    correction = np.eye(3)
    correction[2, 2] = np.sign(
        np.linalg.det(v_matrix @ wt_matrix)
    )

    rotation = v_matrix @ correction @ wt_matrix

    aligned = (
        (mobile - mobile_center) @ rotation
        + reference_center
    )

    return np.asarray(aligned, dtype=np.float32)


def assert_compatible_ca_atoms(
    ca_atoms,
    expected_resids: np.ndarray,
    expected_resnames: np.ndarray,
    source_label: str,
) -> None:
    observed_resids = np.asarray(ca_atoms.resids, dtype=int)
    observed_resnames = np.asarray(ca_atoms.resnames, dtype=str)

    if observed_resids.size != expected_resids.size:
        raise ValueError(
            f"Cα atom-count mismatch for {source_label}: "
            f"{observed_resids.size} vs {expected_resids.size}"
        )

    if not np.array_equal(observed_resnames, expected_resnames):
        raise ValueError(
            f"Cα residue-name ordering mismatch for {source_label}"
        )

    if not np.array_equal(observed_resids, expected_resids):
        print(
            f"[WARNING] Cα residue numbers differ for {source_label}; "
            "continuing because the Cα count and residue-name order match."
        )


def safely_make_whole(protein_atoms, source_label: str) -> None:
    try:
        make_whole(protein_atoms)
    except Exception as exc:
        raise RuntimeError(
            f"PBC make_whole failed for {source_label}: {exc}"
        ) from exc


# =============================================================================
# Baseline coordinates
# =============================================================================

def load_or_build_baseline_data() -> dict:
    if FIGURE7A_BASELINE_CACHE.is_file():
        print(
            "[INFO] Loading Figure 7A PBC-fixed aligned baseline cache:\n"
            f"{FIGURE7A_BASELINE_CACHE}"
        )

        cached = np.load(
            FIGURE7A_BASELINE_CACHE,
            allow_pickle=False,
        )

        required = {
            "coordinates",
            "frame_indices",
            "times_ps",
            "resids",
            "resnames",
            "reference_coordinates",
        }

        missing = required - set(cached.files)
        if missing:
            raise KeyError(
                "Figure 7A baseline cache is missing keys: "
                + ", ".join(sorted(missing))
            )

        all_coordinates = np.asarray(
            cached["coordinates"],
            dtype=np.float32,
        )

        resids = np.asarray(
            cached["resids"],
            dtype=int,
        )

        resnames = np.asarray(
            cached["resnames"],
            dtype=str,
        )

        core_mask, mouth_mask, cover_mask = make_alignment_masks(resids)

        return {
            "all_coordinates": all_coordinates,
            "mouth_coordinates": all_coordinates[:, mouth_mask, :],
            "cover_coordinates": all_coordinates[:, cover_mask, :],
            "frame_indices": np.asarray(
                cached["frame_indices"],
                dtype=int,
            ),
            "times_ps": np.asarray(
                cached["times_ps"],
                dtype=float,
            ),
            "resids": resids,
            "resnames": resnames,
            "reference_coordinates": np.asarray(
                cached["reference_coordinates"],
                dtype=np.float32,
            ),
            "core_mask": core_mask,
            "mouth_mask": mouth_mask,
            "cover_mask": cover_mask,
        }

    baseline_tpr = first_existing(BASELINE_TPR_CANDIDATES)
    baseline_trajectory = first_existing(
        BASELINE_TRAJECTORY_CANDIDATES
    )

    print(f"[INFO] Baseline TPR: {baseline_tpr}")
    print(f"[INFO] Baseline trajectory: {baseline_trajectory}")

    universe = mda.Universe(
        str(baseline_tpr),
        str(baseline_trajectory),
    )

    protein_atoms = universe.select_atoms("protein")
    ca_atoms = universe.select_atoms("protein and name CA")

    if ca_atoms.n_atoms == 0:
        raise ValueError(
            "No protein Cα atoms were found in the baseline trajectory."
        )

    resids = np.asarray(ca_atoms.resids, dtype=int)
    resnames = np.asarray(ca_atoms.resnames, dtype=str)

    core_mask, mouth_mask, cover_mask = make_alignment_masks(resids)

    universe.trajectory[0]
    safely_make_whole(
        protein_atoms,
        "baseline reference frame",
    )

    reference_coordinates = np.asarray(
        ca_atoms.positions,
        dtype=np.float32,
    ).copy()

    coordinates = []
    frame_indices = []
    times_ps = []

    for trajectory_index, time_step in enumerate(universe.trajectory):
        if trajectory_index % BASELINE_STRIDE != 0:
            continue

        safely_make_whole(
            protein_atoms,
            f"baseline frame {trajectory_index}",
        )

        aligned = align_coordinates_to_reference(
            ca_atoms.positions,
            reference_coordinates,
            core_mask,
        )

        coordinates.append(aligned)
        frame_indices.append(int(time_step.frame))
        times_ps.append(float(time_step.time))

        if len(coordinates) % 1000 == 0:
            print(
                f"[INFO] Aligned baseline frames: {len(coordinates)}"
            )

    all_coordinates = np.asarray(
        coordinates,
        dtype=np.float32,
    )

    return {
        "all_coordinates": all_coordinates,
        "mouth_coordinates": all_coordinates[:, mouth_mask, :],
        "cover_coordinates": all_coordinates[:, cover_mask, :],
        "frame_indices": np.asarray(frame_indices, dtype=int),
        "times_ps": np.asarray(times_ps, dtype=float),
        "resids": resids,
        "resnames": resnames,
        "reference_coordinates": reference_coordinates,
        "core_mask": core_mask,
        "mouth_mask": mouth_mask,
        "cover_mask": cover_mask,
    }


# =============================================================================
# Trajectory/topology discovery
# =============================================================================

def find_trajectory_file(
    run_name: str,
    segment: str,
) -> Path:
    run_directory = ROOT / run_name

    for candidate in [
        run_directory / f"{segment}.xtc",
        run_directory / f"{segment}.trr",
    ]:
        if candidate.is_file():
            return candidate

    for extension in ["xtc", "trr"]:
        matches = sorted(
            run_directory.rglob(
                f"{segment}.{extension}"
            )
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

    for candidate in [
        run_directory / f"{segment}.tpr",
        run_directory / "p0_1us.tpr",
        run_directory / "topol.tpr",
    ]:
        if candidate.is_file():
            return candidate

    matches = sorted(run_directory.rglob("*.tpr"))
    if matches:
        return matches[0]

    raise FileNotFoundError(
        f"Could not locate topology for {run_name}/{segment}"
    )


# =============================================================================
# Selected-frame local coordinate cache
# =============================================================================

def selected_record_signature(
    records: list[dict],
) -> str:
    compact = [
        {
            "cell_id": row["cell_id"],
            "strategy": row["strategy"],
            "run_name": row["run_name"],
            "segment": row["segment"],
            "frame_index": row["frame_index"],
        }
        for row in records
    ]

    payload = json.dumps(
        compact,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(payload).hexdigest()


def load_or_build_selected_local_coordinates(
    records: list[dict],
    baseline_data: dict,
) -> tuple[np.ndarray, np.ndarray]:
    signature = selected_record_signature(records)

    if LOCAL_COORDINATE_CACHE.is_file():
        cached = np.load(
            LOCAL_COORDINATE_CACHE,
            allow_pickle=False,
        )

        cached_signature = str(
            cached["selected_record_signature"].item()
        )

        cached_version = str(
            cached["cache_version"].item()
        )

        if (
            cached_signature == signature
            and cached_version == CACHE_VERSION
        ):
            print(
                "[INFO] Loading aligned local-coordinate cache:\n"
                f"{LOCAL_COORDINATE_CACHE}"
            )

            return (
                np.asarray(
                    cached["mouth_coordinates"],
                    dtype=np.float32,
                ),
                np.asarray(
                    cached["cover_coordinates"],
                    dtype=np.float32,
                ),
            )

    expected_resids = baseline_data["resids"]
    expected_resnames = baseline_data["resnames"]
    reference_coordinates = baseline_data[
        "reference_coordinates"
    ]
    core_mask = baseline_data["core_mask"]
    mouth_mask = baseline_data["mouth_mask"]
    cover_mask = baseline_data["cover_mask"]

    mouth_coordinates: list[np.ndarray | None] = [
        None
    ] * len(records)

    cover_coordinates: list[np.ndarray | None] = [
        None
    ] * len(records)

    grouped_indices = defaultdict(list)

    for index, record in enumerate(records):
        grouped_indices[
            (
                record["run_name"],
                record["segment"],
            )
        ].append(index)

    total_loaded = 0

    for (
        run_name,
        segment,
    ), output_indices in sorted(grouped_indices.items()):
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

        protein_atoms = universe.select_atoms("protein")
        ca_atoms = universe.select_atoms("protein and name CA")

        assert_compatible_ca_atoms(
            ca_atoms,
            expected_resids,
            expected_resnames,
            f"{run_name}/{segment}",
        )

        by_frame_index = defaultdict(list)

        for output_index in output_indices:
            by_frame_index[
                records[output_index]["frame_index"]
            ].append(output_index)

        for frame_index, destination_indices in sorted(
            by_frame_index.items()
        ):
            universe.trajectory[frame_index]

            safely_make_whole(
                protein_atoms,
                f"{run_name}/{segment} frame {frame_index}",
            )

            aligned = align_coordinates_to_reference(
                ca_atoms.positions,
                reference_coordinates,
                core_mask,
            )

            mouth = np.asarray(
                aligned[mouth_mask],
                dtype=np.float32,
            )

            cover = np.asarray(
                aligned[cover_mask],
                dtype=np.float32,
            )

            for destination_index in destination_indices:
                mouth_coordinates[destination_index] = mouth
                cover_coordinates[destination_index] = cover

            total_loaded += len(destination_indices)

        print(
            f"[INFO] Loaded {run_name}/{segment}: "
            f"{len(output_indices)} selected frames "
            f"({total_loaded}/{len(records)} total)"
        )

    if (
        any(value is None for value in mouth_coordinates)
        or any(value is None for value in cover_coordinates)
    ):
        raise RuntimeError(
            "One or more selected frames were not loaded."
        )

    mouth_array = np.asarray(
        mouth_coordinates,
        dtype=np.float32,
    )

    cover_array = np.asarray(
        cover_coordinates,
        dtype=np.float32,
    )

    np.savez_compressed(
        LOCAL_COORDINATE_CACHE,
        mouth_coordinates=mouth_array,
        cover_coordinates=cover_array,
        selected_record_signature=np.asarray(signature),
        cache_version=np.asarray(CACHE_VERSION),
    )

    print(
        "[INFO] Saved aligned local-coordinate cache:\n"
        f"{LOCAL_COORDINATE_CACHE}"
    )

    return mouth_array, cover_array


# =============================================================================
# Nearest-baseline local RMSD
# =============================================================================

def pairwise_nearest_local_rmsd(
    query_coordinates: np.ndarray,
    reference_coordinates: np.ndarray,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    query = np.asarray(
        query_coordinates,
        dtype=np.float32,
    )

    reference = np.asarray(
        reference_coordinates,
        dtype=np.float32,
    )

    if query.ndim != 3 or reference.ndim != 3:
        raise ValueError(
            "Local-coordinate arrays must have shape "
            "(n_frames, n_atoms, 3)."
        )

    if query.shape[1:] != reference.shape[1:]:
        raise ValueError(
            f"Local-coordinate shape mismatch: "
            f"{query.shape[1:]} vs {reference.shape[1:]}"
        )

    atom_count = query.shape[1]

    query_flat = query.reshape(
        query.shape[0],
        -1,
    ).astype(np.float64)

    reference_flat = reference.reshape(
        reference.shape[0],
        -1,
    ).astype(np.float64)

    reference_squared = np.sum(
        reference_flat * reference_flat,
        axis=1,
    )

    nearest_rmsd = np.empty(
        query.shape[0],
        dtype=float,
    )

    nearest_indices = np.empty(
        query.shape[0],
        dtype=int,
    )

    for start in range(
        0,
        query.shape[0],
        batch_size,
    ):
        stop = min(
            start + batch_size,
            query.shape[0],
        )

        query_batch = query_flat[start:stop]

        squared = (
            np.sum(
                query_batch * query_batch,
                axis=1,
                keepdims=True,
            )
            + reference_squared[
                np.newaxis,
                :
            ]
            - 2.0
            * (
                query_batch
                @ reference_flat.T
            )
        )

        squared = np.maximum(
            squared,
            0.0,
        )

        indices = np.argmin(
            squared,
            axis=1,
        )

        minimum_squared = squared[
            np.arange(
                stop - start
            ),
            indices,
        ]

        nearest_rmsd[start:stop] = np.sqrt(
            minimum_squared
            / atom_count
        )

        nearest_indices[start:stop] = indices

    return nearest_rmsd, nearest_indices


# =============================================================================
# Baseline internal control
# =============================================================================

def baseline_internal_control_local(
    local_coordinates: np.ndarray,
    times_ps: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coordinates = np.asarray(
        local_coordinates,
        dtype=np.float32,
    )

    times = np.asarray(
        times_ps,
        dtype=float,
    )

    query_count = min(
        BASELINE_CONTROL_QUERY_COUNT,
        coordinates.shape[0],
    )

    query_indices = np.unique(
        np.rint(
            np.linspace(
                0,
                coordinates.shape[0] - 1,
                query_count,
            )
        ).astype(int)
    )

    flattened = coordinates.reshape(
        coordinates.shape[0],
        -1,
    ).astype(np.float64)

    atom_count = coordinates.shape[1]

    reference_squared = np.sum(
        flattened * flattened,
        axis=1,
    )

    rmsd_values = []
    reference_indices = []

    for query_index in query_indices:
        query = flattened[
            query_index
        ]

        squared = (
            np.sum(
                query * query
            )
            + reference_squared
            - 2.0
            * (
                flattened
                @ query
            )
        )

        squared = np.maximum(
            squared,
            0.0,
        )

        excluded = (
            np.abs(
                times
                - times[
                    query_index
                ]
            )
            < BASELINE_CONTROL_MIN_TIME_SEPARATION_PS
        )

        squared[
            excluded
        ] = np.inf

        if not np.any(
            np.isfinite(
                squared
            )
        ):
            raise RuntimeError(
                "No temporally separated baseline reference remained "
                f"for query frame {query_index}."
            )

        reference_index = int(
            np.argmin(
                squared
            )
        )

        rmsd_values.append(
            np.sqrt(
                squared[
                    reference_index
                ]
                / atom_count
            )
        )

        reference_indices.append(
            reference_index
        )

    return (
        np.asarray(
            rmsd_values,
            dtype=float,
        ),
        np.asarray(
            query_indices,
            dtype=int,
        ),
        np.asarray(
            reference_indices,
            dtype=int,
        ),
    )


# =============================================================================
# Output tables
# =============================================================================

def build_frame_level_rows(
    records: list[dict],
    mouth_rmsd: np.ndarray,
    mouth_indices: np.ndarray,
    cover_rmsd: np.ndarray,
    cover_indices: np.ndarray,
    baseline_data: dict,
) -> list[dict]:
    rows = []

    for (
        record,
        mouth_value,
        mouth_index,
        cover_value,
        cover_index,
    ) in zip(
        records,
        mouth_rmsd,
        mouth_indices,
        cover_rmsd,
        cover_indices,
    ):
        rows.append({
            **record,
            "nearest_mouth_ca_rmsd_A":
                float(
                    mouth_value
                ),

            "nearest_mouth_baseline_array_index":
                int(
                    mouth_index
                ),

            "nearest_mouth_baseline_frame":
                int(
                    baseline_data[
                        "frame_indices"
                    ][
                        mouth_index
                    ]
                ),

            "nearest_mouth_baseline_time_ns":
                float(
                    baseline_data[
                        "times_ps"
                    ][
                        mouth_index
                    ]
                    / 1000.0
                ),

            "nearest_cover_ca_rmsd_A":
                float(
                    cover_value
                ),

            "nearest_cover_baseline_array_index":
                int(
                    cover_index
                ),

            "nearest_cover_baseline_frame":
                int(
                    baseline_data[
                        "frame_indices"
                    ][
                        cover_index
                    ]
                ),

            "nearest_cover_baseline_time_ns":
                float(
                    baseline_data[
                        "times_ps"
                    ][
                        cover_index
                    ]
                    / 1000.0
                ),
        })

    return rows


def aggregate_hierarchically(
    frame_rows: list[dict],
    figure7a_cells: list[dict],
) -> tuple[list[dict], list[dict], list[dict]]:
    representative_keys = {
        (
            row[
                "x_index"
            ],
            row[
                "y_index"
            ],
        )
        for row in figure7a_cells
        if row[
            "figure6d_representative_cell"
        ]
    }

    metric_columns = [
        "nearest_mouth_ca_rmsd_A",
        "nearest_cover_ca_rmsd_A",
    ]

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

        output = {
            "cell_id": cell_id,
            "x_index": x_index,
            "y_index": y_index,
            "exact_category": category,
            "strategy": strategy,
            "run_name": run_name,
            "n_selected_frames": len(rows),
        }

        for metric in metric_columns:
            values = np.asarray(
                [
                    float(row[metric])
                    for row in rows
                ],
                dtype=float,
            )

            prefix = (
                "mouth"
                if "mouth" in metric
                else "cover"
            )

            output[
                f"run_median_nearest_{prefix}_ca_rmsd_A"
            ] = float(
                np.median(
                    values
                )
            )

            output[
                f"run_q1_nearest_{prefix}_ca_rmsd_A"
            ] = float(
                np.percentile(
                    values,
                    25,
                )
            )

            output[
                f"run_q3_nearest_{prefix}_ca_rmsd_A"
            ] = float(
                np.percentile(
                    values,
                    75,
                )
            )

        run_rows.append(output)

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

        output = {
            "cell_id": cell_id,
            "x_index": x_index,
            "y_index": y_index,
            "exact_category": category,
            "strategy": strategy,
            "n_supporting_runs": len(rows),
        }

        for prefix in [
            "mouth",
            "cover",
        ]:
            values = np.asarray(
                [
                    float(
                        row[
                            f"run_median_nearest_{prefix}_ca_rmsd_A"
                        ]
                    )
                    for row in rows
                ],
                dtype=float,
            )

            output[
                f"strategy_median_of_run_medians_{prefix}_rmsd_A"
            ] = float(
                np.median(
                    values
                )
            )

            output[
                f"strategy_min_run_median_{prefix}_rmsd_A"
            ] = float(
                np.min(
                    values
                )
            )

            output[
                f"strategy_max_run_median_{prefix}_rmsd_A"
            ] = float(
                np.max(
                    values
                )
            )

        strategy_rows.append(output)

    cell_groups = defaultdict(list)

    for row in strategy_rows:
        key = (
            row["cell_id"],
            row["x_index"],
            row["y_index"],
            row["exact_category"],
        )

        cell_groups[key].append(row)

    frame_counts_by_cell = defaultdict(int)
    run_counts_by_cell = defaultdict(set)

    for row in frame_rows:
        frame_counts_by_cell[
            row["cell_id"]
        ] += 1

        run_counts_by_cell[
            row["cell_id"]
        ].add(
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

        output = {
            "cell_id": cell_id,
            "x_index": x_index,
            "y_index": y_index,
            "exact_category": category,
            "n_supporting_strategies": len(rows),
            "n_supporting_runs": len(
                run_counts_by_cell[
                    cell_id
                ]
            ),
            "n_selected_frames": frame_counts_by_cell[
                cell_id
            ],
            "figure6d_representative_cell":
                (
                    int(
                        x_index
                    ),
                    int(
                        y_index
                    ),
                )
                in representative_keys,
        }

        for prefix in [
            "mouth",
            "cover",
        ]:
            values = np.asarray(
                [
                    float(
                        row[
                            f"strategy_median_of_run_medians_{prefix}_rmsd_A"
                        ]
                    )
                    for row in rows
                ],
                dtype=float,
            )

            output[
                f"cell_median_of_strategy_medians_{prefix}_rmsd_A"
            ] = float(
                np.median(
                    values
                )
            )

            output[
                f"cell_min_strategy_median_{prefix}_rmsd_A"
            ] = float(
                np.min(
                    values
                )
            )

            output[
                f"cell_max_strategy_median_{prefix}_rmsd_A"
            ] = float(
                np.max(
                    values
                )
            )

        cell_rows.append(output)

    return (
        run_rows,
        strategy_rows,
        cell_rows,
    )


def build_baseline_control_rows(
    mouth_rmsd: np.ndarray,
    mouth_queries: np.ndarray,
    mouth_references: np.ndarray,
    cover_rmsd: np.ndarray,
    cover_queries: np.ndarray,
    cover_references: np.ndarray,
    baseline_data: dict,
) -> list[dict]:
    if not np.array_equal(
        mouth_queries,
        cover_queries,
    ):
        raise RuntimeError(
            "Mouth and cover baseline-control query indices differ."
        )

    rows = []

    for (
        query_index,
        mouth_value,
        mouth_reference,
        cover_value,
        cover_reference,
    ) in zip(
        mouth_queries,
        mouth_rmsd,
        mouth_references,
        cover_rmsd,
        cover_references,
    ):
        rows.append({
            "query_array_index":
                int(
                    query_index
                ),

            "query_baseline_frame":
                int(
                    baseline_data[
                        "frame_indices"
                    ][
                        query_index
                    ]
                ),

            "query_baseline_time_ns":
                float(
                    baseline_data[
                        "times_ps"
                    ][
                        query_index
                    ]
                    / 1000.0
                ),

            "baseline_internal_nearest_mouth_ca_rmsd_A":
                float(
                    mouth_value
                ),

            "nearest_mouth_reference_array_index":
                int(
                    mouth_reference
                ),

            "baseline_internal_nearest_cover_ca_rmsd_A":
                float(
                    cover_value
                ),

            "nearest_cover_reference_array_index":
                int(
                    cover_reference
                ),
        })

    return rows


# =============================================================================
# Plot
# =============================================================================

def category_x_positions(
    cell_rows: list[dict],
) -> dict[str, float]:
    rows_by_category = defaultdict(list)

    for row in cell_rows:
        rows_by_category[
            row["exact_category"]
        ].append(row)

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    positions = {}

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

        if len(category_rows) <= 1:
            jitter = np.zeros(
                len(
                    category_rows
                ),
                dtype=float,
            )
        else:
            jitter = rng.uniform(
                -0.16,
                0.16,
                size=len(
                    category_rows
                ),
            )

        for row, offset in zip(
            category_rows,
            jitter,
        ):
            positions[
                row["cell_id"]
            ] = (
                category_index
                + float(
                    offset
                )
            )

    return positions


def draw_panel(
    axis,
    cell_rows: list[dict],
    x_positions: dict[str, float],
    metric_column: str,
    baseline_summary: dict[str, float],
    panel_title: str,
    y_label: str,
    add_legend: bool,
) -> None:
    rows_by_category = defaultdict(list)

    for row in cell_rows:
        rows_by_category[
            row["exact_category"]
        ].append(row)

    axis.axhspan(
        baseline_summary[
            "q1"
        ],
        baseline_summary[
            "q3"
        ],
        color="#BDBDBD",
        alpha=0.22,
        zorder=0,
    )

    axis.axhline(
        baseline_summary[
            "median"
        ],
        color="#666666",
        linestyle="--",
        linewidth=1.35,
        zorder=1,
    )

    axis.axhline(
        baseline_summary[
            "p95"
        ],
        color="#666666",
        linestyle="-.",
        linewidth=1.25,
        zorder=1,
    )

    plotted_values = []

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

        if not category_rows:
            continue

        values = np.asarray(
            [
                float(
                    row[
                        metric_column
                    ]
                )
                for row in category_rows
            ],
            dtype=float,
        )

        plotted_values.extend(
            values.tolist()
        )

        x_values = np.asarray(
            [
                x_positions[
                    row[
                        "cell_id"
                    ]
                ]
                for row in category_rows
            ],
            dtype=float,
        )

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
        color = CATEGORY_COLORS[
            category
        ]

        if np.any(
            regular_mask
        ):
            axis.scatter(
                x_values[
                    regular_mask
                ],
                values[
                    regular_mask
                ],
                s=64,
                facecolor=color,
                edgecolor="black",
                linewidth=0.70,
                alpha=0.88,
                zorder=4,
            )

        if np.any(
            representative_mask
        ):
            axis.scatter(
                x_values[
                    representative_mask
                ],
                values[
                    representative_mask
                ],
                marker="*",
                s=240,
                facecolor=color,
                edgecolor="black",
                linewidth=1.05,
                zorder=6,
            )

        if values.size >= 2:
            category_median = float(
                np.median(
                    values
                )
            )

            axis.plot(
                [
                    category_index
                    - 0.24,
                    category_index
                    + 0.24,
                ],
                [
                    category_median,
                    category_median,
                ],
                color="black",
                linewidth=2.25,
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
            len(
                CATEGORY_ORDER
            )
        )
    )

    axis.set_xticklabels(
        x_labels
    )

    axis.set_ylabel(
        y_label
    )

    axis.set_title(
        panel_title,
        pad=8,
        fontweight="semibold",
    )

    for spine in axis.spines.values():
        spine.set_visible(
            True
        )
        spine.set_linewidth(
            1.05
        )

    axis.tick_params(
        direction="out",
        top=False,
        right=False,
    )

    axis.set_axisbelow(
        True
    )

    axis.yaxis.grid(
        True,
        linestyle="--",
        linewidth=0.55,
        alpha=0.30,
    )

    maximum = max(
        plotted_values
        + [
            baseline_summary[
                "p95"
            ]
        ]
    )

    minimum = min(
        plotted_values
        + [
            baseline_summary[
                "q1"
            ]
        ]
    )

    spread = maximum - minimum
    padding = max(
        0.12,
        0.11
        * spread,
    )

    y_lower = max(
        0.0,
        minimum
        - padding,
    )

    legend_headroom = (
        2.15
        * padding
        if add_legend
        else 1.15
        * padding
    )

    axis.set_ylim(
        y_lower,
        maximum
        + legend_headroom,
    )

    axis.margins(
        x=0.07
    )

    if add_legend:
        handles = [
            Line2D(
                [0],
                [0],
                marker="*",
                linestyle="none",
                markerfacecolor="white",
                markeredgecolor="black",
                markersize=12,
                label="Figure 6D representative cell",
            ),
            Line2D(
                [0],
                [0],
                color="black",
                linewidth=2.25,
                label="Exact-class median",
            ),
            Line2D(
                [0],
                [0],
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
                [0],
                [0],
                color="#666666",
                linestyle="-.",
                linewidth=1.25,
                label="Baseline internal-control 95th percentile",
            ),
        ]

        axis.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(
                0.012,
                0.992,
            ),
            borderaxespad=0.0,
            frameon=False,
            fontsize=8.6,
            ncol=2,
            columnspacing=1.25,
            handlelength=2.3,
            handletextpad=0.6,
            labelspacing=0.48,
        )


def make_figure(
    cell_rows: list[dict],
    mouth_summary: dict[str, float],
    cover_summary: dict[str, float],
) -> tuple[Path, Path, Path]:
    figure, axes = plt.subplots(
        1,
        2,
        figsize=FIGSIZE,
        dpi=PNG_DPI,
    )

    x_positions = category_x_positions(
        cell_rows
    )

    draw_panel(
        axes[0],
        cell_rows,
        x_positions,
        (
            "cell_median_of_strategy_medians_"
            "mouth_rmsd_A"
        ),
        mouth_summary,
        "Mouth region (residues 55–90)",
        (
            "Cell-level median nearest-baseline mouth Cα RMSD\n"
            "after core alignment (Å)"
        ),
        add_legend=True,
    )

    draw_panel(
        axes[1],
        cell_rows,
        x_positions,
        (
            "cell_median_of_strategy_medians_"
            "cover_rmsd_A"
        ),
        cover_summary,
        "FG-cover region (residues 198–203)",
        (
            "Cell-level median nearest-baseline FG-cover Cα RMSD\n"
            "after core alignment (Å)"
        ),
        add_legend=False,
    )

    if SHOW_TITLE:
        figure.suptitle(
            TITLE,
            fontsize=16,
            y=0.995,
        )

    figure.subplots_adjust(
        left=0.065,
        right=0.99,
        bottom=0.22,
        top=0.94,
        wspace=0.20,
    )

    output_stem = (
        OUTDIR
        / "Figure7B_all_exact_cells_local_rmsd_fullmouth"
    )

    output_paths = (
        output_stem.with_suffix(
            ".png"
        ),
        output_stem.with_suffix(
            ".svg"
        ),
        output_stem.with_suffix(
            ".pdf"
        ),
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

    plt.close(
        figure
    )

    return output_paths


# =============================================================================
# Summary report
# =============================================================================

def write_summary_report(
    frame_rows: list[dict],
    run_rows: list[dict],
    strategy_rows: list[dict],
    cell_rows: list[dict],
    mouth_summary: dict[str, float],
    cover_summary: dict[str, float],
    output_paths: tuple[Path, Path, Path],
) -> Path:
    rows_by_category = defaultdict(list)

    for row in cell_rows:
        rows_by_category[
            row["exact_category"]
        ].append(row)

    mouth_above_p95 = sum(
        float(
            row[
                "cell_median_of_strategy_medians_mouth_rmsd_A"
            ]
        )
        > mouth_summary[
            "p95"
        ]
        for row in cell_rows
    )

    cover_above_p95 = sum(
        float(
            row[
                "cell_median_of_strategy_medians_cover_rmsd_A"
            ]
        )
        > cover_summary[
            "p95"
        ]
        for row in cell_rows
    )

    lines = [
        (
            "Figure 7B — all exact Figure 6C cells: "
            "core-aligned local gating-region RMSD"
        ),
        "=" * 100,
        "",
        "Analysis hierarchy:",
        (
            "  local frame RMSD -> supporting-run median "
            "-> strategy median -> cell median"
        ),
        "",
        f"Decorrelated trajectory frames analyzed: {len(frame_rows)}",
        f"Supporting run×cell observations: {len(run_rows)}",
        f"Supporting strategy×cell observations: {len(strategy_rows)}",
        f"Cell-level observations: {len(cell_rows)}",
        "",
        "Mouth baseline internal control:",
        f"  median = {mouth_summary['median']:.4f} Å",
        (
            f"  IQR = {mouth_summary['q1']:.4f}–"
            f"{mouth_summary['q3']:.4f} Å"
        ),
        f"  95th percentile = {mouth_summary['p95']:.4f} Å",
        (
            f"  cells above baseline p95 = "
            f"{mouth_above_p95}/{len(cell_rows)}"
        ),
        "",
        "FG-cover baseline internal control:",
        f"  median = {cover_summary['median']:.4f} Å",
        (
            f"  IQR = {cover_summary['q1']:.4f}–"
            f"{cover_summary['q3']:.4f} Å"
        ),
        f"  95th percentile = {cover_summary['p95']:.4f} Å",
        (
            f"  cells above baseline p95 = "
            f"{cover_above_p95}/{len(cell_rows)}"
        ),
        "",
    ]

    for category in CATEGORY_ORDER:
        category_rows = rows_by_category.get(
            category,
            [],
        )

        mouth_values = np.asarray(
            [
                float(
                    row[
                        "cell_median_of_strategy_medians_mouth_rmsd_A"
                    ]
                )
                for row in category_rows
            ],
            dtype=float,
        )

        cover_values = np.asarray(
            [
                float(
                    row[
                        "cell_median_of_strategy_medians_cover_rmsd_A"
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

        if mouth_values.size:
            lines.append(
                f"  mouth median = {np.median(mouth_values):.4f} Å; "
                f"range = {np.min(mouth_values):.4f}–"
                f"{np.max(mouth_values):.4f} Å"
            )

            lines.append(
                f"  FG-cover median = {np.median(cover_values):.4f} Å; "
                f"range = {np.min(cover_values):.4f}–"
                f"{np.max(cover_values):.4f} Å"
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
            "  Structures were aligned using the stable protein Cα core, "
            "excluding residues 55–90 and 198–203."
        ),
        (
            "  Mouth and FG-cover RMSDs were calculated without local "
            "refitting, preserving their displacement relative to the core."
        ),
        (
            "  Every Figure 6C cell contributes one equally weighted point "
            "after equal run and strategy weighting."
        ),
    ])

    summary_path = (
        OUTDIR
        / "Figure7B_summary_all_exact_cells_fullmouth.txt"
    )

    summary_path.write_text(
        "\n".join(
            lines
        )
        + "\n",
        encoding="utf-8",
    )

    return summary_path


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    print(
        "[INFO] Starting Figure 7B all-exact-cell "
        "local RMSD workflow."
    )

    selected_records = load_selected_frame_records()
    figure7a_cells = load_figure7a_cell_rows()

    baseline_data = load_or_build_baseline_data()

    mouth_coordinates, cover_coordinates = (
        load_or_build_selected_local_coordinates(
            selected_records,
            baseline_data,
        )
    )

    mouth_rmsd, mouth_indices = pairwise_nearest_local_rmsd(
        mouth_coordinates,
        baseline_data[
            "mouth_coordinates"
        ],
        PAIRWISE_BATCH_SIZE,
    )

    cover_rmsd, cover_indices = pairwise_nearest_local_rmsd(
        cover_coordinates,
        baseline_data[
            "cover_coordinates"
        ],
        PAIRWISE_BATCH_SIZE,
    )

    frame_rows = build_frame_level_rows(
        selected_records,
        mouth_rmsd,
        mouth_indices,
        cover_rmsd,
        cover_indices,
        baseline_data,
    )

    (
        run_rows,
        strategy_rows,
        cell_rows,
    ) = aggregate_hierarchically(
        frame_rows,
        figure7a_cells,
    )

    if len(
        cell_rows
    ) != 32:
        raise RuntimeError(
            f"Expected 32 cell-level observations, "
            f"found {len(cell_rows)}."
        )

    (
        mouth_control_rmsd,
        mouth_control_queries,
        mouth_control_references,
    ) = baseline_internal_control_local(
        baseline_data[
            "mouth_coordinates"
        ],
        baseline_data[
            "times_ps"
        ],
    )

    (
        cover_control_rmsd,
        cover_control_queries,
        cover_control_references,
    ) = baseline_internal_control_local(
        baseline_data[
            "cover_coordinates"
        ],
        baseline_data[
            "times_ps"
        ],
    )

    mouth_summary = percentile_summary(
        mouth_control_rmsd
    )

    cover_summary = percentile_summary(
        cover_control_rmsd
    )

    baseline_control_rows = build_baseline_control_rows(
        mouth_control_rmsd,
        mouth_control_queries,
        mouth_control_references,
        cover_control_rmsd,
        cover_control_queries,
        cover_control_references,
        baseline_data,
    )

    frame_csv = (
        OUTDIR
        / "Figure7B_frame_level_local_rmsd.csv"
    )

    run_csv = (
        OUTDIR
        / "Figure7B_run_level_local_rmsd.csv"
    )

    strategy_csv = (
        OUTDIR
        / "Figure7B_strategy_level_local_rmsd.csv"
    )

    cell_csv = (
        OUTDIR
        / "Figure7B_cell_level_local_rmsd.csv"
    )

    baseline_csv = (
        OUTDIR
        / "Figure7B_baseline_internal_control_local_rmsd.csv"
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
        baseline_control_rows,
    )

    output_paths = make_figure(
        cell_rows,
        mouth_summary,
        cover_summary,
    )

    summary_path = write_summary_report(
        frame_rows,
        run_rows,
        strategy_rows,
        cell_rows,
        mouth_summary,
        cover_summary,
        output_paths,
    )

    mouth_above_p95 = sum(
        float(
            row[
                "cell_median_of_strategy_medians_mouth_rmsd_A"
            ]
        )
        > mouth_summary[
            "p95"
        ]
        for row in cell_rows
    )

    cover_above_p95 = sum(
        float(
            row[
                "cell_median_of_strategy_medians_cover_rmsd_A"
            ]
        )
        > cover_summary[
            "p95"
        ]
        for row in cell_rows
    )

    print()
    print(
        "Figure 7B completed."
    )
    print(
        "=" * 96
    )

    print(
        f"Mouth baseline control: "
        f"median={mouth_summary['median']:.4f} Å; "
        f"IQR={mouth_summary['q1']:.4f}–"
        f"{mouth_summary['q3']:.4f} Å; "
        f"p95={mouth_summary['p95']:.4f} Å"
    )

    print(
        f"Mouth cells above baseline p95: "
        f"{mouth_above_p95}/{len(cell_rows)}"
    )

    print(
        f"FG-cover baseline control: "
        f"median={cover_summary['median']:.4f} Å; "
        f"IQR={cover_summary['q1']:.4f}–"
        f"{cover_summary['q3']:.4f} Å; "
        f"p95={cover_summary['p95']:.4f} Å"
    )

    print(
        f"FG-cover cells above baseline p95: "
        f"{cover_above_p95}/{len(cell_rows)}"
    )

    rows_by_category = defaultdict(list)

    for row in cell_rows:
        rows_by_category[
            row[
                "exact_category"
            ]
        ].append(row)

    print()

    for category in CATEGORY_ORDER:
        category_rows = rows_by_category.get(
            category,
            [],
        )

        mouth_values = np.asarray(
            [
                float(
                    row[
                        "cell_median_of_strategy_medians_mouth_rmsd_A"
                    ]
                )
                for row in category_rows
            ],
            dtype=float,
        )

        cover_values = np.asarray(
            [
                float(
                    row[
                        "cell_median_of_strategy_medians_cover_rmsd_A"
                    ]
                )
                for row in category_rows
            ],
            dtype=float,
        )

        if mouth_values.size:
            print(
                f"{category}: n_cells={mouth_values.size}; "
                f"mouth median={np.median(mouth_values):.4f} Å; "
                f"cover median={np.median(cover_values):.4f} Å"
            )

    print()
    print(
        "Outputs:"
    )

    for path in [
        frame_csv,
        run_csv,
        strategy_csv,
        cell_csv,
        baseline_csv,
        summary_path,
        *output_paths,
        LOCAL_COORDINATE_CACHE,
    ]:
        print(
            path
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
