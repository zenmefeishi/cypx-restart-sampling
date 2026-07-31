#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
make_figure7B_core_aligned_local_rmsd_fullmouth.py

Figure 7B
---------
Core-aligned local Cα RMSD distributions for the CypX mouth and FG-cover
regions, using exactly the rare-state trajectory frames selected for Figure 7A.

Scientific question
-------------------
Figure 7A asks whether the replicate-supported rare-state ensembles differ
from the shared 1 μs baseline in the full Cα coordinate space. Figure 7B asks
whether those differences are specifically expressed in the two gating regions
used throughout the paper:

    mouth:    residues 55–90
    FG cover: residues 198–203

All structures are aligned using a stable Cα core that excludes both gating
regions. Local RMSDs are then calculated without refitting the local segment.
This preserves the displacement of each gating region relative to the protein
core.

The script produces two panels:
    left:  nearest-baseline mouth Cα RMSD after core alignment
    right: nearest-baseline FG-cover Cα RMSD after core alignment

Each panel contains:
    - baseline internal-control distribution
    - MSM–RMSD-specific rare-state frames
    - AL+RL-specific rare-state frames
    - Deep-Adaptive-specific rare-state frames
    - shared-by-all-three rare-state frames
    - Figure 6D representative structure as a star
    - baseline internal-control median as a dashed line

Inputs
------
1. Figure 7A selected-frame table:
   /mnt/d/cypx/paper/figure7A_nearest_baseline_rmsd_distribution_fullmouth/
       Figure7A_selected_trajectory_frames_fullmouth.csv

2. Shared baseline trajectory and topology, searched from:
   /mnt/d/cypx/random/p0_1us.tpr
   /mnt/d/cypx/random/p0_1us.trr or p0_1us.xtc

3. Figure 6D representative PDB structures:
   /mnt/d/cypx/paper/figure6D_representative_rare_states_fullmouth/structures/

Outputs
-------
/mnt/d/cypx/paper/figure7B_core_aligned_local_rmsd_fullmouth/

    Figure7B_core_aligned_local_rmsd_fullmouth.png
    Figure7B_core_aligned_local_rmsd_fullmouth.svg
    Figure7B_core_aligned_local_rmsd_fullmouth.pdf
    Figure7B_local_rmsd_values_fullmouth.csv
    Figure7B_local_rmsd_summary_fullmouth.csv
    Figure7B_representative_local_rmsd_fullmouth.csv
    Figure7B_summary_fullmouth.txt
    Figure7B_core_aligned_baseline_cache_fullmouth.npz

Typical usage
-------------
cd /mnt/d/cypx

mkdir -p paper/figure7B_core_aligned_local_rmsd_fullmouth

python3 -m py_compile make_figure7B_core_aligned_local_rmsd_fullmouth.py

python3 -u make_figure7B_core_aligned_local_rmsd_fullmouth.py \
2>&1 | tee \
paper/figure7B_core_aligned_local_rmsd_fullmouth/run_summary_stdout.txt

Required packages
-----------------
    numpy
    matplotlib
    pandas
    MDAnalysis

Install missing packages with:
    pip install numpy matplotlib pandas MDAnalysis
"""

from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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

FIGURE7A_SELECTED_FRAMES = (
    ROOT
    / "paper"
    / "figure7A_nearest_baseline_rmsd_distribution_fullmouth"
    / "Figure7A_selected_trajectory_frames_fullmouth.csv"
)

FIGURE6D_STRUCTURE_DIR = (
    ROOT
    / "paper"
    / "figure6D_representative_rare_states_fullmouth"
    / "structures"
)

OUTDIR = (
    ROOT
    / "paper"
    / "figure7B_core_aligned_local_rmsd_fullmouth"
)
OUTDIR.mkdir(parents=True, exist_ok=True)

BASELINE_TPR_CANDIDATES = [
    ROOT / "random" / "p0_1us.tpr",
    ROOT / "test1" / "p0_1us.tpr",
    ROOT / "test2_AL_RL" / "p0_1us.tpr",
    ROOT / "test3_Deep_Adaptive" / "p0_1us.tpr",
]

BASELINE_TRAJECTORY_CANDIDATES = [
    ROOT / "random" / "p0_1us.trr",
    ROOT / "random" / "p0_1us.xtc",
    ROOT / "test1" / "p0_1us.trr",
    ROOT / "test1" / "p0_1us.xtc",
]

BASELINE_CACHE = (
    OUTDIR
    / "Figure7B_core_aligned_baseline_cache_fullmouth.npz"
)


# =============================================================================
# Definitions
# =============================================================================

MOUTH_RESID_MIN = 55
MOUTH_RESID_MAX = 90

COVER_RESID_MIN = 198
COVER_RESID_MAX = 203

BASELINE_CONTROL_N = 300
BASELINE_TIME_EXCLUSION_PS = 5000.0
RANDOM_SEED = 20260722
DISTANCE_CHUNK_SIZE = 1000

SHOW_TITLE = False
TITLE = "Core-aligned local gating-region RMSD to the shared baseline"
PNG_DPI = 600

CATEGORY_ORDER = [
    "Baseline internal control",
    "MSM–RMSD-specific",
    "AL+RL-specific",
    "Deep-Adaptive-specific",
    "Shared by all three",
]

CATEGORY_COLORS = {
    "Baseline internal control": "#C9C9C9",
    "MSM–RMSD-specific": "#F28E2B",
    "AL+RL-specific": "#59A14F",
    "Deep-Adaptive-specific": "#E15759",
    "Shared by all three": "#4C4C4C",
}

CATEGORY_LABELS = {
    "Baseline internal control": "Baseline\ninternal control",
    "MSM–RMSD-specific": "MSM–RMSD-\nspecific",
    "AL+RL-specific": "AL+RL-\nspecific",
    "Deep-Adaptive-specific": "Deep-Adaptive-\nspecific",
    "Shared by all three": "Shared by\nall three",
}

REPRESENTATIVE_STRUCTURES = {
    "MSM–RMSD-specific": (
        FIGURE6D_STRUCTURE_DIR / "MSM_RMSD_specific.pdb"
    ),
    "AL+RL-specific": (
        FIGURE6D_STRUCTURE_DIR / "AL_RL_specific.pdb"
    ),
    "Deep-Adaptive-specific": (
        FIGURE6D_STRUCTURE_DIR / "Deep_Adaptive_specific.pdb"
    ),
    "Shared by all three": (
        FIGURE6D_STRUCTURE_DIR / "All_three_shared.pdb"
    ),
}

plt.rcParams.update({
    "font.size": 10.8,
    "axes.titlesize": 14.0,
    "axes.labelsize": 13.5,
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 10.8,
    "axes.linewidth": 1.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


# =============================================================================
# Generic helpers
# =============================================================================

def first_existing(paths: list[Path]) -> Path:
    for path in paths:
        if path.is_file():
            return path

    raise FileNotFoundError(
        "Could not locate any usable file among:\n"
        + "\n".join(str(path) for path in paths)
    )


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows supplied for output: {path}")

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def normalize_category(value: str) -> str:
    cleaned = str(value).strip().replace("_", " ")
    cleaned = re.sub(r"\s+", " ", cleaned)

    aliases = {
        "MSM RMSD specific": "MSM–RMSD-specific",
        "MSM-RMSD-specific": "MSM–RMSD-specific",
        "MSM–RMSD-specific": "MSM–RMSD-specific",
        "AL+RL-specific": "AL+RL-specific",
        "AL RL specific": "AL+RL-specific",
        "Deep Adaptive specific": "Deep-Adaptive-specific",
        "Deep-Adaptive-specific": "Deep-Adaptive-specific",
        "Shared by all three": "Shared by all three",
    }

    if cleaned in aliases:
        return aliases[cleaned]

    raise ValueError(f"Unrecognized state category: {value!r}")


def find_column(columns, candidates, required=True):
    lower_to_original = {
        str(column).strip().lower(): column
        for column in columns
    }

    for candidate in candidates:
        if candidate.lower() in lower_to_original:
            return lower_to_original[candidate.lower()]

    if required:
        raise KeyError(
            "Could not find any of the required columns: "
            + ", ".join(candidates)
        )

    return None


def find_trajectory_file(run_name: str, segment: str) -> Path | None:
    run_dir = ROOT / run_name

    for extension in ["xtc", "trr"]:
        direct = run_dir / f"{segment}.{extension}"
        if direct.is_file():
            return direct

    for extension in ["xtc", "trr"]:
        matches = sorted(run_dir.rglob(f"{segment}.{extension}"))
        if matches:
            return matches[0]

    return None


def find_topology_file(run_name: str, segment: str) -> Path | None:
    run_dir = ROOT / run_name

    candidates = [
        run_dir / f"{segment}.tpr",
        run_dir / "p0_1us.tpr",
        run_dir / "topol.tpr",
        ROOT / "random" / "p0_1us.tpr",
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    exact = sorted(run_dir.rglob(f"{segment}.tpr"))
    if exact:
        return exact[0]

    generic = sorted(run_dir.rglob("*.tpr"))
    if generic:
        return generic[0]

    return None


# =============================================================================
# Coordinate operations
# =============================================================================

def rotation_to_reference(
    mobile_core: np.ndarray,
    reference_core: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return mobile center, reference center, and Kabsch rotation."""
    mobile_core = np.asarray(mobile_core, dtype=float)
    reference_core = np.asarray(reference_core, dtype=float)

    if mobile_core.shape != reference_core.shape:
        raise ValueError(
            f"Core-coordinate shape mismatch: "
            f"{mobile_core.shape} vs {reference_core.shape}"
        )

    mobile_center = mobile_core.mean(axis=0)
    reference_center = reference_core.mean(axis=0)

    mobile_centered = mobile_core - mobile_center
    reference_centered = reference_core - reference_center

    covariance = mobile_centered.T @ reference_centered
    v_matrix, _singular_values, w_transpose = np.linalg.svd(covariance)

    correction = np.eye(3)
    correction[2, 2] = np.sign(
        np.linalg.det(v_matrix @ w_transpose)
    )

    rotation = v_matrix @ correction @ w_transpose

    return mobile_center, reference_center, rotation


def align_full_ca_to_reference(
    mobile_full_ca: np.ndarray,
    reference_full_ca: np.ndarray,
    core_indices: np.ndarray,
) -> np.ndarray:
    mobile_center, reference_center, rotation = rotation_to_reference(
        mobile_full_ca[core_indices],
        reference_full_ca[core_indices],
    )

    return (
        (mobile_full_ca - mobile_center)
        @ rotation
        + reference_center
    )


def nearest_rmsd_to_baseline(
    query_coordinates: np.ndarray,
    baseline_coordinates: np.ndarray,
    chunk_size: int = DISTANCE_CHUNK_SIZE,
) -> tuple[float, int]:
    """
    Direct RMSD after common core alignment; no local re-fitting is performed.
    """
    query = np.asarray(query_coordinates, dtype=float)
    baseline = np.asarray(baseline_coordinates, dtype=float)

    best_value = math.inf
    best_index = -1

    for start in range(0, baseline.shape[0], chunk_size):
        stop = min(start + chunk_size, baseline.shape[0])
        chunk = baseline[start:stop]

        diff = chunk - query[None, :, :]
        rmsd = np.sqrt(
            np.mean(
                np.sum(diff * diff, axis=2),
                axis=1,
            )
        )

        local_index = int(np.argmin(rmsd))
        local_value = float(rmsd[local_index])

        if local_value < best_value:
            best_value = local_value
            best_index = start + local_index

    return best_value, best_index


def baseline_internal_nearest_rmsd(
    sample_index: int,
    all_coordinates: np.ndarray,
    all_times_ps: np.ndarray,
    exclusion_ps: float,
    chunk_size: int = DISTANCE_CHUNK_SIZE,
) -> tuple[float, int]:
    query = all_coordinates[sample_index]
    query_time = all_times_ps[sample_index]

    best_value = math.inf
    best_index = -1

    for start in range(0, all_coordinates.shape[0], chunk_size):
        stop = min(start + chunk_size, all_coordinates.shape[0])
        chunk = all_coordinates[start:stop]

        diff = chunk - query[None, :, :]
        rmsd = np.sqrt(
            np.mean(
                np.sum(diff * diff, axis=2),
                axis=1,
            )
        )

        chunk_times = all_times_ps[start:stop]
        excluded = np.abs(chunk_times - query_time) <= exclusion_ps
        rmsd[excluded] = np.inf

        if np.all(~np.isfinite(rmsd)):
            continue

        local_index = int(np.argmin(rmsd))
        local_value = float(rmsd[local_index])

        if local_value < best_value:
            best_value = local_value
            best_index = start + local_index

    if not np.isfinite(best_value):
        raise RuntimeError(
            f"No eligible baseline neighbor remained for sample index "
            f"{sample_index}."
        )

    return best_value, best_index


# =============================================================================
# Baseline cache
# =============================================================================

def build_or_load_baseline_cache():
    if BASELINE_CACHE.is_file():
        data = np.load(BASELINE_CACHE, allow_pickle=False)

        required_keys = {
            "times_ps",
            "frame_indices",
            "mouth_coordinates",
            "cover_coordinates",
            "reference_full_ca",
            "ca_resids",
            "ca_resnames",
            "core_indices",
            "mouth_indices",
            "cover_indices",
        }

        if required_keys.issubset(data.files):
            print(f"[INFO] Loading Figure 7B baseline cache:\n{BASELINE_CACHE}")
            return {
                key: np.asarray(data[key])
                for key in required_keys
            }

        print("[WARNING] Existing Figure 7B cache is incomplete; rebuilding it.")

    baseline_tpr = first_existing(BASELINE_TPR_CANDIDATES)
    baseline_trajectory = first_existing(BASELINE_TRAJECTORY_CANDIDATES)

    print(f"[INFO] Baseline TPR: {baseline_tpr}")
    print(f"[INFO] Baseline trajectory: {baseline_trajectory}")

    universe = mda.Universe(
        str(baseline_tpr),
        str(baseline_trajectory),
    )

    protein_atoms = universe.select_atoms("protein")
    ca_atoms = universe.select_atoms("protein and name CA")

    if ca_atoms.n_atoms == 0:
        raise ValueError("No protein Cα atoms found in the baseline trajectory.")

    ca_resids = np.asarray(ca_atoms.resids, dtype=int)
    ca_resnames = np.asarray(ca_atoms.resnames, dtype="U8")

    mouth_indices = np.flatnonzero(
        (ca_resids >= MOUTH_RESID_MIN)
        & (ca_resids <= MOUTH_RESID_MAX)
    )

    cover_indices = np.flatnonzero(
        (ca_resids >= COVER_RESID_MIN)
        & (ca_resids <= COVER_RESID_MAX)
    )

    core_indices = np.flatnonzero(
        ~(
            (
                (ca_resids >= MOUTH_RESID_MIN)
                & (ca_resids <= MOUTH_RESID_MAX)
            )
            | (
                (ca_resids >= COVER_RESID_MIN)
                & (ca_resids <= COVER_RESID_MAX)
            )
        )
    )

    if mouth_indices.size == 0:
        raise ValueError("No mouth Cα atoms were found for residues 55–90.")

    if cover_indices.size == 0:
        raise ValueError("No cover Cα atoms were found for residues 198–203.")

    if core_indices.size < 20:
        raise ValueError(
            f"Too few Cα atoms remain in the core selection: "
            f"{core_indices.size}"
        )

    universe.trajectory[0]
    make_whole(protein_atoms)
    reference_full_ca = np.asarray(ca_atoms.positions, dtype=float).copy()

    times_ps = []
    frame_indices = []
    mouth_coordinates = []
    cover_coordinates = []

    for processed, ts in enumerate(universe.trajectory, start=1):
        make_whole(protein_atoms)

        full_ca = np.asarray(ca_atoms.positions, dtype=float).copy()
        aligned = align_full_ca_to_reference(
            full_ca,
            reference_full_ca,
            core_indices,
        )

        times_ps.append(float(ts.time))
        frame_indices.append(int(ts.frame))
        mouth_coordinates.append(aligned[mouth_indices])
        cover_coordinates.append(aligned[cover_indices])

        if processed % 1000 == 0:
            print(f"[INFO] Core-aligned baseline frames: {processed}")

    result = {
        "times_ps": np.asarray(times_ps, dtype=float),
        "frame_indices": np.asarray(frame_indices, dtype=int),
        "mouth_coordinates": np.asarray(mouth_coordinates, dtype=np.float32),
        "cover_coordinates": np.asarray(cover_coordinates, dtype=np.float32),
        "reference_full_ca": np.asarray(reference_full_ca, dtype=np.float32),
        "ca_resids": ca_resids,
        "ca_resnames": ca_resnames,
        "core_indices": core_indices,
        "mouth_indices": mouth_indices,
        "cover_indices": cover_indices,
    }

    np.savez_compressed(BASELINE_CACHE, **result)
    print(f"[INFO] Saved Figure 7B baseline cache:\n{BASELINE_CACHE}")

    return result


# =============================================================================
# Selected-frame table
# =============================================================================

def load_selected_frame_table() -> pd.DataFrame:
    if not FIGURE7A_SELECTED_FRAMES.is_file():
        raise FileNotFoundError(
            "Missing Figure 7A selected-frame table:\n"
            f"{FIGURE7A_SELECTED_FRAMES}"
        )

    table = pd.read_csv(FIGURE7A_SELECTED_FRAMES)

    category_col = find_column(
        table.columns,
        ["category", "state_category", "group"],
    )

    run_col = find_column(
        table.columns,
        ["run_name", "run", "source_run"],
    )

    segment_col = find_column(
        table.columns,
        ["segment", "cycle_segment", "trajectory_segment"],
    )

    frame_col = find_column(
        table.columns,
        [
            "frame_index",
            "selected_frame_index",
            "trajectory_frame_index",
            "frame",
        ],
    )

    time_col = find_column(
        table.columns,
        ["time_ps", "selected_time_ps", "trajectory_time_ps"],
        required=False,
    )

    strategy_col = find_column(
        table.columns,
        ["strategy", "selected_strategy"],
        required=False,
    )

    trajectory_col = find_column(
        table.columns,
        ["trajectory_file", "trajectory_path", "source_trajectory"],
        required=False,
    )

    topology_col = find_column(
        table.columns,
        ["topology_file", "topology_path", "source_topology"],
        required=False,
    )

    normalized_rows = []

    for _, row in table.iterrows():
        category = normalize_category(row[category_col])
        run_name = str(row[run_col]).strip()
        segment = str(row[segment_col]).strip()
        frame_index = int(float(row[frame_col]))

        time_ps = (
            float(row[time_col])
            if time_col is not None and pd.notna(row[time_col])
            else math.nan
        )

        strategy = (
            str(row[strategy_col]).strip()
            if strategy_col is not None and pd.notna(row[strategy_col])
            else ""
        )

        trajectory_path = None
        if trajectory_col is not None and pd.notna(row[trajectory_col]):
            candidate = Path(str(row[trajectory_col]).strip())
            if candidate.is_file():
                trajectory_path = candidate

        if trajectory_path is None:
            trajectory_path = find_trajectory_file(run_name, segment)

        topology_path = None
        if topology_col is not None and pd.notna(row[topology_col]):
            candidate = Path(str(row[topology_col]).strip())
            if candidate.is_file():
                topology_path = candidate

        if topology_path is None:
            topology_path = find_topology_file(run_name, segment)

        if trajectory_path is None:
            raise FileNotFoundError(
                f"Trajectory not found for {run_name}/{segment}"
            )

        if topology_path is None:
            raise FileNotFoundError(
                f"Topology not found for {run_name}/{segment}"
            )

        normalized_rows.append({
            "category": category,
            "strategy": strategy,
            "run_name": run_name,
            "segment": segment,
            "frame_index": frame_index,
            "time_ps": time_ps,
            "trajectory_file": str(trajectory_path),
            "topology_file": str(topology_path),
        })

    normalized = pd.DataFrame(normalized_rows)

    for category in CATEGORY_ORDER[1:]:
        count = int((normalized["category"] == category).sum())
        if count == 0:
            raise RuntimeError(
                f"No Figure 7A selected frames were found for {category}."
            )

        run_count = normalized.loc[
            normalized["category"] == category,
            "run_name",
        ].nunique()

        print(
            f"[INFO] {category}: using {count} Figure 7A frames "
            f"from {run_count} contributing runs."
        )

    return normalized


# =============================================================================
# Rare-state coordinate loading
# =============================================================================

def assert_ca_compatibility(
    ca_atoms,
    expected_count: int,
    expected_resnames: np.ndarray,
    source_label: str,
) -> None:
    if ca_atoms.n_atoms != expected_count:
        raise ValueError(
            f"Cα count mismatch for {source_label}: "
            f"expected {expected_count}, observed {ca_atoms.n_atoms}"
        )

    observed_resnames = np.asarray(ca_atoms.resnames, dtype="U8")

    if not np.array_equal(observed_resnames, expected_resnames):
        mismatch = np.flatnonzero(observed_resnames != expected_resnames)
        first = int(mismatch[0]) if mismatch.size else -1

        raise ValueError(
            f"Cα residue-name ordering mismatch for {source_label}; "
            f"first mismatch index={first}"
        )


def load_aligned_rare_state_coordinates(
    selected_frames: pd.DataFrame,
    baseline_data: dict,
):
    reference_full_ca = np.asarray(
        baseline_data["reference_full_ca"],
        dtype=float,
    )
    core_indices = np.asarray(baseline_data["core_indices"], dtype=int)
    mouth_indices = np.asarray(baseline_data["mouth_indices"], dtype=int)
    cover_indices = np.asarray(baseline_data["cover_indices"], dtype=int)
    expected_resnames = np.asarray(baseline_data["ca_resnames"], dtype="U8")
    expected_count = int(reference_full_ca.shape[0])

    records = []
    coordinates = {
        category: {
            "mouth": [],
            "cover": [],
        }
        for category in CATEGORY_ORDER[1:]
    }

    grouped = selected_frames.groupby(
        ["topology_file", "trajectory_file"],
        sort=False,
    )

    for (topology_file, trajectory_file), group in grouped:
        universe = mda.Universe(topology_file, trajectory_file)
        protein_atoms = universe.select_atoms("protein")
        ca_atoms = universe.select_atoms("protein and name CA")

        source_label = f"{trajectory_file}"
        assert_ca_compatibility(
            ca_atoms,
            expected_count,
            expected_resnames,
            source_label,
        )

        n_trajectory_frames = len(universe.trajectory)

        for _, row in group.iterrows():
            frame_index = int(row["frame_index"])

            if frame_index < 0 or frame_index >= n_trajectory_frames:
                raise IndexError(
                    f"Frame {frame_index} is outside trajectory range "
                    f"0–{n_trajectory_frames - 1}: {trajectory_file}"
                )

            ts = universe.trajectory[frame_index]
            make_whole(protein_atoms)

            full_ca = np.asarray(ca_atoms.positions, dtype=float).copy()
            aligned = align_full_ca_to_reference(
                full_ca,
                reference_full_ca,
                core_indices,
            )

            category = row["category"]
            mouth_coord = aligned[mouth_indices]
            cover_coord = aligned[cover_indices]

            coordinates[category]["mouth"].append(mouth_coord)
            coordinates[category]["cover"].append(cover_coord)

            records.append({
                "category": category,
                "strategy": row["strategy"],
                "run_name": row["run_name"],
                "segment": row["segment"],
                "frame_index": frame_index,
                "time_ps": (
                    float(row["time_ps"])
                    if np.isfinite(row["time_ps"])
                    else float(ts.time)
                ),
                "trajectory_file": trajectory_file,
                "topology_file": topology_file,
            })

    for category in CATEGORY_ORDER[1:]:
        coordinates[category]["mouth"] = np.asarray(
            coordinates[category]["mouth"],
            dtype=np.float32,
        )
        coordinates[category]["cover"] = np.asarray(
            coordinates[category]["cover"],
            dtype=np.float32,
        )

        print(
            f"[INFO] Loaded core-aligned local coordinates: "
            f"{category}, n={coordinates[category]['mouth'].shape[0]}"
        )

    return coordinates, records


# =============================================================================
# Representative structures
# =============================================================================

def load_representative_local_coordinates(baseline_data: dict):
    reference_full_ca = np.asarray(
        baseline_data["reference_full_ca"],
        dtype=float,
    )
    core_indices = np.asarray(baseline_data["core_indices"], dtype=int)
    mouth_indices = np.asarray(baseline_data["mouth_indices"], dtype=int)
    cover_indices = np.asarray(baseline_data["cover_indices"], dtype=int)
    expected_resnames = np.asarray(baseline_data["ca_resnames"], dtype="U8")
    expected_count = int(reference_full_ca.shape[0])

    result = {}

    for category, pdb_path in REPRESENTATIVE_STRUCTURES.items():
        if not pdb_path.is_file():
            raise FileNotFoundError(
                f"Missing Figure 6D representative PDB:\n{pdb_path}"
            )

        universe = mda.Universe(str(pdb_path))
        ca_atoms = universe.select_atoms("protein and name CA")

        assert_ca_compatibility(
            ca_atoms,
            expected_count,
            expected_resnames,
            str(pdb_path),
        )

        full_ca = np.asarray(ca_atoms.positions, dtype=float).copy()
        aligned = align_full_ca_to_reference(
            full_ca,
            reference_full_ca,
            core_indices,
        )

        result[category] = {
            "mouth": aligned[mouth_indices],
            "cover": aligned[cover_indices],
            "pdb_path": str(pdb_path),
        }

    return result


# =============================================================================
# RMSD calculation
# =============================================================================

def calculate_all_values(
    baseline_data: dict,
    rare_coordinates: dict,
    rare_records: list[dict],
    representative_coordinates: dict,
):
    baseline_mouth = np.asarray(
        baseline_data["mouth_coordinates"],
        dtype=float,
    )
    baseline_cover = np.asarray(
        baseline_data["cover_coordinates"],
        dtype=float,
    )
    baseline_times = np.asarray(baseline_data["times_ps"], dtype=float)
    baseline_frames = np.asarray(baseline_data["frame_indices"], dtype=int)

    rng = np.random.default_rng(RANDOM_SEED)

    if baseline_mouth.shape[0] <= BASELINE_CONTROL_N:
        control_indices = np.arange(baseline_mouth.shape[0], dtype=int)
    else:
        control_indices = np.sort(
            rng.choice(
                baseline_mouth.shape[0],
                size=BASELINE_CONTROL_N,
                replace=False,
            )
        )

    value_rows = []

    print(
        f"[INFO] Calculating baseline internal control, "
        f"n={control_indices.size}."
    )

    for position, sample_index in enumerate(control_indices, start=1):
        mouth_value, mouth_neighbor = baseline_internal_nearest_rmsd(
            sample_index,
            baseline_mouth,
            baseline_times,
            BASELINE_TIME_EXCLUSION_PS,
        )

        cover_value, cover_neighbor = baseline_internal_nearest_rmsd(
            sample_index,
            baseline_cover,
            baseline_times,
            BASELINE_TIME_EXCLUSION_PS,
        )

        value_rows.append({
            "category": "Baseline internal control",
            "strategy": "Baseline",
            "run_name": "shared_baseline",
            "segment": "p0_1us",
            "frame_index": int(baseline_frames[sample_index]),
            "time_ps": float(baseline_times[sample_index]),
            "nearest_mouth_rmsd_A": mouth_value,
            "nearest_mouth_baseline_index": int(mouth_neighbor),
            "nearest_mouth_baseline_frame": int(baseline_frames[mouth_neighbor]),
            "nearest_mouth_baseline_time_ps": float(baseline_times[mouth_neighbor]),
            "nearest_cover_rmsd_A": cover_value,
            "nearest_cover_baseline_index": int(cover_neighbor),
            "nearest_cover_baseline_frame": int(baseline_frames[cover_neighbor]),
            "nearest_cover_baseline_time_ps": float(baseline_times[cover_neighbor]),
            "trajectory_file": "",
            "topology_file": "",
        })

        if position % 50 == 0:
            print(
                f"[INFO] Baseline internal-control samples completed: "
                f"{position}/{control_indices.size}"
            )

    record_indices = defaultdict(int)

    for category in CATEGORY_ORDER[1:]:
        mouth_query = rare_coordinates[category]["mouth"]
        cover_query = rare_coordinates[category]["cover"]

        category_records = [
            record
            for record in rare_records
            if record["category"] == category
        ]

        if mouth_query.shape[0] != len(category_records):
            raise ValueError(
                f"Record/coordinate count mismatch for {category}: "
                f"{len(category_records)} vs {mouth_query.shape[0]}"
            )

        for index, record in enumerate(category_records):
            mouth_value, mouth_neighbor = nearest_rmsd_to_baseline(
                mouth_query[index],
                baseline_mouth,
            )

            cover_value, cover_neighbor = nearest_rmsd_to_baseline(
                cover_query[index],
                baseline_cover,
            )

            value_rows.append({
                **record,
                "nearest_mouth_rmsd_A": mouth_value,
                "nearest_mouth_baseline_index": int(mouth_neighbor),
                "nearest_mouth_baseline_frame": int(baseline_frames[mouth_neighbor]),
                "nearest_mouth_baseline_time_ps": float(baseline_times[mouth_neighbor]),
                "nearest_cover_rmsd_A": cover_value,
                "nearest_cover_baseline_index": int(cover_neighbor),
                "nearest_cover_baseline_frame": int(baseline_frames[cover_neighbor]),
                "nearest_cover_baseline_time_ps": float(baseline_times[cover_neighbor]),
            })

        print(
            f"[INFO] Completed nearest-baseline local RMSD: "
            f"{category}, n={mouth_query.shape[0]}"
        )

    representative_rows = []

    for category in CATEGORY_ORDER[1:]:
        representative = representative_coordinates[category]

        mouth_value, mouth_neighbor = nearest_rmsd_to_baseline(
            representative["mouth"],
            baseline_mouth,
        )

        cover_value, cover_neighbor = nearest_rmsd_to_baseline(
            representative["cover"],
            baseline_cover,
        )

        representative_rows.append({
            "category": category,
            "representative_pdb": representative["pdb_path"],
            "nearest_mouth_rmsd_A": mouth_value,
            "nearest_mouth_baseline_index": int(mouth_neighbor),
            "nearest_mouth_baseline_frame": int(baseline_frames[mouth_neighbor]),
            "nearest_mouth_baseline_time_ps": float(baseline_times[mouth_neighbor]),
            "nearest_cover_rmsd_A": cover_value,
            "nearest_cover_baseline_index": int(cover_neighbor),
            "nearest_cover_baseline_frame": int(baseline_frames[cover_neighbor]),
            "nearest_cover_baseline_time_ps": float(baseline_times[cover_neighbor]),
        })

    return value_rows, representative_rows


# =============================================================================
# Summaries
# =============================================================================

def summarize_values(value_rows: list[dict]) -> list[dict]:
    table = pd.DataFrame(value_rows)
    summary_rows = []

    metric_definitions = [
        (
            "Mouth residues 55–90",
            "nearest_mouth_rmsd_A",
        ),
        (
            "FG cover residues 198–203",
            "nearest_cover_rmsd_A",
        ),
    ]

    for region, column in metric_definitions:
        for category in CATEGORY_ORDER:
            values = table.loc[
                table["category"] == category,
                column,
            ].dropna().to_numpy(dtype=float)

            if values.size == 0:
                continue

            summary_rows.append({
                "region": region,
                "category": category,
                "n_frames": int(values.size),
                "mean_rmsd_A": float(np.mean(values)),
                "sd_rmsd_A": float(np.std(values, ddof=1)) if values.size > 1 else math.nan,
                "median_rmsd_A": float(np.median(values)),
                "q1_rmsd_A": float(np.percentile(values, 25)),
                "q3_rmsd_A": float(np.percentile(values, 75)),
                "minimum_rmsd_A": float(np.min(values)),
                "maximum_rmsd_A": float(np.max(values)),
            })

    return summary_rows


# =============================================================================
# Plotting
# =============================================================================

def add_distribution_panel(
    axis,
    values_table: pd.DataFrame,
    representative_table: pd.DataFrame,
    metric_column: str,
    panel_title: str,
    region_label: str,
    random_seed_offset: int,
):
    positions = np.arange(len(CATEGORY_ORDER), dtype=float)

    datasets = [
        values_table.loc[
            values_table["category"] == category,
            metric_column,
        ].dropna().to_numpy(dtype=float)
        for category in CATEGORY_ORDER
    ]

    violins = axis.violinplot(
        datasets,
        positions=positions,
        widths=0.78,
        showmeans=False,
        showmedians=False,
        showextrema=False,
        bw_method=0.25,
    )

    for body, category in zip(violins["bodies"], CATEGORY_ORDER):
        body.set_facecolor(CATEGORY_COLORS[category])
        body.set_edgecolor("black")
        body.set_linewidth(0.85)
        body.set_alpha(0.82)

    box = axis.boxplot(
        datasets,
        positions=positions,
        widths=0.24,
        patch_artist=True,
        showfliers=False,
        medianprops={
            "color": "black",
            "linewidth": 1.7,
        },
        boxprops={
            "facecolor": "white",
            "edgecolor": "black",
            "linewidth": 0.9,
            "alpha": 0.88,
        },
        whiskerprops={
            "color": "black",
            "linewidth": 0.9,
        },
        capprops={
            "color": "black",
            "linewidth": 0.9,
        },
    )

    rng = np.random.default_rng(RANDOM_SEED + random_seed_offset)

    for position, category, values in zip(
        positions,
        CATEGORY_ORDER,
        datasets,
    ):
        jitter = rng.normal(
            loc=0.0,
            scale=0.055,
            size=values.size,
        )

        axis.scatter(
            np.full(values.size, position) + jitter,
            values,
            s=13,
            color=CATEGORY_COLORS[category],
            alpha=0.23 if values.size > 50 else 0.34,
            edgecolors="none",
            zorder=2,
        )

    representative_map = {
        row["category"]: float(row[metric_column])
        for _, row in representative_table.iterrows()
    }

    for position, category in zip(positions[1:], CATEGORY_ORDER[1:]):
        value = representative_map[category]

        axis.scatter(
            position,
            value,
            marker="*",
            s=145,
            facecolor="black",
            edgecolor="white",
            linewidth=0.75,
            zorder=6,
        )

    baseline_values = datasets[0]
    baseline_median = float(np.median(baseline_values))

    axis.axhline(
        baseline_median,
        color="#606060",
        linestyle="--",
        linewidth=1.0,
        zorder=0,
    )

    labels = []
    for category, values in zip(CATEGORY_ORDER, datasets):
        labels.append(
            CATEGORY_LABELS[category]
            + f"\n$\\it{{n}}$={values.size}"
        )

    axis.set_xticks(positions)
    axis.set_xticklabels(labels)
    axis.set_title(panel_title, pad=8, fontweight="semibold")
    axis.set_ylabel(region_label)

    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(direction="out")
    axis.set_axisbelow(True)
    axis.yaxis.grid(
        True,
        linestyle="--",
        linewidth=0.55,
        alpha=0.40,
    )

    return baseline_median, datasets


def make_figure(
    value_rows: list[dict],
    representative_rows: list[dict],
):
    values_table = pd.DataFrame(value_rows)
    representative_table = pd.DataFrame(representative_rows)

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(13.8, 6.4),
        sharey=False,
    )

    mouth_median, mouth_sets = add_distribution_panel(
        axes[0],
        values_table,
        representative_table,
        "nearest_mouth_rmsd_A",
        "Mouth region (residues 55–90)",
        "Nearest-baseline mouth Cα RMSD\nafter core alignment (Å)",
        random_seed_offset=10,
    )

    cover_median, cover_sets = add_distribution_panel(
        axes[1],
        values_table,
        representative_table,
        "nearest_cover_rmsd_A",
        "FG-cover region (residues 198–203)",
        "Nearest-baseline FG-cover Cα RMSD\nafter core alignment (Å)",
        random_seed_offset=20,
    )

    # Use a shared upper limit only when it does not strongly compress one panel.
    all_values = np.concatenate(
        [
            *mouth_sets,
            *cover_sets,
        ]
    )
    overall_upper = float(np.percentile(all_values, 99.5))
    overall_max = float(np.max(all_values))
    y_upper = max(overall_upper * 1.12, overall_max * 1.03, 0.5)

    axes[0].set_ylim(bottom=0.0, top=y_upper)
    axes[1].set_ylim(bottom=0.0, top=y_upper)

    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="*",
            linestyle="none",
            markersize=11,
            markerfacecolor="black",
            markeredgecolor="white",
            label="Figure 6D representative frame",
        ),
        plt.Line2D(
            [0],
            [0],
            color="#606060",
            linestyle="--",
            linewidth=1.0,
            label="Baseline internal-control median",
        ),
    ]

    figure.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=2,
        frameon=False,
        fontsize=10.2,
    )

    if SHOW_TITLE:
        figure.suptitle(
            TITLE,
            fontsize=16,
            y=1.025,
        )

    figure.subplots_adjust(
        left=0.075,
        right=0.985,
        bottom=0.22,
        top=0.88,
        wspace=0.20,
    )

    output_stem = OUTDIR / "Figure7B_core_aligned_local_rmsd_fullmouth"
    output_paths = [
        output_stem.with_suffix(".png"),
        output_stem.with_suffix(".svg"),
        output_stem.with_suffix(".pdf"),
    ]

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

    return output_paths, mouth_median, cover_median


# =============================================================================
# Text summary
# =============================================================================

def write_summary(
    summary_rows: list[dict],
    representative_rows: list[dict],
    output_paths: list[Path],
    mouth_control_median: float,
    cover_control_median: float,
) -> Path:
    lines = [
        "Figure 7B summary: core-aligned local gating-region RMSD",
        "=" * 86,
        "",
        (
            "All structures were aligned using protein Cα atoms excluding "
            "residues 55–90 and 198–203. Local mouth and FG-cover RMSDs were "
            "then calculated without local re-fitting."
        ),
        "",
        (
            f"Baseline internal-control median mouth RMSD: "
            f"{mouth_control_median:.4f} Å"
        ),
        (
            f"Baseline internal-control median FG-cover RMSD: "
            f"{cover_control_median:.4f} Å"
        ),
        "",
    ]

    for region in [
        "Mouth residues 55–90",
        "FG cover residues 198–203",
    ]:
        lines.extend([
            region,
            "-" * len(region),
        ])

        for row in summary_rows:
            if row["region"] != region:
                continue

            lines.append(
                f"{row['category']}: n={row['n_frames']}; "
                f"median={row['median_rmsd_A']:.4f} Å; "
                f"IQR={row['q1_rmsd_A']:.4f}–{row['q3_rmsd_A']:.4f} Å"
            )

        lines.append("")

    lines.extend([
        "Figure 6D representative structures",
        "-" * 36,
    ])

    for row in representative_rows:
        lines.append(
            f"{row['category']}: mouth={row['nearest_mouth_rmsd_A']:.4f} Å; "
            f"FG cover={row['nearest_cover_rmsd_A']:.4f} Å"
        )

    lines.extend([
        "",
        "Interpretation caution:",
        (
            "The displayed n values are trajectory-frame counts, not "
            "independent experimental replicates. The distributions are "
            "descriptive ensemble comparisons. Any inferential test should "
            "use replicate-, cycle-, or block-level resampling."
        ),
        "",
        "Figure outputs:",
        *[str(path) for path in output_paths],
        "",
    ])

    summary_path = OUTDIR / "Figure7B_summary_fullmouth.txt"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    print("[INFO] Starting Figure 7B core-aligned local RMSD workflow.")

    selected_frames = load_selected_frame_table()
    baseline_data = build_or_load_baseline_cache()

    rare_coordinates, rare_records = load_aligned_rare_state_coordinates(
        selected_frames,
        baseline_data,
    )

    representative_coordinates = load_representative_local_coordinates(
        baseline_data
    )

    value_rows, representative_rows = calculate_all_values(
        baseline_data,
        rare_coordinates,
        rare_records,
        representative_coordinates,
    )

    summary_rows = summarize_values(value_rows)

    value_csv = OUTDIR / "Figure7B_local_rmsd_values_fullmouth.csv"
    summary_csv = OUTDIR / "Figure7B_local_rmsd_summary_fullmouth.csv"
    representative_csv = (
        OUTDIR
        / "Figure7B_representative_local_rmsd_fullmouth.csv"
    )

    write_csv(value_csv, value_rows)
    write_csv(summary_csv, summary_rows)
    write_csv(representative_csv, representative_rows)

    output_paths, mouth_control_median, cover_control_median = make_figure(
        value_rows,
        representative_rows,
    )

    summary_txt = write_summary(
        summary_rows,
        representative_rows,
        output_paths,
        mouth_control_median,
        cover_control_median,
    )

    print()
    print("Figure 7B completed.")
    print("=" * 90)

    for region in [
        "Mouth residues 55–90",
        "FG cover residues 198–203",
    ]:
        print(region)

        for row in summary_rows:
            if row["region"] != region:
                continue

            print(
                f"  {row['category']}: n={row['n_frames']}; "
                f"median={row['median_rmsd_A']:.4f} Å; "
                f"IQR={row['q1_rmsd_A']:.4f}–"
                f"{row['q3_rmsd_A']:.4f} Å"
            )

        print()

    print("Figure 6D representative structures")
    for row in representative_rows:
        print(
            f"  {row['category']}: "
            f"mouth={row['nearest_mouth_rmsd_A']:.4f} Å; "
            f"cover={row['nearest_cover_rmsd_A']:.4f} Å"
        )

    print()
    print("Outputs:")
    for path in [
        value_csv,
        summary_csv,
        representative_csv,
        summary_txt,
        *output_paths,
        BASELINE_CACHE,
    ]:
        print(path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
