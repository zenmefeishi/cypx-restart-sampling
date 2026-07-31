#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Figure 7A — three-dimensional structural novelty of all exact Figure 6C cells.

This script analyzes all 32 intelligent-discovery grid cells reported by
Figure 6C, rather than only the four representative cells used in Figure 6D.

Exact Figure 6C intersection classes
------------------------------------
MSM–RMSD only                  9 cells
AL+RL only                     1 cell
Deep Adaptive only             8 cells
MSM–RMSD + AL+RL only         11 cells
AL+RL + Deep Adaptive only     1 cell
All three                      2 cells

Analysis hierarchy
------------------
1. For every Figure 6C cell, identify the strategy/strategies defining its
   exact intersection class.
2. Recompute run-level robust support from restart-only CV data. A run is a
   supporting run when it contributes at least 3 frames to that cell.
3. Within every supporting run, select temporally separated real frames
   (>= 1 ns within the same cycle), with a maximum of 15 frames per run.
4. Repair periodic-boundary fragmentation, align all structures using the
   stable protein Cα core (all protein Cα except residues 55–90 and 198–203),
   and compute each selected frame's nearest Cα RMSD to the shared 1 μs
   baseline ensemble.
5. Avoid frame-level pseudoreplication by hierarchical aggregation:
       frame RMSDs -> run median -> strategy median -> cell median.
   Thus, every Figure 6C cell contributes exactly one equally weighted point.
6. Plot the 32 cell-level points in the six exact intersection classes.
   Figure 6D representative cells are marked with black stars.
7. Add the shared-baseline internal-control median, IQR, and 95th percentile.

The main output is a cell-level strip/scatter plot. Frame-, run-, strategy-,
and cell-level CSV files are also written for auditability and later Figure 7B
analysis.

Dependencies
------------
numpy, matplotlib, MDAnalysis

Install MDAnalysis when needed:
    pip install MDAnalysis

Run
---
cd /mnt/d/cypx
python3 -m py_compile make_figure7A_all_exact_cells_cell_level_rmsd_fullmouth.py
python3 -u make_figure7A_all_exact_cells_cell_level_rmsd_fullmouth.py \
  2>&1 | tee \
  paper/figure7A_all_exact_cells_cell_level_rmsd_fullmouth/run_summary_stdout.txt
"""

from __future__ import annotations

import csv
import math
import re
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

FIGURE6C_CELLS_CSV = (
    ROOT
    / "paper"
    / "figure6C_intelligent_overlap_fullmouth"
    / "Figure6C_intersection_cells_fullmouth.csv"
)

FIGURE6D_SELECTED_CSV = (
    ROOT
    / "paper"
    / "figure6D_representative_rare_states_fullmouth"
    / "Figure6D_selected_states_fullmouth.csv"
)

CV_CACHE_ROOT = ROOT / "_figure3_cv_cache_fullmouth_55_90"

OUTDIR = (
    ROOT
    / "paper"
    / "figure7A_all_exact_cells_cell_level_rmsd_fullmouth"
)
OUTDIR.mkdir(parents=True, exist_ok=True)

BASELINE_CACHE_NPZ = (
    OUTDIR
    / "Figure7A_aligned_baseline_cache_pbc_fixed_fullmouth.npz"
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
# Strategies, runs, exact intersection classes
# =============================================================================

STRATEGIES = [
    "MSM–RMSD",
    "AL+RL",
    "Deep Adaptive",
]

RUNS = {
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

MEMBER_COLUMNS = {
    "MSM–RMSD": "msm_rmsd_member",
    "AL+RL": "al_rl_member",
    "Deep Adaptive": "deep_adaptive_member",
}

SUPPORT_COLUMNS = {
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

CATEGORY_TICK_LABELS = {
    "MSM–RMSD only": "MSM–RMSD\nonly",
    "AL+RL only": "AL+RL\nonly",
    "Deep Adaptive only": "Deep Adaptive\nonly",
    "MSM–RMSD + AL+RL only": "MSM–RMSD +\nAL+RL only",
    "AL+RL + Deep Adaptive only": "AL+RL +\nDeep Adaptive only",
    "All three": "All three",
}

FIG6D_CATEGORY_TO_EXACT = {
    "MSM–RMSD-specific": "MSM–RMSD only",
    "AL+RL-specific": "AL+RL only",
    "Deep-Adaptive-specific": "Deep Adaptive only",
    "Shared by all three": "All three",
}


# =============================================================================
# Analysis settings
# =============================================================================

# A run robustly supports a cell when at least this many restart-only frames
# fall inside that cell, matching the Figure 6B/6C operational definition.
ROBUST_FRAMES_PER_RUN = 3

# Temporal thinning is applied within each individual 0.2 μs cycle.
MIN_TIME_SEPARATION_NS = 1.0
MAX_FRAMES_PER_SUPPORTING_RUN = 15

# Shared baseline settings.
BASELINE_STRIDE = 1
BASELINE_CONTROL_QUERY_COUNT = 300
BASELINE_SELF_EXCLUSION_NS = 5.0

# Pairwise RMSD batch size.
PAIRWISE_BATCH_SIZE = 32

# Stable-core alignment definition.
MOUTH_RESID_START = 55
MOUTH_RESID_END = 90
COVER_RESID_START = 198
COVER_RESID_END = 203

# Reproducible point jitter.
RANDOM_SEED = 20260722

# Figure settings.
SHOW_TITLE = False
TITLE = (
    "Three-dimensional structural novelty of all replicate-supported "
    "intelligent-discovery cells"
)
FIGSIZE = (11.4, 6.5)
PNG_DPI = 600

plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 14,
    "axes.titlesize": 15,
    "xtick.labelsize": 9.7,
    "ytick.labelsize": 11,
    "axes.linewidth": 1.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


# =============================================================================
# Generic helpers
# =============================================================================

def first_existing(candidates: list[Path]) -> Path:
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Could not locate any usable file among:\n"
        + "\n".join(str(path) for path in candidates)
    )


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing CSV input:\n{path}")
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"CSV contains no rows:\n{path}")
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows supplied for:\n{path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_bool(value) -> bool:
    cleaned = str(value).strip().lower()
    if cleaned in {"true", "1", "yes", "y", "t"}:
        return True
    if cleaned in {"false", "0", "no", "n", "f", ""}:
        return False
    raise ValueError(f"Cannot parse Boolean value: {value!r}")


def evenly_spaced_indices(length: int, count: int) -> np.ndarray:
    if length <= 0 or count <= 0:
        return np.asarray([], dtype=int)
    if length <= count:
        return np.arange(length, dtype=int)
    return np.unique(
        np.rint(np.linspace(0, length - 1, num=count)).astype(int)
    )


def percentile_summary(values: np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "median": float(np.median(array)),
        "q1": float(np.percentile(array, 25)),
        "q3": float(np.percentile(array, 75)),
        "p95": float(np.percentile(array, 95)),
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
    }


# =============================================================================
# Figure 6C cells and Figure 6D representative-cell markers
# =============================================================================

def normalize_cell(row: dict) -> dict:
    required = [
        "x_index",
        "y_index",
        "d_mouth_left_A",
        "d_mouth_right_A",
        "d_cover_lower_A",
        "d_cover_upper_A",
        *MEMBER_COLUMNS.values(),
        *SUPPORT_COLUMNS.values(),
    ]
    missing = [column for column in required if column not in row]
    if missing:
        raise KeyError(
            "Figure 6C cell table is missing columns: " + ", ".join(missing)
        )

    membership = tuple(
        parse_bool(row[MEMBER_COLUMNS[strategy]])
        for strategy in STRATEGIES
    )
    if membership not in MEMBERSHIP_TO_CATEGORY:
        raise ValueError(
            f"Unsupported or empty membership pattern: {membership}"
        )

    x_index = int(float(row["x_index"]))
    y_index = int(float(row["y_index"]))

    normalized = {
        "cell_id": f"x{x_index:02d}_y{y_index:02d}",
        "x_index": x_index,
        "y_index": y_index,
        "exact_category": MEMBERSHIP_TO_CATEGORY[membership],
        "membership": membership,
        "d_mouth_left_A": float(row["d_mouth_left_A"]),
        "d_mouth_right_A": float(row["d_mouth_right_A"]),
        "d_cover_lower_A": float(row["d_cover_lower_A"]),
        "d_cover_upper_A": float(row["d_cover_upper_A"]),
    }

    for strategy in STRATEGIES:
        normalized[MEMBER_COLUMNS[strategy]] = parse_bool(
            row[MEMBER_COLUMNS[strategy]]
        )
        normalized[SUPPORT_COLUMNS[strategy]] = int(
            float(row[SUPPORT_COLUMNS[strategy]])
        )

    return normalized


def load_exact_cells() -> list[dict]:
    cells = [normalize_cell(row) for row in read_csv(FIGURE6C_CELLS_CSV)]

    counts = defaultdict(int)
    for cell in cells:
        counts[cell["exact_category"]] += 1

    print("[INFO] Exact Figure 6C intersection-cell counts:")
    for category in CATEGORY_ORDER:
        observed = counts.get(category, 0)
        expected = EXPECTED_CATEGORY_COUNTS[category]
        print(f"[INFO]   {category}: {observed} cells")
        if observed != expected:
            print(
                f"[WARNING] Expected {expected} cells for {category}, "
                f"but found {observed}. The script will use the CSV as source of truth."
            )

    if len(cells) != 32:
        print(
            f"[WARNING] Expected 32 Figure 6C cells, found {len(cells)}. "
            "The script will continue using all available rows."
        )

    return sorted(
        cells,
        key=lambda cell: (
            CATEGORY_ORDER.index(cell["exact_category"]),
            cell["x_index"],
            cell["y_index"],
        ),
    )


def load_figure6d_representative_cell_keys() -> set[tuple[int, int]]:
    if not FIGURE6D_SELECTED_CSV.is_file():
        print(
            f"[WARNING] Figure 6D selected-state table was not found:\n"
            f"{FIGURE6D_SELECTED_CSV}\n"
            "Representative-cell stars will not be drawn."
        )
        return set()

    keys = set()
    for row in read_csv(FIGURE6D_SELECTED_CSV):
        category = row.get("category", "")
        if category not in FIG6D_CATEGORY_TO_EXACT:
            continue
        keys.add(
            (
                int(float(row["x_index"])),
                int(float(row["y_index"])),
            )
        )
    return keys


# =============================================================================
# CV-cache loading and robust-support frame selection
# =============================================================================

def read_xvg_time_value(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing XVG file:\n{path}")

    times = []
    values = []
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith(("#", "@")):
                continue
            fields = stripped.split()
            if len(fields) < 2:
                continue
            try:
                times.append(float(fields[0]))
                values.append(float(fields[-1]))
            except ValueError:
                continue

    time_array = np.asarray(times, dtype=float)
    value_array = np.asarray(values, dtype=float)
    if value_array.size == 0:
        raise ValueError(f"No numeric XVG data in:\n{path}")

    finite = value_array[np.isfinite(value_array)]
    if finite.size == 0:
        raise ValueError(f"No finite XVG values in:\n{path}")

    # GROMACS distances are generally in nm; convert to Å.
    if float(np.median(finite)) < 10.0:
        value_array *= 10.0

    return time_array, value_array


def discover_segments(cache_directory: Path) -> list[str]:
    pattern = re.compile(r"^d_mouth_(c\d{2}_0p2us)\.xvg$")
    segments = []
    for path in sorted(cache_directory.glob("d_mouth_c*_0p2us.xvg")):
        match = pattern.match(path.name)
        if match is None:
            continue
        segment = match.group(1)
        if (cache_directory / f"d_cover_{segment}.xvg").is_file():
            segments.append(segment)
    return segments


def load_all_cv_data() -> dict[tuple[str, str], dict[str, np.ndarray]]:
    data = {}
    all_runs = [run for strategy in STRATEGIES for run in RUNS[strategy]]

    for run_name in all_runs:
        cache_directory = CV_CACHE_ROOT / run_name
        if not cache_directory.is_dir():
            raise FileNotFoundError(
                f"Missing full-mouth CV cache directory:\n{cache_directory}"
            )

        segments = discover_segments(cache_directory)
        if not segments:
            raise RuntimeError(f"No cycle CV files found in:\n{cache_directory}")

        for segment in segments:
            mouth_time, mouth = read_xvg_time_value(
                cache_directory / f"d_mouth_{segment}.xvg"
            )
            cover_time, cover = read_xvg_time_value(
                cache_directory / f"d_cover_{segment}.xvg"
            )
            count = min(
                mouth_time.size,
                mouth.size,
                cover_time.size,
                cover.size,
            )
            data[(run_name, segment)] = {
                "time_ps": mouth_time[:count],
                "d_mouth_A": mouth[:count],
                "d_cover_A": cover[:count],
            }

        print(f"[INFO] Loaded CV data: {run_name}, {len(segments)} cycles")

    return data


def values_inside_cell(
    mouth: np.ndarray,
    cover: np.ndarray,
    cell: dict,
) -> np.ndarray:
    return (
        np.isfinite(mouth)
        & np.isfinite(cover)
        & (mouth >= cell["d_mouth_left_A"])
        & (mouth < cell["d_mouth_right_A"])
        & (cover >= cell["d_cover_lower_A"])
        & (cover < cell["d_cover_upper_A"])
    )


def temporally_thin_records(records: list[dict]) -> list[dict]:
    """Thin records within each cycle and cap the final per-run contribution."""
    minimum_gap_ps = MIN_TIME_SEPARATION_NS * 1000.0
    by_segment = defaultdict(list)
    for record in records:
        by_segment[record["segment"]].append(record)

    thinned = []
    for segment in sorted(by_segment):
        ordered = sorted(
            by_segment[segment],
            key=lambda record: (record["time_ps"], record["frame_index"]),
        )
        last_time = -math.inf
        for record in ordered:
            if record["time_ps"] - last_time >= minimum_gap_ps:
                thinned.append(record)
                last_time = record["time_ps"]

    thinned = sorted(
        thinned,
        key=lambda record: (
            record["segment"],
            record["time_ps"],
            record["frame_index"],
        ),
    )

    if len(thinned) > MAX_FRAMES_PER_SUPPORTING_RUN:
        indices = evenly_spaced_indices(
            len(thinned),
            MAX_FRAMES_PER_SUPPORTING_RUN,
        )
        thinned = [thinned[int(index)] for index in indices]

    return thinned


def collect_selected_frame_records(
    cells: list[dict],
    cv_data: dict[tuple[str, str], dict[str, np.ndarray]],
) -> tuple[list[dict], list[dict]]:
    """
    Return selected frame records and a support-audit table.

    Only runs with >= ROBUST_FRAMES_PER_RUN raw matching frames are included.
    Only strategies belonging to the cell's exact Figure 6C class are queried.
    """
    selected_records = []
    audit_rows = []

    for cell in cells:
        active_strategies = [
            strategy
            for strategy, member in zip(STRATEGIES, cell["membership"])
            if member
        ]

        cell_selected_count = 0

        for strategy in active_strategies:
            computed_supporting_runs = 0

            for replicate_index, run_name in enumerate(RUNS[strategy], start=1):
                raw_records = []

                run_segments = sorted(
                    segment
                    for candidate_run, segment in cv_data
                    if candidate_run == run_name
                )

                for segment in run_segments:
                    arrays = cv_data[(run_name, segment)]
                    mask = values_inside_cell(
                        arrays["d_mouth_A"],
                        arrays["d_cover_A"],
                        cell,
                    )
                    for frame_index in np.flatnonzero(mask):
                        raw_records.append({
                            "cell_id": cell["cell_id"],
                            "x_index": cell["x_index"],
                            "y_index": cell["y_index"],
                            "exact_category": cell["exact_category"],
                            "strategy": strategy,
                            "replicate": replicate_index,
                            "run_name": run_name,
                            "segment": segment,
                            "frame_index": int(frame_index),
                            "time_ps": float(arrays["time_ps"][frame_index]),
                            "d_mouth_A": float(arrays["d_mouth_A"][frame_index]),
                            "d_cover_A": float(arrays["d_cover_A"][frame_index]),
                        })

                is_supporting = len(raw_records) >= ROBUST_FRAMES_PER_RUN
                selected_for_run = (
                    temporally_thin_records(raw_records)
                    if is_supporting
                    else []
                )

                if is_supporting:
                    computed_supporting_runs += 1
                    selected_records.extend(selected_for_run)
                    cell_selected_count += len(selected_for_run)

                audit_rows.append({
                    "cell_id": cell["cell_id"],
                    "x_index": cell["x_index"],
                    "y_index": cell["y_index"],
                    "exact_category": cell["exact_category"],
                    "strategy": strategy,
                    "run_name": run_name,
                    "raw_matching_frames": len(raw_records),
                    "robust_supporting_run": is_supporting,
                    "selected_decorrelated_frames": len(selected_for_run),
                })

            expected_support = int(cell[SUPPORT_COLUMNS[strategy]])
            if computed_supporting_runs != expected_support:
                print(
                    f"[WARNING] {cell['cell_id']} / {strategy}: computed "
                    f"{computed_supporting_runs} supporting runs, Figure 6C CSV "
                    f"reports {expected_support}. Check whether the original "
                    "Figure 6B support calculation used identical restart-only inputs."
                )

        if cell_selected_count == 0:
            raise RuntimeError(
                f"No decorrelated frames were selected for {cell['cell_id']} "
                f"({cell['exact_category']})."
            )

        print(
            f"[INFO] {cell['cell_id']} | {cell['exact_category']}: "
            f"selected {cell_selected_count} frames"
        )

    return selected_records, audit_rows


# =============================================================================
# Trajectory/topology discovery
# =============================================================================

def find_trajectory_file(run_name: str, segment: str) -> Path:
    run_directory = ROOT / run_name
    for candidate in [
        run_directory / f"{segment}.xtc",
        run_directory / f"{segment}.trr",
    ]:
        if candidate.is_file():
            return candidate

    for extension in ["xtc", "trr"]:
        matches = sorted(run_directory.rglob(f"{segment}.{extension}"))
        if matches:
            return matches[0]

    raise FileNotFoundError(
        f"Could not locate trajectory for {run_name}/{segment}"
    )


def find_topology_file(run_name: str, segment: str) -> Path:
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
# Core alignment and PBC repair
# =============================================================================

def make_alignment_masks(
    resids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
            "Stable-core selection contains fewer than three Cα atoms."
        )

    return core_mask, mouth_mask, cover_mask


def align_coordinates_to_reference(
    mobile_coordinates: np.ndarray,
    reference_coordinates: np.ndarray,
    core_mask: np.ndarray,
) -> np.ndarray:
    mobile = np.asarray(mobile_coordinates, dtype=float)
    reference = np.asarray(reference_coordinates, dtype=float)

    mobile_core = mobile[core_mask]
    reference_core = reference[core_mask]

    mobile_center = mobile_core.mean(axis=0)
    reference_center = reference_core.mean(axis=0)

    mobile_centered = mobile_core - mobile_center
    reference_centered = reference_core - reference_center

    covariance = mobile_centered.T @ reference_centered
    u_matrix, _singular_values, v_transpose = np.linalg.svd(covariance)

    correction = np.eye(3)
    correction[2, 2] = np.sign(np.linalg.det(u_matrix @ v_transpose))
    rotation = u_matrix @ correction @ v_transpose

    aligned = (mobile - mobile_center) @ rotation + reference_center
    return np.asarray(aligned, dtype=np.float32)


def assert_compatible_ca_atoms(
    expected_resids: np.ndarray,
    expected_resnames: np.ndarray,
    atom_group,
    source_label: str,
) -> None:
    observed_resids = np.asarray(atom_group.resids, dtype=int)
    observed_resnames = np.asarray(atom_group.resnames, dtype=str)

    if observed_resids.shape != expected_resids.shape:
        raise ValueError(
            f"Cα count mismatch for {source_label}: "
            f"{observed_resids.size} versus {expected_resids.size}"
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
# Shared baseline loading and cache
# =============================================================================

def load_or_build_aligned_baseline() -> dict:
    baseline_tpr = first_existing(BASELINE_TPR_CANDIDATES)
    baseline_trajectory = first_existing(BASELINE_TRAJECTORY_CANDIDATES)

    signature = (
        str(baseline_tpr),
        str(baseline_trajectory),
        int(BASELINE_STRIDE),
        "pbc_fixed_core_alignment_v1",
    )

    if BASELINE_CACHE_NPZ.is_file():
        cached = np.load(BASELINE_CACHE_NPZ, allow_pickle=False)
        cached_signature = (
            str(cached["baseline_tpr"].item()),
            str(cached["baseline_trajectory"].item()),
            int(cached["baseline_stride"].item()),
            str(cached["cache_version"].item()),
        )
        if cached_signature == signature:
            print(f"[INFO] Loading aligned baseline cache:\n{BASELINE_CACHE_NPZ}")
            resids = np.asarray(cached["resids"], dtype=int)
            core_mask, mouth_mask, cover_mask = make_alignment_masks(resids)
            return {
                "coordinates": np.asarray(cached["coordinates"], dtype=np.float32),
                "frame_indices": np.asarray(cached["frame_indices"], dtype=int),
                "times_ps": np.asarray(cached["times_ps"], dtype=float),
                "resids": resids,
                "resnames": np.asarray(cached["resnames"], dtype=str),
                "reference_coordinates": np.asarray(
                    cached["reference_coordinates"], dtype=np.float32
                ),
                "core_mask": core_mask,
                "mouth_mask": mouth_mask,
                "cover_mask": cover_mask,
                "baseline_tpr": baseline_tpr,
                "baseline_trajectory": baseline_trajectory,
            }

    print(f"[INFO] Baseline TPR: {baseline_tpr}")
    print(f"[INFO] Baseline trajectory: {baseline_trajectory}")

    universe = mda.Universe(str(baseline_tpr), str(baseline_trajectory))
    protein_atoms = universe.select_atoms("protein")
    ca_atoms = universe.select_atoms("protein and name CA")

    if ca_atoms.n_atoms == 0:
        raise ValueError("No protein Cα atoms found in baseline trajectory.")

    resids = np.asarray(ca_atoms.resids, dtype=int)
    resnames = np.asarray(ca_atoms.resnames, dtype=str)
    core_mask, mouth_mask, cover_mask = make_alignment_masks(resids)

    universe.trajectory[0]
    safely_make_whole(protein_atoms, "baseline reference frame")
    reference_coordinates = np.asarray(ca_atoms.positions, dtype=np.float32).copy()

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
            print(f"[INFO] Aligned baseline frames: {len(coordinates)}")

    coordinate_array = np.asarray(coordinates, dtype=np.float32)
    frame_index_array = np.asarray(frame_indices, dtype=int)
    time_array = np.asarray(times_ps, dtype=float)

    np.savez_compressed(
        BASELINE_CACHE_NPZ,
        coordinates=coordinate_array,
        frame_indices=frame_index_array,
        times_ps=time_array,
        resids=resids,
        resnames=resnames,
        reference_coordinates=reference_coordinates,
        baseline_tpr=np.asarray(str(baseline_tpr)),
        baseline_trajectory=np.asarray(str(baseline_trajectory)),
        baseline_stride=np.asarray(BASELINE_STRIDE),
        cache_version=np.asarray("pbc_fixed_core_alignment_v1"),
    )

    print(f"[INFO] Saved aligned baseline cache:\n{BASELINE_CACHE_NPZ}")

    return {
        "coordinates": coordinate_array,
        "frame_indices": frame_index_array,
        "times_ps": time_array,
        "resids": resids,
        "resnames": resnames,
        "reference_coordinates": reference_coordinates,
        "core_mask": core_mask,
        "mouth_mask": mouth_mask,
        "cover_mask": cover_mask,
        "baseline_tpr": baseline_tpr,
        "baseline_trajectory": baseline_trajectory,
    }


# =============================================================================
# Load and align all selected rare-state frames
# =============================================================================

def load_aligned_selected_frames(
    records: list[dict],
    baseline_data: dict,
) -> tuple[np.ndarray, list[dict]]:
    expected_resids = baseline_data["resids"]
    expected_resnames = baseline_data["resnames"]
    reference = baseline_data["reference_coordinates"]
    core_mask = baseline_data["core_mask"]

    records_by_source = defaultdict(list)
    for output_index, record in enumerate(records):
        records_by_source[(record["run_name"], record["segment"])].append(
            (output_index, record)
        )

    loaded_coordinates = [None] * len(records)
    loaded_metadata = [None] * len(records)

    for (run_name, segment), indexed_records in sorted(records_by_source.items()):
        trajectory_path = find_trajectory_file(run_name, segment)
        topology_path = find_topology_file(run_name, segment)

        universe = mda.Universe(str(topology_path), str(trajectory_path))
        protein_atoms = universe.select_atoms("protein")
        ca_atoms = universe.select_atoms("protein and name CA")

        assert_compatible_ca_atoms(
            expected_resids,
            expected_resnames,
            ca_atoms,
            f"{run_name}/{segment}",
        )

        for output_index, record in indexed_records:
            frame_index = int(record["frame_index"])
            if frame_index >= len(universe.trajectory):
                raise IndexError(
                    f"Frame {frame_index} outside {run_name}/{segment} "
                    f"(n={len(universe.trajectory)})."
                )

            universe.trajectory[frame_index]
            safely_make_whole(
                protein_atoms,
                f"{run_name}/{segment}, frame {frame_index}",
            )
            aligned = align_coordinates_to_reference(
                ca_atoms.positions,
                reference,
                core_mask,
            )

            loaded_coordinates[output_index] = aligned
            metadata = dict(record)
            metadata["trajectory_file"] = str(trajectory_path)
            metadata["topology_file"] = str(topology_path)
            loaded_metadata[output_index] = metadata

        print(
            f"[INFO] Loaded selected frames: {run_name}/{segment}, "
            f"n={len(indexed_records)}"
        )

    if any(coordinate is None for coordinate in loaded_coordinates):
        raise RuntimeError("Failed to load all selected rare-state frames.")

    return (
        np.asarray(loaded_coordinates, dtype=np.float32),
        loaded_metadata,
    )


# =============================================================================
# Nearest-baseline RMSD calculations
# =============================================================================

def pairwise_nearest_indices(
    query_coordinates: np.ndarray,
    reference_coordinates: np.ndarray,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    query = np.asarray(query_coordinates, dtype=np.float32)
    reference = np.asarray(reference_coordinates, dtype=np.float32)

    if query.ndim != 3 or reference.ndim != 3:
        raise ValueError("Coordinates must have shape (frames, atoms, 3).")
    if query.shape[1:] != reference.shape[1:]:
        raise ValueError(
            f"Coordinate-shape mismatch: {query.shape[1:]} vs "
            f"{reference.shape[1:]}"
        )

    atom_count = query.shape[1]
    query_flat = query.reshape(query.shape[0], -1)
    reference_flat = reference.reshape(reference.shape[0], -1)
    reference_norm = np.einsum("ij,ij->i", reference_flat, reference_flat)

    minimum_rmsd = np.empty(query.shape[0], dtype=float)
    nearest_index = np.empty(query.shape[0], dtype=int)

    for start in range(0, query.shape[0], batch_size):
        stop = min(start + batch_size, query.shape[0])
        batch = query_flat[start:stop]
        batch_norm = np.einsum("ij,ij->i", batch, batch)[:, None]
        squared = (
            batch_norm
            + reference_norm[None, :]
            - 2.0 * (batch @ reference_flat.T)
        )
        squared = np.maximum(squared, 0.0)
        squared /= float(atom_count)

        local_indices = np.argmin(squared, axis=1)
        local_values = squared[np.arange(stop - start), local_indices]

        nearest_index[start:stop] = local_indices
        minimum_rmsd[start:stop] = np.sqrt(local_values)

        print(f"[INFO] Nearest-baseline RMSD frames: {stop}/{query.shape[0]}")

    return minimum_rmsd, nearest_index


def baseline_internal_control(
    baseline_data: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coordinates = baseline_data["coordinates"]
    times_ps = baseline_data["times_ps"]

    query_indices = evenly_spaced_indices(
        coordinates.shape[0],
        BASELINE_CONTROL_QUERY_COUNT,
    )

    flattened = coordinates.reshape(coordinates.shape[0], -1)
    norms = np.einsum("ij,ij->i", flattened, flattened)
    atom_count = coordinates.shape[1]

    nearest_rmsd = np.empty(query_indices.size, dtype=float)
    nearest_indices = np.empty(query_indices.size, dtype=int)
    exclusion_ps = BASELINE_SELF_EXCLUSION_NS * 1000.0

    for output_index, query_index in enumerate(query_indices):
        query_vector = flattened[query_index]
        squared = (
            norms[query_index]
            + norms
            - 2.0 * (flattened @ query_vector)
        )
        squared = np.maximum(squared, 0.0)

        excluded = (
            np.abs(times_ps - times_ps[query_index]) <= exclusion_ps
        )
        squared[excluded] = np.inf

        if not np.any(np.isfinite(squared)):
            raise RuntimeError(
                "No temporally separated baseline reference remained for "
                "the internal-control calculation."
            )

        reference_index = int(np.argmin(squared))
        nearest_indices[output_index] = reference_index
        nearest_rmsd[output_index] = math.sqrt(
            float(squared[reference_index]) / float(atom_count)
        )

    return nearest_rmsd, query_indices, nearest_indices


# =============================================================================
# Frame-, run-, strategy-, and cell-level output tables
# =============================================================================

def build_frame_level_rows(
    metadata: list[dict],
    nearest_rmsd: np.ndarray,
    nearest_indices: np.ndarray,
    baseline_data: dict,
) -> list[dict]:
    rows = []
    baseline_frames = baseline_data["frame_indices"]
    baseline_times = baseline_data["times_ps"]

    for record, rmsd_value, nearest_index in zip(
        metadata,
        nearest_rmsd,
        nearest_indices,
    ):
        row = dict(record)
        row["nearest_global_ca_rmsd_A"] = float(rmsd_value)
        row["nearest_baseline_array_index"] = int(nearest_index)
        row["nearest_baseline_frame"] = int(baseline_frames[nearest_index])
        row["nearest_baseline_time_ps"] = float(baseline_times[nearest_index])
        row["nearest_baseline_time_ns"] = float(
            baseline_times[nearest_index] / 1000.0
        )
        rows.append(row)

    return rows


def aggregate_hierarchically(
    frame_rows: list[dict],
    representative_keys: set[tuple[int, int]],
) -> tuple[list[dict], list[dict], list[dict]]:
    # Run level: median of decorrelated frame RMSDs.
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
        run_groups[key].append(float(row["nearest_global_ca_rmsd_A"]))

    run_rows = []
    for key, values in sorted(run_groups.items()):
        cell_id, x_index, y_index, category, strategy, run_name = key
        run_rows.append({
            "cell_id": cell_id,
            "x_index": x_index,
            "y_index": y_index,
            "exact_category": category,
            "strategy": strategy,
            "run_name": run_name,
            "n_selected_frames": len(values),
            "run_median_nearest_global_ca_rmsd_A": float(np.median(values)),
            "run_q1_nearest_global_ca_rmsd_A": float(np.percentile(values, 25)),
            "run_q3_nearest_global_ca_rmsd_A": float(np.percentile(values, 75)),
        })

    # Strategy level: median of supporting-run medians.
    strategy_groups = defaultdict(list)
    for row in run_rows:
        key = (
            row["cell_id"],
            row["x_index"],
            row["y_index"],
            row["exact_category"],
            row["strategy"],
        )
        strategy_groups[key].append(
            float(row["run_median_nearest_global_ca_rmsd_A"])
        )

    strategy_rows = []
    for key, values in sorted(strategy_groups.items()):
        cell_id, x_index, y_index, category, strategy = key
        strategy_rows.append({
            "cell_id": cell_id,
            "x_index": x_index,
            "y_index": y_index,
            "exact_category": category,
            "strategy": strategy,
            "n_supporting_runs": len(values),
            "strategy_median_of_run_medians_rmsd_A": float(np.median(values)),
            "strategy_min_run_median_rmsd_A": float(np.min(values)),
            "strategy_max_run_median_rmsd_A": float(np.max(values)),
        })

    # Cell level: median of strategy-level medians, giving equal strategy weight
    # to pairwise/all-three shared cells.
    cell_groups = defaultdict(list)
    for row in strategy_rows:
        key = (
            row["cell_id"],
            row["x_index"],
            row["y_index"],
            row["exact_category"],
        )
        cell_groups[key].append(
            float(row["strategy_median_of_run_medians_rmsd_A"])
        )

    frame_counts_by_cell = defaultdict(int)
    run_counts_by_cell = defaultdict(set)
    for row in frame_rows:
        frame_counts_by_cell[row["cell_id"]] += 1
        run_counts_by_cell[row["cell_id"]].add(
            (row["strategy"], row["run_name"])
        )

    cell_rows = []
    for key, values in sorted(cell_groups.items()):
        cell_id, x_index, y_index, category = key
        cell_rows.append({
            "cell_id": cell_id,
            "x_index": x_index,
            "y_index": y_index,
            "exact_category": category,
            "n_supporting_strategies": len(values),
            "n_supporting_runs": len(run_counts_by_cell[cell_id]),
            "n_selected_frames": frame_counts_by_cell[cell_id],
            "cell_median_of_strategy_medians_rmsd_A": float(np.median(values)),
            "cell_min_strategy_median_rmsd_A": float(np.min(values)),
            "cell_max_strategy_median_rmsd_A": float(np.max(values)),
            "figure6d_representative_cell": (
                (int(x_index), int(y_index)) in representative_keys
            ),
        })

    return run_rows, strategy_rows, cell_rows


def build_baseline_control_rows(
    control_rmsd: np.ndarray,
    query_indices: np.ndarray,
    reference_indices: np.ndarray,
    baseline_data: dict,
) -> list[dict]:
    rows = []
    for value, query_index, reference_index in zip(
        control_rmsd,
        query_indices,
        reference_indices,
    ):
        rows.append({
            "query_array_index": int(query_index),
            "query_baseline_frame": int(
                baseline_data["frame_indices"][query_index]
            ),
            "query_baseline_time_ns": float(
                baseline_data["times_ps"][query_index] / 1000.0
            ),
            "nearest_reference_array_index": int(reference_index),
            "nearest_reference_baseline_frame": int(
                baseline_data["frame_indices"][reference_index]
            ),
            "nearest_reference_baseline_time_ns": float(
                baseline_data["times_ps"][reference_index] / 1000.0
            ),
            "baseline_internal_nearest_global_ca_rmsd_A": float(value),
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
        rows_by_category[row["exact_category"]].append(row)

    figure, axis = plt.subplots(figsize=FIGSIZE, dpi=PNG_DPI)

    # Baseline internal-control reference band and lines.
    axis.axhspan(
        baseline_summary["q1"],
        baseline_summary["q3"],
        color="#BDBDBD",
        alpha=0.20,
        zorder=0,
    )
    axis.axhline(
        baseline_summary["median"],
        color="#666666",
        linestyle="--",
        linewidth=1.25,
        zorder=1,
    )
    axis.axhline(
        baseline_summary["p95"],
        color="#666666",
        linestyle="-.",
        linewidth=1.15,
        zorder=1,
    )

    rng = np.random.default_rng(RANDOM_SEED)
    all_values = []

    for category_index, category in enumerate(CATEGORY_ORDER):
        category_rows = sorted(
            rows_by_category.get(category, []),
            key=lambda row: (row["x_index"], row["y_index"]),
        )
        values = np.asarray(
            [
                float(row["cell_median_of_strategy_medians_rmsd_A"])
                for row in category_rows
            ],
            dtype=float,
        )
        all_values.extend(values.tolist())

        if values.size == 0:
            continue

        if values.size == 1:
            jitter = np.asarray([0.0])
        else:
            jitter = rng.uniform(-0.16, 0.16, size=values.size)

        x_values = category_index + jitter
        color = CATEGORY_COLORS[category]

        regular_mask = np.asarray(
            [not bool(row["figure6d_representative_cell"]) for row in category_rows]
        )
        representative_mask = ~regular_mask

        if np.any(regular_mask):
            axis.scatter(
                x_values[regular_mask],
                values[regular_mask],
                s=56,
                facecolor=color,
                edgecolor="black",
                linewidth=0.65,
                alpha=0.88,
                zorder=4,
            )

        if np.any(representative_mask):
            axis.scatter(
                x_values[representative_mask],
                values[representative_mask],
                marker="*",
                s=190,
                facecolor=color,
                edgecolor="black",
                linewidth=1.0,
                zorder=6,
            )

        # Equal-weight class median, shown only when at least two cells exist.
        if values.size >= 2:
            category_median = float(np.median(values))
            axis.plot(
                [category_index - 0.24, category_index + 0.24],
                [category_median, category_median],
                color="black",
                linewidth=2.1,
                solid_capstyle="round",
                zorder=5,
            )

    x_labels = []
    for category in CATEGORY_ORDER:
        n_cells = len(rows_by_category.get(category, []))
        x_labels.append(
            f"{CATEGORY_TICK_LABELS[category]}\n"
            f"$n$={n_cells} cell{'s' if n_cells != 1 else ''}"
        )

    axis.set_xticks(np.arange(len(CATEGORY_ORDER)))
    axis.set_xticklabels(x_labels)
    axis.set_ylabel(
        "Cell-level median nearest-baseline Cα RMSD\n"
        "after core alignment (Å)"
    )

    if SHOW_TITLE:
        axis.set_title(TITLE, pad=10)

    # Use a closed plotting frame for the final manuscript figure.
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)

    # Keep ticks only on the conventional left and bottom axes while
    # retaining the top and right frame lines.
    axis.tick_params(
        direction="out",
        top=False,
        right=False,
    )
    axis.set_axisbelow(True)
    axis.yaxis.grid(True, linestyle="--", linewidth=0.55, alpha=0.32)

    maximum = max(all_values + [baseline_summary["p95"]])
    minimum = min(all_values + [baseline_summary["q1"]])
    padding = max(0.18, 0.12 * (maximum - minimum))
    axis.set_ylim(max(0.0, minimum - padding), maximum + 1.35 * padding)
    axis.margins(x=0.06)

    legend_handles = [
        Line2D(
            [0], [0],
            marker="*",
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor="black",
            markersize=12,
            label="Figure 6D representative cell",
        ),
        Line2D(
            [0], [0],
            color="black",
            linewidth=2.1,
            label="Exact-class median",
        ),
        Line2D(
            [0], [0],
            color="#666666",
            linestyle="--",
            linewidth=1.25,
            label="Baseline internal-control median",
        ),
        Patch(
            facecolor="#BDBDBD",
            edgecolor="none",
            alpha=0.30,
            label="Baseline internal-control IQR",
        ),
        Line2D(
            [0], [0],
            color="#666666",
            linestyle="-.",
            linewidth=1.15,
            label="Baseline internal-control 95th percentile",
        ),
    ]

    # Place the legend just above the plotting frame so that it does not
    # cover the upper MSM–RMSD-only data points.
    axis.legend(
        handles=legend_handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.015),
        borderaxespad=0.0,
        frameon=False,
        fontsize=9.3,
        ncol=2,
        columnspacing=1.5,
        handlelength=2.4,
    )

    # Reserve vertical space for the externally positioned legend.
    figure.subplots_adjust(
        left=0.105,
        right=0.985,
        bottom=0.205,
        top=0.82 if not SHOW_TITLE else 0.78,
    )

    output_stem = OUTDIR / "Figure7A_all_exact_cells_cell_level_rmsd_fullmouth"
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
    figure.savefig(output_paths[1], bbox_inches="tight", facecolor="white")
    figure.savefig(output_paths[2], bbox_inches="tight", facecolor="white")
    plt.close(figure)

    return output_paths


# =============================================================================
# Summary report
# =============================================================================

def write_summary_report(
    cells: list[dict],
    frame_rows: list[dict],
    run_rows: list[dict],
    strategy_rows: list[dict],
    cell_rows: list[dict],
    baseline_summary: dict[str, float],
    output_paths: tuple[Path, Path, Path],
) -> Path:
    rows_by_category = defaultdict(list)
    for row in cell_rows:
        rows_by_category[row["exact_category"]].append(row)

    overall_above_p95 = sum(
        float(row["cell_median_of_strategy_medians_rmsd_A"])
        > baseline_summary["p95"]
        for row in cell_rows
    )

    lines = [
        "Figure 7A — all exact Figure 6C cells: cell-level nearest-baseline Cα RMSD",
        "=" * 96,
        "",
        "Analysis hierarchy:",
        "  frame RMSD -> supporting-run median -> strategy median -> cell median",
        "",
        f"Figure 6C cells analyzed: {len(cells)}",
        f"Decorrelated trajectory frames analyzed: {len(frame_rows)}",
        f"Supporting run×cell observations: {len(run_rows)}",
        f"Supporting strategy×cell observations: {len(strategy_rows)}",
        "",
        "Baseline internal control:",
        f"  median = {baseline_summary['median']:.4f} Å",
        f"  IQR = {baseline_summary['q1']:.4f}–{baseline_summary['q3']:.4f} Å",
        f"  95th percentile = {baseline_summary['p95']:.4f} Å",
        "",
        (
            f"Cells above the baseline internal-control 95th percentile: "
            f"{overall_above_p95}/{len(cell_rows)}"
        ),
        "",
    ]

    for category in CATEGORY_ORDER:
        category_rows = rows_by_category.get(category, [])
        values = np.asarray(
            [
                float(row["cell_median_of_strategy_medians_rmsd_A"])
                for row in category_rows
            ],
            dtype=float,
        )
        lines.append(category)
        lines.append("-" * len(category))
        lines.append(f"  n_cells = {values.size}")
        if values.size:
            lines.append(f"  median cell RMSD = {np.median(values):.4f} Å")
            lines.append(
                f"  range = {np.min(values):.4f}–{np.max(values):.4f} Å"
            )
            above = int(np.sum(values > baseline_summary["p95"]))
            lines.append(
                f"  cells above baseline p95 = {above}/{values.size}"
            )
        lines.append("")

    lines.extend([
        "Figure outputs:",
        *[f"  {path}" for path in output_paths],
        "",
        "Interpretation note:",
        "  Each plotted point is one Figure 6C grid cell, not one trajectory frame.",
        "  Pairwise/all-three cells use equal strategy weighting after equal run weighting.",
        "  The plot is therefore not dominated by high-occupancy cells or by strategies",
        "  contributing more raw frames.",
    ])

    summary_path = OUTDIR / "Figure7A_summary_all_exact_cells_fullmouth.txt"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    print("[INFO] Starting Figure 7A all-exact-cell workflow.")

    cells = load_exact_cells()
    representative_keys = load_figure6d_representative_cell_keys()

    cv_data = load_all_cv_data()
    selected_records, support_audit_rows = collect_selected_frame_records(
        cells,
        cv_data,
    )

    selected_frames_csv = (
        OUTDIR / "Figure7A_selected_decorrelated_frames_all_exact_cells.csv"
    )
    support_audit_csv = (
        OUTDIR / "Figure7A_supporting_run_audit_all_exact_cells.csv"
    )
    write_csv(selected_frames_csv, selected_records)
    write_csv(support_audit_csv, support_audit_rows)

    baseline_data = load_or_build_aligned_baseline()
    rare_coordinates, loaded_metadata = load_aligned_selected_frames(
        selected_records,
        baseline_data,
    )

    nearest_rmsd, nearest_indices = pairwise_nearest_indices(
        rare_coordinates,
        baseline_data["coordinates"],
        PAIRWISE_BATCH_SIZE,
    )

    frame_rows = build_frame_level_rows(
        loaded_metadata,
        nearest_rmsd,
        nearest_indices,
        baseline_data,
    )

    run_rows, strategy_rows, cell_rows = aggregate_hierarchically(
        frame_rows,
        representative_keys,
    )

    if len(cell_rows) != len(cells):
        raise RuntimeError(
            f"Cell-level output contains {len(cell_rows)} cells, but Figure 6C "
            f"input contains {len(cells)} cells."
        )

    control_rmsd, control_queries, control_references = baseline_internal_control(
        baseline_data
    )
    baseline_summary = percentile_summary(control_rmsd)
    baseline_control_rows = build_baseline_control_rows(
        control_rmsd,
        control_queries,
        control_references,
        baseline_data,
    )

    frame_csv = OUTDIR / "Figure7A_frame_level_nearest_baseline_rmsd.csv"
    run_csv = OUTDIR / "Figure7A_run_level_summary.csv"
    strategy_csv = OUTDIR / "Figure7A_strategy_level_summary.csv"
    cell_csv = OUTDIR / "Figure7A_cell_level_summary.csv"
    baseline_csv = OUTDIR / "Figure7A_baseline_internal_control.csv"

    write_csv(frame_csv, frame_rows)
    write_csv(run_csv, run_rows)
    write_csv(strategy_csv, strategy_rows)
    write_csv(cell_csv, cell_rows)
    write_csv(baseline_csv, baseline_control_rows)

    output_paths = make_figure(cell_rows, baseline_summary)
    summary_path = write_summary_report(
        cells,
        frame_rows,
        run_rows,
        strategy_rows,
        cell_rows,
        baseline_summary,
        output_paths,
    )

    overall_above_p95 = sum(
        float(row["cell_median_of_strategy_medians_rmsd_A"])
        > baseline_summary["p95"]
        for row in cell_rows
    )

    print()
    print("Figure 7A completed.")
    print("=" * 92)
    print(
        f"Baseline internal control: median={baseline_summary['median']:.4f} Å; "
        f"IQR={baseline_summary['q1']:.4f}–{baseline_summary['q3']:.4f} Å; "
        f"p95={baseline_summary['p95']:.4f} Å"
    )
    print(
        f"Cells above baseline p95: {overall_above_p95}/{len(cell_rows)}"
    )

    rows_by_category = defaultdict(list)
    for row in cell_rows:
        rows_by_category[row["exact_category"]].append(row)

    for category in CATEGORY_ORDER:
        values = np.asarray(
            [
                float(row["cell_median_of_strategy_medians_rmsd_A"])
                for row in rows_by_category.get(category, [])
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
    for path in [
        selected_frames_csv,
        support_audit_csv,
        frame_csv,
        run_csv,
        strategy_csv,
        cell_csv,
        baseline_csv,
        summary_path,
        *output_paths,
        BASELINE_CACHE_NPZ,
    ]:
        print(path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
