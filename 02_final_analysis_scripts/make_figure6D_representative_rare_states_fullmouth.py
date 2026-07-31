#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
make_figure6D_representative_rare_states_fullmouth.py

Figure 6D workflow:
Representative real structures for strategy-specific and shared
baseline-sparse states.

The script performs five linked tasks:

1. Reads the exact intersection classes produced for Figure 6C.
2. Selects one reproducible grid state from each of four categories:
       - MSM–RMSD-specific
       - AL+RL-specific
       - Deep-Adaptive-specific
       - shared by all three intelligent strategies
3. Locates real restart-trajectory frames inside each selected grid cell.
4. Writes an executable GROMACS extraction script and ChimeraX render scripts.
5. Produces:
       - a state-selection QC map;
       - a final 2 × 2 structure panel when the four rendered PNGs exist.

The selection uses the same Figure 6B/6C definition:

    eligible baseline-sparse
    AND Random support < 2 replicates
    AND intelligent-strategy support >= 2 replicates

No interpolated or artificial structure is generated. Every selected structure
is tied to a real frame from a restart trajectory.

Inputs
------
1. Figure 6C cell table:
   /mnt/d/cypx/paper/figure6C_intelligent_overlap_fullmouth/
       Figure6C_intersection_cells_fullmouth.csv

2. Full-mouth CV cache:
   /mnt/d/cypx/_figure3_cv_cache_fullmouth_55_90/<run_name>/
       d_mouth_c01_0p2us.xvg ... d_mouth_c20_0p2us.xvg
       d_cover_c01_0p2us.xvg ... d_cover_c20_0p2us.xvg

3. Original run directories:
   /mnt/d/cypx/<run_name>/

4. Optional shared baseline FEL:
   /mnt/d/cypx/paper/figure2_fixed_grid_occupancy_fel/baseline/
       Shared_baseline_FEL.npz

Outputs
-------
/mnt/d/cypx/paper/figure6D_representative_rare_states_fullmouth/

    Figure6D_state_selection_map_fullmouth.png/.svg/.pdf
    Figure6D_selected_states_fullmouth.csv
    Figure6D_candidate_frames_fullmouth.csv
    Figure6D_summary_fullmouth.txt

    extract_figure6D_representative_frames.sh

    chimerax/
        render_all_figure6D.cxc
        render_MSM_RMSD_specific.cxc
        render_AL_RL_specific.cxc
        render_Deep_Adaptive_specific.cxc
        render_All_three_shared.cxc

    structures/
        predicted output PDB paths after running the extraction shell script

    renders/
        predicted ChimeraX PNG outputs

    Figure6D_representative_structures_fullmouth.png/.svg/.pdf
        generated automatically after all four render PNGs exist

Typical workflow
----------------
python3 make_figure6D_representative_rare_states_fullmouth.py

bash paper/figure6D_representative_rare_states_fullmouth/\
extract_figure6D_representative_frames.sh

Open ChimeraX and run:
    open /mnt/d/cypx/paper/figure6D_representative_rare_states_fullmouth/\
chimerax/render_all_figure6D.cxc

Then rerun:
python3 make_figure6D_representative_rare_states_fullmouth.py
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import shlex
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle


# ============================================================================
# Paths
# ============================================================================

ROOT = Path("/mnt/d/cypx")

FIGURE6C_CELLS = (
    ROOT
    / "paper"
    / "figure6C_intelligent_overlap_fullmouth"
    / "Figure6C_intersection_cells_fullmouth.csv"
)

CACHE_ROOT = (
    ROOT
    / "_figure3_cv_cache_fullmouth_55_90"
)

BASELINE_FEL_NPZ = (
    ROOT
    / "paper"
    / "figure2_fixed_grid_occupancy_fel"
    / "baseline"
    / "Shared_baseline_FEL.npz"
)

OUTDIR = (
    ROOT
    / "paper"
    / "figure6D_representative_rare_states_fullmouth"
)

STRUCTURE_DIR = OUTDIR / "structures"
RENDER_DIR = OUTDIR / "renders"
CHIMERAX_DIR = OUTDIR / "chimerax"

for directory in [
    OUTDIR,
    STRUCTURE_DIR,
    RENDER_DIR,
    CHIMERAX_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================================
# Strategy/run definitions
# ============================================================================

STRATEGIES = [
    "MSM–RMSD",
    "AL+RL",
    "Deep Adaptive",
]

RUNS = {
    "Random": [
        "random",
        "random1",
        "random2",
    ],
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

SUPPORT_COLUMNS = {
    "MSM–RMSD": "msm_rmsd_support_replicates",
    "AL+RL": "al_rl_support_replicates",
    "Deep Adaptive": "deep_adaptive_support_replicates",
}

MEMBER_COLUMNS = {
    "MSM–RMSD": "msm_rmsd_member",
    "AL+RL": "al_rl_member",
    "Deep Adaptive": "deep_adaptive_member",
}


# ============================================================================
# Category definitions
# ============================================================================

CATEGORY_ORDER = [
    "MSM–RMSD-specific",
    "AL+RL-specific",
    "Deep-Adaptive-specific",
    "Shared by all three",
]

CATEGORY_MEMBERSHIP = {
    "MSM–RMSD-specific": (
        True,
        False,
        False,
    ),
    "AL+RL-specific": (
        False,
        True,
        False,
    ),
    "Deep-Adaptive-specific": (
        False,
        False,
        True,
    ),
    "Shared by all three": (
        True,
        True,
        True,
    ),
}

CATEGORY_ACTIVE_STRATEGIES = {
    "MSM–RMSD-specific": [
        "MSM–RMSD",
    ],
    "AL+RL-specific": [
        "AL+RL",
    ],
    "Deep-Adaptive-specific": [
        "Deep Adaptive",
    ],
    "Shared by all three": [
        "MSM–RMSD",
        "AL+RL",
        "Deep Adaptive",
    ],
}

CATEGORY_COLORS = {
    "MSM–RMSD-specific": "#F28E2B",
    "AL+RL-specific": "#59A14F",
    "Deep-Adaptive-specific": "#E15759",
    "Shared by all three": "#4C4C4C",
}

CATEGORY_SAFE_NAMES = {
    "MSM–RMSD-specific": "MSM_RMSD_specific",
    "AL+RL-specific": "AL_RL_specific",
    "Deep-Adaptive-specific": "Deep_Adaptive_specific",
    "Shared by all three": "All_three_shared",
}

# Optional manual cell overrides.
# Use (x_index, y_index), or leave as None for automatic selection.
MANUAL_CELL_OVERRIDES = {
    "MSM–RMSD-specific": None,
    "AL+RL-specific": None,
    "Deep-Adaptive-specific": None,
    "Shared by all three": None,
}


# ============================================================================
# Grid and plotting settings
# ============================================================================

X_MIN = 24.0
X_MAX = 34.0
Y_MIN = 21.0
Y_MAX = 29.0

N_X = 18
N_Y = 18

X_EDGES = np.linspace(
    X_MIN,
    X_MAX,
    N_X + 1,
)

Y_EDGES = np.linspace(
    Y_MIN,
    Y_MAX,
    N_Y + 1,
)

SHOW_SELECTION_MAP_TITLE = True
SELECTION_MAP_TITLE = (
    "Representative intelligent-discovery states selected for structure analysis"
)

SHOW_BASELINE_CONTOURS = True
BASELINE_CONTOUR_LEVELS = [
    2.0,
    4.0,
    6.0,
    8.0,
]

PNG_DPI = 600
SELECTION_MAP_FIGSIZE = (
    11.4,
    8.7,
)

STRUCTURE_PANEL_FIGSIZE = (
    11.0,
    9.0,
)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 14,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "axes.linewidth": 1.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


# ============================================================================
# Frame/extraction settings
# ============================================================================

TOP_CANDIDATES_PER_CATEGORY = 30

# GROMACS group numbers used in the generated extraction shell script.
# Standard GROMACS numbering is commonly:
#   1 = Protein
#   0 = System
# Change these in the shell script if your index differs.
DEFAULT_CENTER_GROUP = 1
DEFAULT_OUTPUT_GROUP = 0

GMX_COMMAND = "gmx"

# ChimeraX display definitions, consistent with the earlier CypX figures.
MOUTH_RESIDUES = "55-90"
COVER_RESIDUES = "198-203"

# If all four rendered PNGs already exist, assemble the final structure panel.
ASSEMBLE_IF_RENDERS_EXIST = True


# ============================================================================
# Generic helpers
# ============================================================================

def parse_bool(
    value,
) -> bool:
    cleaned = str(
        value
    ).strip().lower()

    if cleaned in {
        "true",
        "1",
        "yes",
        "y",
        "t",
    }:
        return True

    if cleaned in {
        "false",
        "0",
        "no",
        "n",
        "f",
        "",
    }:
        return False

    raise ValueError(
        f"Cannot parse Boolean value: {value!r}"
    )


def read_csv(
    path: Path,
) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing input CSV:\n{path}"
        )

    with path.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        rows = list(
            csv.DictReader(
                handle
            )
        )

    if not rows:
        raise ValueError(
            f"Input CSV contains no rows:\n{path}"
        )

    return rows


def write_csv(
    path: Path,
    rows: list[dict],
) -> None:
    if not rows:
        raise ValueError(
            f"No rows supplied for output:\n{path}"
        )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(
            rows
        )


def category_membership(
    row: dict,
) -> tuple[bool, bool, bool]:
    return tuple(
        parse_bool(
            row[
                MEMBER_COLUMNS[
                    strategy
                ]
            ]
        )
        for strategy in STRATEGIES
    )


def safe_float(
    value,
    default: float = math.nan,
) -> float:
    try:
        return float(
            value
        )
    except (TypeError, ValueError):
        return default


# ============================================================================
# Baseline FEL
# ============================================================================

def load_baseline_fel():
    if not BASELINE_FEL_NPZ.is_file():
        return None

    data = np.load(
        BASELINE_FEL_NPZ,
        allow_pickle=False,
    )

    if not {
        "X",
        "Y",
        "F",
    }.issubset(
        data.files
    ):
        return None

    x_values = np.asarray(
        data[
            "X"
        ],
        dtype=float,
    )

    y_values = np.asarray(
        data[
            "Y"
        ],
        dtype=float,
    )

    free_energy = np.asarray(
        data[
            "F"
        ],
        dtype=float,
    )

    if free_energy.shape == (
        x_values.size,
        y_values.size,
    ):
        free_energy = free_energy.T

    elif free_energy.shape != (
        y_values.size,
        x_values.size,
    ):
        return None

    x_mesh, y_mesh = np.meshgrid(
        x_values,
        y_values,
        indexing="xy",
    )

    masked_energy = np.ma.masked_invalid(
        free_energy
    )

    if masked_energy.count() == 0:
        minimum_xy = None
    else:
        flat_index = int(
            np.nanargmin(
                np.asarray(
                    masked_energy.filled(
                        np.nan
                    )
                )
            )
        )

        y_index, x_index = np.unravel_index(
            flat_index,
            free_energy.shape,
        )

        minimum_xy = (
            float(
                x_values[
                    x_index
                ]
            ),
            float(
                y_values[
                    y_index
                ]
            ),
        )

    return {
        "X": x_mesh,
        "Y": y_mesh,
        "F": masked_energy,
        "minimum_xy": minimum_xy,
    }


# ============================================================================
# Cell selection
# ============================================================================

def validate_figure6c_columns(
    rows: list[dict],
) -> None:
    required = {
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
        "random_support_replicates",
        "msm_rmsd_support_replicates",
        "al_rl_support_replicates",
        "deep_adaptive_support_replicates",
        "msm_rmsd_member",
        "al_rl_member",
        "deep_adaptive_member",
    }

    missing = (
        required
        - set(
            rows[0].keys()
        )
    )

    if missing:
        raise KeyError(
            "Missing required Figure 6C columns: "
            + ", ".join(
                sorted(
                    missing
                )
            )
        )


def normalize_cell_row(
    row: dict,
) -> dict:
    return {
        "x_index":
            int(
                float(
                    row[
                        "x_index"
                    ]
                )
            ),

        "y_index":
            int(
                float(
                    row[
                        "y_index"
                    ]
                )
            ),

        "d_mouth_left_A":
            float(
                row[
                    "d_mouth_left_A"
                ]
            ),

        "d_mouth_right_A":
            float(
                row[
                    "d_mouth_right_A"
                ]
            ),

        "d_mouth_center_A":
            float(
                row[
                    "d_mouth_center_A"
                ]
            ),

        "d_cover_lower_A":
            float(
                row[
                    "d_cover_lower_A"
                ]
            ),

        "d_cover_upper_A":
            float(
                row[
                    "d_cover_upper_A"
                ]
            ),

        "d_cover_center_A":
            float(
                row[
                    "d_cover_center_A"
                ]
            ),

        "baseline_count":
            int(
                float(
                    row[
                        "baseline_count"
                    ]
                )
            ),

        "eligible_baseline_sparse":
            parse_bool(
                row[
                    "eligible_baseline_sparse"
                ]
            ),

        "random_support_replicates":
            int(
                float(
                    row[
                        "random_support_replicates"
                    ]
                )
            ),

        "msm_rmsd_support_replicates":
            int(
                float(
                    row[
                        "msm_rmsd_support_replicates"
                    ]
                )
            ),

        "al_rl_support_replicates":
            int(
                float(
                    row[
                        "al_rl_support_replicates"
                    ]
                )
            ),

        "deep_adaptive_support_replicates":
            int(
                float(
                    row[
                        "deep_adaptive_support_replicates"
                    ]
                )
            ),

        "membership":
            category_membership(
                row
            ),
    }


def category_candidates(
    cells: list[dict],
    category: str,
) -> list[dict]:
    target_membership = CATEGORY_MEMBERSHIP[
        category
    ]

    return [
        cell
        for cell in cells
        if (
            cell[
                "membership"
            ]
            == target_membership
        )
    ]


def cell_selection_rank(
    cell: dict,
    category: str,
    baseline_minimum_xy,
    category_centroid,
):
    active_strategies = CATEGORY_ACTIVE_STRATEGIES[
        category
    ]

    supports = [
        cell[
            SUPPORT_COLUMNS[
                strategy
            ]
        ]
        for strategy in active_strategies
    ]

    minimum_active_support = min(
        supports
    )

    total_active_support = sum(
        supports
    )

    baseline_count = cell[
        "baseline_count"
    ]

    x_center = cell[
        "d_mouth_center_A"
    ]

    y_center = cell[
        "d_cover_center_A"
    ]

    if baseline_minimum_xy is None:
        distance_from_baseline = 0.0
    else:
        distance_from_baseline = math.dist(
            (
                x_center,
                y_center,
            ),
            baseline_minimum_xy,
        )

    centroid_distance = math.dist(
        (
            x_center,
            y_center,
        ),
        category_centroid,
    )

    # Sort ascending. Negative terms therefore prioritize larger values.
    return (
        -minimum_active_support,
        -total_active_support,
        baseline_count,
        centroid_distance,
        -distance_from_baseline,
        cell[
            "x_index"
        ],
        cell[
            "y_index"
        ],
    )


def select_representative_cells(
    cells: list[dict],
    baseline_minimum_xy,
) -> dict[str, dict]:
    selected = {}

    for category in CATEGORY_ORDER:
        candidates = category_candidates(
            cells,
            category,
        )

        if not candidates:
            raise RuntimeError(
                f"No cells were found for category: {category}"
            )

        override = MANUAL_CELL_OVERRIDES[
            category
        ]

        if override is not None:
            matched = [
                cell
                for cell in candidates
                if (
                    cell[
                        "x_index"
                    ],
                    cell[
                        "y_index"
                    ],
                )
                == tuple(
                    override
                )
            ]

            if len(
                matched
            ) != 1:
                raise ValueError(
                    f"Manual override {override} did not uniquely match "
                    f"a {category} cell."
                )

            selected[
                category
            ] = matched[
                0
            ]

            continue

        category_centroid = (
            float(
                np.mean(
                    [
                        cell[
                            "d_mouth_center_A"
                        ]
                        for cell in candidates
                    ]
                )
            ),
            float(
                np.mean(
                    [
                        cell[
                            "d_cover_center_A"
                        ]
                        for cell in candidates
                    ]
                )
            ),
        )

        candidates = sorted(
            candidates,
            key=lambda cell: cell_selection_rank(
                cell,
                category,
                baseline_minimum_xy,
                category_centroid,
            ),
        )

        selected[
            category
        ] = candidates[
            0
        ]

    return selected


# ============================================================================
# CV cache/frame search
# ============================================================================

def read_xvg_time_value(
    path: Path,
) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing XVG file:\n{path}"
        )

    times = []
    values = []

    with path.open(
        "r",
        encoding="utf-8",
        errors="ignore",
    ) as handle:
        for line in handle:
            stripped = line.strip()

            if (
                not stripped
                or stripped.startswith(
                    (
                        "#",
                        "@",
                    )
                )
            ):
                continue

            fields = stripped.split()

            if len(
                fields
            ) < 2:
                continue

            try:
                times.append(
                    float(
                        fields[
                            0
                        ]
                    )
                )

                values.append(
                    float(
                        fields[
                            -1
                        ]
                    )
                )

            except ValueError:
                continue

    time_array = np.asarray(
        times,
        dtype=float,
    )

    value_array = np.asarray(
        values,
        dtype=float,
    )

    if (
        time_array.size == 0
        or value_array.size == 0
    ):
        raise ValueError(
            f"No numeric XVG data found in:\n{path}"
        )

    finite_values = value_array[
        np.isfinite(
            value_array
        )
    ]

    if finite_values.size == 0:
        raise ValueError(
            f"No finite XVG values found in:\n{path}"
        )

    # GROMACS distances are generally in nm.
    if float(
        np.median(
            finite_values
        )
    ) < 10.0:
        value_array *= 10.0

    return (
        time_array,
        value_array,
    )


def discover_segments(
    cache_directory: Path,
) -> list[str]:
    pattern = re.compile(
        r"^d_mouth_(c\d{2}_0p2us)\.xvg$"
    )

    segments = []

    for path in sorted(
        cache_directory.glob(
            "d_mouth_c*_0p2us.xvg"
        )
    ):
        match = pattern.match(
            path.name
        )

        if match is None:
            continue

        segment = match.group(
            1
        )

        cover_path = (
            cache_directory
            / f"d_cover_{segment}.xvg"
        )

        if cover_path.is_file():
            segments.append(
                segment
            )

    return segments


def values_inside_cell(
    mouth: np.ndarray,
    cover: np.ndarray,
    cell: dict,
) -> np.ndarray:
    mouth_left = cell[
        "d_mouth_left_A"
    ]

    mouth_right = cell[
        "d_mouth_right_A"
    ]

    cover_lower = cell[
        "d_cover_lower_A"
    ]

    cover_upper = cell[
        "d_cover_upper_A"
    ]

    mouth_right_operator = (
        mouth <= mouth_right
        if math.isclose(
            mouth_right,
            X_MAX
        )
        else mouth < mouth_right
    )

    cover_upper_operator = (
        cover <= cover_upper
        if math.isclose(
            cover_upper,
            Y_MAX
        )
        else cover < cover_upper
    )

    return (
        np.isfinite(
            mouth
        )
        & np.isfinite(
            cover
        )
        & (
            mouth >= mouth_left
        )
        & mouth_right_operator
        & (
            cover >= cover_lower
        )
        & cover_upper_operator
    )


def find_trajectory_file(
    run_name: str,
    segment: str,
) -> Path | None:
    run_directory = ROOT / run_name

    direct_candidates = [
        run_directory / f"{segment}.xtc",
        run_directory / f"{segment}.trr",
    ]

    for candidate in direct_candidates:
        if candidate.is_file():
            return candidate

    for extension in [
        "xtc",
        "trr",
    ]:
        matches = sorted(
            run_directory.rglob(
                f"{segment}.{extension}"
            )
        )

        if matches:
            return matches[
                0
            ]

    return None


def find_topology_file(
    run_name: str,
    segment: str,
) -> Path | None:
    run_directory = ROOT / run_name

    preferred = [
        run_directory / f"{segment}.tpr",
        run_directory / "p0_1us.tpr",
        run_directory / "topol.tpr",
        run_directory / "step5_1.tpr",
        ROOT / "p0_1us.tpr",
    ]

    for candidate in preferred:
        if candidate.is_file():
            return candidate

    exact_matches = sorted(
        run_directory.rglob(
            f"{segment}.tpr"
        )
    )

    if exact_matches:
        return exact_matches[
            0
        ]

    generic_matches = sorted(
        run_directory.rglob(
            "*.tpr"
        )
    )

    if generic_matches:
        return generic_matches[
            0
        ]

    return None


def locate_candidate_frames(
    category: str,
    cell: dict,
) -> list[dict]:
    active_strategies = CATEGORY_ACTIVE_STRATEGIES[
        category
    ]

    raw_candidates = []
    run_cell_counts = defaultdict(
        int
    )

    for strategy in active_strategies:
        for replicate_index, run_name in enumerate(
            RUNS[
                strategy
            ],
            start=1,
        ):
            cache_directory = (
                CACHE_ROOT
                / run_name
            )

            if not cache_directory.is_dir():
                raise FileNotFoundError(
                    f"Missing full-mouth CV cache:\n{cache_directory}"
                )

            for segment in discover_segments(
                cache_directory
            ):
                mouth_time, mouth = read_xvg_time_value(
                    cache_directory
                    / f"d_mouth_{segment}.xvg"
                )

                cover_time, cover = read_xvg_time_value(
                    cache_directory
                    / f"d_cover_{segment}.xvg"
                )

                frame_count = min(
                    mouth_time.size,
                    mouth.size,
                    cover_time.size,
                    cover.size,
                )

                mouth_time = mouth_time[
                    :frame_count
                ]

                mouth = mouth[
                    :frame_count
                ]

                cover = cover[
                    :frame_count
                ]

                mask = values_inside_cell(
                    mouth,
                    cover,
                    cell,
                )

                matching_indices = np.flatnonzero(
                    mask
                )

                run_cell_counts[
                    (
                        strategy,
                        run_name,
                    )
                ] += int(
                    matching_indices.size
                )

                for frame_index in matching_indices:
                    distance_to_center = math.dist(
                        (
                            float(
                                mouth[
                                    frame_index
                                ]
                            ),
                            float(
                                cover[
                                    frame_index
                                ]
                            ),
                        ),
                        (
                            cell[
                                "d_mouth_center_A"
                            ],
                            cell[
                                "d_cover_center_A"
                            ],
                        ),
                    )

                    raw_candidates.append({
                        "category":
                            category,

                        "strategy":
                            strategy,

                        "replicate":
                            replicate_index,

                        "run_name":
                            run_name,

                        "segment":
                            segment,

                        "frame_index":
                            int(
                                frame_index
                            ),

                        "time_ps":
                            float(
                                mouth_time[
                                    frame_index
                                ]
                            ),

                        "d_mouth_A":
                            float(
                                mouth[
                                    frame_index
                                ]
                            ),

                        "d_cover_A":
                            float(
                                cover[
                                    frame_index
                                ]
                            ),

                        "distance_to_cell_center_A":
                            distance_to_center,
                    })

    if not raw_candidates:
        raise RuntimeError(
            f"No real restart frames were found inside the selected "
            f"{category} cell."
        )

    for candidate in raw_candidates:
        candidate[
            "run_cell_frame_count"
        ] = run_cell_counts[
            (
                candidate[
                    "strategy"
                ],
                candidate[
                    "run_name"
                ],
            )
        ]

    raw_candidates.sort(
        key=lambda candidate: (
            -candidate[
                "run_cell_frame_count"
            ],
            candidate[
                "distance_to_cell_center_A"
            ],
            candidate[
                "strategy"
            ],
            candidate[
                "run_name"
            ],
            candidate[
                "segment"
            ],
            candidate[
                "frame_index"
            ],
        )
    )

    # Enrich only the top candidates with source-file searches.
    enriched = []

    for candidate in raw_candidates[
        :TOP_CANDIDATES_PER_CATEGORY
    ]:
        trajectory = find_trajectory_file(
            candidate[
                "run_name"
            ],
            candidate[
                "segment"
            ],
        )

        topology = find_topology_file(
            candidate[
                "run_name"
            ],
            candidate[
                "segment"
            ],
        )

        enriched_candidate = dict(
            candidate
        )

        enriched_candidate[
            "trajectory_file"
        ] = (
            str(
                trajectory
            )
            if trajectory is not None
            else ""
        )

        enriched_candidate[
            "topology_file"
        ] = (
            str(
                topology
            )
            if topology is not None
            else ""
        )

        enriched.append(
            enriched_candidate
        )

    return enriched


def choose_final_frame(
    candidates: list[dict],
) -> dict:
    with_sources = [
        candidate
        for candidate in candidates
        if (
            candidate[
                "trajectory_file"
            ]
            and candidate[
                "topology_file"
            ]
        )
    ]

    if with_sources:
        return with_sources[
            0
        ]

    return candidates[
        0
    ]


# ============================================================================
# Selection map
# ============================================================================

def make_selection_map(
    all_cells: list[dict],
    selected_cells: dict[str, dict],
    baseline_fel,
) -> tuple[Path, Path, Path]:
    figure, axes = plt.subplots(
        2,
        2,
        figsize=SELECTION_MAP_FIGSIZE,
        sharex=True,
        sharey=True,
    )

    axes_flat = axes.ravel()

    union_mask = np.zeros(
        (
            N_Y,
            N_X,
        ),
        dtype=bool,
    )

    for cell in all_cells:
        if any(
            cell[
                "membership"
            ]
        ):
            union_mask[
                cell[
                    "y_index"
                ],
                cell[
                    "x_index"
                ],
            ] = True

    background = np.zeros(
        (
            N_Y,
            N_X,
        ),
        dtype=int,
    )

    for panel_index, category in enumerate(
        CATEGORY_ORDER
    ):
        axis = axes_flat[
            panel_index
        ]

        axis.pcolormesh(
            X_EDGES,
            Y_EDGES,
            background,
            cmap=ListedColormap([
                "#F0F0F0"
            ]),
            shading="flat",
            edgecolors="white",
            linewidth=0.45,
            zorder=0,
        )

        union_grid = np.ma.masked_where(
            ~union_mask,
            np.ones_like(
                background
            ),
        )

        axis.pcolormesh(
            X_EDGES,
            Y_EDGES,
            union_grid,
            cmap=ListedColormap([
                "#D6D6D6"
            ]),
            shading="flat",
            edgecolors="white",
            linewidth=0.45,
            zorder=1,
        )

        category_mask = np.zeros(
            (
                N_Y,
                N_X,
            ),
            dtype=bool,
        )

        target_membership = CATEGORY_MEMBERSHIP[
            category
        ]

        for cell in all_cells:
            if (
                cell[
                    "membership"
                ]
                == target_membership
            ):
                category_mask[
                    cell[
                        "y_index"
                    ],
                    cell[
                        "x_index"
                    ],
                ] = True

        category_grid = np.ma.masked_where(
            ~category_mask,
            np.ones_like(
                background
            ),
        )

        axis.pcolormesh(
            X_EDGES,
            Y_EDGES,
            category_grid,
            cmap=ListedColormap([
                CATEGORY_COLORS[
                    category
                ]
            ]),
            shading="flat",
            edgecolors="white",
            linewidth=0.55,
            alpha=0.88,
            zorder=2,
        )

        if (
            SHOW_BASELINE_CONTOURS
            and baseline_fel is not None
        ):
            axis.contour(
                baseline_fel[
                    "X"
                ],
                baseline_fel[
                    "Y"
                ],
                baseline_fel[
                    "F"
                ],
                levels=BASELINE_CONTOUR_LEVELS,
                colors="#5A5A5A",
                linewidths=0.75,
                linestyles="dashed",
                alpha=0.72,
                zorder=3,
            )

        selected = selected_cells[
            category
        ]

        selected_rectangle = Rectangle(
            (
                selected[
                    "d_mouth_left_A"
                ],
                selected[
                    "d_cover_lower_A"
                ],
            ),
            selected[
                "d_mouth_right_A"
            ]
            - selected[
                "d_mouth_left_A"
            ],
            selected[
                "d_cover_upper_A"
            ]
            - selected[
                "d_cover_lower_A"
            ],
            fill=False,
            edgecolor="black",
            linewidth=2.0,
            zorder=5,
        )

        axis.add_patch(
            selected_rectangle
        )

        axis.scatter(
            selected[
                "d_mouth_center_A"
            ],
            selected[
                "d_cover_center_A"
            ],
            marker="*",
            s=185,
            facecolor="white",
            edgecolor="black",
            linewidth=1.2,
            zorder=6,
        )

        category_count = int(
            np.count_nonzero(
                category_mask
            )
        )

        axis.text(
            0.025,
            0.975,
            (
                f"Category cells: {category_count}\n"
                f"Selected: "
                f"({selected['d_mouth_center_A']:.2f}, "
                f"{selected['d_cover_center_A']:.2f}) Å\n"
                f"Baseline frames: {selected['baseline_count']}"
            ),
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=9.2,
            linespacing=1.15,
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "edgecolor": "#BBBBBB",
                "linewidth": 0.7,
                "alpha": 0.92,
            },
            zorder=7,
        )

        axis.set_title(
            category,
            color=CATEGORY_COLORS[
                category
            ],
            fontweight="semibold",
            pad=7,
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

    axes[
        1,
        0
    ].set_xlabel(
        r"$d_{\mathrm{mouth}}$ ($\AA$)"
    )

    axes[
        1,
        1
    ].set_xlabel(
        r"$d_{\mathrm{mouth}}$ ($\AA$)"
    )

    axes[
        0,
        0
    ].set_ylabel(
        r"$d_{\mathrm{cover}}$ ($\AA$)"
    )

    axes[
        1,
        0
    ].set_ylabel(
        r"$d_{\mathrm{cover}}$ ($\AA$)"
    )

    if SHOW_SELECTION_MAP_TITLE:
        figure.suptitle(
            SELECTION_MAP_TITLE,
            fontsize=17,
            y=0.985,
        )

    legend_handles = [
        Patch(
            facecolor="#D6D6D6",
            edgecolor="none",
            label="Other intelligent-discovery cells",
        ),
        Line2D(
            [0],
            [0],
            marker="*",
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor="black",
            markersize=11,
            label="Selected representative state",
        ),
    ]

    if baseline_fel is not None:
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color="#5A5A5A",
                linestyle="dashed",
                linewidth=0.9,
                label="Shared baseline FEL contours",
            )
        )

    figure.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(
            0.5,
            0.015,
        ),
        ncol=3,
        frameon=False,
        fontsize=9.5,
    )

    figure.subplots_adjust(
        left=0.085,
        right=0.975,
        bottom=0.12,
        top=(
            0.925
            if SHOW_SELECTION_MAP_TITLE
            else 0.96
        ),
        wspace=0.10,
        hspace=0.16,
    )

    output_stem = (
        OUTDIR
        / "Figure6D_state_selection_map_fullmouth"
    )

    paths = (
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
        paths[
            0
        ],
        dpi=PNG_DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    figure.savefig(
        paths[
            1
        ],
        bbox_inches="tight",
        facecolor="white",
    )

    figure.savefig(
        paths[
            2
        ],
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(
        figure
    )

    return paths


# ============================================================================
# Extraction and ChimeraX scripts
# ============================================================================

def output_structure_path(
    category: str,
) -> Path:
    return (
        STRUCTURE_DIR
        / (
            CATEGORY_SAFE_NAMES[
                category
            ]
            + ".pdb"
        )
    )


def output_render_path(
    category: str,
) -> Path:
    return (
        RENDER_DIR
        / (
            CATEGORY_SAFE_NAMES[
                category
            ]
            + ".png"
        )
    )


def write_extraction_script(
    selected_frames: dict[str, dict],
) -> Path:
    script_path = (
        OUTDIR
        / "extract_figure6D_representative_frames.sh"
    )

    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        f'GMX="${{GMX:-{GMX_COMMAND}}}"',
        (
            f'CENTER_GROUP="${{CENTER_GROUP:-'
            f'{DEFAULT_CENTER_GROUP}}}"'
        ),
        (
            f'OUTPUT_GROUP="${{OUTPUT_GROUP:-'
            f'{DEFAULT_OUTPUT_GROUP}}}"'
        ),
        "",
        f"mkdir -p {shlex.quote(str(STRUCTURE_DIR))}",
        "",
        (
            "# The generated commands use Protein (commonly group 1) "
            "for centering and System (commonly group 0) for output."
        ),
        (
            "# Override when needed, for example: "
            "CENTER_GROUP=1 OUTPUT_GROUP=0 bash "
            + shlex.quote(
                str(
                    script_path
                )
            )
        ),
        "",
    ]

    for category in CATEGORY_ORDER:
        frame = selected_frames[
            category
        ]

        trajectory = frame[
            "trajectory_file"
        ]

        topology = frame[
            "topology_file"
        ]

        output_pdb = output_structure_path(
            category
        )

        lines.extend([
            f'echo "Extracting {category}"',
        ])

        if (
            not trajectory
            or not topology
        ):
            lines.extend([
                (
                    f'echo "WARNING: source trajectory/topology was not '
                    f'located for {category}; skipping."'
                ),
                "",
            ])

            continue

        lines.extend([
            (
                'printf "%s\\n%s\\n" '
                '"$CENTER_GROUP" "$OUTPUT_GROUP" | '
                '"$GMX" trjconv '
                f'-s {shlex.quote(topology)} '
                f'-f {shlex.quote(trajectory)} '
                f'-o {shlex.quote(str(output_pdb))} '
                f'-dump {frame["time_ps"]:.6f} '
                '-pbc mol -center'
            ),
            "",
        ])

    lines.append(
        'echo "Figure 6D representative-frame extraction completed."'
    )

    script_path.write_text(
        "\n".join(
            lines
        )
        + "\n",
        encoding="utf-8",
    )

    script_path.chmod(
        0o755
    )

    return script_path


def chimerax_style_commands(
    pdb_path: Path,
    render_path: Path,
) -> list[str]:
    return [
        f"open {pdb_path.as_posix()}",
        "delete solvent",
        "delete ions",
        "delete H",
        "hide atoms",
        "show cartoons",
        "color #B3B3B3 cartoons",
        "surface protein",
        "color white surfaces",
        "transparency 75 surfaces",
        (
            f"color #1E90FF :{MOUTH_RESIDUES} "
            "cartoons,surfaces"
        ),
        (
            f"color #D81B60 :{COVER_RESIDUES} "
            "cartoons,surfaces"
        ),
        "show :HEM atoms",
        "show :HEME atoms",
        "style :HEM stick",
        "style :HEME stick",
        "color firebrick :HEM atoms",
        "color firebrick :HEME atoms",
        "color red :HEM@FE atoms",
        "color red :HEME@FE atoms",
        "set bgColor white",
        "lighting soft",
        "view",
        (
            f"save {render_path.as_posix()} "
            "width 1800 height 1800 supersample 3"
        ),
        "close all",
    ]


def write_chimerax_scripts() -> tuple[Path, list[Path]]:
    individual_paths = []
    master_lines = [
        "# Figure 6D standardized structure rendering",
        "",
    ]

    for category in CATEGORY_ORDER:
        safe_name = CATEGORY_SAFE_NAMES[
            category
        ]

        pdb_path = output_structure_path(
            category
        )

        render_path = output_render_path(
            category
        )

        script_path = (
            CHIMERAX_DIR
            / f"render_{safe_name}.cxc"
        )

        commands = chimerax_style_commands(
            pdb_path,
            render_path,
        )

        script_path.write_text(
            "\n".join(
                commands
            )
            + "\n",
            encoding="utf-8",
        )

        individual_paths.append(
            script_path
        )

        master_lines.extend(
            [
                f"# {category}",
                *commands,
                "",
            ]
        )

    master_path = (
        CHIMERAX_DIR
        / "render_all_figure6D.cxc"
    )

    master_path.write_text(
        "\n".join(
            master_lines
        )
        + "\n",
        encoding="utf-8",
    )

    return (
        master_path,
        individual_paths,
    )


# ============================================================================
# Final rendered structure panel
# ============================================================================

def assemble_structure_panel(
    selected_cells: dict[str, dict],
    selected_frames: dict[str, dict],
) -> tuple[Path, Path, Path] | None:
    render_paths = {
        category: output_render_path(
            category
        )
        for category in CATEGORY_ORDER
    }

    missing = [
        path
        for path in render_paths.values()
        if not path.is_file()
    ]

    if missing:
        return None

    figure, axes = plt.subplots(
        2,
        2,
        figsize=STRUCTURE_PANEL_FIGSIZE,
    )

    axes_flat = axes.ravel()

    panel_letters = [
        "a",
        "b",
        "c",
        "d",
    ]

    for panel_index, category in enumerate(
        CATEGORY_ORDER
    ):
        axis = axes_flat[
            panel_index
        ]

        image = plt.imread(
            render_paths[
                category
            ]
        )

        axis.imshow(
            image
        )

        axis.axis(
            "off"
        )

        selected_cell = selected_cells[
            category
        ]

        selected_frame = selected_frames[
            category
        ]

        axis.set_title(
            category,
            fontsize=14.5,
            color=CATEGORY_COLORS[
                category
            ],
            fontweight="semibold",
            pad=7,
        )

        axis.text(
            0.015,
            0.985,
            panel_letters[
                panel_index
            ],
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=17,
            fontweight="bold",
            color="black",
        )

        axis.text(
            0.5,
            0.01,
            (
                f"$d_{{mouth}}$={selected_frame['d_mouth_A']:.2f} Å; "
                f"$d_{{cover}}$={selected_frame['d_cover_A']:.2f} Å\n"
                f"{selected_frame['strategy']}, "
                f"{selected_frame['run_name']}, "
                f"{selected_frame['segment']}"
            ),
            transform=axis.transAxes,
            ha="center",
            va="bottom",
            fontsize=9.4,
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "edgecolor": "#C0C0C0",
                "linewidth": 0.7,
                "alpha": 0.90,
            },
        )

    figure.subplots_adjust(
        left=0.025,
        right=0.975,
        bottom=0.035,
        top=0.96,
        wspace=0.035,
        hspace=0.10,
    )

    output_stem = (
        OUTDIR
        / "Figure6D_representative_structures_fullmouth"
    )

    paths = (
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
        paths[
            0
        ],
        dpi=PNG_DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    figure.savefig(
        paths[
            1
        ],
        bbox_inches="tight",
        facecolor="white",
    )

    figure.savefig(
        paths[
            2
        ],
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(
        figure
    )

    return paths


# ============================================================================
# Tables and summary
# ============================================================================

def selected_state_output_rows(
    selected_cells: dict[str, dict],
    selected_frames: dict[str, dict],
) -> list[dict]:
    rows = []

    for category in CATEGORY_ORDER:
        cell = selected_cells[
            category
        ]

        frame = selected_frames[
            category
        ]

        rows.append({
            "category":
                category,

            "x_index":
                cell[
                    "x_index"
                ],

            "y_index":
                cell[
                    "y_index"
                ],

            "d_mouth_left_A":
                cell[
                    "d_mouth_left_A"
                ],

            "d_mouth_right_A":
                cell[
                    "d_mouth_right_A"
                ],

            "d_mouth_center_A":
                cell[
                    "d_mouth_center_A"
                ],

            "d_cover_lower_A":
                cell[
                    "d_cover_lower_A"
                ],

            "d_cover_upper_A":
                cell[
                    "d_cover_upper_A"
                ],

            "d_cover_center_A":
                cell[
                    "d_cover_center_A"
                ],

            "baseline_count":
                cell[
                    "baseline_count"
                ],

            "random_support_replicates":
                cell[
                    "random_support_replicates"
                ],

            "msm_rmsd_support_replicates":
                cell[
                    "msm_rmsd_support_replicates"
                ],

            "al_rl_support_replicates":
                cell[
                    "al_rl_support_replicates"
                ],

            "deep_adaptive_support_replicates":
                cell[
                    "deep_adaptive_support_replicates"
                ],

            "selected_strategy":
                frame[
                    "strategy"
                ],

            "selected_replicate":
                frame[
                    "replicate"
                ],

            "selected_run_name":
                frame[
                    "run_name"
                ],

            "selected_segment":
                frame[
                    "segment"
                ],

            "selected_frame_index":
                frame[
                    "frame_index"
                ],

            "selected_time_ps":
                frame[
                    "time_ps"
                ],

            "selected_d_mouth_A":
                frame[
                    "d_mouth_A"
                ],

            "selected_d_cover_A":
                frame[
                    "d_cover_A"
                ],

            "distance_to_cell_center_A":
                frame[
                    "distance_to_cell_center_A"
                ],

            "run_cell_frame_count":
                frame[
                    "run_cell_frame_count"
                ],

            "trajectory_file":
                frame[
                    "trajectory_file"
                ],

            "topology_file":
                frame[
                    "topology_file"
                ],

            "output_pdb":
                str(
                    output_structure_path(
                        category
                    )
                ),

            "output_render_png":
                str(
                    output_render_path(
                        category
                    )
                ),
        })

    return rows


def write_summary(
    selected_cells: dict[str, dict],
    selected_frames: dict[str, dict],
    selection_map_paths,
    extraction_script: Path,
    chimerax_master: Path,
    assembled_paths,
) -> Path:
    lines = [
        "Figure 6D representative rare-state structure summary",
        "=" * 86,
        "",
        (
            "Selection definition: eligible baseline-sparse state, "
            "Random support <2, intelligent-strategy support >=2."
        ),
        (
            "Each final structure is linked to a real restart-trajectory "
            "frame inside the selected fixed-grid cell."
        ),
        "",
    ]

    for category in CATEGORY_ORDER:
        cell = selected_cells[
            category
        ]

        frame = selected_frames[
            category
        ]

        lines.extend([
            category,
            "-" * len(
                category
            ),
            (
                f"Selected cell: x_index={cell['x_index']}, "
                f"y_index={cell['y_index']}"
            ),
            (
                f"Cell center: d_mouth={cell['d_mouth_center_A']:.4f} Å; "
                f"d_cover={cell['d_cover_center_A']:.4f} Å"
            ),
            (
                f"Support counts: Random={cell['random_support_replicates']}; "
                f"MSM–RMSD={cell['msm_rmsd_support_replicates']}; "
                f"AL+RL={cell['al_rl_support_replicates']}; "
                f"Deep Adaptive={cell['deep_adaptive_support_replicates']}"
            ),
            (
                f"Selected frame: {frame['strategy']}; "
                f"{frame['run_name']}; {frame['segment']}; "
                f"frame={frame['frame_index']}; "
                f"time={frame['time_ps']:.6f} ps"
            ),
            (
                f"Frame coordinates: d_mouth={frame['d_mouth_A']:.4f} Å; "
                f"d_cover={frame['d_cover_A']:.4f} Å"
            ),
            (
                f"Trajectory: {frame['trajectory_file'] or 'NOT FOUND'}"
            ),
            (
                f"Topology: {frame['topology_file'] or 'NOT FOUND'}"
            ),
            "",
        ])

    lines.extend([
        "Selection-map outputs:",
        *[
            f"  {path}"
            for path in selection_map_paths
        ],
        "",
        f"Extraction script: {extraction_script}",
        f"ChimeraX master script: {chimerax_master}",
        "",
    ])

    if assembled_paths is None:
        lines.extend([
            (
                "Final structure panel not assembled because one or more "
                "render PNG files are still missing."
            ),
            (
                "Run the extraction script, then render the four structures "
                "with ChimeraX, and rerun this Python script."
            ),
        ])

    else:
        lines.extend([
            "Final structure-panel outputs:",
            *[
                f"  {path}"
                for path in assembled_paths
            ],
        ])

    summary_path = (
        OUTDIR
        / "Figure6D_summary_fullmouth.txt"
    )

    summary_path.write_text(
        "\n".join(
            lines
        )
        + "\n",
        encoding="utf-8",
    )

    return summary_path


# ============================================================================
# Main
# ============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Select and prepare representative real structures for Figure 6D."
        )
    )

    parser.add_argument(
        "--assemble-only",
        action="store_true",
        help=(
            "Skip cell/frame selection and only attempt to assemble the "
            "four existing ChimeraX render PNGs. The normal mode is "
            "recommended for the first run."
        ),
    )

    args = parser.parse_args()

    if args.assemble_only:
        selected_rows = read_csv(
            OUTDIR
            / "Figure6D_selected_states_fullmouth.csv"
        )

        selected_cells = {}
        selected_frames = {}

        for row in selected_rows:
            category = row[
                "category"
            ]

            selected_cells[
                category
            ] = {
                "d_mouth_center_A":
                    float(
                        row[
                            "d_mouth_center_A"
                        ]
                    ),

                "d_cover_center_A":
                    float(
                        row[
                            "d_cover_center_A"
                        ]
                    ),
            }

            selected_frames[
                category
            ] = {
                "d_mouth_A":
                    float(
                        row[
                            "selected_d_mouth_A"
                        ]
                    ),

                "d_cover_A":
                    float(
                        row[
                            "selected_d_cover_A"
                        ]
                    ),

                "strategy":
                    row[
                        "selected_strategy"
                    ],

                "run_name":
                    row[
                        "selected_run_name"
                    ],

                "segment":
                    row[
                        "selected_segment"
                    ],
            }

        assembled = assemble_structure_panel(
            selected_cells,
            selected_frames,
        )

        if assembled is None:
            raise SystemExit(
                "The four render PNGs are not all present yet."
            )

        print(
            "Figure 6D structure panel assembled:"
        )

        for path in assembled:
            print(
                path
            )

        return 0

    rows = read_csv(
        FIGURE6C_CELLS
    )

    validate_figure6c_columns(
        rows
    )

    cells = [
        normalize_cell_row(
            row
        )
        for row in rows
    ]

    baseline_fel = load_baseline_fel()

    baseline_minimum_xy = (
        baseline_fel[
            "minimum_xy"
        ]
        if baseline_fel is not None
        else None
    )

    selected_cells = select_representative_cells(
        cells,
        baseline_minimum_xy,
    )

    candidate_rows = []
    selected_frames = {}

    for category in CATEGORY_ORDER:
        candidates = locate_candidate_frames(
            category,
            selected_cells[
                category
            ],
        )

        for rank, candidate in enumerate(
            candidates,
            start=1,
        ):
            output_candidate = dict(
                candidate
            )

            output_candidate[
                "candidate_rank"
            ] = rank

            output_candidate[
                "selected_cell_x_index"
            ] = selected_cells[
                category
            ][
                "x_index"
            ]

            output_candidate[
                "selected_cell_y_index"
            ] = selected_cells[
                category
            ][
                "y_index"
            ]

            candidate_rows.append(
                output_candidate
            )

        selected_frames[
            category
        ] = choose_final_frame(
            candidates
        )

    selection_map_paths = make_selection_map(
        cells,
        selected_cells,
        baseline_fel,
    )

    selected_rows = selected_state_output_rows(
        selected_cells,
        selected_frames,
    )

    selected_csv = (
        OUTDIR
        / "Figure6D_selected_states_fullmouth.csv"
    )

    write_csv(
        selected_csv,
        selected_rows,
    )

    candidate_csv = (
        OUTDIR
        / "Figure6D_candidate_frames_fullmouth.csv"
    )

    write_csv(
        candidate_csv,
        candidate_rows,
    )

    extraction_script = write_extraction_script(
        selected_frames
    )

    chimerax_master, chimerax_individual = write_chimerax_scripts()

    assembled_paths = None

    if ASSEMBLE_IF_RENDERS_EXIST:
        assembled_paths = assemble_structure_panel(
            selected_cells,
            selected_frames,
        )

    summary_path = write_summary(
        selected_cells,
        selected_frames,
        selection_map_paths,
        extraction_script,
        chimerax_master,
        assembled_paths,
    )

    print()
    print(
        "Figure 6D representative-state workflow prepared."
    )

    print(
        "=" * 86
    )

    for category in CATEGORY_ORDER:
        cell = selected_cells[
            category
        ]

        frame = selected_frames[
            category
        ]

        print()
        print(
            category
        )

        print(
            f"  cell: x={cell['x_index']}, y={cell['y_index']}; "
            f"center=({cell['d_mouth_center_A']:.3f}, "
            f"{cell['d_cover_center_A']:.3f}) Å"
        )

        print(
            f"  frame: {frame['strategy']}; {frame['run_name']}; "
            f"{frame['segment']}; t={frame['time_ps']:.3f} ps"
        )

        print(
            f"  trajectory: {frame['trajectory_file'] or 'NOT FOUND'}"
        )

        print(
            f"  topology: {frame['topology_file'] or 'NOT FOUND'}"
        )

    print()
    print(
        "Outputs:"
    )

    for path in [
        *selection_map_paths,
        selected_csv,
        candidate_csv,
        extraction_script,
        chimerax_master,
        *chimerax_individual,
        summary_path,
    ]:
        print(
            path
        )

    if assembled_paths is None:
        print()
        print(
            "The final 2 × 2 structure panel has not been assembled yet."
        )

        print(
            "Run the extraction shell script, render the generated PDBs "
            "with the ChimeraX master script, then rerun this Python script."
        )

    else:
        print()
        print(
            "Final structure panel:"
        )

        for path in assembled_paths:
            print(
                path
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
