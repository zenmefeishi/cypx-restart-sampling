#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
calculate_table2_fullmouth.py

Recalculate all statistics required for the full-mouth version of Table 2.

Inputs
------
1. Full-mouth fixed-grid metrics:
   /mnt/d/cypx/paper/figure3_fixed_grid_fullmouth/
       figure3_fixedgrid_metrics.csv

2. Recalculated restart RMSD values (unchanged by the mouth definition):
   /mnt/d/cypx/paper/figure3_fixed_grid/recalculated_restart_rmsd/
       restart_rmsd_per_replicate.csv

3. Optional cross-check against Figure 4:
   /mnt/d/cypx/paper/figure4_fixed_grid_fullmouth/
       fixed_grid_cycle_coverage.csv

Metrics
-------
- Final fixed-grid coverage (%)
- Robust sparse-state filling (%)
- Mean cycle-wise minimum restart C-alpha RMSD (Å)

Statistics
----------
- Mean, SD, median, range, and coefficient of variation for each strategy
- Kruskal-Wallis H and asymptotic p
- Exhaustive exact permutation p:
      12! / (3!^4) = 369,600 labelled assignments
- Exploratory epsilon-squared
- Holm adjustment across the three exploratory exact permutation tests
- Spearman correlations among the three metrics

Main Table 2
------------
The recommended main table contains:
- Final fixed-grid coverage
- Mean cycle-wise minimum restart C-alpha RMSD

Robust sparse-state filling is retained for Figure 3A and supplementary
statistics because it is conceptually related to fixed-grid coverage.

Outputs
-------
/mnt/d/cypx/paper/table2_reanalysis_fullmouth/

    table2_replicate_values.csv
    table2_strategy_summary.csv
    table2_permutation_results.csv
    table2_metric_correlations.csv
    Table2_main_draft.csv
    Table2_main_word_ready.tsv
    TableS_full_metrics_draft.csv
    Table2_footnote_draft.txt
    table2_permutation_summary.txt
"""

from __future__ import annotations

import csv
import math
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats


# ============================================================================
# Paths
# ============================================================================

ROOT = Path("/mnt/d/cypx")

GRID_FILE = (
    ROOT
    / "paper"
    / "figure3_fixed_grid_fullmouth"
    / "figure3_fixedgrid_metrics.csv"
)

RMSD_FILE = (
    ROOT
    / "paper"
    / "figure3_fixed_grid"
    / "recalculated_restart_rmsd"
    / "restart_rmsd_per_replicate.csv"
)

FIGURE4_FILE = (
    ROOT
    / "paper"
    / "figure4_fixed_grid_fullmouth"
    / "fixed_grid_cycle_coverage.csv"
)

OUTDIR = (
    ROOT
    / "paper"
    / "table2_reanalysis_fullmouth"
)

OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================================
# Study design
# ============================================================================

STRATEGIES = [
    "Random",
    "MSM–RMSD",
    "AL+RL",
    "Deep Adaptive",
]

REPLICATES = [
    1,
    2,
    3,
]

RUN_ORDER = [
    (
        strategy,
        replicate,
    )
    for strategy in STRATEGIES
    for replicate in REPLICATES
]

METRICS = [
    (
        "final_fixed_grid_coverage_percent",
        "Final fixed-grid coverage (%)",
    ),
    (
        "robust_sparse_state_filling_percent",
        "Robust sparse-state filling (%)",
    ),
    (
        "mean_cyclewise_minimum_restart_ca_rmsd_A",
        "Mean cycle-wise minimum restart Cα RMSD (Å)",
    ),
]


# ============================================================================
# Helpers
# ============================================================================

def read_csv(
    path: Path,
) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing input file:\n{path}"
        )

    with path.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        return list(
            csv.DictReader(
                handle
            )
        )


def write_csv(
    path: Path,
    rows: list[dict],
) -> None:
    if not rows:
        raise ValueError(
            f"No rows available for {path}"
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


def write_tsv(
    path: Path,
    rows: list[list[str]],
) -> None:
    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(
            handle,
            delimiter="\t",
        )

        writer.writerows(
            rows
        )


def normalize_strategy(
    value,
) -> str:
    mapping = {
        "Random": "Random",
        "MSM-RMSD": "MSM–RMSD",
        "MSM–RMSD": "MSM–RMSD",
        "MSM—RMSD": "MSM–RMSD",
        "AL+RL": "AL+RL",
        "Deep Adaptive": "Deep Adaptive",
        "Deep adaptive": "Deep Adaptive",
    }

    cleaned = str(
        value
    ).strip()

    if cleaned not in mapping:
        raise ValueError(
            f"Unknown strategy name: {value!r}"
        )

    return mapping[
        cleaned
    ]


def row_key(
    row: dict,
) -> tuple[str, int]:
    return (
        normalize_strategy(
            row[
                "strategy"
            ]
        ),
        int(
            float(
                row[
                    "replicate"
                ]
            )
        ),
    )


def tie_correction(
    values: np.ndarray,
) -> float:
    _, counts = np.unique(
        values,
        return_counts=True,
    )

    n = len(
        values
    )

    correction = (
        1.0
        - np.sum(
            counts**3
            - counts
        )
        / (
            n**3
            - n
        )
    )

    if correction <= 0:
        raise ValueError(
            "Tie correction is zero or negative."
        )

    return float(
        correction
    )


def holm_adjust(
    p_values: list[float],
) -> list[float]:
    """
    Holm step-down adjustment with monotonicity enforcement.
    """

    p_array = np.asarray(
        p_values,
        dtype=float,
    )

    m = len(
        p_array
    )

    order = np.argsort(
        p_array
    )

    sorted_p = p_array[
        order
    ]

    adjusted_sorted = np.empty(
        m,
        dtype=float,
    )

    running_max = 0.0

    for rank, p_value in enumerate(
        sorted_p
    ):
        multiplier = (
            m
            - rank
        )

        candidate = min(
            1.0,
            multiplier
            * p_value,
        )

        running_max = max(
            running_max,
            candidate,
        )

        adjusted_sorted[
            rank
        ] = running_max

    adjusted = np.empty(
        m,
        dtype=float,
    )

    adjusted[
        order
    ] = adjusted_sorted

    return [
        float(
            value
        )
        for value in adjusted
    ]


def mean_sd_text(
    mean: float,
    sd: float,
    decimals: int,
) -> str:
    return (
        f"{mean:.{decimals}f} ± "
        f"{sd:.{decimals}f}"
    )


def sample_sd(
    values: np.ndarray,
) -> float:
    return float(
        np.std(
            values,
            ddof=1,
        )
    )


# ============================================================================
# Read and join the replicate-level metrics
# ============================================================================

grid_rows = read_csv(
    GRID_FILE
)

rmsd_rows = read_csv(
    RMSD_FILE
)

grid_by_run = {}

for row in grid_rows:
    key = row_key(
        row
    )

    grid_by_run[
        key
    ] = {
        "final_fixed_grid_coverage_percent":
            float(
                row[
                    "final_coverage_ge1_percent"
                ]
            ),

        "robust_sparse_state_filling_percent":
            float(
                row[
                    "robust_sparse_fill_common_support_percent"
                ]
            ),
    }

rmsd_by_run = {}

for row in rmsd_rows:
    key = row_key(
        row
    )

    rmsd_by_run[
        key
    ] = (
        float(
            row[
                "mean_min_ca_rmsd_nm"
            ]
        )
        * 10.0
    )


missing_grid = [
    key
    for key in RUN_ORDER
    if key not in grid_by_run
]

missing_rmsd = [
    key
    for key in RUN_ORDER
    if key not in rmsd_by_run
]

if missing_grid:
    raise ValueError(
        f"Missing full-mouth grid metrics for: {missing_grid}"
    )

if missing_rmsd:
    raise ValueError(
        f"Missing RMSD metrics for: {missing_rmsd}"
    )


replicate_rows = []

for strategy, replicate in RUN_ORDER:
    key = (
        strategy,
        replicate,
    )

    replicate_rows.append({
        "strategy":
            strategy,

        "replicate":
            replicate,

        "final_fixed_grid_coverage_percent":
            grid_by_run[
                key
            ][
                "final_fixed_grid_coverage_percent"
            ],

        "robust_sparse_state_filling_percent":
            grid_by_run[
                key
            ][
                "robust_sparse_state_filling_percent"
            ],

        "mean_cyclewise_minimum_restart_ca_rmsd_A":
            rmsd_by_run[
                key
            ],
    })


replicate_values_path = (
    OUTDIR
    / "table2_replicate_values.csv"
)

write_csv(
    replicate_values_path,
    replicate_rows,
)


# ============================================================================
# Cross-check Figure 3 coverage against Figure 4 cycle-20 coverage
# ============================================================================

figure4_crosscheck_lines = []

if FIGURE4_FILE.is_file():
    figure4_rows = read_csv(
        FIGURE4_FILE
    )

    figure4_cycle20 = {}

    for row in figure4_rows:
        if int(
            float(
                row[
                    "cycle"
                ]
            )
        ) != 20:
            continue

        key = row_key(
            row
        )

        figure4_cycle20[
            key
        ] = float(
            row[
                "coverage_ge1_percent"
            ]
        )

    differences = []

    for strategy, replicate in RUN_ORDER:
        key = (
            strategy,
            replicate,
        )

        if key not in figure4_cycle20:
            raise ValueError(
                f"Missing Figure 4 cycle-20 coverage for {key}"
            )

        difference = (
            grid_by_run[
                key
            ][
                "final_fixed_grid_coverage_percent"
            ]
            - figure4_cycle20[
                key
            ]
        )

        differences.append(
            difference
        )

    maximum_difference = float(
        np.max(
            np.abs(
                differences
            )
        )
    )

    figure4_crosscheck_lines.extend([
        "Figure 3 / Figure 4 coverage cross-check:",
        (
            "  Maximum absolute replicate-level difference = "
            f"{maximum_difference:.12f} percentage points"
        ),
    ])

    if maximum_difference > 1e-9:
        raise ValueError(
            "Figure 3 final coverage and Figure 4 cycle-20 "
            f"coverage do not match; maximum difference={maximum_difference}"
        )

else:
    figure4_crosscheck_lines.extend([
        "Figure 3 / Figure 4 coverage cross-check:",
        f"  Skipped because file was not found: {FIGURE4_FILE}",
    ])


# ============================================================================
# Prepare metric arrays
# ============================================================================

metric_arrays = {
    metric_key:
        np.asarray(
            [
                row[
                    metric_key
                ]
                for row in replicate_rows
            ],
            dtype=float,
        )
    for metric_key, metric_label in METRICS
}

n_total = len(
    replicate_rows
)

n_groups = len(
    STRATEGIES
)

group_size = len(
    REPLICATES
)


# ============================================================================
# Observed Kruskal-Wallis statistics
# ============================================================================

observed_h = {}
asymptotic_p = {}
epsilon_squared = {}
rank_matrix = []
tie_corrections = []

for metric_key, metric_label in METRICS:
    values = metric_arrays[
        metric_key
    ]

    groups = [
        values[
            index
            * group_size
            :
            (
                index
                + 1
            )
            * group_size
        ]
        for index in range(
            n_groups
        )
    ]

    result = stats.kruskal(
        *groups
    )

    observed_h[
        metric_key
    ] = float(
        result.statistic
    )

    asymptotic_p[
        metric_key
    ] = float(
        result.pvalue
    )

    epsilon_squared[
        metric_key
    ] = float(
        max(
            0.0,
            (
                result.statistic
                - n_groups
                + 1
            )
            / (
                n_total
                - n_groups
            ),
        )
    )

    rank_matrix.append(
        stats.rankdata(
            values,
            method="average",
        )
    )

    tie_corrections.append(
        tie_correction(
            values
        )
    )


rank_matrix = np.asarray(
    rank_matrix,
    dtype=float,
)

tie_corrections = np.asarray(
    tie_corrections,
    dtype=float,
)

observed_h_array = np.asarray(
    [
        observed_h[
            metric_key
        ]
        for metric_key, metric_label in METRICS
    ],
    dtype=float,
)


# ============================================================================
# Exhaustive exact permutation tests
# ============================================================================

all_indices = tuple(
    range(
        n_total
    )
)

exceed_counts = np.zeros(
    len(
        METRICS
    ),
    dtype=np.int64,
)

permutation_count = 0


for group_1 in combinations(
    all_indices,
    group_size,
):
    remaining_1 = tuple(
        index
        for index in all_indices
        if index not in group_1
    )

    for group_2 in combinations(
        remaining_1,
        group_size,
    ):
        remaining_2 = tuple(
            index
            for index in remaining_1
            if index not in group_2
        )

        for group_3 in combinations(
            remaining_2,
            group_size,
        ):
            group_4 = tuple(
                index
                for index in remaining_2
                if index not in group_3
            )

            rank_sums = np.column_stack([
                np.sum(
                    rank_matrix[
                        :,
                        group_1,
                    ],
                    axis=1,
                ),
                np.sum(
                    rank_matrix[
                        :,
                        group_2,
                    ],
                    axis=1,
                ),
                np.sum(
                    rank_matrix[
                        :,
                        group_3,
                    ],
                    axis=1,
                ),
                np.sum(
                    rank_matrix[
                        :,
                        group_4,
                    ],
                    axis=1,
                ),
            ])

            raw_h = (
                12.0
                / (
                    n_total
                    * (
                        n_total
                        + 1
                    )
                )
                * np.sum(
                    rank_sums**2
                    / group_size,
                    axis=1,
                )
                - 3.0
                * (
                    n_total
                    + 1
                )
            )

            permuted_h = (
                raw_h
                / tie_corrections
            )

            exceed_counts += (
                permuted_h
                >= (
                    observed_h_array
                    - 1e-12
                )
            )

            permutation_count += 1


expected_count = (
    math.factorial(
        n_total
    )
    // (
        math.factorial(
            group_size
        )
        ** n_groups
    )
)

if permutation_count != expected_count:
    raise RuntimeError(
        f"Unexpected permutation count: {permutation_count}; "
        f"expected {expected_count}"
    )


exact_p = {
    metric_key:
        float(
            exceed_counts[
                metric_index
            ]
            / permutation_count
        )
    for metric_index, (
        metric_key,
        metric_label,
    ) in enumerate(
        METRICS
    )
}


exact_p_ordered = [
    exact_p[
        metric_key
    ]
    for metric_key, metric_label in METRICS
]

holm_adjusted_values = holm_adjust(
    exact_p_ordered
)

holm_adjusted_p = {
    metric_key:
        holm_adjusted_values[
            metric_index
        ]
    for metric_index, (
        metric_key,
        metric_label,
    ) in enumerate(
        METRICS
    )
}


# ============================================================================
# Strategy summaries
# ============================================================================

strategy_summary_rows = []

for strategy_index, strategy in enumerate(
    STRATEGIES
):
    start = (
        strategy_index
        * group_size
    )

    stop = (
        start
        + group_size
    )

    row = {
        "strategy":
            strategy
    }

    for metric_key, metric_label in METRICS:
        values = metric_arrays[
            metric_key
        ][
            start:stop
        ]

        mean_value = float(
            np.mean(
                values
            )
        )

        sd_value = sample_sd(
            values
        )

        row[
            f"{metric_key}_mean"
        ] = mean_value

        row[
            f"{metric_key}_sd"
        ] = sd_value

        row[
            f"{metric_key}_median"
        ] = float(
            np.median(
                values
            )
        )

        row[
            f"{metric_key}_minimum"
        ] = float(
            np.min(
                values
            )
        )

        row[
            f"{metric_key}_maximum"
        ] = float(
            np.max(
                values
            )
        )

        row[
            f"{metric_key}_cv_percent"
        ] = float(
            sd_value
            / mean_value
            * 100.0
        )

    strategy_summary_rows.append(
        row
    )


strategy_summary_path = (
    OUTDIR
    / "table2_strategy_summary.csv"
)

write_csv(
    strategy_summary_path,
    strategy_summary_rows,
)


# ============================================================================
# Overall test output
# ============================================================================

test_result_rows = []

for metric_key, metric_label in METRICS:
    test_result_rows.append({
        "metric_key":
            metric_key,

        "metric":
            metric_label,

        "observed_H":
            observed_h[
                metric_key
            ],

        "asymptotic_p":
            asymptotic_p[
                metric_key
            ],

        "exact_permutation_p":
            exact_p[
                metric_key
            ],

        "holm_adjusted_exact_p_across_3_metrics":
            holm_adjusted_p[
                metric_key
            ],

        "epsilon_squared_exploratory":
            epsilon_squared[
                metric_key
            ],

        "number_of_exact_assignments":
            permutation_count,
    })


permutation_results_path = (
    OUTDIR
    / "table2_permutation_results.csv"
)

write_csv(
    permutation_results_path,
    test_result_rows,
)


# ============================================================================
# Correlations
# ============================================================================

correlation_rows = []

for metric_index_1 in range(
    len(
        METRICS
    )
):
    key_1, label_1 = METRICS[
        metric_index_1
    ]

    for metric_index_2 in range(
        metric_index_1
        + 1,
        len(
            METRICS
        ),
    ):
        key_2, label_2 = METRICS[
            metric_index_2
        ]

        result = stats.spearmanr(
            metric_arrays[
                key_1
            ],
            metric_arrays[
                key_2
            ],
        )

        correlation_rows.append({
            "metric_1":
                label_1,

            "metric_2":
                label_2,

            "spearman_rho":
                float(
                    result.statistic
                ),

            "spearman_p":
                float(
                    result.pvalue
                ),
        })


correlations_path = (
    OUTDIR
    / "table2_metric_correlations.csv"
)

write_csv(
    correlations_path,
    correlation_rows,
)


# ============================================================================
# Main Table 2 draft
# ============================================================================

coverage_key = (
    "final_fixed_grid_coverage_percent"
)

rmsd_key = (
    "mean_cyclewise_minimum_restart_ca_rmsd_A"
)

main_table_rows = []

for summary_row in strategy_summary_rows:
    main_table_rows.append({
        "Sampling strategy":
            summary_row[
                "strategy"
            ],

        "Final fixed-grid coverage (%)":
            mean_sd_text(
                summary_row[
                    f"{coverage_key}_mean"
                ],
                summary_row[
                    f"{coverage_key}_sd"
                ],
                decimals=2,
            ),

        "Mean minimum restart Cα RMSD (Å)":
            mean_sd_text(
                summary_row[
                    f"{rmsd_key}_mean"
                ],
                summary_row[
                    f"{rmsd_key}_sd"
                ],
                decimals=3,
            ),
    })


main_table_rows.extend([
    {
        "Sampling strategy":
            "Exact permutation p, unadjusted",

        "Final fixed-grid coverage (%)":
            f"{exact_p[coverage_key]:.4f}",

        "Mean minimum restart Cα RMSD (Å)":
            f"{exact_p[rmsd_key]:.4f}",
    },
    {
        "Sampling strategy":
            "Holm-adjusted pᵃ",

        "Final fixed-grid coverage (%)":
            f"{holm_adjusted_p[coverage_key]:.4f}",

        "Mean minimum restart Cα RMSD (Å)":
            f"{holm_adjusted_p[rmsd_key]:.4f}",
    },
])


main_table_csv_path = (
    OUTDIR
    / "Table2_main_draft.csv"
)

write_csv(
    main_table_csv_path,
    main_table_rows,
)


word_ready_rows = [
    [
        "Sampling strategy",
        "Final fixed-grid coverage (%)",
        "Mean minimum restart Cα RMSD (Å)",
    ],
]

for row in main_table_rows:
    word_ready_rows.append([
        row[
            "Sampling strategy"
        ],
        row[
            "Final fixed-grid coverage (%)"
        ],
        row[
            "Mean minimum restart Cα RMSD (Å)"
        ],
    ])


word_ready_path = (
    OUTDIR
    / "Table2_main_word_ready.tsv"
)

write_tsv(
    word_ready_path,
    word_ready_rows,
)


# ============================================================================
# Supplementary full-metric draft
# ============================================================================

supplementary_rows = []

for summary_row in strategy_summary_rows:
    output_row = {
        "Strategy":
            summary_row[
                "strategy"
            ]
    }

    for metric_key, metric_label in METRICS:
        output_row[
            f"{metric_label}, mean ± SD"
        ] = mean_sd_text(
            summary_row[
                f"{metric_key}_mean"
            ],
            summary_row[
                f"{metric_key}_sd"
            ],
            decimals=(
                3
                if "RMSD" in metric_label
                else 2
            ),
        )

        output_row[
            f"{metric_label}, median [range]"
        ] = (
            f"{summary_row[f'{metric_key}_median']:.3f} "
            f"[{summary_row[f'{metric_key}_minimum']:.3f}–"
            f"{summary_row[f'{metric_key}_maximum']:.3f}]"
        )

        output_row[
            f"{metric_label}, CV (%)"
        ] = (
            f"{summary_row[f'{metric_key}_cv_percent']:.2f}"
        )

    supplementary_rows.append(
        output_row
    )


supplementary_path = (
    OUTDIR
    / "TableS_full_metrics_draft.csv"
)

write_csv(
    supplementary_path,
    supplementary_rows,
)


# ============================================================================
# Footnote draft
# ============================================================================

footnote_text = (
    "Values are presented as mean ± SD across three stochastic replicate "
    "runs. Final fixed-grid coverage was calculated at cycle 20 on a common "
    "18 × 18 grid spanning d_mouth = 24–34 Å and d_cover = 21–29 Å. "
    "The full-mouth coordinate was defined as the distance between the Cα "
    "centers of geometry of residues 55–90 and 198–203. Restart novelty was "
    "calculated for cycles 2–20 as the minimum protein Cα RMSD of each restart "
    "structure to all previously selected restart structures and then averaged "
    "within each replicate. Exact permutation p-values were obtained by "
    "enumerating all 369,600 possible assignments of the 12 replicate-level "
    "observations to four groups of three. Values shown as Holm-adjusted pᵃ "
    "were adjusted across the three exploratory metrics evaluated: final "
    "fixed-grid coverage, robust sparse-state filling, and restart RMSD."
)

footnote_path = (
    OUTDIR
    / "Table2_footnote_draft.txt"
)

footnote_path.write_text(
    footnote_text
    + "\n",
    encoding="utf-8",
)


# ============================================================================
# Detailed summary
# ============================================================================

summary_lines = [
    "Exact permutation analysis for full-mouth Table 2",
    "=" * 82,
    "",
    f"Full-mouth grid input: {GRID_FILE}",
    f"Restart RMSD input: {RMSD_FILE}",
    "",
    *figure4_crosscheck_lines,
    "",
    f"Replicate-level observations: {n_total}",
    f"Strategies: {n_groups}",
    f"Replicates per strategy: {group_size}",
    f"Exact labelled assignments: {permutation_count}",
    "",
    "Overall tests:",
]


for metric_key, metric_label in METRICS:
    summary_lines.extend([
        "",
        metric_label,
        f"  H = {observed_h[metric_key]:.6f}",
        f"  Asymptotic p = {asymptotic_p[metric_key]:.6f}",
        f"  Exact permutation p = {exact_p[metric_key]:.6f}",
        (
            "  Holm-adjusted exact p across three metrics = "
            f"{holm_adjusted_p[metric_key]:.6f}"
        ),
        (
            "  Exploratory epsilon-squared = "
            f"{epsilon_squared[metric_key]:.6f}"
        ),
    ])


summary_lines.extend([
    "",
    "Spearman correlations among metrics:",
])

for row in correlation_rows:
    summary_lines.append(
        f"  {row['metric_1']} vs {row['metric_2']}: "
        f"rho={row['spearman_rho']:.6f}, "
        f"p={row['spearman_p']:.6f}"
    )


summary_lines.extend([
    "",
    "Strategy summaries:",
])

for row in strategy_summary_rows:
    summary_lines.append(
        row[
            "strategy"
        ]
    )

    for metric_key, metric_label in METRICS:
        summary_lines.append(
            f"  {metric_label}: "
            f"{row[f'{metric_key}_mean']:.6f} ± "
            f"{row[f'{metric_key}_sd']:.6f}; "
            f"median={row[f'{metric_key}_median']:.6f}; "
            f"range={row[f'{metric_key}_minimum']:.6f}–"
            f"{row[f'{metric_key}_maximum']:.6f}; "
            f"CV={row[f'{metric_key}_cv_percent']:.2f}%"
        )


summary_lines.extend([
    "",
    "Recommended main-table rows:",
])

for row in main_table_rows:
    summary_lines.append(
        f"{row['Sampling strategy']:32s} | "
        f"{row['Final fixed-grid coverage (%)']:18s} | "
        f"{row['Mean minimum restart Cα RMSD (Å)']}"
    )


summary_lines.extend([
    "",
    "Outputs:",
    str(
        replicate_values_path
    ),
    str(
        strategy_summary_path
    ),
    str(
        permutation_results_path
    ),
    str(
        correlations_path
    ),
    str(
        main_table_csv_path
    ),
    str(
        word_ready_path
    ),
    str(
        supplementary_path
    ),
    str(
        footnote_path
    ),
])


summary_path = (
    OUTDIR
    / "table2_permutation_summary.txt"
)

summary_text = "\n".join(
    summary_lines
)

summary_path.write_text(
    summary_text
    + "\n",
    encoding="utf-8",
)


# ============================================================================
# Terminal output
# ============================================================================

print()
print(
    "Full-mouth Table 2 analysis completed."
)

print(
    "=" * 82
)

print(
    f"Exact assignments enumerated: {permutation_count}"
)

print()

for metric_key, metric_label in METRICS:
    print(
        metric_label
    )

    print(
        f"  H={observed_h[metric_key]:.4f}, "
        f"asymptotic p={asymptotic_p[metric_key]:.6f}, "
        f"exact p={exact_p[metric_key]:.6f}, "
        f"Holm p={holm_adjusted_p[metric_key]:.6f}, "
        f"epsilon²={epsilon_squared[metric_key]:.4f}"
    )


print()
print(
    "Recommended main Table 2:"
)

for row in main_table_rows:
    print(
        f"{row['Sampling strategy']:32s} "
        f"{row['Final fixed-grid coverage (%)']:18s} "
        f"{row['Mean minimum restart Cα RMSD (Å)']}"
    )


print()
print(
    "Outputs:"
)

for path in (
    replicate_values_path,
    strategy_summary_path,
    permutation_results_path,
    correlations_path,
    main_table_csv_path,
    word_ready_path,
    supplementary_path,
    footnote_path,
    summary_path,
):
    print(
        path
    )
