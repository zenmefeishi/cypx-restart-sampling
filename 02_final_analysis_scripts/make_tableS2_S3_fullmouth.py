#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
make_tableS2_S3_fullmouth.py

Create:
- Table S2: overall statistical tests for the three exploratory metrics.
- Table S3: Spearman correlations among the three replicate-level metrics.

Inputs
------
/mnt/d/cypx/paper/table2_reanalysis_fullmouth/
    table2_permutation_results.csv
    table2_metric_correlations.csv

Outputs
-------
/mnt/d/cypx/paper/tableS2_S3_fullmouth/

    TableS2_statistical_tests.csv
    TableS2_statistical_tests_word_ready.tsv
    TableS3_metric_correlations.csv
    TableS3_metric_correlations_word_ready.tsv
    TableS2_S3_combined_word_ready.tsv
    TableS2_S3_caption_and_footnotes.txt
    TableS2_S3_summary.txt
"""

from __future__ import annotations

import csv
from pathlib import Path


# ============================================================================
# Paths
# ============================================================================

ROOT = Path("/mnt/d/cypx")

INPUT_DIR = (
    ROOT
    / "paper"
    / "table2_reanalysis_fullmouth"
)

TEST_FILE = (
    INPUT_DIR
    / "table2_permutation_results.csv"
)

CORRELATION_FILE = (
    INPUT_DIR
    / "table2_metric_correlations.csv"
)

OUTDIR = (
    ROOT
    / "paper"
    / "tableS2_S3_fullmouth"
)

OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)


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
            f"No rows supplied for {path}"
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


def find_value(
    row: dict,
    candidates: list[str],
) -> str:
    for candidate in candidates:
        if candidate in row:
            return row[candidate]

    raise KeyError(
        "None of the expected columns were found: "
        + ", ".join(candidates)
        + "\nAvailable columns: "
        + ", ".join(row.keys())
    )


def format_float(
    value,
    decimals: int,
) -> str:
    return f"{float(value):.{decimals}f}"


def format_p(
    value,
) -> str:
    numeric = float(value)

    if numeric < 0.0001:
        return f"{numeric:.2e}"

    return f"{numeric:.4f}"


def correlation_interpretation(
    rho: float,
    p_value: float,
) -> str:
    absolute_rho = abs(rho)

    if absolute_rho >= 0.90:
        strength = "Very strong"
    elif absolute_rho >= 0.70:
        strength = "Strong"
    elif absolute_rho >= 0.50:
        strength = "Moderate"
    elif absolute_rho >= 0.30:
        strength = "Weak"
    else:
        strength = "Very weak"

    direction = (
        "positive"
        if rho > 0
        else "negative"
        if rho < 0
        else "null"
    )

    significance = (
        "nominally significant"
        if p_value < 0.05
        else "not nominally significant"
    )

    return (
        f"{strength} {direction}; "
        f"{significance}"
    )


# ============================================================================
# Table S2
# ============================================================================

test_rows = read_csv(
    TEST_FILE
)

table_s2_rows = []

for row in test_rows:
    metric = find_value(
        row,
        [
            "metric",
            "Metric",
        ],
    )

    h_value = find_value(
        row,
        [
            "observed_H",
            "H",
            "kruskal_wallis_H",
        ],
    )

    asymptotic_p = find_value(
        row,
        [
            "asymptotic_p",
            "Asymptotic p",
        ],
    )

    exact_p = find_value(
        row,
        [
            "exact_permutation_p",
            "Exact permutation p",
        ],
    )

    holm_p = find_value(
        row,
        [
            "holm_adjusted_exact_p_across_3_metrics",
            "holm_adjusted_p",
            "Holm-adjusted p",
        ],
    )

    epsilon_squared = find_value(
        row,
        [
            "epsilon_squared_exploratory",
            "epsilon_squared",
            "epsilon²",
        ],
    )

    assignments = find_value(
        row,
        [
            "number_of_exact_assignments",
            "exact_assignments",
        ],
    )

    table_s2_rows.append({
        "Metric":
            metric,

        "Kruskal–Wallis H":
            format_float(
                h_value,
                4,
            ),

        "Asymptotic p":
            format_p(
                asymptotic_p
            ),

        "Exact permutation p":
            format_p(
                exact_p
            ),

        "Holm-adjusted exact pᵃ":
            format_p(
                holm_p
            ),

        "Exploratory ε²":
            format_float(
                epsilon_squared,
                4,
            ),

        "Exact assignments":
            str(
                int(
                    float(
                        assignments
                    )
                )
            ),
    })


table_s2_csv = (
    OUTDIR
    / "TableS2_statistical_tests.csv"
)

write_csv(
    table_s2_csv,
    table_s2_rows,
)


table_s2_tsv_rows = [
    list(
        table_s2_rows[0].keys()
    )
]

for row in table_s2_rows:
    table_s2_tsv_rows.append([
        str(
            row[column]
        )
        for column in table_s2_rows[0].keys()
    ])


table_s2_tsv = (
    OUTDIR
    / "TableS2_statistical_tests_word_ready.tsv"
)

write_tsv(
    table_s2_tsv,
    table_s2_tsv_rows,
)


# ============================================================================
# Table S3
# ============================================================================

correlation_rows = read_csv(
    CORRELATION_FILE
)

table_s3_rows = []

for row in correlation_rows:
    metric_1 = find_value(
        row,
        [
            "metric_1",
            "Metric 1",
        ],
    )

    metric_2 = find_value(
        row,
        [
            "metric_2",
            "Metric 2",
        ],
    )

    rho = float(
        find_value(
            row,
            [
                "spearman_rho",
                "Spearman rho",
                "rho",
            ],
        )
    )

    p_value = float(
        find_value(
            row,
            [
                "spearman_p",
                "Spearman p",
                "p",
            ],
        )
    )

    table_s3_rows.append({
        "Metric 1":
            metric_1,

        "Metric 2":
            metric_2,

        "Spearman ρ":
            f"{rho:.4f}",

        "p":
            format_p(
                p_value
            ),

        "Interpretation":
            correlation_interpretation(
                rho,
                p_value,
            ),
    })


table_s3_csv = (
    OUTDIR
    / "TableS3_metric_correlations.csv"
)

write_csv(
    table_s3_csv,
    table_s3_rows,
)


table_s3_tsv_rows = [
    list(
        table_s3_rows[0].keys()
    )
]

for row in table_s3_rows:
    table_s3_tsv_rows.append([
        str(
            row[column]
        )
        for column in table_s3_rows[0].keys()
    ])


table_s3_tsv = (
    OUTDIR
    / "TableS3_metric_correlations_word_ready.tsv"
)

write_tsv(
    table_s3_tsv,
    table_s3_tsv_rows,
)


# ============================================================================
# Combined Word-ready file
# ============================================================================

combined_rows = [
    [
        "Table S2. Overall statistical tests for the three exploratory sampling metrics."
    ],
    [],
    table_s2_tsv_rows[0],
    *table_s2_tsv_rows[1:],
    [],
    [
        "Table S3. Rank correlations among replicate-level sampling metrics."
    ],
    [],
    table_s3_tsv_rows[0],
    *table_s3_tsv_rows[1:],
]


combined_tsv = (
    OUTDIR
    / "TableS2_S3_combined_word_ready.tsv"
)

write_tsv(
    combined_tsv,
    combined_rows,
)


# ============================================================================
# Captions and footnotes
# ============================================================================

caption_s2 = (
    "Table S2. Overall statistical comparison of final fixed-grid coverage, "
    "robust sparse-state filling, and restart-structure novelty across the "
    "four restart-selection strategies."
)

footnote_s2 = (
    "Kruskal–Wallis statistics were calculated from the 12 replicate-level "
    "observations, comprising three stochastic replicates for each of four "
    "strategies. Exact permutation p-values were obtained by enumerating all "
    "369,600 labelled assignments of the 12 observations to four groups of "
    "three. ᵃHolm adjustment was performed across the three exploratory "
    "metrics. Exploratory ε² was truncated at zero when the conventional "
    "estimator yielded a negative value."
)

caption_s3 = (
    "Table S3. Spearman rank correlations among replicate-level fixed-grid "
    "coverage, robust sparse-state filling, and restart-structure novelty."
)

footnote_s3 = (
    "Correlations were calculated across all 12 stochastic replicates. "
    "The coefficients describe associations among exploration metrics and "
    "should not be interpreted as causal relationships. No multiplicity "
    "adjustment was applied to these descriptive correlation analyses."
)


caption_file = (
    OUTDIR
    / "TableS2_S3_caption_and_footnotes.txt"
)

caption_file.write_text(
    caption_s2
    + "\n"
    + footnote_s2
    + "\n\n"
    + caption_s3
    + "\n"
    + footnote_s3
    + "\n",
    encoding="utf-8",
)


# ============================================================================
# Summary
# ============================================================================

summary_lines = [
    "Tables S2 and S3 generated.",
    "=" * 82,
    "",
    "Table S2:",
]

for row in table_s2_rows:
    summary_lines.append(
        f"{row['Metric']}: "
        f"H={row['Kruskal–Wallis H']}; "
        f"asymptotic p={row['Asymptotic p']}; "
        f"exact p={row['Exact permutation p']}; "
        f"Holm p={row['Holm-adjusted exact pᵃ']}; "
        f"epsilon²={row['Exploratory ε²']}"
    )


summary_lines.extend([
    "",
    "Table S3:",
])

for row in table_s3_rows:
    summary_lines.append(
        f"{row['Metric 1']} vs {row['Metric 2']}: "
        f"rho={row['Spearman ρ']}; "
        f"p={row['p']}; "
        f"{row['Interpretation']}"
    )


summary_lines.extend([
    "",
    "Outputs:",
    str(
        table_s2_csv
    ),
    str(
        table_s2_tsv
    ),
    str(
        table_s3_csv
    ),
    str(
        table_s3_tsv
    ),
    str(
        combined_tsv
    ),
    str(
        caption_file
    ),
])


summary_text = "\n".join(
    summary_lines
)

summary_file = (
    OUTDIR
    / "TableS2_S3_summary.txt"
)

summary_file.write_text(
    summary_text
    + "\n",
    encoding="utf-8",
)

print()
print(
    summary_text
)
