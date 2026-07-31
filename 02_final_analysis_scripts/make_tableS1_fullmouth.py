#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
make_tableS1_fullmouth.py

Create Supplementary Table S1 containing:
A. The 12 replicate-level raw values.
B. Descriptive statistics for each sampling strategy.

Input
-----
/mnt/d/cypx/paper/table2_reanalysis_fullmouth/
    table2_replicate_values.csv

Output
------
/mnt/d/cypx/paper/tableS1_fullmouth/

    TableS1A_replicate_values.csv
    TableS1A_replicate_values_word_ready.tsv
    TableS1B_descriptive_statistics.csv
    TableS1B_descriptive_statistics_word_ready.tsv
    TableS1_combined_word_ready.tsv
    TableS1_caption_and_footnote.txt
    TableS1_summary.txt
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


# ============================================================================
# Paths
# ============================================================================

ROOT = Path("/mnt/d/cypx")

INPUT_FILE = (
    ROOT
    / "paper"
    / "table2_reanalysis_fullmouth"
    / "table2_replicate_values.csv"
)

OUTDIR = (
    ROOT
    / "paper"
    / "tableS1_fullmouth"
)

OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================================
# Metadata
# ============================================================================

STRATEGIES = [
    "Random",
    "MSM–RMSD",
    "AL+RL",
    "Deep Adaptive",
]

METRICS = [
    (
        "final_fixed_grid_coverage_percent",
        "Final fixed-grid coverage (%)",
        2,
    ),
    (
        "robust_sparse_state_filling_percent",
        "Robust sparse-state filling (%)",
        2,
    ),
    (
        "mean_cyclewise_minimum_restart_ca_rmsd_A",
        "Mean cycle-wise minimum restart Cα RMSD (Å)",
        3,
    ),
]


# ============================================================================
# Helpers
# ============================================================================

def normalize_strategy(value: str) -> str:
    mapping = {
        "Random": "Random",
        "MSM-RMSD": "MSM–RMSD",
        "MSM–RMSD": "MSM–RMSD",
        "MSM—RMSD": "MSM–RMSD",
        "AL+RL": "AL+RL",
        "Deep Adaptive": "Deep Adaptive",
    }

    cleaned = str(value).strip()

    if cleaned not in mapping:
        raise ValueError(
            f"Unknown strategy name: {value!r}"
        )

    return mapping[cleaned]


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing input file:\n{path}"
        )

    with path.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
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
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def write_tsv(path: Path, rows: list[list[str]]) -> None:
    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(
            handle,
            delimiter="\t",
        )
        writer.writerows(rows)


def sample_sd(values: np.ndarray) -> float:
    return float(
        np.std(
            values,
            ddof=1,
        )
    )


def format_value(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}"


def format_mean_sd(
    mean_value: float,
    sd_value: float,
    decimals: int,
) -> str:
    return (
        f"{mean_value:.{decimals}f} ± "
        f"{sd_value:.{decimals}f}"
    )


def format_median_range(
    median_value: float,
    minimum_value: float,
    maximum_value: float,
    decimals: int,
) -> str:
    return (
        f"{median_value:.{decimals}f} "
        f"[{minimum_value:.{decimals}f}–"
        f"{maximum_value:.{decimals}f}]"
    )


# ============================================================================
# Read and validate replicate values
# ============================================================================

rows = read_csv(INPUT_FILE)

required_columns = {
    "strategy",
    "replicate",
    *[
        metric_key
        for metric_key, metric_label, decimals in METRICS
    ],
}

missing_columns = (
    required_columns
    - set(rows[0].keys())
)

if missing_columns:
    raise KeyError(
        "Missing required columns in input CSV: "
        + ", ".join(sorted(missing_columns))
    )


clean_rows = []

for row in rows:
    clean_rows.append({
        "strategy":
            normalize_strategy(row["strategy"]),

        "replicate":
            int(float(row["replicate"])),

        **{
            metric_key:
                float(row[metric_key])
            for metric_key, metric_label, decimals in METRICS
        },
    })


clean_rows.sort(
    key=lambda row: (
        STRATEGIES.index(row["strategy"]),
        row["replicate"],
    )
)


expected_keys = {
    (strategy, replicate)
    for strategy in STRATEGIES
    for replicate in (1, 2, 3)
}

observed_keys = {
    (
        row["strategy"],
        row["replicate"],
    )
    for row in clean_rows
}

if observed_keys != expected_keys:
    raise ValueError(
        "The input does not contain exactly three replicates "
        "for each of the four strategies.\n"
        f"Missing: {sorted(expected_keys - observed_keys)}\n"
        f"Unexpected: {sorted(observed_keys - expected_keys)}"
    )


# ============================================================================
# Table S1A: replicate-level raw values
# ============================================================================

raw_rows = []

for row in clean_rows:
    output_row = {
        "Sampling strategy":
            row["strategy"],

        "Replicate":
            row["replicate"],
    }

    for metric_key, metric_label, decimals in METRICS:
        output_row[metric_label] = format_value(
            row[metric_key],
            decimals,
        )

    raw_rows.append(output_row)


raw_csv_path = (
    OUTDIR
    / "TableS1A_replicate_values.csv"
)

write_csv(
    raw_csv_path,
    raw_rows,
)


raw_tsv_rows = [
    list(raw_rows[0].keys())
]

for row in raw_rows:
    raw_tsv_rows.append(
        [
            str(row[column])
            for column in raw_rows[0].keys()
        ]
    )


raw_tsv_path = (
    OUTDIR
    / "TableS1A_replicate_values_word_ready.tsv"
)

write_tsv(
    raw_tsv_path,
    raw_tsv_rows,
)


# ============================================================================
# Table S1B: descriptive statistics
# ============================================================================

summary_rows = []

for strategy in STRATEGIES:
    strategy_rows = [
        row
        for row in clean_rows
        if row["strategy"] == strategy
    ]

    summary_row = {
        "Sampling strategy":
            strategy,
    }

    for metric_key, metric_label, decimals in METRICS:
        values = np.asarray(
            [
                row[metric_key]
                for row in strategy_rows
            ],
            dtype=float,
        )

        mean_value = float(np.mean(values))
        sd_value = sample_sd(values)
        median_value = float(np.median(values))
        minimum_value = float(np.min(values))
        maximum_value = float(np.max(values))
        cv_percent = float(
            sd_value
            / mean_value
            * 100.0
        )

        summary_row[
            f"{metric_label}, mean ± SD"
        ] = format_mean_sd(
            mean_value,
            sd_value,
            decimals,
        )

        summary_row[
            f"{metric_label}, median [range]"
        ] = format_median_range(
            median_value,
            minimum_value,
            maximum_value,
            decimals,
        )

        summary_row[
            f"{metric_label}, CV (%)"
        ] = f"{cv_percent:.2f}"

    summary_rows.append(summary_row)


summary_csv_path = (
    OUTDIR
    / "TableS1B_descriptive_statistics.csv"
)

write_csv(
    summary_csv_path,
    summary_rows,
)


summary_tsv_rows = [
    list(summary_rows[0].keys())
]

for row in summary_rows:
    summary_tsv_rows.append(
        [
            str(row[column])
            for column in summary_rows[0].keys()
        ]
    )


summary_tsv_path = (
    OUTDIR
    / "TableS1B_descriptive_statistics_word_ready.tsv"
)

write_tsv(
    summary_tsv_path,
    summary_tsv_rows,
)


# ============================================================================
# Combined Word-ready table
# ============================================================================

combined_rows = [
    [
        "Table S1A. Replicate-level exploration metrics",
    ],
    [],
    raw_tsv_rows[0],
    *raw_tsv_rows[1:],
    [],
    [
        "Table S1B. Descriptive statistics across three replicates",
    ],
    [],
    summary_tsv_rows[0],
    *summary_tsv_rows[1:],
]


combined_tsv_path = (
    OUTDIR
    / "TableS1_combined_word_ready.tsv"
)

write_tsv(
    combined_tsv_path,
    combined_rows,
)


# ============================================================================
# Caption and footnote
# ============================================================================

caption = (
    "Table S1. Replicate-level exploration metrics and descriptive "
    "statistics for the four restart sampling strategies."
)

footnote = (
    "Final fixed-grid coverage was calculated at cycle 20 as the percentage "
    "of occupied cells on a common 18 × 18 grid spanning "
    "d_mouth = 24–34 Å and d_cover = 21–29 Å. The full-mouth coordinate "
    "d_mouth was defined between the Cα centers of geometry of residues "
    "55–90 and 198–203, whereas d_cover was defined between the Cα center "
    "of geometry of residues 198–203 and the heme iron. Robust sparse-state "
    "filling represents the percentage of baseline-sparse grid cells "
    "(<3 baseline frames) within common robust support that reached at least "
    "three frames in the final pooled trajectory of a replicate. Restart "
    "novelty was calculated for cycles 2–20 as the minimum protein Cα RMSD "
    "of each restart structure to all previously selected restart structures "
    "and then averaged within each replicate. SD denotes sample standard "
    "deviation and CV denotes coefficient of variation."
)


caption_path = (
    OUTDIR
    / "TableS1_caption_and_footnote.txt"
)

caption_path.write_text(
    caption
    + "\n\n"
    + footnote
    + "\n",
    encoding="utf-8",
)


# ============================================================================
# Text summary
# ============================================================================

summary_lines = [
    "Supplementary Table S1 generated.",
    "=" * 82,
    "",
    f"Input: {INPUT_FILE}",
    "",
    "Replicate-level values:",
]

for row in raw_rows:
    summary_lines.append(
        f"{row['Sampling strategy']:14s} "
        f"rep{row['Replicate']}: "
        f"coverage={row['Final fixed-grid coverage (%)']}%; "
        f"sparse filling={row['Robust sparse-state filling (%)']}%; "
        f"restart RMSD="
        f"{row['Mean cycle-wise minimum restart Cα RMSD (Å)']} Å"
    )


summary_lines.extend([
    "",
    "Strategy-level descriptive statistics:",
])

for row in summary_rows:
    summary_lines.append(
        row["Sampling strategy"]
    )

    for metric_key, metric_label, decimals in METRICS:
        summary_lines.append(
            f"  {metric_label}: "
            f"{row[f'{metric_label}, mean ± SD']}; "
            f"median [range] = "
            f"{row[f'{metric_label}, median [range]']}; "
            f"CV = {row[f'{metric_label}, CV (%)']}%"
        )


summary_lines.extend([
    "",
    "Outputs:",
    str(raw_csv_path),
    str(raw_tsv_path),
    str(summary_csv_path),
    str(summary_tsv_path),
    str(combined_tsv_path),
    str(caption_path),
])


text_summary_path = (
    OUTDIR
    / "TableS1_summary.txt"
)

summary_text = "\n".join(summary_lines)

text_summary_path.write_text(
    summary_text
    + "\n",
    encoding="utf-8",
)


print()
print(summary_text)
