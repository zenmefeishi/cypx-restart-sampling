#!/usr/bin/env python3
from pathlib import Path
from itertools import combinations
import csv
import math
import numpy as np
from scipy import stats

ROOT = Path(".")
GRID_FILE = ROOT / "paper/figure3_fixed_grid/figure3_fixedgrid_metrics.csv"
RMSD_FILE = ROOT / "paper/figure3_fixed_grid/recalculated_restart_rmsd/restart_rmsd_per_replicate.csv"
OUTDIR = ROOT / "paper/table2_reanalysis"
OUTDIR.mkdir(parents=True, exist_ok=True)

STRATEGIES = ["Random", "MSM–RMSD", "AL+RL", "Deep Adaptive"]
REPLICATES = [1, 2, 3]
RUN_ORDER = [(s, r) for s in STRATEGIES for r in REPLICATES]

METRICS = [
    ("final_fixed_grid_coverage_percent", "Final fixed-grid coverage (%)"),
    ("robust_sparse_state_filling_percent", "Robust sparse-state filling (%)"),
    ("mean_cyclewise_minimum_restart_ca_rmsd_A",
     "Mean cycle-wise minimum restart Cα RMSD (Å)"),
]

def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))

def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows available for {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

def normalize_strategy(value):
    mapping = {
        "Random": "Random",
        "MSM-RMSD": "MSM–RMSD",
        "MSM–RMSD": "MSM–RMSD",
        "MSM—RMSD": "MSM–RMSD",
        "AL+RL": "AL+RL",
        "Deep Adaptive": "Deep Adaptive",
        "Deep adaptive": "Deep Adaptive",
    }
    cleaned = str(value).strip()
    if cleaned not in mapping:
        raise ValueError(f"Unknown strategy name: {value!r}")
    return mapping[cleaned]

def row_key(row):
    return normalize_strategy(row["strategy"]), int(float(row["replicate"]))

def tie_correction(values):
    _, counts = np.unique(values, return_counts=True)
    n = len(values)
    correction = 1.0 - np.sum(counts**3 - counts) / (n**3 - n)
    if correction <= 0:
        raise ValueError("Tie correction is zero or negative.")
    return float(correction)

grid_rows = read_csv(GRID_FILE)
rmsd_rows = read_csv(RMSD_FILE)

grid_by_run = {}
for row in grid_rows:
    key = row_key(row)
    grid_by_run[key] = {
        "final_fixed_grid_coverage_percent":
            float(row["final_coverage_ge1_percent"]),
        "robust_sparse_state_filling_percent":
            float(row["robust_sparse_fill_common_support_percent"]),
    }

rmsd_by_run = {}
for row in rmsd_rows:
    rmsd_by_run[row_key(row)] = float(row["mean_min_ca_rmsd_nm"]) * 10.0

missing_grid = [key for key in RUN_ORDER if key not in grid_by_run]
missing_rmsd = [key for key in RUN_ORDER if key not in rmsd_by_run]
if missing_grid:
    raise ValueError(f"Missing grid metrics for: {missing_grid}")
if missing_rmsd:
    raise ValueError(f"Missing RMSD metrics for: {missing_rmsd}")

replicate_rows = []
for strategy, replicate in RUN_ORDER:
    key = (strategy, replicate)
    replicate_rows.append({
        "strategy": strategy,
        "replicate": replicate,
        "final_fixed_grid_coverage_percent":
            grid_by_run[key]["final_fixed_grid_coverage_percent"],
        "robust_sparse_state_filling_percent":
            grid_by_run[key]["robust_sparse_state_filling_percent"],
        "mean_cyclewise_minimum_restart_ca_rmsd_A":
            rmsd_by_run[key],
    })

write_csv(OUTDIR / "table2_replicate_values.csv", replicate_rows)

metric_arrays = {
    key: np.asarray([row[key] for row in replicate_rows], dtype=float)
    for key, _ in METRICS
}

n_total = len(replicate_rows)
n_groups = len(STRATEGIES)
group_size = len(REPLICATES)

observed_h = {}
asymptotic_p = {}
epsilon_squared = {}
rank_matrix = []
tie_corrections = []

for metric_key, _ in METRICS:
    values = metric_arrays[metric_key]
    groups = [
        values[i * group_size:(i + 1) * group_size]
        for i in range(n_groups)
    ]
    result = stats.kruskal(*groups)
    observed_h[metric_key] = float(result.statistic)
    asymptotic_p[metric_key] = float(result.pvalue)
    epsilon_squared[metric_key] = float(max(
        0.0,
        (result.statistic - n_groups + 1) / (n_total - n_groups)
    ))
    rank_matrix.append(stats.rankdata(values, method="average"))
    tie_corrections.append(tie_correction(values))

rank_matrix = np.asarray(rank_matrix, dtype=float)
tie_corrections = np.asarray(tie_corrections, dtype=float)
observed_h_array = np.asarray(
    [observed_h[key] for key, _ in METRICS], dtype=float
)

all_indices = tuple(range(n_total))
exceed_counts = np.zeros(len(METRICS), dtype=np.int64)
permutation_count = 0

for group_1 in combinations(all_indices, group_size):
    remaining_1 = tuple(i for i in all_indices if i not in group_1)
    for group_2 in combinations(remaining_1, group_size):
        remaining_2 = tuple(i for i in remaining_1 if i not in group_2)
        for group_3 in combinations(remaining_2, group_size):
            group_4 = tuple(i for i in remaining_2 if i not in group_3)

            rank_sums = np.column_stack([
                np.sum(rank_matrix[:, group_1], axis=1),
                np.sum(rank_matrix[:, group_2], axis=1),
                np.sum(rank_matrix[:, group_3], axis=1),
                np.sum(rank_matrix[:, group_4], axis=1),
            ])

            raw_h = (
                12.0 / (n_total * (n_total + 1))
                * np.sum(rank_sums**2 / group_size, axis=1)
                - 3.0 * (n_total + 1)
            )
            permuted_h = raw_h / tie_corrections
            exceed_counts += permuted_h >= (observed_h_array - 1e-12)
            permutation_count += 1

expected_count = math.factorial(n_total) // (
    math.factorial(group_size) ** n_groups
)
if permutation_count != expected_count:
    raise RuntimeError(
        f"Unexpected permutation count: {permutation_count}; "
        f"expected {expected_count}"
    )

exact_p = {
    metric_key: float(exceed_counts[i] / permutation_count)
    for i, (metric_key, _) in enumerate(METRICS)
}

strategy_summary_rows = []
for strategy_index, strategy in enumerate(STRATEGIES):
    start = strategy_index * group_size
    stop = start + group_size
    row = {"strategy": strategy}
    for metric_key, _ in METRICS:
        values = metric_arrays[metric_key][start:stop]
        mean = float(np.mean(values))
        sd = float(np.std(values, ddof=1))
        row[f"{metric_key}_mean"] = mean
        row[f"{metric_key}_sd"] = sd
        row[f"{metric_key}_median"] = float(np.median(values))
        row[f"{metric_key}_minimum"] = float(np.min(values))
        row[f"{metric_key}_maximum"] = float(np.max(values))
        row[f"{metric_key}_cv_percent"] = float(sd / mean * 100.0)
    strategy_summary_rows.append(row)

write_csv(OUTDIR / "table2_strategy_summary.csv", strategy_summary_rows)

test_result_rows = []
for metric_key, metric_label in METRICS:
    test_result_rows.append({
        "metric": metric_label,
        "observed_H": observed_h[metric_key],
        "asymptotic_p": asymptotic_p[metric_key],
        "exact_permutation_p": exact_p[metric_key],
        "epsilon_squared_exploratory": epsilon_squared[metric_key],
        "number_of_exact_assignments": permutation_count,
    })
write_csv(OUTDIR / "table2_permutation_results.csv", test_result_rows)

correlation_rows = []
for i in range(len(METRICS)):
    key_1, label_1 = METRICS[i]
    for j in range(i + 1, len(METRICS)):
        key_2, label_2 = METRICS[j]
        result = stats.spearmanr(metric_arrays[key_1], metric_arrays[key_2])
        correlation_rows.append({
            "metric_1": label_1,
            "metric_2": label_2,
            "spearman_rho": float(result.statistic),
            "spearman_p": float(result.pvalue),
        })
write_csv(OUTDIR / "table2_metric_correlations.csv", correlation_rows)

summary_lines = [
    "Exact permutation analysis for revised Table 2",
    "=" * 78,
    "",
    f"Replicate-level observations: {n_total}",
    f"Strategies: {n_groups}",
    f"Replicates per strategy: {group_size}",
    f"Exact labelled assignments: {permutation_count}",
    "",
    "Overall tests:",
]

for metric_key, metric_label in METRICS:
    summary_lines += [
        "",
        metric_label,
        f"  H = {observed_h[metric_key]:.6f}",
        f"  Asymptotic p = {asymptotic_p[metric_key]:.6f}",
        f"  Exact permutation p = {exact_p[metric_key]:.6f}",
        f"  Exploratory epsilon-squared = "
        f"{epsilon_squared[metric_key]:.6f}",
    ]

summary_lines += ["", "Spearman correlations among metrics:"]
for row in correlation_rows:
    summary_lines.append(
        f"  {row['metric_1']} vs {row['metric_2']}: "
        f"rho={row['spearman_rho']:.6f}, "
        f"p={row['spearman_p']:.6f}"
    )

summary_lines += ["", "Strategy summaries:"]
for row in strategy_summary_rows:
    summary_lines.append(row["strategy"])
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

summary_path = OUTDIR / "table2_permutation_summary.txt"
summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

print()
print("Exact Table 2 permutation tests completed.")
print("=" * 78)
print(f"Exact assignments enumerated: {permutation_count}")
print()

for metric_key, metric_label in METRICS:
    print(metric_label)
    print(
        f"  H={observed_h[metric_key]:.4f}, "
        f"asymptotic p={asymptotic_p[metric_key]:.6f}, "
        f"exact p={exact_p[metric_key]:.6f}, "
        f"epsilon²={epsilon_squared[metric_key]:.4f}"
    )

print()
print("Metric correlations:")
for row in correlation_rows:
    print(
        f"  rho={row['spearman_rho']:.4f}, "
        f"p={row['spearman_p']:.6f}: "
        f"{row['metric_1']} vs {row['metric_2']}"
    )

print()
print("Outputs:")
for filename in (
    "table2_replicate_values.csv",
    "table2_strategy_summary.csv",
    "table2_permutation_results.csv",
    "table2_metric_correlations.csv",
    "table2_permutation_summary.txt",
):
    print(OUTDIR / filename)
