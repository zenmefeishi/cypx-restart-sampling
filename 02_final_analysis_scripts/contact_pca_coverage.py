#!/usr/bin/env python3
"""
Contact-feature PCA coverage analysis for the CypX restart-sampling benchmark.

Main design
-----------
- Uses restart-derived trajectories only (c01-c20); the shared baseline is excluded.
- Samples every 1 ns by default from trajectories saved every 100 ps (stride=10).
- Represents each residue by Cbeta, or Calpha for glycine.
- Uses smooth residue-contact features q = 1 / (1 + (d / 8 A)^6).
- Excludes near-neighbour sequence pairs (default separation < 4 residues).
- In "nongating" mode, excludes every pair containing residues 55-90 or 198-203.
- Fits one pooled PCA model to all 12 equal-length replicate datasets.
- Calculates fixed-grid PC-space coverage for every replicate and
  replicate-supported states for every strategy.

Example
-------
python3 contact_pca_coverage.py \
    --root /mnt/d/cypx \
    --mode nongating \
    --out contact_pca_nongating
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Iterable

import MDAnalysis as mda
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from MDAnalysis.lib.distances import calc_bonds
from scipy.stats import rankdata
from sklearn.decomposition import IncrementalPCA


RUNS = {
    "Random": ["random", "random1", "random2"],
    "MSM-RMSD": ["test1", "test1_1", "test1_2"],
    "AL+RL": ["test2_AL_RL", "test2_AL_RL_rep2", "test2_AL_RL_rep3"],
    "Deep Adaptive": [
        "test3_Deep_Adaptive",
        "test3_Deep_Adaptive_1",
        "test3_Deep_Adaptive_2",
    ],
}
STRATEGY_ORDER = list(RUNS)
GATING_RANGES = ((55, 90), (198, 203))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Residue-contact PCA and fixed-grid coverage analysis."
    )
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("contact_pca_nongating"))
    p.add_argument(
        "--mode",
        choices=("nongating", "all"),
        default="nongating",
        help="nongating excludes all contact pairs involving residues 55-90 or 198-203.",
    )
    p.add_argument("--stride", type=int, default=10, help="Main extraction stride in saved frames.")
    p.add_argument(
        "--prescan-stride",
        type=int,
        default=100,
        help="Stride for selecting informative contact pairs.",
    )
    p.add_argument("--min-separation", type=int, default=4)
    p.add_argument("--contact-distance", type=float, default=8.0, help="Smooth-contact d0 in A.")
    p.add_argument(
        "--candidate-distance",
        type=float,
        default=12.0,
        help="A pair must reach this distance or less during the prescan.",
    )
    p.add_argument("--min-variance", type=float, default=1e-4)
    p.add_argument("--max-features", type=int, default=12000)
    p.add_argument("--n-components", type=int, default=10)
    p.add_argument("--pca-batch-size", type=int, default=2000)
    p.add_argument("--bins", type=int, default=25)
    p.add_argument("--robust-threshold", type=int, default=3)
    p.add_argument("--seed", type=int, default=20260727)
    return p.parse_args()


def log(message: str) -> None:
    print(message, flush=True)


def make_manifest(root: Path) -> pd.DataFrame:
    rows: list[dict] = []
    missing: list[str] = []

    for strategy, runs in RUNS.items():
        for replicate, run in enumerate(runs, start=1):
            for cycle in range(1, 21):
                stem = f"c{cycle:02d}_0p2us"
                tpr = root / run / f"{stem}.tpr"
                xtc = root / run / f"{stem}.xtc"
                if not tpr.is_file():
                    missing.append(str(tpr))
                if not xtc.is_file():
                    missing.append(str(xtc))
                rows.append(
                    {
                        "strategy": strategy,
                        "run": run,
                        "replicate": replicate,
                        "cycle": cycle,
                        "tpr": str(tpr),
                        "xtc": str(xtc),
                    }
                )

    if missing:
        preview = "\n".join(missing[:20])
        raise FileNotFoundError(
            f"Missing {len(missing)} required trajectory/topology files. First entries:\n{preview}"
        )

    manifest = pd.DataFrame(rows)
    if len(manifest) != 240:
        raise RuntimeError(f"Expected 240 restart trajectories, found {len(manifest)}.")
    return manifest


def residue_representatives(tpr: str, xtc: str) -> tuple[np.ndarray, pd.DataFrame]:
    u = mda.Universe(tpr, xtc)
    protein = u.select_atoms("protein")
    residues = protein.residues

    atom_indices: list[int] = []
    rows: list[dict] = []
    for seq_index, residue in enumerate(residues):
        cb = residue.atoms.select_atoms("name CB")
        chosen = cb if cb.n_atoms else residue.atoms.select_atoms("name CA")
        if chosen.n_atoms != 1:
            raise RuntimeError(
                f"Could not select exactly one CB/CA representative for "
                f"{residue.resname} {residue.resid}: n={chosen.n_atoms}"
            )
        atom = chosen[0]
        atom_indices.append(int(atom.ix))
        rows.append(
            {
                "seq_index": seq_index,
                "resid": int(residue.resid),
                "resname": str(residue.resname),
                "atom_name": str(atom.name),
                "atom_index": int(atom.ix),
            }
        )

    return np.asarray(atom_indices, dtype=np.int32), pd.DataFrame(rows)


def is_gating_residue(resid: int) -> bool:
    return any(start <= resid <= end for start, end in GATING_RANGES)


def eligible_pairs(
    residue_table: pd.DataFrame,
    min_separation: int,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    n_residues = len(residue_table)
    pair_i, pair_j = np.triu_indices(n_residues, k=min_separation)

    if mode == "nongating":
        resids = residue_table["resid"].to_numpy()
        gating = np.asarray([is_gating_residue(int(x)) for x in resids])
        keep = ~(gating[pair_i] | gating[pair_j])
        pair_i = pair_i[keep]
        pair_j = pair_j[keep]

    return pair_i.astype(np.int32), pair_j.astype(np.int32)


def smooth_contacts(distances_a: np.ndarray, d0_a: float) -> np.ndarray:
    ratio = distances_a / d0_a
    return (1.0 / (1.0 + ratio**6)).astype(np.float32, copy=False)


def prescan_contacts(
    manifest: pd.DataFrame,
    rep_atom_indices: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    stride: int,
    d0_a: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    n_pairs = len(pair_i)
    means = np.zeros(n_pairs, dtype=np.float64)
    m2 = np.zeros(n_pairs, dtype=np.float64)
    min_dist = np.full(n_pairs, np.inf, dtype=np.float32)
    count = 0

    total_files = len(manifest)
    for file_no, row in enumerate(manifest.itertuples(index=False), start=1):
        u = mda.Universe(row.tpr, row.xtc)
        if u.atoms.n_atoms <= int(rep_atom_indices.max()):
            raise RuntimeError(f"Atom indexing mismatch in {row.xtc}")

        for ts in u.trajectory[::stride]:
            coords = u.atoms.positions[rep_atom_indices]
            d = calc_bonds(
                coords[pair_i],
                coords[pair_j],
                box=ts.dimensions,
            ).astype(np.float32, copy=False)
            np.minimum(min_dist, d, out=min_dist)
            q = smooth_contacts(d, d0_a)

            count += 1
            delta = q - means
            means += delta / count
            m2 += delta * (q - means)

        if file_no == 1 or file_no % 10 == 0 or file_no == total_files:
            log(
                f"[prescan] {file_no:3d}/{total_files} files; "
                f"{count:,} sampled frames"
            )

    variance = m2 / max(count - 1, 1)
    return means, variance, min_dist, count


def choose_features(
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    means: np.ndarray,
    variance: np.ndarray,
    min_dist: np.ndarray,
    candidate_distance: float,
    min_variance: float,
    max_features: int,
) -> np.ndarray:
    keep = (min_dist <= candidate_distance) & (variance >= min_variance)
    selected = np.flatnonzero(keep)

    if len(selected) > max_features:
        order = np.argsort(variance[selected])[::-1]
        selected = selected[order[:max_features]]
    selected = np.sort(selected)

    if len(selected) < 10:
        raise RuntimeError(
            f"Only {len(selected)} informative contacts remained. "
            "Relax --candidate-distance or --min-variance."
        )
    return selected


def save_feature_table(
    outdir: Path,
    residue_table: pd.DataFrame,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    means: np.ndarray,
    variance: np.ndarray,
    min_dist: np.ndarray,
    selected: np.ndarray,
) -> None:
    pi = pair_i[selected]
    pj = pair_j[selected]
    ri = residue_table.iloc[pi].reset_index(drop=True)
    rj = residue_table.iloc[pj].reset_index(drop=True)

    table = pd.DataFrame(
        {
            "feature_index": np.arange(len(selected), dtype=int),
            "resid_i": ri["resid"],
            "resname_i": ri["resname"],
            "atom_i": ri["atom_name"],
            "resid_j": rj["resid"],
            "resname_j": rj["resname"],
            "atom_j": rj["atom_name"],
            "prescan_mean_contact": means[selected],
            "prescan_variance": variance[selected],
            "prescan_min_distance_A": min_dist[selected],
        }
    )
    table.to_csv(outdir / "selected_contact_features.csv", index=False)


def count_sampled_frames(manifest: pd.DataFrame, stride: int) -> np.ndarray:
    counts = np.zeros(len(manifest), dtype=np.int32)
    for idx, row in enumerate(manifest.itertuples(index=False)):
        u = mda.Universe(row.tpr, row.xtc)
        counts[idx] = (len(u.trajectory) + stride - 1) // stride
        if idx == 0 or (idx + 1) % 20 == 0 or idx + 1 == len(manifest):
            log(f"[count] {idx + 1:3d}/{len(manifest)} files")
    return counts


def extract_feature_memmap(
    manifest: pd.DataFrame,
    frame_counts: np.ndarray,
    rep_atom_indices: np.ndarray,
    selected_pair_i: np.ndarray,
    selected_pair_j: np.ndarray,
    stride: int,
    d0_a: float,
    outdir: Path,
) -> tuple[np.memmap, pd.DataFrame]:
    total_frames = int(frame_counts.sum())
    n_features = len(selected_pair_i)
    mmap_path = outdir / "contact_features.float32.mmap"
    matrix = np.memmap(
        mmap_path,
        dtype=np.float32,
        mode="w+",
        shape=(total_frames, n_features),
    )

    metadata_rows: list[dict] = []
    cursor = 0
    total_files = len(manifest)

    for file_no, (row, expected) in enumerate(
        zip(manifest.itertuples(index=False), frame_counts), start=1
    ):
        u = mda.Universe(row.tpr, row.xtc)
        local_count = 0

        for ts in u.trajectory[::stride]:
            coords = u.atoms.positions[rep_atom_indices]
            d = calc_bonds(
                coords[selected_pair_i],
                coords[selected_pair_j],
                box=ts.dimensions,
            )
            matrix[cursor] = smooth_contacts(d, d0_a)
            metadata_rows.append(
                {
                    "row_index": cursor,
                    "strategy": row.strategy,
                    "run": row.run,
                    "replicate": int(row.replicate),
                    "cycle": int(row.cycle),
                    "trajectory_frame": int(ts.frame),
                    "time_ps": float(ts.time),
                }
            )
            cursor += 1
            local_count += 1

        if local_count != int(expected):
            raise RuntimeError(
                f"Frame-count mismatch for {row.xtc}: "
                f"expected {expected}, extracted {local_count}"
            )

        if file_no == 1 or file_no % 10 == 0 or file_no == total_files:
            log(
                f"[extract] {file_no:3d}/{total_files} files; "
                f"{cursor:,}/{total_frames:,} rows"
            )

    if cursor != total_frames:
        raise RuntimeError(f"Expected {total_frames} rows but wrote {cursor}.")

    matrix.flush()
    metadata = pd.DataFrame(metadata_rows)
    metadata.to_csv(outdir / "frame_metadata.csv", index=False)
    return matrix, metadata


def fit_incremental_pca(
    matrix: np.memmap,
    n_components: int,
    batch_size: int,
    seed: int,
) -> IncrementalPCA:
    n_frames = matrix.shape[0]
    if n_components >= min(matrix.shape):
        raise ValueError(
            f"n_components={n_components} is invalid for matrix shape {matrix.shape}"
        )

    rng = np.random.default_rng(seed)
    order = rng.permutation(n_frames)
    n_batches = max(1, math.ceil(n_frames / batch_size))
    batches = [x for x in np.array_split(order, n_batches) if len(x) >= n_components]

    ipca = IncrementalPCA(n_components=n_components, batch_size=batch_size)
    for i, idx in enumerate(batches, start=1):
        ipca.partial_fit(np.asarray(matrix[idx], dtype=np.float32))
        if i == 1 or i % 5 == 0 or i == len(batches):
            log(f"[PCA fit] batch {i}/{len(batches)}")
    return ipca


def transform_pca(
    matrix: np.memmap,
    ipca: IncrementalPCA,
    batch_size: int,
) -> np.ndarray:
    n_frames = matrix.shape[0]
    scores = np.empty((n_frames, ipca.n_components_), dtype=np.float32)
    for start in range(0, n_frames, batch_size):
        stop = min(start + batch_size, n_frames)
        scores[start:stop] = ipca.transform(matrix[start:stop]).astype(np.float32)
        if start == 0 or stop == n_frames or (start // batch_size + 1) % 5 == 0:
            log(f"[PCA transform] {stop:,}/{n_frames:,} rows")
    return scores


def padded_bounds(values: np.ndarray, fraction: float = 0.02) -> tuple[float, float]:
    lo = float(np.min(values))
    hi = float(np.max(values))
    width = hi - lo
    if width <= 0:
        width = 1.0
    return lo - fraction * width, hi + fraction * width


def grid_ids_2d(
    x: np.ndarray,
    y: np.ndarray,
    bounds: tuple[float, float, float, float],
    bins: int,
) -> np.ndarray:
    xmin, xmax, ymin, ymax = bounds
    ix = np.floor((x - xmin) / (xmax - xmin) * bins).astype(int)
    iy = np.floor((y - ymin) / (ymax - ymin) * bins).astype(int)
    ix = np.clip(ix, 0, bins - 1)
    iy = np.clip(iy, 0, bins - 1)
    return ix * bins + iy


def grid_ids_3d(
    xyz: np.ndarray,
    bounds: list[tuple[float, float]],
    bins: int,
) -> np.ndarray:
    indices = []
    for dim in range(3):
        lo, hi = bounds[dim]
        idx = np.floor((xyz[:, dim] - lo) / (hi - lo) * bins).astype(int)
        indices.append(np.clip(idx, 0, bins - 1))
    return (indices[0] * bins + indices[1]) * bins + indices[2]


def coverage_metrics(
    scores: np.ndarray,
    metadata: pd.DataFrame,
    bins: int,
    robust_threshold: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    pc_pairs = [(0, 1), (0, 2), (1, 2)]
    metric_rows: list[dict] = []
    support_rows: list[dict] = []
    all_bounds: dict = {}
    map_store: dict = {}

    for a, b in pc_pairs:
        label = f"PC{a + 1}-PC{b + 1}"
        xlo, xhi = padded_bounds(scores[:, a])
        ylo, yhi = padded_bounds(scores[:, b])
        bounds = (xlo, xhi, ylo, yhi)
        all_bounds[label] = bounds
        ids = grid_ids_2d(scores[:, a], scores[:, b], bounds, bins)
        total_cells = bins * bins

        run_robust: dict[str, np.ndarray] = {}
        for strategy in STRATEGY_ORDER:
            for run in RUNS[strategy]:
                mask = metadata["run"].to_numpy() == run
                counts = np.bincount(ids[mask], minlength=total_cells)
                occupied = counts >= 1
                robust = counts >= robust_threshold
                run_robust[run] = robust
                metric_rows.append(
                    {
                        "space": label,
                        "strategy": strategy,
                        "run": run,
                        "replicate": RUNS[strategy].index(run) + 1,
                        "n_frames": int(mask.sum()),
                        "occupied_cells": int(occupied.sum()),
                        "occupied_coverage_pct": 100.0 * occupied.mean(),
                        "robust_cells": int(robust.sum()),
                        "robust_coverage_pct": 100.0 * robust.mean(),
                    }
                )

        strategy_maps = {}
        for strategy in STRATEGY_ORDER:
            matrix = np.vstack([run_robust[run] for run in RUNS[strategy]])
            support_count = matrix.sum(axis=0)
            supported = support_count >= 2
            strategy_maps[strategy] = supported.reshape(bins, bins)
            support_rows.append(
                {
                    "space": label,
                    "strategy": strategy,
                    "replicate_supported_cells": int(supported.sum()),
                    "replicate_supported_coverage_pct": 100.0 * supported.mean(),
                }
            )

        map_store[label] = {
            "ids": ids,
            "strategy_supported": strategy_maps,
            "bounds": bounds,
        }

    bins3 = 15
    bounds3 = [padded_bounds(scores[:, i]) for i in range(3)]
    ids3 = grid_ids_3d(scores[:, :3], bounds3, bins3)
    total3 = bins3**3
    for strategy in STRATEGY_ORDER:
        for run in RUNS[strategy]:
            mask = metadata["run"].to_numpy() == run
            counts = np.bincount(ids3[mask], minlength=total3)
            metric_rows.append(
                {
                    "space": "PC1-PC2-PC3",
                    "strategy": strategy,
                    "run": run,
                    "replicate": RUNS[strategy].index(run) + 1,
                    "n_frames": int(mask.sum()),
                    "occupied_cells": int((counts >= 1).sum()),
                    "occupied_coverage_pct": 100.0 * np.mean(counts >= 1),
                    "robust_cells": int((counts >= robust_threshold).sum()),
                    "robust_coverage_pct": 100.0 * np.mean(counts >= robust_threshold),
                }
            )
    all_bounds["PC1-PC2-PC3"] = bounds3

    return (
        pd.DataFrame(metric_rows),
        pd.DataFrame(support_rows),
        all_bounds,
        map_store,
    )


def kruskal_h_from_ranks(ranks: np.ndarray, groups: list[np.ndarray]) -> float:
    n = len(ranks)
    h = 12.0 / (n * (n + 1.0)) * sum(
        float(ranks[g].sum()) ** 2 / len(g) for g in groups
    ) - 3.0 * (n + 1.0)

    _, counts = np.unique(ranks, return_counts=True)
    tie_correction = 1.0 - np.sum(counts**3 - counts) / (n**3 - n)
    return h / tie_correction if tie_correction > 0 else 0.0


def exact_permutation_p(values: np.ndarray) -> tuple[float, float, int]:
    values = np.asarray(values, dtype=float)
    if len(values) != 12:
        raise ValueError("Exact four-group test expects exactly 12 observations.")

    ranks = rankdata(values, method="average")
    observed_groups = [
        np.arange(0, 3),
        np.arange(3, 6),
        np.arange(6, 9),
        np.arange(9, 12),
    ]
    observed = kruskal_h_from_ranks(ranks, observed_groups)

    indices = tuple(range(12))
    extreme = 0
    total = 0
    for g0_tuple in itertools.combinations(indices, 3):
        g0 = np.asarray(g0_tuple)
        rem0 = tuple(i for i in indices if i not in g0_tuple)
        for g1_tuple in itertools.combinations(rem0, 3):
            g1 = np.asarray(g1_tuple)
            rem1 = tuple(i for i in rem0 if i not in g1_tuple)
            for g2_tuple in itertools.combinations(rem1, 3):
                g2 = np.asarray(g2_tuple)
                g3 = np.asarray(tuple(i for i in rem1 if i not in g2_tuple))
                h = kruskal_h_from_ranks(ranks, [g0, g1, g2, g3])
                total += 1
                if h >= observed - 1e-12:
                    extreme += 1

    return observed, extreme / total, total


def holm_adjust(p_values: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(p_values), dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        value = (m - rank) * p[idx]
        running = max(running, value)
        adjusted[idx] = min(running, 1.0)
    return adjusted


def make_statistics(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    main = metrics[metrics["space"] == "PC1-PC2"].copy()
    summary = (
        main.groupby("strategy", sort=False)
        .agg(
            occupied_mean=("occupied_coverage_pct", "mean"),
            occupied_sd=("occupied_coverage_pct", "std"),
            occupied_median=("occupied_coverage_pct", "median"),
            occupied_min=("occupied_coverage_pct", "min"),
            occupied_max=("occupied_coverage_pct", "max"),
            robust_mean=("robust_coverage_pct", "mean"),
            robust_sd=("robust_coverage_pct", "std"),
            robust_median=("robust_coverage_pct", "median"),
            robust_min=("robust_coverage_pct", "min"),
            robust_max=("robust_coverage_pct", "max"),
        )
        .reindex(STRATEGY_ORDER)
        .reset_index()
    )

    tests = []
    for metric in ("occupied_coverage_pct", "robust_coverage_pct"):
        ordered = np.concatenate(
            [
                main.loc[main["strategy"] == strategy, metric].to_numpy()
                for strategy in STRATEGY_ORDER
            ]
        )
        h, p_exact, n_perm = exact_permutation_p(ordered)
        tests.append(
            {
                "space": "PC1-PC2",
                "metric": metric,
                "kruskal_wallis_H": h,
                "exact_permutation_p": p_exact,
                "n_labelled_assignments": n_perm,
            }
        )

    tests_df = pd.DataFrame(tests)
    tests_df["holm_adjusted_p"] = holm_adjust(tests_df["exact_permutation_p"])
    return summary, tests_df


def plot_density(
    scores: np.ndarray,
    metadata: pd.DataFrame,
    map_info: dict,
    bins: int,
    outdir: Path,
) -> None:
    bounds = map_info["PC1-PC2"]["bounds"]
    xmin, xmax, ymin, ymax = bounds
    run_maps: dict[str, np.ndarray] = {}

    for strategy in STRATEGY_ORDER:
        maps = []
        for run in RUNS[strategy]:
            mask = metadata["run"].to_numpy() == run
            hist, _, _ = np.histogram2d(
                scores[mask, 0],
                scores[mask, 1],
                bins=bins,
                range=[[xmin, xmax], [ymin, ymax]],
            )
            if hist.sum() > 0:
                hist = hist / hist.sum()
            maps.append(hist)
        run_maps[strategy] = np.mean(maps, axis=0)

    vmax = max(float(x.max()) for x in run_maps.values())
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 7.4), constrained_layout=True)
    image = None
    for ax, strategy in zip(axes.flat, STRATEGY_ORDER):
        image = ax.imshow(
            run_maps[strategy].T,
            origin="lower",
            extent=[xmin, xmax, ymin, ymax],
            aspect="auto",
            vmin=0,
            vmax=vmax,
            interpolation="nearest",
        )
        ax.set_title(strategy)
        ax.set_xlabel("Contact PC1")
        ax.set_ylabel("Contact PC2")

    if image is not None:
        fig.colorbar(image, ax=axes, label="Mean replicate probability")
    fig.savefig(outdir / "contact_pca_strategy_landscapes.png", dpi=300)
    fig.savefig(outdir / "contact_pca_strategy_landscapes.pdf")
    plt.close(fig)


def plot_coverage(
    metrics: pd.DataFrame,
    support: pd.DataFrame,
    outdir: Path,
) -> None:
    main = metrics[metrics["space"] == "PC1-PC2"].copy()
    main["strategy"] = pd.Categorical(
        main["strategy"], categories=STRATEGY_ORDER, ordered=True
    )
    main = main.sort_values(["strategy", "replicate"])

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2), constrained_layout=True)
    rng = np.random.default_rng(20260727)

    for idx, strategy in enumerate(STRATEGY_ORDER):
        values = main.loc[
            main["strategy"] == strategy, "robust_coverage_pct"
        ].to_numpy()
        jitter = rng.uniform(-0.07, 0.07, size=len(values))
        axes[0].scatter(np.full(len(values), idx) + jitter, values, s=42)
        axes[0].errorbar(
            idx,
            values.mean(),
            yerr=values.std(ddof=1),
            fmt="o",
            markersize=7,
            capsize=4,
            linewidth=1.5,
        )

    axes[0].set_xticks(range(len(STRATEGY_ORDER)), STRATEGY_ORDER, rotation=18)
    axes[0].set_ylabel("Robust PC1-PC2 coverage (%)")
    axes[0].set_xlabel("")
    axes[0].grid(axis="y", alpha=0.25)

    s = (
        support[support["space"] == "PC1-PC2"]
        .set_index("strategy")
        .reindex(STRATEGY_ORDER)
    )
    axes[1].bar(
        np.arange(len(STRATEGY_ORDER)),
        s["replicate_supported_cells"].to_numpy(),
    )
    axes[1].set_xticks(range(len(STRATEGY_ORDER)), STRATEGY_ORDER, rotation=18)
    axes[1].set_ylabel("Replicate-supported PC cells")
    axes[1].set_xlabel("")
    axes[1].grid(axis="y", alpha=0.25)

    fig.savefig(outdir / "contact_pca_coverage_summary.png", dpi=300)
    fig.savefig(outdir / "contact_pca_coverage_summary.pdf")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    outdir = args.out
    if not outdir.is_absolute():
        outdir = root / outdir
    outdir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    log(f"Root: {root}")
    log(f"Output: {outdir}")
    log(f"Mode: {args.mode}")

    manifest = make_manifest(root)
    manifest.to_csv(outdir / "trajectory_manifest.csv", index=False)

    first = manifest.iloc[0]
    rep_atom_indices, residue_table = residue_representatives(
        first["tpr"], first["xtc"]
    )
    residue_table.to_csv(outdir / "residue_representatives.csv", index=False)
    log(
        f"Protein residues: {len(residue_table)}; "
        f"representative atoms: {len(rep_atom_indices)}"
    )

    pair_i, pair_j = eligible_pairs(
        residue_table,
        min_separation=args.min_separation,
        mode=args.mode,
    )
    log(f"Eligible residue pairs: {len(pair_i):,}")

    means, variance, min_dist, prescan_frames = prescan_contacts(
        manifest,
        rep_atom_indices,
        pair_i,
        pair_j,
        stride=args.prescan_stride,
        d0_a=args.contact_distance,
    )
    selected = choose_features(
        pair_i,
        pair_j,
        means,
        variance,
        min_dist,
        candidate_distance=args.candidate_distance,
        min_variance=args.min_variance,
        max_features=args.max_features,
    )
    selected_pair_i = pair_i[selected]
    selected_pair_j = pair_j[selected]
    log(f"Selected informative contact features: {len(selected):,}")

    save_feature_table(
        outdir,
        residue_table,
        pair_i,
        pair_j,
        means,
        variance,
        min_dist,
        selected,
    )

    frame_counts = count_sampled_frames(manifest, args.stride)
    manifest["sampled_frames"] = frame_counts
    manifest.to_csv(outdir / "trajectory_manifest.csv", index=False)
    log(f"Total main-analysis frames: {int(frame_counts.sum()):,}")

    matrix, metadata = extract_feature_memmap(
        manifest,
        frame_counts,
        rep_atom_indices,
        selected_pair_i,
        selected_pair_j,
        stride=args.stride,
        d0_a=args.contact_distance,
        outdir=outdir,
    )

    n_components = min(
        args.n_components,
        matrix.shape[0] - 1,
        matrix.shape[1] - 1,
    )
    ipca = fit_incremental_pca(
        matrix,
        n_components=n_components,
        batch_size=args.pca_batch_size,
        seed=args.seed,
    )
    scores = transform_pca(matrix, ipca, args.pca_batch_size)

    np.savez_compressed(
        outdir / "contact_pca_model.npz",
        components=ipca.components_,
        mean=ipca.mean_,
        explained_variance=ipca.explained_variance_,
        explained_variance_ratio=ipca.explained_variance_ratio_,
        singular_values=ipca.singular_values_,
    )

    score_columns = {f"PC{i + 1}": scores[:, i] for i in range(scores.shape[1])}
    scores_df = pd.concat(
        [metadata.reset_index(drop=True), pd.DataFrame(score_columns)], axis=1
    )
    scores_df.to_csv(outdir / "contact_pca_scores.csv.gz", index=False)

    explained = pd.DataFrame(
        {
            "PC": np.arange(1, len(ipca.explained_variance_ratio_) + 1),
            "explained_variance": ipca.explained_variance_,
            "explained_variance_ratio": ipca.explained_variance_ratio_,
            "cumulative_explained_variance_ratio": np.cumsum(
                ipca.explained_variance_ratio_
            ),
        }
    )
    explained.to_csv(outdir / "contact_pca_explained_variance.csv", index=False)

    metrics, support, bounds, map_store = coverage_metrics(
        scores,
        metadata,
        bins=args.bins,
        robust_threshold=args.robust_threshold,
    )
    metrics.to_csv(outdir / "contact_pca_coverage_by_run.csv", index=False)
    support.to_csv(
        outdir / "contact_pca_replicate_supported_states.csv", index=False
    )

    with open(outdir / "contact_pca_grid_parameters.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "mode": args.mode,
                "stride_saved_frames": args.stride,
                "prescan_stride_saved_frames": args.prescan_stride,
                "main_bins_2d": args.bins,
                "sensitivity_bins_3d": 15,
                "robust_threshold_frames": args.robust_threshold,
                "bounds": bounds,
            },
            fh,
            indent=2,
        )

    summary, tests = make_statistics(metrics)
    summary.to_csv(outdir / "contact_pca_strategy_summary.csv", index=False)
    tests.to_csv(outdir / "contact_pca_exact_statistics.csv", index=False)

    map_arrays = {}
    for label, info in map_store.items():
        safe = label.replace("-", "_")
        for strategy, array in info["strategy_supported"].items():
            key = f"{safe}_{strategy.replace(' ', '_').replace('+', 'plus')}"
            map_arrays[key] = array.astype(np.uint8)
    np.savez_compressed(outdir / "contact_pca_supported_state_maps.npz", **map_arrays)

    plot_density(scores, metadata, map_store, args.bins, outdir)
    plot_coverage(metrics, support, outdir)

    elapsed = time.time() - start_time
    report_lines = [
        "Contact-feature PCA analysis completed",
        f"Mode: {args.mode}",
        f"Restart trajectories: {len(manifest)}",
        f"Main-analysis frames: {len(metadata)}",
        f"Eligible residue pairs: {len(pair_i)}",
        f"Selected contact features: {len(selected)}",
        f"Prescan frames: {prescan_frames}",
        f"PC1 explained variance ratio: {ipca.explained_variance_ratio_[0]:.6f}",
        f"PC1-PC2 cumulative ratio: {ipca.explained_variance_ratio_[:2].sum():.6f}",
        f"PC1-PC3 cumulative ratio: {ipca.explained_variance_ratio_[:3].sum():.6f}",
        f"Elapsed seconds: {elapsed:.1f}",
        "",
        "PC1-PC2 strategy summary:",
        summary.to_string(index=False),
        "",
        "Exact permutation tests:",
        tests.to_string(index=False),
    ]
    report = "\n".join(report_lines)
    (outdir / "run_summary.txt").write_text(report, encoding="utf-8")
    log("\n" + report)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        raise SystemExit(130)
