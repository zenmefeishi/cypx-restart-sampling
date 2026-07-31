#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/d/cypx")
OUT_ROOT = ROOT / "_figure3_cv_cache_fullmouth_55_90"

RUNS = [
    "random",
    "random1",
    "random2",
    "test1",
    "test1_1",
    "test1_2",
    "test2_AL_RL",
    "test2_AL_RL_rep2",
    "test2_AL_RL_rep3",
    "test3_Deep_Adaptive",
    "test3_Deep_Adaptive_1",
    "test3_Deep_Adaptive_2",
]

SEGMENTS = ["p0_1us"] + [f"c{i:02d}_0p2us" for i in range(1, 21)]

MOUTH_SEL = (
    "cog of (resnr 55 to 90 and name CA) "
    "plus cog of (resnr 198 to 203 and name CA)"
)

COVER_SEL = (
    "cog of (resnr 198 to 203 and name CA) "
    "plus (resname HEME and name FE)"
)

def read_xvg(path: Path) -> tuple[np.ndarray, np.ndarray]:
    times = []
    values = []
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            s = line.strip()
            if not s or s.startswith(("#", "@")):
                continue
            parts = re.split(r"\s+", s)
            try:
                nums = [float(x) for x in parts]
            except ValueError:
                continue
            if len(nums) >= 2:
                times.append(nums[0])
                values.append(nums[-1])
    if not times:
        raise ValueError(f"No numeric rows in {path}")
    return np.asarray(times, float), np.asarray(values, float)

def resolve_tpr(run_dir: Path) -> Path:
    for name in ("p0_1us.tpr", "step5_1.tpr"):
        candidate = run_dir / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No p0_1us.tpr or step5_1.tpr in {run_dir}")

def resolve_traj(run_dir: Path, segment: str) -> Path:
    for suffix in (".trr", ".xtc"):
        candidate = run_dir / f"{segment}{suffix}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No trajectory for {run_dir.name}/{segment}")

def run_distance(
    gmx: str,
    run_dir: Path,
    tpr: Path,
    traj: Path,
    selection: str,
    output: Path,
    force: bool,
) -> None:
    if output.is_file() and output.stat().st_size > 0 and not force:
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.parent / f".{output.stem}.tmp.xvg"
    tmp.unlink(missing_ok=True)

    cmd = [
        gmx,
        "distance",
        "-s",
        str(tpr),
        "-f",
        str(traj),
        "-oall",
        str(tmp),
        "-select",
        selection,
    ]

    result = subprocess.run(
        cmd,
        cwd=str(run_dir),
        text=True,
        capture_output=True,
    )

    if result.returncode != 0 or not tmp.is_file():
        tail = (result.stderr or result.stdout or "")[-2000:]
        raise RuntimeError(
            f"gmx distance failed for {run_dir.name}/{traj.name}\n{tail}"
        )

    tmp.replace(output)

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--gmx", default="gmx")
    args = parser.parse_args()

    if shutil.which(args.gmx) is None:
        print(f"ERROR: cannot find executable: {args.gmx}", file=sys.stderr)
        return 1

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    print(f"[INFO] output cache: {OUT_ROOT}")
    print(f"[INFO] mouth: {MOUTH_SEL}")
    print(f"[INFO] cover: {COVER_SEL}")

    for run_index, run_name in enumerate(RUNS, start=1):
        run_dir = ROOT / run_name
        cache_dir = OUT_ROOT / run_name
        cache_dir.mkdir(parents=True, exist_ok=True)

        print()
        print(f"[RUN {run_index:02d}/{len(RUNS)}] {run_name}")

        if not run_dir.is_dir():
            raise FileNotFoundError(f"Missing run directory: {run_dir}")

        tpr = resolve_tpr(run_dir)
        run_metadata = {
            "run_name": run_name,
            "run_dir": str(run_dir),
            "cache_dir": str(cache_dir),
            "tpr": str(tpr),
            "mouth_selection": MOUTH_SEL,
            "cover_selection": COVER_SEL,
            "segments": [],
        }

        for seg_index, segment in enumerate(SEGMENTS, start=1):
            traj = resolve_traj(run_dir, segment)
            mouth_out = cache_dir / f"d_mouth_{segment}.xvg"
            cover_out = cache_dir / f"d_cover_{segment}.xvg"

            print(f"  [{seg_index:02d}/{len(SEGMENTS)}] {segment}", flush=True)

            run_distance(
                args.gmx,
                run_dir,
                tpr,
                traj,
                MOUTH_SEL,
                mouth_out,
                args.force,
            )
            run_distance(
                args.gmx,
                run_dir,
                tpr,
                traj,
                COVER_SEL,
                cover_out,
                args.force,
            )

            mouth_time, mouth_val = read_xvg(mouth_out)
            cover_time, cover_val = read_xvg(cover_out)

            n = min(
                mouth_time.size,
                cover_time.size,
                mouth_val.size,
                cover_val.size,
            )

            if n == 0:
                raise RuntimeError(f"No frames for {run_name}/{segment}")

            if mouth_time.size != cover_time.size:
                raise RuntimeError(
                    f"Frame-count mismatch for {run_name}/{segment}: "
                    f"mouth={mouth_time.size}, cover={cover_time.size}"
                )

            if not np.allclose(mouth_time[:n], cover_time[:n], atol=1e-6, rtol=0):
                raise RuntimeError(f"Time-axis mismatch for {run_name}/{segment}")

            row = {
                "run_name": run_name,
                "segment": segment,
                "trajectory": str(traj),
                "tpr": str(tpr),
                "mouth_xvg": str(mouth_out),
                "cover_xvg": str(cover_out),
                "frames": int(n),
                "start_time_ps": float(mouth_time[0]),
                "end_time_ps": float(mouth_time[n - 1]),
                "median_d_mouth_raw": float(np.median(mouth_val[:n])),
                "median_d_cover_raw": float(np.median(cover_val[:n])),
            }
            summary_rows.append(row)
            run_metadata["segments"].append(row)

        metadata_path = cache_dir / "cv_metadata_fullmouth_55_90.json"
        metadata_path.write_text(
            json.dumps(run_metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    summary_csv = OUT_ROOT / "fullmouth_55_90_cache_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    expected_rows = len(RUNS) * len(SEGMENTS)
    print()
    print("[DONE] full-mouth CV cache rebuilt")
    print(f"[DONE] segments: {len(summary_rows)}/{expected_rows}")
    print(f"[DONE] summary: {summary_csv}")

    if len(summary_rows) != expected_rows:
        raise RuntimeError(
            f"Incomplete cache: got {len(summary_rows)}, expected {expected_rows}"
        )

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
