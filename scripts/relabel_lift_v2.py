#!/usr/bin/env python3
"""Build v2 step labels with a contiguous post-grasp lift phase."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def smooth(x: np.ndarray, samples: int) -> np.ndarray:
    if samples <= 1:
        return x.astype(float)
    pad = samples // 2
    padded = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(samples) / samples
    return np.stack([np.convolve(padded[:, j], kernel, mode="valid")[: len(x)]
                     for j in range(x.shape[1])], axis=1)


def runs(labels: np.ndarray, times: np.ndarray, frames: np.ndarray) -> list[dict]:
    edges = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    return [dict(f0=int(frames[a]), f1=int(frames[min(b, len(frames) - 1)]),
                 t0=float(times[a]), t1=float(times[min(b, len(times) - 1)]),
                 step=str(labels[a]))
            for a, b in zip(edges[:-1], edges[1:])]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smooth-s", type=float, default=0.25)
    p.add_argument("--stationary-s", type=float, default=0.5)
    p.add_argument("--speed-mm-s", type=float, default=2.0)
    p.add_argument("--min-displacement-mm", type=float, default=2.0)
    a = p.parse_args()

    output = []
    changed = 0
    lift_episodes = 0
    for line in a.src.read_text().splitlines():
        row = json.loads(line)
        n = int(row["frames"])
        start, end = row["steps"][0]["t0"], row["steps"][-1]["t1"]
        times = np.linspace(start, end, n)
        frames = np.arange(n)
        labels = np.empty(n, object)
        for step in row["steps"]:
            labels[(times >= step["t0"]) & (times <= step["t1"])] = step["step"]

        lift_interval = None
        tg, tc = row.get("grasp_event_t"), row.get("cut_event_t")
        h5 = a.root / "MCU/4_left_gripper" / f"episode_{row['episode']}.h5"
        if tg is not None and h5.exists():
            try:
                with h5py.File(h5) as f:
                    bt = np.asarray(f["timestamp"][:], float)
                    bp = np.asarray(f["rcm_position"][:], float)
                order = np.argsort(bt)
                bt, bp = bt[order], bp[order]
                hz = 1.0 / max(float(np.median(np.diff(bt))), 1e-6)
                sp = smooth(bp, max(3, int(round(a.smooth_s * hz))))
                speed = np.linalg.norm(np.gradient(sp, bt, axis=0), axis=1)
                lift_start = tg + 1.2
                lift_limit = min(tc - 3.0 if tc is not None else end, end)
                valid = np.flatnonzero((bt >= lift_start) & (bt < lift_limit))
                if len(valid) >= 3:
                    base = sp[valid[0]]
                    displacement = np.linalg.norm(sp[valid] - base, axis=1)
                    moving = speed[valid] > a.speed_mm_s
                    first_candidates = np.flatnonzero(moving & (bt[valid] <= lift_start + 1.0))
                    reaches = np.flatnonzero(displacement >= a.min_displacement_mm)
                    if len(first_candidates) and len(reaches):
                        first = int(first_candidates[0])
                        stop_n = max(1, int(round(a.stationary_s * hz)))
                        lift_end_i = len(valid) - 1
                        for j in range(max(first + 1, int(reaches[0])), len(valid) - stop_n + 1):
                            if not np.any(moving[j:j + stop_n]):
                                lift_end_i = j
                                break
                        lift_end = float(bt[valid[lift_end_i]])
                        if lift_end - lift_start >= 0.25:
                            mask = (times >= lift_start) & (times < lift_end)
                            # Never overwrite the cut phases.
                            mask &= ~np.isin(labels, ["cut_approach", "cut_close", "withdraw"])
                            if np.any(mask):
                                old = labels.copy()
                                labels[mask] = "lift"
                                changed += int(np.count_nonzero(old != labels))
                                lift_episodes += 1
                                lift_interval = [lift_start, lift_end]
            except (OSError, KeyError, ValueError):
                pass

        row["steps"] = runs(labels, times, frames)
        row["label_version"] = 2
        row["lift_interval_t"] = lift_interval
        row["lift_grounding"] = {
            "signal": "MCU/4_left_gripper/rcm_position",
            "ordering": "immediately after grasp_close; cut phases take priority",
            "smooth_s": a.smooth_s,
            "speed_mm_s": a.speed_mm_s,
            "min_displacement_mm": a.min_displacement_mm,
            "stationary_s": a.stationary_s,
        }
        output.append(row)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(row) + "\n" for row in output))
    print(f"episodes={len(output)} lift_episodes={lift_episodes} changed_frames={changed}")
    print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
