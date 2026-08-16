#!/usr/bin/env python3
"""Audit one d712 episode's episode-level controller-native conversion.

This is intentionally a numerical first-stage tool.  It reads one source
parquet, verifies ``action[t] == state[t+1]``, retimes the episode once, and
prints the expansion/integration contract.  It does not write under ``/data3``
and it does not decode or re-encode video.  ``--out`` may be used to save a
small NPZ mapping for inspection; a full LeRobot builder must use
``source_observation`` to repeat frames causally and encode a new MP4.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import pyarrow.parquet as pq

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from rosota_preprocess import action_space as A  # noqa: E402
from rosota_preprocess.controller_timeline import retime_episode, verify_timeline  # noqa: E402


def _episode_path(root: pathlib.Path, episode: int) -> pathlib.Path:
    matches = list(root.glob(f"data/**/episode_{episode:06d}.parquet"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected one parquet for episode {episode} under {root}, found {len(matches)}"
        )
    return matches[0]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="d712_train")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--control-hz", type=float, default=30.0)
    parser.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args()

    root = pathlib.Path("/data3/in_vivo/split") / args.dataset
    path = _episode_path(root, args.episode)
    columns = ["observation.state", "action", "timestamp"]
    table = pq.read_table(path, columns=columns)
    state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    source_timestamp = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)

    timeline = retime_episode(
        state,
        action,
        source_timestamp=source_timestamp,
        control_hz=args.control_hz,
    )
    verify_timeline(timeline)
    native = timeline.action[:-1].reshape(-1, 2, A.CTRL_DIM)
    translation_mm = np.linalg.norm(native[:, :, :3], axis=-1) * 1000.0
    roll_deg = np.degrees(np.abs(native[:, :, 5]))
    repeated = np.count_nonzero(
        np.diff(timeline.source_observation, prepend=timeline.source_observation[0]) == 0
    )

    print(f"source      : {path}")
    print(
        f"timeline    : {len(state)} source rows -> {len(timeline.state)} native rows "
        f"({timeline.action.shape[1]}D at {timeline.control_hz:g} Hz)"
    )
    print(
        f"expansion   : total={timeline.expansion.sum()} "
        f"mean={timeline.expansion.mean():.3f} max={timeline.expansion.max()}"
    )
    print(
        f"limits      : translation={translation_mm.max():.6f} mm "
        f"roll={roll_deg.max():.6f} deg"
    )
    print(
        f"causal map  : {repeated}/{len(timeline.state)} rows repeat the latest source "
        "observation; future selections=0"
    )
    print(
        "integration : every action reaches the next stored pose; state grip is causal "
        "measurement and action grip is controller setpoint"
    )

    if args.out is not None:
        if args.out.resolve().is_relative_to(pathlib.Path("/data3").resolve()):
            raise ValueError("this numerical audit intentionally refuses writes under /data3")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.out,
            state=timeline.state,
            action=timeline.action,
            timestamp=timeline.timestamp,
            source_position=timeline.source_position,
            source_timestamp=timeline.source_timestamp,
            source_observation=timeline.source_observation,
            source_transition=timeline.source_transition,
            expansion=timeline.expansion,
        )
        print(f"wrote       : {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
