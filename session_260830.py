#!/usr/bin/env python3
"""Data access for the 260830 in-vivo session, whose layout is not 260712's.

Three things moved, and each one is a place the old reader would silently read
nothing rather than fail:

    MCU layout    260712 put the board first and the episode second
                  (`MCU/4/episode_<stem>.h5`). 260830 inverts it
                  (`MCU/episode_<stem>/<board>.h5`), so the old path never
                  resolves and every episode comes back boardless.

    board names   260712's folders were literally `4` and `5`, which WERE the
                  arms. 260830 logs four named devices -- `muon-1`,
                  `board-10-l1x`, `board-11-l1x`, `board-12-l1x` -- and the rig
                  was rebuilt eleven times, so which board is on which arm is a
                  property of the SECTION, not of the board. `board-10-l1x` is
                  the cutter in S3/S5 and the grasper in S10.

    the cut       260712 had to infer it from the cutter's deepest advance and
                  said so: "not proof of a cut". 260830 records the
                  electrocautery pedal at 100 Hz, and 932 of 1013 episodes
                  carry exactly one activation, so the cut is read rather than
                  guessed. It is still a pedal mimicking the instrument's
                  timing, not the instrument itself.

The arm map in `260830_boards.json` was derived from the procedure's own order
-- the grasper opens at ~7% of the episode and closes at ~25%, the cutter opens
at ~35% and closes at ~55%, and the two populations do not overlap -- then
confirmed on video for S10, where `muon-1` is visibly the cutter at 3.16 s of
`episode_cam2_20260830_204925`.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

DATA = Path(__file__).resolve().parent / "data" / "step_labels"
BOARDS_JSON = DATA / "260830_boards.json"
EXCLUDED_JSON = DATA / "260830_excluded.json"

ARMS = ("grasper", "cutter")


def load_boards(path: Path | None = None) -> list[dict]:
    return json.loads((path or BOARDS_JSON).read_text())["sections"]


def load_excluded(path: Path | None = None) -> dict:
    return json.loads((path or EXCLUDED_JSON).read_text())


def section_of(episode: str, sections: list[dict]) -> dict | None:
    """The rig configuration in force for `episode` (a `20260830_HHMMSS` stem).

    Sections are keyed on the wall clock because that is what actually changed:
    the operator swapped a board or a BLE adapter and carried on. Every one of
    the 1012 recorded episodes falls inside exactly one section and carries the
    two boards that section names -- checked, not assumed.
    """
    hhmmss = episode.split("_")[-1]
    for s in sections:
        if s["from"] <= hhmmss <= s["to"]:
            return s
    return None


def board_file(root: Path, episode: str, arm: str, sections: list[dict]) -> Path | None:
    """Path to the h5 for `arm` in `episode`, or None if this section has none."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, not {arm!r}")
    s = section_of(episode, sections)
    if s is None or s.get(arm) is None:
        return None
    return root / "MCU" / f"episode_{episode}" / f"{s[arm]}.h5"


def read_board(root: Path, arm: str, episode: str,
               sections: list[dict] | None = None) -> dict | None:
    """The four channels a boundary can be read off, on the shared unix clock.

    Same return shape as `label_steps_v3.read_board` so the labeller does not
    care which session it is looking at. `timestamp` is the PC arrival time,
    which is the one the report tells us to merge on: it carries no BLE clock
    residual and no wrap-around, unlike the per-sensor `t` mappings.
    """
    path = board_file(root, episode, arm, sections or load_boards())
    if path is None or not path.exists():
        return None
    try:
        with h5py.File(path) as f:
            t = np.asarray(f["timestamp"][:], float)
            order = np.argsort(t)
            return dict(t=t[order],
                        grip=np.asarray(f["grip"][:], float)[order],
                        dist=np.asarray(f["dist"][:], float)[order],
                        pos=np.asarray(f["rcm_position"][:], float)[order])
    except (OSError, KeyError, ValueError):
        return None


def dead_grip(board: dict | None) -> bool:
    """True when the channel carries no information about the jaw.

    The hall sensor drifts out of its band and the firmware clamps the reading,
    so a dead channel is a CONSTANT, not a gap: 139 episodes read a flat 100 and
    11 read a flat 0. `hall/adc` is still moving underneath, but the healthy
    calibration saturates at adc 1960 and the clamped episodes sit entirely
    above it, so there is no overlap to fit a recovery on. Those boundaries have
    to come from the video instead.
    """
    return board is None or len(board["grip"]) < 30 or float(np.std(board["grip"])) < 2.0


def _seconds(stem: str) -> int:
    hhmmss = stem.split("_")[-1]
    return int(hhmmss[:2]) * 3600 + int(hhmmss[2:4]) * 60 + int(hhmmss[4:6])


def stem_index(root: Path, sub: str, prefix: str, suffix: str) -> list[tuple[int, str]]:
    """Every stem in one stream, by wall-clock second, for proximity matching."""
    n, m = len(prefix), len(suffix)
    return sorted((_seconds(p.name[n:len(p.name) - m]), p.name[n:len(p.name) - m])
                  for p in (root / sub).glob(f"{prefix}*{suffix}"))


def camera_index(root: Path) -> list[tuple[int, str]]:
    return stem_index(root, "Camera", "episode_cam2_", ".mp4")


def energy_index(root: Path) -> list[tuple[int, str]]:
    return stem_index(root, "Energy", "episode_energy_", ".h5")


def match_stem(episode: str, index: list[tuple[int, str]], tol_s: int = 3) -> str | None:
    """The stem in `index` belonging to `episode`, matched on time, not on name.

    Every recorder names its files from its own clock and those clocks disagree,
    so an MCU episode and its video are usually NOT the same string: of the 68
    MCU stems with no identically-named clip, 63 have one exactly one second
    earlier, and the Energy stream is off by the same second for all 68.
    Matching on the name alone drops them silently -- they come back as "no
    video" or "no cautery" and fall out with no error. That is not hypothetical:
    it removed 52 cuts and mislabelled part of the exclusion list before it was
    caught.

    The five MCU stems with no near neighbour are the long rabbit-preparation
    recordings, excluded anyway; their nearest clip is 14 to 24 minutes away,
    which is what `tol_s` refuses.
    """
    want = _seconds(episode)
    best = None
    for sec, stem in index:
        d = abs(sec - want)
        if d == 0:
            return stem
        if d <= tol_s and (best is None or d < best[0]):
            best = (d, stem)
    return best[1] if best else None


def camera_stem(root: Path, episode: str, index: list[tuple[int, str]] | None = None,
                tol_s: int = 3) -> str | None:
    return match_stem(episode, index if index is not None else camera_index(root), tol_s)


def read_camera(root: Path, episode: str,
                index: list[tuple[int, str]] | None = None) -> dict | None:
    """Per-frame absolute capture times for the endoscope clip.

    This replaces the v1 labels file 260712's pipeline needed: the camera's own
    sidecar already carries `timestamp[i]`, the unix time mp4 frame i was
    captured, so the frame count and the timeline come from the recording
    rather than from an earlier labelling pass.

    The declared rate is not usable and does not need to be. 260705/260712 were
    stamped 30.0 while running at 22.36; 260830 is stamped 29.92 and measured
    29.70, which is close, but nothing here reads either number.
    """
    stem = camera_stem(root, episode, index)
    if stem is None:
        return None
    path = root / "Camera" / f"episode_cam2_{stem}.mp4"
    side = path.with_suffix(".h5")
    if not (path.exists() and side.exists()):
        return None
    try:
        with h5py.File(side) as f:
            t = np.asarray(f["timestamp"][:], float)
            if len(t) < 2:
                return None
            return dict(t=t, frames=len(t), mp4=path, stem=stem,
                        fps=float(f.attrs.get("measured_fps", 0.0)) or
                            (len(t) - 1) / max(t[-1] - t[0], 1e-9))
    except (OSError, KeyError, ValueError):
        return None


def read_cut(root: Path, episode: str,
             index: list[tuple[int, str]] | None = None) -> float | None:
    """Unix time the electrocautery was first switched ON, or None.

    Taken from `event/`, which the recorder writes with its 30 ms debounce
    already corrected -- 963 of the 965 episodes that carry events have exactly
    two per activation (ON then OFF), so the group agrees with the raw `state`
    channel rather than replacing it.

    An empty `event/` is not a missing recording. It means the pedal was never
    pressed: all 48 such files have zero rising edges in `state` too, and the
    session report counts 47 of them (the difference is one of the three
    out-of-abdomen episodes, which is excluded anyway).
    """
    stem = match_stem(episode, index if index is not None else energy_index(root))
    if stem is None:
        return None
    path = root / "Energy" / f"episode_energy_{stem}.h5"
    if not path.exists():
        return None
    try:
        with h5py.File(path) as f:
            if "event" not in f or "timestamp" not in f["event"]:
                return None
            t = np.asarray(f["event"]["timestamp"][:], float)
            s = np.asarray(f["event"]["state"][:], int)
            on = t[s == 1]
            return float(on[0]) if len(on) else None
    except (OSError, KeyError, ValueError):
        return None


def episodes(root: Path) -> list[str]:
    """Every recorded episode stem, in time order."""
    return sorted(p.name[len("episode_"):]
                  for p in (root / "MCU").glob("episode_*") if p.is_dir())
