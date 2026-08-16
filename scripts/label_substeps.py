#!/usr/bin/env python3
"""Give the recorded appendectomy sub-steps grounded language labels.

The original three pseudo-labels hide several mechanically different phases in
one sentence.  This converter makes nine *monotone episode segments* from the
recorded state channels.  It deliberately does not classify every 30 Hz frame
independently: doing that with the 4/6 mm/s thresholds creates a median 88 prompt
changes per episode and makes almost every action chunk multi-prompt.

Version 4 makes both jaw contracts literal.  ``close the jaws`` is cut from
the measured left gripper decreasing (0 is shut, 100 is open), never from the
old gripping-force pseudo-label.  Every phase-2 anchor that survives an H=4
phase filter must contain at least three closing increments and close by at
least four gripper units.  An episode that contains a pre-grasp stage but no
such segment is an error, or may be dropped explicitly; it is never filled with
a plausible-looking but opposite action.

The old final phase contained both the right jaw opening and a later sustained
re-close.  Version 4 splits those measured strokes into ``open the clipper`` and
``close the clipper`` and gives them exact 100/0 controller setpoints.  It does
not claim ``cut`` or ``on the base`` because the demonstrations contain no
right-tool contact or tissue-cut outcome channel to ground either phrase.

Typical use (write to new names; never overwrite the source split):

    python scripts/finer_substeps.py --src /data3/in_vivo/split/d712_train \
        --out d712phase9v4_train --horizon 4 --missing-close drop
    python scripts/finer_substeps.py --src /data3/in_vivo/split/d712_val \
        --out d712phase9v4_val --horizon 4 --missing-close drop

Observations and pose actions remain byte-equivalent to their source rows. Grip
actions become explicit controller setpoints: the left commands 0 from the
destination close phase onward, and the right commands 100 in the destination
open-clipper phase. When ``--missing-close drop`` is selected, rejected episodes
are removed and episode/global indices, videos, and metadata are rebuilt
consistently. Training must still use the phase-anchor filter: a scalar prompt
at t must not supervise actions belonging to the next phase.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import os
import pathlib
import shutil
import tempfile

import numpy as np
import pandas as pd

DEFAULT_SRC = pathlib.Path("/data3/in_vivo/260712_appendectomy_lerobot_extras")
SPLIT = pathlib.Path("/data3/in_vivo/split")

# The order follows the observed event order: after the left jaw closes, the
# right clipper accelerates; the left then settles; the right finally slows for
# alignment.  "hold" therefore comes after "advance", not before it.
TASKS = [
    "approach the appendix",
    "line up the jaws on the appendix",
    "close the jaws on the appendix",
    "lift the appendix",
    "advance the clipper",
    "hold the appendix still",
    "line up the clipper",
    "open the clipper",
    "close the clipper",
]
FPS = 30.0
LABELER_VERSION = 4
ACTION_HORIZON = 4
LINEUP_FRAMES = 12             # 0.4 s before measured jaw motion begins
CLOSE_HORIZON = 4              # deployment executes four 30 Hz targets per call
CLOSE_NEGATIVE_STEPS = 3       # tolerate one quantised/flat increment
CLOSE_NET = 4.0                # at least one gripper unit/frame over H=4
CLOSE_MIN_ANCHORS = 2          # overlapping evidence, not one accidental window
CLOSE_EPS = 0.05
SMOOTH_FRAMES = 5
EVENT_FRAMES = 6
SETTLE_FRAMES = 8
MIN_PHASE_FRAMES = 8
LEFT_SETTLED_MM_S = 4.0        # task-1 last third median: 3.65 mm/s
CLIPPER_FAST_MM_S = 6.0         # task-1 middle/last medians: 7.61 / 4.92
CLIPPER_PRECISE_MM_S = 5.0
OPEN_WINDOW = 6                 # 0.2 s of commanded opening
OPEN_POSITIVE_FRAMES = 4
OPEN_MEAN_PER_STEP = 0.5        # gripper units per 30 Hz step
OPEN_NET = 10.0                 # phase must finish materially more open
CLIPPER_CLOSE_OPEN_LEVEL = 68.0 # train minimum at a sustained re-close onset

PHASE2_GROUNDING = {
    "signal": "observation.state[9]",
    "horizon": CLOSE_HORIZON,
    "negative_steps": CLOSE_NEGATIVE_STEPS,
    "net_close": CLOSE_NET,
    "min_adjacent_anchors": CLOSE_MIN_ANCHORS,
}
ACTION_SEMANTICS = {
    "pose": "source_next_state",
    "gripper": "controller_setpoint",
    "destination_phase_key": "phase_next",
    "left": {"when": "phase_next >= 2", "value": 0.0, "meaning": "shut"},
    "right": {"when": "phase_next == 7", "value": 100.0, "meaning": "open"},
    "right_close": {"when": "phase_next == 8", "value": 0.0, "meaning": "shut"},
    "otherwise": "source action unchanged",
}


class MissingCloseError(ValueError):
    """A pre-grasp episode has no defensible measured closing segment."""


@dataclasses.dataclass(frozen=True)
class RelabelResult:
    """Labels aligned to the source rows plus episode-level inclusion evidence.

    Rejected rows carry ``-1`` so accidentally writing them is immediately
    visible. ``accepted`` and ``rejected`` use the source episode ids; publishing
    a dropped dataset remaps the accepted ids to a contiguous range.
    """

    labels: np.ndarray
    accepted: tuple[int, ...]
    rejected: dict[int, str]
    downstream_only: tuple[int, ...]
    close_segments: dict[int, tuple[int, int]]
    clipper_close_segments: dict[int, tuple[int, int]]


def _trailing_mean(x: np.ndarray, width: int = SMOOTH_FRAMES) -> np.ndarray:
    c = np.concatenate(([0.0], np.cumsum(x, dtype=np.float64)))
    return np.asarray([
        (c[i + 1] - c[max(0, i + 1 - width)]) /
        (i + 1 - max(0, i + 1 - width))
        for i in range(len(x))
    ])


def _run_start(flag: np.ndarray, n: int, start: int, end: int) -> int | None:
    """First start of a sustained event inside ``[start, end)``."""
    start, end = max(0, start), min(len(flag), end)
    if end - start < n:
        return None
    c = np.convolve(flag[start:end].astype(np.int8), np.ones(n, int), "valid")
    hit = np.flatnonzero(c == n)
    return start + int(hit[0]) if len(hit) else None


def _fallback_mid(start: int, end: int) -> int:
    """Keep a downstream stage non-empty when its speed event is absent."""
    if end <= start:
        return start
    return min(start + max(MIN_PHASE_FRAMES, (end - start) // 2), end)


def _clipper_open_start(grip: np.ndarray, old_final: np.ndarray) -> int:
    """First demonstrated clipper-opening command, or episode end."""
    if len(old_final) < OPEN_WINDOW + 1:
        return len(grip)
    lo, hi = int(old_final[0]), int(old_final[-1]) + 1
    delta = np.diff(grip[lo:hi])
    for k in range(len(delta) - OPEN_WINDOW + 1):
        window = delta[k:k + OPEN_WINDOW]
        if (np.count_nonzero(window > 0) >= OPEN_POSITIVE_FRAMES
                and window.mean() >= OPEN_MEAN_PER_STEP
                and grip[hi - 1] - grip[lo + k] >= OPEN_NET):
            return lo + k
    return len(grip)


def _strong_close_anchors(grip: np.ndarray, end: int) -> np.ndarray:
    """H=4 source-state anchors whose four actions strongly close the jaw."""
    grip = np.asarray(grip, dtype=np.float64)
    end = min(max(int(end), 0), len(grip))
    flag = np.zeros(len(grip), dtype=bool)
    # At anchor t, action[t:t+H] lands in state[t+1:t+H+1]. The last
    # destination must remain before `end`, the start of the old cutter phase.
    for t in range(max(0, end - CLOSE_HORIZON)):
        step = np.diff(grip[t:t + CLOSE_HORIZON + 1])
        flag[t] = (
            np.count_nonzero(step < -CLOSE_EPS) >= CLOSE_NEGATIVE_STEPS
            and step.sum() <= -CLOSE_NET
        )
    return flag


def _close_segment(grip: np.ndarray, search_end: int) -> tuple[int, int] | None:
    """Return ``[start, end)`` whose phase-filtered H4 anchors all close.

    Adjacent strong anchors are one physical closing stroke. The stroke with
    the largest measured drop wins; ties prefer more evidence and then the
    earlier event. Extending the label through the final target state makes the
    valid H4 phase-2 anchors exactly the selected strong-anchor run.
    """
    strong = np.flatnonzero(_strong_close_anchors(grip, search_end))
    if not len(strong):
        return None
    runs = np.split(strong, np.where(np.diff(strong) != 1)[0] + 1)
    runs = [run for run in runs if len(run) >= CLOSE_MIN_ANCHORS]
    if not runs:
        return None
    run = max(
        runs,
        key=lambda r: (
            float(grip[r[0]] - grip[r[-1] + CLOSE_HORIZON]),
            len(r),
            -int(r[0]),
        ),
    )
    return int(run[0]), int(run[-1] + CLOSE_HORIZON + 1)


def _clipper_close_segment(grip: np.ndarray, open_start: int) -> tuple[int, int] | None:
    """First sustained right-jaw close after it demonstrably opened."""
    strong = np.flatnonzero(_strong_close_anchors(grip, len(grip)))
    strong = strong[(strong >= int(open_start)) &
                    (grip[strong] >= CLIPPER_CLOSE_OPEN_LEVEL)]
    if not len(strong):
        return None
    runs = np.split(strong, np.where(np.diff(strong) != 1)[0] + 1)
    runs = [run for run in runs if len(run) >= CLOSE_MIN_ANCHORS]
    if not runs:
        return None
    run = runs[0]
    return int(run[0]), int(run[-1] + CLOSE_HORIZON + 1)


def relabel(df: pd.DataFrame, *, missing_close: str = "error") -> RelabelResult:
    """Return v4 monotone labels grounded in the measured jaw trajectories.

    The old three-way label is used only to distinguish recordings that begin
    after the grasp and to bound the search before the final cutter stage. It
    never chooses the phase-2 boundary. Episodes with any pre-grasp frames must
    contain a measured close; ``missing_close='error'`` fails the conversion,
    while ``'drop'`` marks the whole episode rejected.
    """
    if missing_close not in {"error", "drop"}:
        raise ValueError("missing_close must be 'error' or 'drop'")
    state = np.stack(df["observation.state"].to_numpy()).astype(np.float64)
    old = df["task_index"].to_numpy()
    ep = df["episode_index"].to_numpy()
    out = np.full(len(old), -1, dtype=int)
    accepted: list[int] = []
    rejected: dict[int, str] = {}
    downstream_only: list[int] = []
    close_segments: dict[int, tuple[int, int]] = {}
    clipper_close_segments: dict[int, tuple[int, int]] = {}

    for episode in np.unique(ep):
        m = np.flatnonzero(ep == episode)
        if not np.array_equal(m, np.arange(m[0], m[-1] + 1)):
            raise ValueError(f"episode {episode} rows are not contiguous")
        t, s = old[m], state[m]
        n = len(m)
        gl, gr = s[:, 9], s[:, 19]
        vl = np.zeros(n)
        vr = np.zeros(n)
        vl[1:] = np.linalg.norm(np.diff(s[:, 0:3], axis=0), axis=1) * FPS
        vr[1:] = np.linalg.norm(np.diff(s[:, 10:13], axis=0), axis=1) * FPS
        vl, vr = _trailing_mean(vl), _trailing_mean(vr)

        old_final = np.flatnonzero(t == 2)
        k_open = _clipper_open_start(gr, old_final)
        clipper_close = _clipper_close_segment(gr, k_open)
        k_clipper_close = n if clipper_close is None else clipper_close[0]
        if clipper_close is not None:
            clipper_close_segments[int(episode)] = clipper_close
        y = np.full(n, 6, dtype=int)
        pregrasp = bool(np.any(t[:k_open] == 0))

        if pregrasp:
            # Do not let a later instrument reset masquerade as the grasp. The
            # old label only bounds the search; its force-derived onset is not
            # consulted and cannot move either close boundary.
            search_end = int(old_final[0]) if len(old_final) else k_open
            segment = _close_segment(gl, min(search_end, k_open))
            if segment is None:
                rejected[int(episode)] = (
                    f"no {CLOSE_MIN_ANCHORS} adjacent H{CLOSE_HORIZON} left-jaw "
                    f"anchors with >= {CLOSE_NEGATIVE_STEPS} closing steps and "
                    f"net <= -{CLOSE_NET:g}"
                )
                continue
            k_shut, k_closed = segment
            close_segments[int(episode)] = segment
            k_lineup = max(k_shut - LINEUP_FRAMES, 0)
            closed_level = float(gl[k_closed - 1])
            jaw_shut = gl <= closed_level + CLOSE_NET

            # lift -> clipper advance -> left hold -> precise clipper alignment.
            k_advance = _run_start(
                vr >= CLIPPER_FAST_MM_S, EVENT_FRAMES,
                min(k_closed + MIN_PHASE_FRAMES, k_open), k_open)
            if k_advance is None:
                k_advance = min(k_closed + 20, k_open)

            k_hold = _run_start(
                jaw_shut & (vl <= LEFT_SETTLED_MM_S), SETTLE_FRAMES,
                min(k_advance + MIN_PHASE_FRAMES, k_open), k_open)
            if k_hold is None:
                k_hold = _fallback_mid(k_advance, k_open)

            k_precise = _run_start(
                vr <= CLIPPER_PRECISE_MM_S, SETTLE_FRAMES + 2,
                min(k_hold + MIN_PHASE_FRAMES, k_open), k_open)
            if k_precise is None:
                k_precise = _fallback_mid(k_hold, k_open)

            edges = np.maximum.accumulate(np.clip([
                0, k_lineup, k_shut, k_closed, k_advance,
                k_hold, k_precise, k_open, k_clipper_close, n,
            ], 0, n))
            for label, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
                y[lo:hi] = label
        else:
            # These recordings begin after the grasp. They have no evidence for
            # phases 0-3, so preserve only their observed downstream motion.
            downstream_only.append(int(episode))
            k_hold = _run_start(vl <= LEFT_SETTLED_MM_S, SETTLE_FRAMES, 0, k_open)
            if k_hold is None:
                k_hold = _fallback_mid(0, k_open)
            k_precise = _run_start(
                vr <= CLIPPER_PRECISE_MM_S, SETTLE_FRAMES + 2,
                min(k_hold + MIN_PHASE_FRAMES, k_open), k_open)
            if k_precise is None:
                k_precise = _fallback_mid(k_hold, k_open)
            y[:k_hold] = 4
            y[k_hold:k_precise] = 5
            y[k_precise:k_open] = 6
            y[k_open:k_clipper_close] = 7
            y[k_clipper_close:] = 8

        out[m] = y
        accepted.append(int(episode))

    if rejected and missing_close == "error":
        examples = "; ".join(f"{e}: {why}" for e, why in list(rejected.items())[:8])
        raise MissingCloseError(
            f"{len(rejected)} pre-grasp episodes have no defensible close segment; "
            f"rerun with --missing-close drop to exclude them. {examples}"
        )
    return RelabelResult(
        labels=out,
        accepted=tuple(accepted),
        rejected=rejected,
        downstream_only=tuple(downstream_only),
        close_segments=close_segments,
        clipper_close_segments=clipper_close_segments,
    )


def destination_phases(labels: np.ndarray, episodes: np.ndarray) -> np.ndarray:
    """Phase that ``action[t]`` lands in, with an explicit episode-final hold."""
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    episodes = np.asarray(episodes, dtype=np.int64).reshape(-1)
    if len(labels) == 0 or len(labels) != len(episodes):
        raise ValueError("labels and episodes must have equal non-zero length")
    out = np.empty_like(labels)
    inside = episodes[1:] == episodes[:-1]
    out[:-1] = labels[:-1]
    out[:-1][inside] = labels[1:][inside]
    final = np.r_[episodes[1:] != episodes[:-1], True]
    out[final] = labels[final]
    return out


def rewrite_gripper_setpoints(
    source_actions: np.ndarray,
    labels: np.ndarray,
    episodes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Turn measured apertures into explicit controller grip setpoints.

    Pose channels remain byte-identical. The destination phase, not the source
    prompt phase, chooses the command because ``action[t]`` lands at ``t+1``.
    """
    source = np.asarray(source_actions)
    if source.ndim != 2 or source.shape[1] < 20 or len(source) != len(labels):
        raise ValueError("source_actions must be (N, >=20) and align with labels")
    phase_next = destination_phases(labels, episodes)
    out = source.copy()
    out[phase_next >= 2, 9] = 0.0
    out[phase_next == 7, 19] = 100.0
    out[phase_next == 8, 19] = 0.0
    return out, phase_next


def validate_action_rewrite(
    source_actions: np.ndarray,
    actions: np.ndarray,
    phase_next: np.ndarray,
) -> dict[str, int | float]:
    """Fail unless exactly the two authorised gripper rewrites occurred."""
    source = np.asarray(source_actions)
    actions = np.asarray(actions)
    phase_next = np.asarray(phase_next, dtype=np.int64).reshape(-1)
    if source.shape != actions.shape or len(source) != len(phase_next):
        raise ValueError("source/actions/phase_next are not aligned")
    pose = [i for i in range(source.shape[1]) if i not in (9, 19)]
    if not np.array_equal(actions[:, pose], source[:, pose]):
        raise ValueError("action rewrite changed a pose or non-gripper channel")
    left = phase_next >= 2
    right = phase_next == 7
    right_close = phase_next == 8
    if not np.all(actions[left, 9] == 0.0):
        raise ValueError("phase_next >= 2 must command left gripper 0 (shut)")
    if not np.array_equal(actions[~left, 9], source[~left, 9]):
        raise ValueError("left gripper changed before destination phase 2")
    if not np.all(actions[right, 19] == 100.0):
        raise ValueError("phase_next == 7 must command right gripper 100 (open)")
    if not np.all(actions[right_close, 19] == 0.0):
        raise ValueError("phase_next == 8 must command right gripper 0 (shut)")
    unchanged_right = ~(right | right_close)
    if not np.array_equal(actions[unchanged_right, 19], source[unchanged_right, 19]):
        raise ValueError("right gripper changed outside destination phases 7/8")
    left_delta = np.abs(actions[left, 9] - source[left, 9])
    right_delta = np.abs(actions[right, 19] - source[right, 19])
    return {
        "left_shut_rows": int(left.sum()),
        "left_changed_rows": int(np.count_nonzero(left_delta)),
        "left_abs_change_median": float(np.median(left_delta)) if len(left_delta) else 0.0,
        "left_abs_change_p95": float(np.percentile(left_delta, 95)) if len(left_delta) else 0.0,
        "right_open_rows": int(right.sum()),
        "right_changed_rows": int(np.count_nonzero(right_delta)),
        "right_abs_change_median": float(np.median(right_delta)) if len(right_delta) else 0.0,
        "right_abs_change_p95": float(np.percentile(right_delta, 95)) if len(right_delta) else 0.0,
    }


def audit(
    labels: np.ndarray,
    episodes: np.ndarray,
    horizon: int = ACTION_HORIZON,
    *,
    state: np.ndarray | None = None,
    actions: np.ndarray | None = None,
    source_actions: np.ndarray | None = None,
) -> dict:
    """Validate monotonicity, target alignment, and the literal close contract."""
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    episodes = np.asarray(episodes, dtype=np.int64).reshape(-1)
    if len(labels) == 0 or len(labels) != len(episodes):
        raise ValueError("labels and episodes must have equal non-zero length")
    if np.any(labels < 0):
        raise ValueError("rejected episode rows reached audit")
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")

    supplied = (state is not None, actions is not None, source_actions is not None)
    if len(set(supplied)) != 1:
        raise ValueError("state, actions, and source_actions must be supplied together")
    rewrite_stats: dict[str, int | float] | None = None
    if state is not None:
        state = np.asarray(state, dtype=np.float64)
        actions = np.asarray(actions, dtype=np.float64)
        source_actions = np.asarray(source_actions, dtype=np.float64)
        if (state.shape != actions.shape or state.shape != source_actions.shape
                or len(state) != len(labels) or state.shape[1] < 20):
            raise ValueError(
                "state/actions/source_actions must be aligned arrays with both grippers"
            )
        phase_next = destination_phases(labels, episodes)
        rewrite_stats = validate_action_rewrite(source_actions, actions, phase_next)

    patterns: collections.Counter[tuple[int, ...]] = collections.Counter()
    mixed_anchors = mixed_slots = padded_slots = total_slots = 0
    close_anchors = 0
    close_nets: list[float] = []
    for episode in np.unique(episodes):
        rows = np.flatnonzero(episodes == episode)
        z = labels[rows]
        runs = z[np.r_[True, z[1:] != z[:-1]]]
        patterns[tuple(map(int, runs))] += 1
        if np.any(np.diff(runs) <= 0):
            raise ValueError(f"episode {episode}: non-monotone phases {runs.tolist()}")

        if state is not None:
            s, source = state[rows], source_actions[rows]
            if len(s) > 1 and not np.allclose(source[:-1], s[1:], rtol=0, atol=1e-6):
                raise ValueError(f"episode {episode}: action[t] != state[t+1]")
            if not np.allclose(source[-1], s[-1], rtol=0, atol=1e-6):
                raise ValueError(f"episode {episode}: final action is not an explicit hold")

            episode_close = 0
            for i in np.flatnonzero(z == 2):
                destination = np.minimum(
                    i + np.arange(1, CLOSE_HORIZON + 1), len(z) - 1
                )
                if not np.all(z[destination] == 2):
                    continue
                action_rows = np.minimum(
                    i + np.arange(CLOSE_HORIZON), len(z) - 1
                )
                grip = np.r_[s[i, 9], source[action_rows, 9]]
                step = np.diff(grip)
                net = float(step.sum())
                negative = int(np.count_nonzero(step < -CLOSE_EPS))
                if negative < CLOSE_NEGATIVE_STEPS or net > -CLOSE_NET:
                    raise ValueError(
                        f"episode {episode} phase-2 H{CLOSE_HORIZON} anchor {i} "
                        f"is not strongly closing: net={net:.3f}, "
                        f"negative_steps={negative}"
                    )
                episode_close += 1
                close_anchors += 1
                close_nets.append(net)
            if np.any(z == 2) and episode_close == 0:
                raise ValueError(
                    f"episode {episode} contains phase 2 but no valid "
                    f"H{CLOSE_HORIZON} close anchor"
                )

        for i in range(len(z)):
            # action[t] == state[t+1], so H action targets correspond to the
            # labels at t+1..t+H, not t..t+H-1.  Compare them with the scalar
            # prompt at t; this is exactly the leakage the phase loader removes.
            raw = np.arange(i + 1, i + horizon + 1)
            q = z[np.minimum(raw, len(z) - 1)]
            mixed_anchors += int(np.any(q != z[i]))
            mixed_slots += int(np.count_nonzero(q != z[i]))
            padded_slots += int(np.count_nonzero(raw >= len(z)))
            total_slots += horizon
    report = {
        "episodes": int(len(np.unique(episodes))),
        "patterns": {"-".join(map(str, k)): v for k, v in patterns.most_common()},
        "horizon": horizon,
        "unbounded_mixed_anchors": mixed_anchors,
        "unbounded_mixed_anchor_pct": 100 * mixed_anchors / len(labels),
        "unbounded_mixed_slot_pct": 100 * mixed_slots / total_slots,
        "episode_pad_slot_pct": 100 * padded_slots / total_slots,
    }
    if state is not None:
        if close_anchors == 0:
            raise ValueError("dataset has no valid phase-2 close anchors")
        report["phase2_close_contract"] = {
            "horizon": CLOSE_HORIZON,
            "valid_anchors": close_anchors,
            "strong_fraction": 1.0,
            "net_close_median": float(np.median(close_nets)),
            "net_close_max": float(np.max(close_nets)),
            "required_negative_steps": CLOSE_NEGATIVE_STEPS,
            "required_net_close": CLOSE_NET,
        }
        report["gripper_setpoint_rewrite"] = rewrite_stats
    return report


def _jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _task_stats(labels: np.ndarray) -> dict[str, list[float | int]]:
    return {
        "min": [int(labels.min())],
        "max": [int(labels.max())],
        "mean": [float(labels.mean())],
        "std": [float(labels.std())],
        "count": [int(len(labels))],
    }


def _array_stats(values: np.ndarray) -> dict[str, list]:
    """LeRobot per-episode numeric stats with the existing JSON schema."""
    values = np.asarray(values)
    return {
        "min": np.min(values, axis=0).tolist(),
        "max": np.max(values, axis=0).tolist(),
        "mean": np.mean(values, axis=0).tolist(),
        "std": np.std(values, axis=0).tolist(),
        "count": [int(len(values))],
    }


def phase_spec(source: pathlib.Path, action_horizon: int) -> dict:
    """Single semantic contract consumed by training, packing, and rollout."""
    if int(action_horizon) != CLOSE_HORIZON:
        raise ValueError(
            f"v{LABELER_VERSION} requires action_horizon={CLOSE_HORIZON}; "
            f"got {action_horizon}"
        )
    spec = {
        "tasks": TASKS,
        "action_horizon": int(action_horizon),
        "labeler": {
            "version": LABELER_VERSION,
            "phase2_grounding": PHASE2_GROUNDING,
            "phase8_grounding": {
                "signal": "observation.state[19]",
                "after_phase": 7,
                "open_level": CLIPPER_CLOSE_OPEN_LEVEL,
                "horizon": CLOSE_HORIZON,
                "negative_steps": CLOSE_NEGATIVE_STEPS,
                "net_close": CLOSE_NET,
                "min_adjacent_anchors": CLOSE_MIN_ANCHORS,
            },
        },
        "action_semantics": ACTION_SEMANTICS,
        "thresholds": {
            "lineup_frames": LINEUP_FRAMES,
            "left_settled_mm_s": LEFT_SETTLED_MM_S,
            "clipper_fast_mm_s": CLIPPER_FAST_MM_S,
            "clipper_precise_mm_s": CLIPPER_PRECISE_MM_S,
            "open_net": OPEN_NET,
        },
        "gripper": {"zero_is": "shut", "hundred_is": "open"},
        "source": str(source),
    }
    blob = json.dumps(spec, indent=2, sort_keys=True)
    spec["sha256"] = __import__("hashlib").sha256(blob.encode()).hexdigest()[:16]
    return spec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(DEFAULT_SRC),
                    help="a LeRobot dataset carrying the three recorded labels; "
                         "pass the split dirs to keep train and val apart")
    ap.add_argument("--out", default="d712phase8_train",
                    help="new directory name under /data3/in_vivo/split")
    ap.add_argument("--horizon", type=int, default=ACTION_HORIZON,
                    help="deployment/training horizon to audit (phase-aware loader still required)")
    ap.add_argument("--missing-close", choices=("error", "drop"), default="error",
                    help="fail closed by default; 'drop' excludes whole pre-grasp episodes "
                         "without a measured closing stroke")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace an existing --out only after a complete temporary build")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.horizon != CLOSE_HORIZON:
        ap.error(
            f"v{LABELER_VERSION} close grounding and controller targets require "
            f"--horizon {CLOSE_HORIZON}"
        )

    SRC = pathlib.Path(args.src)
    files = sorted(SRC.glob("data/**/*.parquet"))
    if not files:
        raise SystemExit(f"no parquet under {SRC}")
    frames = {f: pd.read_parquet(f) for f in files}
    source_df = pd.concat(frames.values(), ignore_index=True)
    if set(np.unique(source_df["task_index"])) - {0, 1, 2}:
        raise SystemExit("source must carry the original 3-way labels 0,1,2")
    result = relabel(source_df, missing_close=args.missing_close)
    keep = result.labels >= 0
    if not np.any(keep):
        raise SystemExit("no episodes remain after close-segment validation")

    df = source_df.loc[keep].copy().reset_index(drop=True)
    new = result.labels[keep]
    source_episode = df["episode_index"].to_numpy(dtype=np.int64, copy=True)
    episode_map = {old: new_id for new_id, old in enumerate(result.accepted)}
    df["episode_index"] = np.asarray([episode_map[int(e)] for e in source_episode], np.int64)
    df["index"] = np.arange(len(df), dtype=np.int64)
    for _, rows in df.groupby("episode_index", sort=True).groups.items():
        df.loc[rows, "frame_index"] = np.arange(len(rows), dtype=np.int64)

    episodes = df["episode_index"].to_numpy(dtype=np.int64)
    state = np.stack(df["observation.state"].to_numpy())
    source_actions = np.stack(df["action"].to_numpy())
    actions, phase_next = rewrite_gripper_setpoints(source_actions, new, episodes)
    df["task_index"] = new.astype(np.int64)
    df["phase"] = new.astype(np.int64)
    df["phase_next"] = phase_next.astype(np.int64)
    df["action"] = list(actions)
    report = audit(
        new,
        episodes,
        args.horizon,
        state=state,
        actions=actions,
        source_actions=source_actions,
    )

    n = len(new)
    print(f"v{LABELER_VERSION}: {len(source_df)} source frames -> {n} accepted frames "
          f"({len(result.accepted)} episodes), {len(TASKS)} instructions")
    if result.rejected:
        print(f"  excluded {len(result.rejected)} episodes without a measured close: "
              + ", ".join(map(str, list(result.rejected)[:12]))
              + (" ..." if len(result.rejected) > 12 else ""))
    print(f"  downstream-only episodes retained without invented phases 0-3: "
          f"{len(result.downstream_only)}")
    for i, t in enumerate(TASKS):
        c = int((new == i).sum())
        print(f"  {i}  {t:34s} {c:6d}  {100 * c / n:5.1f} %")
    print(f"monotone patterns: {len(report['patterns'])}; "
          f"unbounded H={args.horizon} would cross a phase in "
          f"{report['unbounded_mixed_anchor_pct']:.1f}% of anchors / "
          f"{report['unbounded_mixed_slot_pct']:.1f}% of target slots")
    close = report["phase2_close_contract"]
    rewrite = report["gripper_setpoint_rewrite"]
    print(f"phase-2 H{close['horizon']}: {close['valid_anchors']} measured close anchors, "
          f"strong={close['strong_fraction']:.0%}, median net={close['net_close_median']:.2f}")
    print(f"controller grip setpoints: left shut {rewrite['left_shut_rows']} rows "
          f"({rewrite['left_changed_rows']} changed, |delta| p95 "
          f"{rewrite['left_abs_change_p95']:.1f}); right open "
          f"{rewrite['right_open_rows']} rows ({rewrite['right_changed_rows']} changed, "
          f"|delta| p95 {rewrite['right_abs_change_p95']:.1f})")
    print("phase-anchor filtering is required before tokenisation")
    if args.dry_run:
        return 0

    dst_arg = pathlib.Path(args.out)
    if dst_arg.is_absolute() or len(dst_arg.parts) != 1:
        raise SystemExit("--out must be one new directory name under /data3/in_vivo/split")
    dst = SPLIT / dst_arg
    if dst.exists():
        if not args.overwrite:
            raise SystemExit(f"{dst} exists; choose a new --out or pass --overwrite")

    # Build beside the destination, then rename.  A killed relabel process must
    # never leave a directory that LeRobot mistakes for a complete dataset.
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = pathlib.Path(tempfile.mkdtemp(prefix=f".{dst.name}.building-", dir=dst.parent))
    tmp.rmdir()
    shutil.copytree(SRC, tmp, symlinks=True,
                    ignore=shutil.ignore_patterns("*.parquet", "*.mp4"))
    (tmp / "meta" / "tasks.jsonl").write_text(
        "\n".join(json.dumps({"task_index": i, "task": t}) for i, t in enumerate(TASKS)) + "\n")

    info_p = tmp / "meta" / "info.json"
    info = json.loads(info_p.read_text())
    chunk_size = int(info.get("chunks_size", 1000))
    video_keys = [key for key, value in info.get("features", {}).items()
                  if value.get("dtype") == "video"]
    info.update({
        "total_episodes": len(result.accepted),
        "total_frames": n,
        "total_tasks": len(TASKS),
        "total_videos": len(result.accepted) * len(video_keys),
        "total_chunks": (len(result.accepted) - 1) // chunk_size + 1,
        "splits": {"train": f"0:{len(result.accepted)}"},
    })
    feats = info.setdefault("features", {})
    feats["phase"] = {"dtype": "int64", "shape": [1], "names": None}
    feats["phase_next"] = {"dtype": "int64", "shape": [1], "names": None}
    info_p.write_text(json.dumps(info, indent=4) + "\n")

    # ONE place the sentences live. Training reads it to build the prompts and
    # the adapter ships it, so a rollout cannot send a different order, a
    # different word, or a reversed gripper direction than the labels were cut
    # with -- all three of which happened when the two lists were typed twice.
    spec = phase_spec(SRC, args.horizon)
    (tmp / "meta" / "phase_spec.json").write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    print(f"phase_spec.json written, sha256 {spec['sha256']}")

    # Each d712 parquet is one episode. Accepted episodes are reindexed so a
    # dropped source episode cannot leave holes that LeRobot interprets as
    # missing files. The two video features are linked under the same mapping.
    data_template = info["data_path"]
    video_template = info["video_path"]
    source_by_new: dict[int, int] = {}
    at = 0
    for new_episode, rows in df.groupby("episode_index", sort=True).groups.items():
        new_episode = int(new_episode)
        row_index = np.asarray(list(rows), dtype=np.int64)
        old_ids = np.unique(source_episode[row_index])
        if len(old_ids) != 1:
            raise RuntimeError(f"published episode {new_episode} mixes source episodes {old_ids}")
        old_episode = int(old_ids[0])
        source_by_new[new_episode] = old_episode

        part = df.iloc[row_index].copy()
        rel = pathlib.Path(data_template.format(
            episode_chunk=new_episode // chunk_size,
            episode_index=new_episode,
        ))
        out = tmp / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        part.to_parquet(out, index=False)
        at += len(part)

        for key in video_keys:
            source_video = SRC / video_template.format(
                episode_chunk=old_episode // chunk_size,
                episode_index=old_episode,
                video_key=key,
            )
            if not source_video.exists():
                raise FileNotFoundError(f"source video missing: {source_video}")
            target_video = tmp / video_template.format(
                episode_chunk=new_episode // chunk_size,
                episode_index=new_episode,
                video_key=key,
            )
            target_video.parent.mkdir(parents=True, exist_ok=True)
            target_video.symlink_to(source_video.resolve())
    if at != len(new):
        raise RuntimeError(f"wrote {at} parquet rows, expected {len(new)}")

    # All metadata consumers must see the same eight labels.  The previous
    # converter updated tasks.jsonl only, leaving total_tasks=3, old episode
    # strings and old per-episode task statistics behind.
    episode_labels = {int(e): new[episodes == e] for e in np.unique(episodes)}
    episodes_p = tmp / "meta" / "episodes.jsonl"
    source_episode_rows = {int(row["episode_index"]): row for row in _jsonl(episodes_p)}
    episode_rows = []
    for new_episode, old_episode in sorted(source_by_new.items()):
        row = dict(source_episode_rows[old_episode])
        row["episode_index"] = new_episode
        z = episode_labels[new_episode]
        present = z[np.r_[True, z[1:] != z[:-1]]]
        row["tasks"] = [TASKS[int(i)] for i in present]
        row["length"] = int(len(z))
        episode_rows.append(row)
    _write_jsonl(episodes_p, episode_rows)

    stats_p = tmp / "meta" / "episodes_stats.jsonl"
    source_stats_rows = {int(row["episode_index"]): row for row in _jsonl(stats_p)}
    stats_rows = []
    for new_episode, old_episode in sorted(source_by_new.items()):
        row = dict(source_stats_rows[old_episode])
        row["stats"] = dict(row["stats"])
        row["episode_index"] = new_episode
        part = df[episodes == new_episode]
        lab = episode_labels[new_episode]
        dest = part["phase_next"].to_numpy(dtype=np.int64)
        row["stats"]["action"] = _array_stats(np.stack(part["action"].to_numpy()))
        row["stats"]["episode_index"] = _array_stats(
            part["episode_index"].to_numpy(dtype=np.int64)[:, None])
        row["stats"]["index"] = _array_stats(
            part["index"].to_numpy(dtype=np.int64)[:, None])
        row["stats"]["frame_index"] = _array_stats(
            part["frame_index"].to_numpy(dtype=np.int64)[:, None])
        row["stats"]["task_index"] = _task_stats(lab)
        row["stats"]["phase"] = _task_stats(lab)
        row["stats"]["phase_next"] = _task_stats(dest)
        stats_rows.append(row)
    _write_jsonl(stats_p, stats_rows)

    manifest = {
        "labeler_version": LABELER_VERSION,
        "source": str(SRC.resolve()),
        "source_frames": int(len(source_df)),
        "source_episodes": int(source_df["episode_index"].nunique()),
        "tasks": TASKS,
        "frames": n,
        "episodes": len(result.accepted),
        "missing_close": args.missing_close,
        "rejected_episodes": {str(k): v for k, v in result.rejected.items()},
        "downstream_only_episodes": list(result.downstream_only),
        "close_segments": {str(k): list(v) for k, v in result.close_segments.items()},
        "counts": [int(np.count_nonzero(new == i)) for i in range(len(TASKS))],
        "algorithm": {
            "fps": FPS,
            "smooth_frames": SMOOTH_FRAMES,
            "event_frames": EVENT_FRAMES,
            "settle_frames": SETTLE_FRAMES,
            "left_settled_mm_s": LEFT_SETTLED_MM_S,
            "cutter_fast_mm_s": CLIPPER_FAST_MM_S,
            "cutter_precise_mm_s": CLIPPER_PRECISE_MM_S,
            "open_window": OPEN_WINDOW,
            "open_positive_frames": OPEN_POSITIVE_FRAMES,
            "open_mean_per_step": OPEN_MEAN_PER_STEP,
            "open_net": OPEN_NET,
            "phase2_grounding": PHASE2_GROUNDING,
            "signal": "measured observation.state; old force onset is not a boundary",
        },
        "action_semantics": ACTION_SEMANTICS,
        "numeric_rewrite": {
            "state": "byte-identical source values",
            "pose_action_channels": "byte-identical source values",
            "gripper_action_channels": "rewritten only by action_semantics",
        },
        "audit": report,
        "required_loader": "phase anchor filter before tokenisation",
    }
    (tmp / "meta" / "phase_relabel.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # Read every rewritten numeric contract back before publishing. Parquet is
    # allowed to change container encoding, not one source pose/state bit or an
    # unauthorised gripper value.
    written = pd.concat(
        [pd.read_parquet(path) for path in sorted(tmp.glob("data/**/*.parquet"))],
        ignore_index=True,
    )
    written_labels = written["task_index"].to_numpy(dtype=np.int64)
    written_episode = written["episode_index"].to_numpy(dtype=np.int64)
    written_phase_next = written["phase_next"].to_numpy(dtype=np.int64)
    written_state = np.stack(written["observation.state"].to_numpy())
    written_actions = np.stack(written["action"].to_numpy())
    if not np.array_equal(written_labels, new):
        raise RuntimeError("written task_index differs from validated labels")
    if not np.array_equal(written_phase_next, phase_next):
        raise RuntimeError("written phase_next differs from destination phases")
    if not np.array_equal(written_state, state):
        raise RuntimeError("written observation.state differs from source")
    validate_action_rewrite(source_actions, written_actions, written_phase_next)
    written_report = audit(
        written_labels,
        written_episode,
        args.horizon,
        state=written_state,
        actions=written_actions,
        source_actions=source_actions,
    )
    if written_report != report:
        raise RuntimeError("written audit differs from in-memory audit")

    if dst.exists():
        backup = dst.with_name(dst.name + ".previous")
        if backup.exists():
            raise SystemExit(f"refusing overwrite: recovery directory already exists: {backup}")
        os.replace(dst, backup)
        print(f"previous dataset preserved at {backup}")
    os.replace(tmp, dst)
    print(f"wrote {dst} ({at} frames re-labelled, metadata consistent)")
    print(f"normalisation was NOT copied: recompute it with the phase-filtered H={args.horizon} loader")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
