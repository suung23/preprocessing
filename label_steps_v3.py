#!/usr/bin/env python3
"""Re-derive the step labels from the 3-D tool position instead of `dist`.

v1/v2 tested whether a tool was moving with |d dist/dt| -- the rate of change of
the rod INSERTION DEPTH, one scalar. Approach and lift are mostly lateral and
pivot motion, so they barely register on that axis: over the 533 episodes with a
pre-grasp region the left hand's median speed there is 2.75 mm/s on `dist`
against 17.01 mm/s on the 3-D `rcm_position`. The 4 mm/s threshold therefore
sat ABOVE the motion it was meant to detect, and the leftover threshold noise
(the raw decision flips ~137 times per episode, median run 2 frames) was then
absorbed by the run-length smoother, which cascades: 81 % of episodes had their
whole pre-grasp region collapsed into a single label. That is where the false
`idle` came from -- 96 % of v2's idle seconds have the left hand actually
moving.

Phases are stretches of time; opening or closing a jaw is an instant, so those
are recorded as EVENT frames (`grasp_open`, `grasp_close`, `cut`) rather than
given a phase of their own. `grasp_approach` therefore runs from the jaw opening
to the jaw closing, and `lift` starts at the closing instant and runs on -- the
specimen stays held once raised, so holding is not a phase of its own.

v3 changes three things and nothing else:

    motion   3-D speed of `rcm_position`, box-smoothed over 0.25 s, read
             through a Schmitt trigger (on above --move-hi, off below
             --move-lo) with a --dwell-s debounce, so the decision no longer
             flickers and no label smoothing is needed.

    lift     starts at the closing INSTANT, not at a hard-coded tg + 1.2 s.
             Measured over 433 episodes the jaw settles at tg + 0.35 s while
             the lift's own speed peak is at tg + 1.0 s, so v2 began the label
             after the acceleration it was supposed to be labelling.

    events   an instant is when the tool STARTS moving, not when it arrives,
             and every phase boundary is one of them:

                 preparing | grasp_approach   left jaw starts OPENING
                 grasp_approach | lift        left jaw starts CLOSING
                 lift | cut_approach          right jaw starts OPENING
                 cut_approach | post_cut_retract   the cut

             The first three are threshold crossings on the two grip channels.
             The cut is the cutter's DEEPEST ADVANCE on its insertion depth --
             the grip marks it too, but four times worse when it is wrong.
             Every constant is fitted on half the 198 reviewed episodes and
             scored on the other half.

`lift_interval_t` still records the stretch the hand is genuinely moving after
the grasp, for anyone who wants the raising separated from the holding.

    python3 label_steps_v3.py \
        --root /data4/.../surgilogger_collected_data_260712_appendectomy_exvivo \
        --src  data/step_labels/260712_step_labels.jsonl \
        --out  data/step_labels/260712_step_labels_v3.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

# The FSM's own order. A label may only ever advance along it: the procedure
# does not un-grasp back into an approach, so neither may the labels.
#
# Opening and closing a jaw is an instant, not a stretch of time, so those are
# not phases -- they are the EVENTS below, recorded as a single frame each.
# Every phase here is something the tools spend time doing.
ORDER = ("preparing", "grasp_approach", "lift", "cut_approach", "post_cut_retract")
RANK = {step: i for i, step in enumerate(ORDER)}

EVENTS = ("grasp_open", "grasp_close", "cut")

# The review UI reads its palette and its clip location off whichever taxonomy
# module it was pointed at, so a second session can be reviewed in the same UI
# without either one knowing about the other.
COLORS = {"preparing": "#6b7280", "grasp_approach": "#3b82f6", "lift": "#f59e0b",
          "cut_approach": "#06b6d4", "post_cut_retract": "#8b5cf6"}
EVENT_COLORS = {"grasp_open": "#38bdf8", "grasp_close": "#fde047", "cut": "#fb7185"}

# Which arm each boundary is read from, in this session's own naming.
LEFT_KEY, RIGHT_KEY = "4_left_gripper", "5_right_cutter"

# What `tune` may search, and over what. It lives beside the parser it has to
# agree with: the previous copy sat in `manual_labels` and had drifted, naming
# two v1/v2 knobs (`cut_advance_mm`, `cut_approach_frac`) that no longer exist,
# so any grid search raised before it ran.
#
# Only the constants the docstrings call fitted are here. The smoothing windows
# and the Schmitt levels were measured against the noise floor rather than
# against a reviewer, and searching them fits the search to the review set.
TUNE_GRID = {
    "open_grip":        [25.0, 30.0, 35.0, 45.0, 55.0],
    "open_lead_s":      [0.0, 0.08, 0.16, 0.25],
    "close_grip":       [25.0, 30.0, 35.0, 40.0, 45.0],
    "close_lead_s":     [0.15, 0.22, 0.30, 0.40, 0.50],
    "closed_grip":      [15.0, 20.0, 25.0, 30.0],
    "grasp_hold_ratio": [0.2, 0.3, 0.4, 0.5],
    "cutter_open_gain": [5.0, 8.0, 10.0, 14.0, 20.0],
    "cut_lead_s":       [0.16, 0.25, 0.33, 0.45],
}

KNOB_BOUNDARY = {
    "open_grip": "grasp_approach", "open_lead_s": "grasp_approach",
    "close_grip": "lift", "close_lead_s": "lift", "closed_grip": "lift",
    "grasp_hold_ratio": "lift",
    "cutter_open_gain": "cut_approach", "cut_lead_s": "post_cut_retract",
}


# 260712's clips are 4K 10-bit HEVC and no browser will play one, so each is
# transcoded once to a small H.264 proxy and cached.
NEEDS_PROXY = True


def clip_path(root, episode: str, row: dict | None = None):
    """The source video a proxy is transcoded from."""
    return root / "Blackmagic" / f"episode_hyperdeck_{episode}.mp4"


def derive_row(root, row: dict) -> dict:
    """Whatever `label_episode` needs beyond the stored row. Here, nothing:
    this labeller reads its timeline out of the row's own first and last
    stamps."""
    return row

# Each event IS the frame a phase begins on. One table, so the labeller, the CLI
# and the UI cannot drift apart on which boundary an event names.
EVENT_BOUNDARY = {"grasp_open": "grasp_approach",
                  "grasp_close": "lift",
                  "cut": "post_cut_retract"}

# v1/v2 named these differently and made four of them phases.
RENAMED = {"idle": "preparing", "reposition": "preparing",
           "withdraw": "post_cut_retract", "hold": "lift",
           "grasp_close": None, "cut_close": None}


def box(x: np.ndarray, samples: int) -> np.ndarray:
    if samples <= 1:
        return x.astype(float)
    pad = samples // 2
    padded = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(samples) / samples
    return np.stack([np.convolve(padded[:, j], kernel, mode="valid")[: len(x)]
                     for j in range(x.shape[1])], axis=1)


def debounce(state: np.ndarray, t: np.ndarray, dwell_s: float) -> np.ndarray:
    """Give any run shorter than `dwell_s` the value of the run before it.

    Unlike the v1 label smoother this cannot cascade: each run is resolved
    against its PREDECESSOR only, so a stretch of alternating noise decays to
    the state that preceded it rather than to whichever neighbour happens to be
    longest.
    """
    out = np.asarray(state, bool).copy()
    edges = np.r_[0, np.flatnonzero(out[1:] != out[:-1]) + 1, len(out)]
    for a, b in zip(edges[:-1], edges[1:]):
        if a and t[min(b, len(t) - 1)] - t[a] < dwell_s:
            out[a:b] = out[a - 1]
    return out


def speed_of(pos: np.ndarray, t: np.ndarray, smooth_s: float) -> np.ndarray:
    """3-D tool speed in mm/s, box-smoothed over `smooth_s`."""
    hz = 1.0 / max(float(np.median(np.diff(t))), 1e-6)
    return np.linalg.norm(
        np.gradient(box(pos, max(3, int(round(smooth_s * hz)))), t, axis=0), axis=1)


def moving(pos: np.ndarray, t: np.ndarray, hi: float, lo: float,
           smooth_s: float, dwell_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Schmitt-triggered moving/not-moving state, and the speed it rests on."""
    speed = speed_of(pos, t, smooth_s)
    state = np.zeros(len(speed), bool)
    on = False
    for i, v in enumerate(speed):
        on = v > hi if not on else v >= lo
        state[i] = on
    return debounce(state, t, dwell_s), speed


def read_board(root: Path, board: str, episode: str) -> dict | None:
    path = root / "MCU" / board / f"episode_{episode}.h5"
    if not path.exists():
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


def close_end(board: dict, tg: float, min_s: float, max_s: float,
              settle_s: float) -> float:
    """When the jaw stops closing: grip stops falling for `settle_s`."""
    t, grip = board["t"], board["grip"]
    hz = 1.0 / max(float(np.median(np.diff(t))), 1e-6)
    n = max(2, int(round(settle_s * hz)))
    slope = np.gradient(grip, t)
    for i in np.flatnonzero(t >= tg)[:-n or None]:
        if np.all(slope[i:i + n] > -2.0):
            return tg + float(np.clip(t[i] - tg, min_s, max_s))
    return tg + max_s


def lift_end(board: dict, mv: np.ndarray, start: float, limit: float,
             stationary_s: float, min_displacement_mm: float) -> float | None:
    """First sustained stationary stretch after the hand has actually moved."""
    t, pos = board["t"], board["pos"]
    valid = np.flatnonzero((t >= start) & (t < limit))
    if len(valid) < 3:
        return None
    hz = 1.0 / max(float(np.median(np.diff(t))), 1e-6)
    n = max(1, int(round(stationary_s * hz)))
    displaced = np.linalg.norm(pos[valid] - pos[valid[0]], axis=1) >= min_displacement_mm
    reached = np.flatnonzero(displaced)
    if not len(reached):
        return None
    for j in range(int(reached[0]), len(valid) - n + 1):
        if not np.any(mv[valid[j:j + n]]):
            return float(t[valid[j]])
    return float(t[valid[-1]])


def one_way(labels: np.ndarray, pinned: np.ndarray,
            order: tuple[str, ...] = ORDER) -> np.ndarray | None:
    """Cheapest relabelling that never moves backwards along `order`.

    Isotonic regression on the FSM rank, by exact DP: the returned sequence is
    non-decreasing and disagrees with the per-frame reading on as few frames as
    possible. Event-anchored frames are pinned and cannot be rewritten, so the
    grasp and cut boundaries stay exactly where the events put them and only
    the free frames between them are reconciled.

    A running maximum would also be monotone, but one stray high frame would
    drag the whole remainder of the episode up with it. The DP pays one unit
    per rewritten frame instead, so an isolated flicker loses to the run around
    it. Returns None if the pins themselves are out of order.
    """
    rank = {step: i for i, step in enumerate(order)}
    n, k = len(labels), len(order)
    seen = np.array([rank[v] for v in labels])
    cost = np.ones((n, k))
    cost[np.arange(n), seen] = 0.0
    cost[pinned] = np.inf
    cost[np.flatnonzero(pinned), seen[pinned]] = 0.0

    best = cost[0].copy()
    back = np.zeros((n, k), np.int8)
    for i in range(1, n):
        prefix_min = np.minimum.accumulate(best)
        source = np.empty(k, np.int8)
        arg = 0
        for j in range(k):
            if best[j] < best[arg]:
                arg = j
            source[j] = arg
        back[i] = source
        best = cost[i] + prefix_min

    if not np.isfinite(best).any():
        return None
    out = np.empty(n, object)
    j = int(np.argmin(best))
    for i in range(n - 1, -1, -1):
        out[i] = order[j]
        j = int(back[i][j])
    return out


def runs(labels: np.ndarray, times: np.ndarray) -> list[dict]:
    edges = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    return [dict(f0=int(a), f1=int(min(b, len(labels) - 1)),
                 t0=float(times[a]), t1=float(times[min(b, len(times) - 1)]),
                 step=str(labels[a]))
            for a, b in zip(edges[:-1], edges[1:])]


def gesture_start(t: np.ndarray, grip: np.ndarray, when: float, max_s: float,
                  sign: int) -> float:
    """Walk back to where the jaw STARTED moving towards `when`.

    An event is the moment the decision is taken, which is when the gripper
    begins to move -- not when it finishes. `sign` is +1 for the rise that
    opens it and -1 for the fall that closes it; a 1 % wobble is not read as
    the gesture ending.
    """
    i = min(int(np.searchsorted(t, when)), len(t) - 1)
    while i > 0 and sign * (grip[i] - grip[i - 1]) >= -1.0 and when - t[i - 1] <= max_s:
        i -= 1
    return float(t[i])


def closing_start(board: dict, stuck: float, close_grip: float, lead_s: float,
                  smooth_s: float, max_s: float) -> float:
    """When the left jaw starts closing on tissue: the last time it falls
    through `close_grip` on its way to the close that holds.

    Same shape as `grasp_open`, mirrored, and for the same reason: walking back
    through the whole fall overshoots when the descent is slow or stepped. The
    crossing keeps the tail in check -- against 142 reviewed marks the walk-back
    scores a median 8 frames but a p90 of 70, while this scores a median 12 and
    a p90 of 28.
    """
    t = board["t"]
    hz = 1.0 / max(float(np.median(np.diff(t))), 1e-6)
    grip = box(board["grip"][:, None], max(3, int(round(smooth_s * hz))))[:, 0]
    anchor = min(int(np.searchsorted(t, stuck)), len(t) - 1)
    pre = grip[:anchor + 1]
    down = np.flatnonzero((pre[:-1] >= close_grip) & (pre[1:] < close_grip))
    if not len(down):
        return gesture_start(t, grip, stuck, max_s, -1)
    return float(t[int(down[-1]) + 1]) - lead_s


def grasp_open(board: dict, before: float | None, open_grip: float,
               lead_s: float, smooth_s: float) -> tuple[float | None, float | None]:
    """(instant the left jaw starts opening, time from which it is open).

    The LAST upward crossing of `open_grip` before the grasp closes, less a
    small fitted lead. Fitted against 170 reviewed marks on half the episodes
    and scored on the other half it lands a median 3 frames out either way.

    Two earlier tries were much worse, both by trying to be cleverer. Crossing
    at 55 % put the median 10 frames out because the reviewer marks the rise
    low down -- their marks sit at grip 25 (p25 16, p75 39) while the jaw is
    still climbing at ~105 points/s. Walking back from the crossing through the
    whole rise was worse still, a median 42 frames out, because on a slow or
    stepped opening the walk runs back past the start of the gesture.

    The two returns differ on the 88 grasping episodes that were already
    recording with the jaw open: the opening happened before the clip, so there
    is no event to report, but `grasp_approach` still covers the clip from its
    first frame. Reporting an event there would invent a frame never filmed.
    """
    t = board["t"]
    keep = np.flatnonzero(t < before) if before is not None else np.arange(len(t))
    if len(keep) < 5:
        return None, None
    hz = 1.0 / max(float(np.median(np.diff(t))), 1e-6)
    tt = t[keep]
    gg = box(board["grip"][keep][:, None], max(3, int(round(smooth_s * hz))))[:, 0]
    crossings = np.flatnonzero((gg[:-1] < open_grip) & (gg[1:] >= open_grip))
    if not len(crossings):
        return None, (float(tt[0]) if gg[0] >= open_grip else None)
    opened = float(tt[int(crossings[-1]) + 1]) - lead_s
    return opened, opened


def grasp_close_event(board: dict, closed: float, open_: float, hold_s: float,
                      hold_ratio: float) -> float | None:
    """The FIRST close that is a serious grasp, judged within its own episode.

    Neither "first" nor "longest" reproduces the reviewer. On 114142 the first
    close is a 1.06 s squeeze and the grasp that carries the specimen lasts
    6.39 s, so the first is wrong; on 122425 the jaw closes six times and the
    reviewer marked the first of them at 6.70 s while the longest is 9.72 s
    near the end of the clip, so the longest is wrong too.

    What separates them is scale: a squeeze is short RELATIVE to the real grasp
    in the same episode. So a close qualifies when it is held at least
    `hold_ratio` as long as the longest close there, and the earliest qualifier
    wins. Over the six reviewed episodes that reproduces every one, and it does
    so for any ratio between 0.2 and 0.5.
    """
    t, grip = board["t"], board["grip"]
    if len(t) < 5 or float(np.std(grip)) < 2.0:
        return None                      # flat channel carries no information
    shut = grip <= closed
    reopens = np.flatnonzero(~shut[1:] & shut[:-1]) + 1
    found = []
    for i in np.flatnonzero(shut[1:] & ~shut[:-1]) + 1:
        if not np.any(grip[:i] >= open_):
            continue                     # never opened first: not a grasp
        after = reopens[reopens > i]
        found.append((float(t[i]),
                      float((t[after[0]] if len(after) else t[-1]) - t[i])))
    if not found:
        return None
    need = max(hold_s, hold_ratio * max(held for _, held in found))
    return next((when for when, held in found if held >= need), None)


def cutter_opens(right: dict, after: float, gain: float,
                 smooth_s: float) -> float | None:
    """When the cutter starts opening its jaw: `cut_approach` begins.

    The same gesture as `grasp_open`, on the other board, but it cannot use the
    same 55 % crossing: the cutter's grip sits around 45-55 and wobbles across
    that line, which on 112403 alone produces nine spurious crossings, while on
    112042 the whole channel spans 32-46 and never crosses at all. So a rise is
    taken on its own size instead -- the first one that gains `gain` points --
    and its start is where the rise began.
    """
    t = right["t"]
    keep = np.flatnonzero(t >= after)
    if len(keep) < 5:
        return None
    hz = 1.0 / max(float(np.median(np.diff(t))), 1e-6)
    grip = box(right["grip"][keep][:, None], max(3, int(round(smooth_s * hz))))[:, 0]
    i = 0
    while i < len(grip) - 1:
        if grip[i + 1] <= grip[i] + 0.05:
            i += 1
            continue
        j = i
        while j < len(grip) - 1 and grip[j + 1] >= grip[j] - 1.0:
            j += 1
        if grip[j] - grip[i] >= gain:
            return float(t[keep][i])
        i = j + 1
    return None


def cut_deepest(right: dict, after: float, lead_s: float,
                smooth_s: float) -> float | None:
    """The cut: the cutter at its deepest advance, less a fitted lead.

    This is the one boundary that is NOT on a grip channel. The cutter's grip
    also marks it -- it sits on an open plateau and that plateau ends a median
    22 frames past the reviewer's mark -- and on 154 reviewed marks the two
    signals score almost the same in the middle, grip a median 10 frames out
    against insertion's 12. The tails decide it:

        signal              median   mean   p95   worst
        grip plateau end        10 f   33 f  48 f   812 f
        insertion argmax        12 f   18 f  43 f   178 f

    The grip plateau is 4.6x worse when it is wrong, because a cutter that
    opens and half-closes several times has no single plateau. An extremum
    needs no threshold and cannot be fooled that way.
    """
    t = right["t"]
    keep = np.flatnonzero(t >= after)
    if len(keep) < 5:
        return None
    hz = 1.0 / max(float(np.median(np.diff(t))), 1e-6)
    depth = box(right["dist"][keep][:, None], max(3, int(round(smooth_s * hz))))[:, 0]
    return float(t[keep][int(np.argmax(depth))]) - lead_s



def label_episode(row: dict, left: dict | None, right: dict | None,
                  a: argparse.Namespace) -> tuple[np.ndarray, dict]:
    n = int(row["frames"])
    times = np.linspace(row["steps"][0]["t0"], row["steps"][-1]["t1"], n)
    have_left = left is not None and len(left["t"]) >= 5
    stuck = (grasp_close_event(left, a.closed_grip, a.open_grip, a.hold_s,
                               a.grasp_hold_ratio)
             if have_left and a.grasp_pick == "derived" else row.get("grasp_event_t"))
    mvL = None
    if have_left:
        mvL, _ = moving(left["pos"], left["t"], a.move_hi, a.move_lo,
                        a.smooth_s, a.dwell_s)

    # Both jaw events are the moment the gripper STARTS moving. The sticking
    # close is only the anchor to walk back from; on its own it reports the
    # jaw already shut, which is the end of the gesture, not the decision.
    tg = stuck
    if stuck is not None and have_left:
        tg = closing_start(left, stuck, a.close_grip, a.close_lead_s,
                           a.cutter_smooth_s, a.open_max_s)
    t_open, open_from = (grasp_open(left, tg, a.open_grip, a.open_lead_s,
                                a.cutter_smooth_s)
                         if have_left else (None, None))
    cut_from = (cutter_opens(right, tg, a.cutter_open_gain, a.cutter_smooth_s)
                if right is not None and tg is not None else None)
    # The cut is searched from the GRASP, not from the cutter's opening. Tying it
    # to that opening cost 34 of the reviewed cuts outright: where the cutter's
    # grip never rises the 10 points `cutter_opens` wants -- on 112042 the whole
    # channel spans 32 to 46 -- there was no `cut_approach` to search after, so
    # the cut vanished with it even though the insertion advance is plain.
    tc = None
    if right is not None and tg is not None and a.cut == "derive":
        tc = cut_deepest(right, tg, a.cut_lead_s, a.cutter_smooth_s)
        if tc is not None and tc <= tg:
            tc = None
    if tc is not None and cut_from is not None and cut_from >= tc:
        cut_from = None                   # the opening is not before the cut


    labels = np.full(n, "preparing", object)
    pinned = np.zeros(n, bool)
    marks: dict = {}

    if tg is not None:
        if open_from is not None and open_from < tg:
            labels[(times >= open_from) & (times < tg)] = "grasp_approach"
        limit = min(cut_from if cut_from is not None else times[-1], times[-1])
        stop = (lift_end(left, mvL, tg, limit, a.stationary_s, a.min_displacement_mm)
                if mvL is not None else None)
        labels[times >= tg] = "lift"
        pinned |= times >= tg
        # The specimen stays held once it is raised, so holding is not a phase of
        # its own; the stretch that is actually still moving is kept as metadata.
        marks["lift_interval_t"] = (None if stop is None or stop <= tg
                                    else [float(tg), float(stop)])
        marks["close_end_t"] = (float(close_end(left, tg, a.min_close_s,
                                                a.max_close_s, a.settle_s))
                                if left is not None else None)
        if cut_from is not None and cut_from > tg:
            labels[times >= cut_from] = "cut_approach"
            pinned |= times >= cut_from
        marks["cut_approach_t"] = None if cut_from is None else float(cut_from)
    if tc is not None:
        labels[times >= tc] = "post_cut_retract"
        pinned |= times >= tc

    if a.one_way:
        monotone = one_way(labels, pinned)
        if monotone is None:
            marks["one_way"] = False
        else:
            labels = monotone

    # An event IS a phase boundary, so it is read back off the labels rather
    # than reported alongside them. Detection times can be clipped by the one-way
    # pass, or land outside the clip, or -- as when the jaw was already open at
    # the first frame -- be missing while the boundary they define is plainly
    # there. Any of those left an episode with a `grasp_approach` and no
    # `grasp_open`. Taking both from the same place makes that impossible: if the
    # phase is in the episode, so is its event, on the same frame.
    starts = {}
    for i, step in enumerate(labels):
        if step not in starts:
            starts[step] = i
    marks["events"] = {name: starts.get(phase)
                       for name, phase in EVENT_BOUNDARY.items()}
    marks["event_t"] = {name: None if f is None else float(times[f])
                        for name, f in marks["events"].items()}
    marks["detected_t"] = dict(grasp_open=t_open, grasp_close=tg, cut=tc)
    marks["grasp_stuck_t"] = stuck          # where the jaw finished closing

    covered = left is not None and len(left["t"]) >= 5
    marks["uncovered_frames"] = int(np.count_nonzero(
        (times < left["t"][0]) | (times > left["t"][-1]))) if covered else n
    return labels, marks


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smooth-s", type=float, default=0.25)
    p.add_argument("--move-hi", type=float, default=5.0,
                   help="mm/s above which a tool starts counting as moving")
    p.add_argument("--move-lo", type=float, default=3.0,
                   help="mm/s below which it stops (noise floor is ~2)")
    p.add_argument("--dwell-s", type=float, default=0.15)
    p.add_argument("--settle-s", type=float, default=0.2,
                   help="grip must stop falling this long to end grasp_close")
    p.add_argument("--min-close-s", type=float, default=0.25)
    p.add_argument("--max-close-s", type=float, default=1.2)
    p.add_argument("--stationary-s", type=float, default=0.5)
    p.add_argument("--min-displacement-mm", type=float, default=2.0)
    p.add_argument("--closed-grip", type=float, default=25.0,
                   help="grip %% at or below which a jaw counts as shut")
    p.add_argument("--hold-s", type=float, default=0.4,
                   help="a close must stay shut this long to count at all")
    p.add_argument("--grasp-pick", choices=("derived", "v1"), default="derived",
                   help="re-find the grasp, or reuse v1's first sticking close")
    p.add_argument("--grasp-hold-ratio", type=float, default=0.3,
                   help="a close counts once held this fraction of the longest one")
    p.add_argument("--open-grip", type=float, default=30.0,
                   help="grip %% the left jaw rises through as it opens (fitted)")
    p.add_argument("--open-lead-s", type=float, default=0.08,
                   help="the mark sits this far before that crossing (fitted)")
    p.add_argument("--close-grip", type=float, default=35.0,
                   help="grip %% the left jaw falls through as it closes (fitted)")
    p.add_argument("--close-lead-s", type=float, default=0.30,
                   help="the mark sits this far before that crossing (fitted)")
    p.add_argument("--open-max-s", type=float, default=3.0,
                   help="longest run still read as one jaw gesture")
    p.add_argument("--cutter-smooth-s", type=float, default=0.15,
                   help="smoothing for the cutter grip; its rises are small")
    p.add_argument("--cutter-open-gain", type=float, default=10.0,
                   help="grip points a rise must gain to be the cutter opening")
    p.add_argument("--cut", choices=("derive", "manual"), default="derive",
                   help="derive the cut from the cutter's advance, or leave it blank")
    p.add_argument("--cut-lead-s", type=float, default=0.33,
                   help="the mark sits this far before the deepest advance (fitted)")
    p.add_argument("--free-flow", dest="one_way", action="store_false",
                   help="allow labels to run backwards along ORDER (default: not)")
    return p


def tuning_defaults() -> dict:
    """Every knob and its default, read off the parser so the two cannot drift."""
    return {action.dest: action.default for action in build_parser()._actions
            if action.default is not None and action.dest not in
            ("help", "root", "src", "out")}


def main() -> int:
    a = build_parser().parse_args()

    out, seconds, episodes, found = [], Counter(), Counter(), Counter()
    lifted = uncovered = boardless = 0
    for line in a.src.read_text().splitlines():
        row = json.loads(line)
        left = read_board(a.root, "4_left_gripper", row["episode"])
        right = read_board(a.root, "5_right_cutter", row["episode"])
        boardless += left is None or right is None
        labels, marks = label_episode(row, left, right, a)
        row["steps"] = runs(labels, np.linspace(row["steps"][0]["t0"],
                                                row["steps"][-1]["t1"],
                                                int(row["frames"])))
        row["label_version"] = 3
        row.update(marks)
        row["grounding"] = {
            "phases": " < ".join(ORDER),
            "events": "instants, not phases: " + ", ".join(EVENTS),
            "grasp_open": "start of the rise that carries the left grip open",
            "grasp_open / grasp_close": "where the gripper starts moving",
            "grasp_pick": a.grasp_pick,
            "grasp_approach": "grasp_open -> grasp_close",
            "lift": "grasp_close onward; lift_interval_t marks the moving part",
            "cut_approach": "starts when the cutter starts opening its jaw",
            "motion_signal": "MCU/4_left_gripper/rcm_position, 3-D speed",
            "one_way": ("labels never move backwards along " + " < ".join(ORDER)
                        if a.one_way else False),
            "smooth_s": a.smooth_s, "move_hi_mm_s": a.move_hi,
            "move_lo_mm_s": a.move_lo, "dwell_s": a.dwell_s,
            "open_grip": a.open_grip, "open_lead_s": a.open_lead_s,
            "close_grip": a.close_grip, "close_lead_s": a.close_lead_s,
            "open_max_s": a.open_max_s,
            "cutter_open_gain": a.cutter_open_gain,
            "cut_lead_s": a.cut_lead_s,
            "cutter_smooth_s": a.cutter_smooth_s, "cut": a.cut,
            "stationary_s": a.stationary_s,
            "min_displacement_mm": a.min_displacement_mm,
        }
        for s in row["steps"]:
            seconds[s["step"]] += s["t1"] - s["t0"]
        for step in {s["step"] for s in row["steps"]}:
            episodes[step] += 1
        lifted += row.get("lift_interval_t") is not None
        uncovered += row.get("uncovered_frames", 0)
        for name, frame in row["events"].items():
            found[name] += frame is not None
        out.append(row)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(r) + "\n" for r in out))

    total = sum(seconds.values()) or 1.0
    print(f"{len(out)} episodes -> {a.out}")
    print(f"{lifted} episodes with a lift; {uncovered} frames outside MCU coverage\n")
    print(f"{'phase':<18}{'seconds':>9}{'share':>8}{'episodes':>10}")
    for step, secs in seconds.most_common():
        print(f"{step:<18}{secs:>9.0f}{100 * secs / total:>7.1f}%{episodes[step]:>10}")
    print(f"\n{'event':<18}{'episodes':>10}{'missing':>9}")
    for name in EVENTS:
        print(f"{name:<18}{found[name]:>10}{len(out) - found[name]:>9}")
    if boardless:
        print(f"\n{boardless} episode(s) have no MCU file for one of the boards, so "
              f"they can carry no events at all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
