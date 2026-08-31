#!/usr/bin/env python3
"""Four surgical phases for the 260830 in-vivo session, from the channels.

    grasper_approach -> appendix_lift -> cut_approach -> appendix_cut
                     (1)              (2)             (3)

Three boundaries, no events. Each one is an instant a tool starts moving, read
off a measured channel:

    boundary  starts             channel                 rule
    (1)       appendix_lift      grasper grip            last fall through
                                                         --close-grip, less a
                                                         fitted lead
    (2)       cut_approach       cutter grip             first rise of
                                                         --cutter-open-gain
    (3)       appendix_cut       Energy `event/`         the pedal's first ON

What is different from 260712's five-phase labelling, and why
------------------------------------------------------------
`preparing` is gone and `grasper_approach` starts at frame 0. That absorbs the
pre-grasp stretch instead of naming it, which removes the whole `grasp_open`
detection along with its three constants -- and with it the boundary that went
missing most often, because 88 of 260712's episodes were already recording with
the jaw open and had no opening to find.

Events are gone. In 260712 each event WAS the frame its phase began on, kept as
a separate field so the two could be checked against each other; with only
phases to write there is nothing to keep in step, so the boundary is the whole
record.

The cut is no longer inferred. 260712 took it from the cutter's deepest advance
and the data README said plainly that this "is not proof of a cut". 260830
records the electrocautery pedal at 100 Hz with its debounce already corrected,
and 932 of 1013 episodes carry exactly one activation. Reading it removes
`--cut-lead-s` and the extremum search together.

Nothing here reads `rcm_position`. 260712 used the 3-D tool speed only to split
`lift_interval_t` out of the lift, which four phases do not need. That matters
more than it looks: the l1x boards emit a corrupt quaternion on 0.056-0.065% of
samples, and because `rcm_position` is rebuilt through a normalisation it comes
back with unit norm and a 180-degree jump rather than an obvious defect. The
mask is still required in `to_lerobot`, which does read the pose -- it is only
this labeller that no longer has to care.

    python3 label_steps_260830.py \
        --root /data/rabbit_data/surgilogger_collected_data_260830_rabbit \
        --out  data/step_labels/260830_step_labels.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_steps_v3 import (                                            # noqa: E402
    closing_start, cutter_opens, grasp_close_event, one_way, runs,
)
import session_260830 as S                                              # noqa: E402

# The one-way order. A run may stop early -- an episode can end before the cut
# -- but it may never go back: the procedure does not un-grasp into an approach.
ORDER = ("grasper_approach", "appendix_lift", "cut_approach", "appendix_cut")
RANK = {step: i for i, step in enumerate(ORDER)}

# There are none. Both consumers (`manual_labels.py`, `label_ui.py`) read these
# names off whichever taxonomy module they were pointed at, and an empty pair
# turns every event code path into a no-op rather than a special case.
EVENTS: tuple[str, ...] = ()
EVENT_BOUNDARY: dict[str, str] = {}

# Which arm each boundary is read from. `manual_labels.derive` passes these
# through to `read_board`, so the two taxonomies can disagree about arm naming
# without either one hard-coding the other's.
LEFT_KEY, RIGHT_KEY = "grasper", "cutter"

# Warm at the grasp, cool at the cut, so the eye reads the handover.
COLORS = {"grasper_approach": "#3b82f6", "appendix_lift": "#f59e0b",
          "cut_approach": "#06b6d4", "appendix_cut": "#f43f5e"}
EVENT_COLORS: dict[str, str] = {}

# What `tune` may search. Boundary 3 has no constants at all -- it is the pedal
# -- so everything here moves boundary 1 or boundary 2 and nothing else.
#
# The ranges are wider than 260712's because these values were fitted on ex-vivo
# tissue with another sensor and another operator, so the honest prior is that
# the old default is a starting point rather than a centre. `cutter_open_gain`
# is widest: it is the constant 260712 already had to invent to escape a level
# crossing, and this session's board-11 tops out at grip 78.
TUNE_GRID = {
    "close_grip":       [20.0, 25.0, 30.0, 35.0, 40.0, 50.0],
    "close_lead_s":     [0.0, 0.10, 0.20, 0.30, 0.45],
    "closed_grip":      [10.0, 15.0, 20.0, 25.0, 30.0],
    "open_grip":        [20.0, 30.0, 40.0, 55.0],
    "grasp_hold_ratio": [0.2, 0.3, 0.4, 0.5],
    "hold_s":           [0.2, 0.4, 0.6],
    "cutter_open_gain": [4.0, 6.0, 8.0, 10.0, 14.0, 20.0],
    "cutter_smooth_s":  [0.10, 0.15, 0.25],
}

# Which boundary each knob moves, so the panel can group them and a search can
# be aimed at the boundary that is actually wrong.
KNOB_BOUNDARY = {
    "close_grip": "appendix_lift", "close_lead_s": "appendix_lift",
    "closed_grip": "appendix_lift", "open_grip": "appendix_lift",
    "grasp_hold_ratio": "appendix_lift", "hold_s": "appendix_lift",
    "cutter_open_gain": "cut_approach", "cutter_smooth_s": "cut_approach",
}


def read_board(root, arm: str, episode: str):
    """Boundary channels for one arm, resolving the board from the section map."""
    return S.read_board(root, arm, episode)


# 1920x1080 H.264 High / yuv420p, which every browser plays as recorded. The
# proxy pass exists for 260712's 4K 10-bit HEVC; running it here would transcode
# 882 clips to produce files no better than the originals.
NEEDS_PROXY = False


def clip_path(root, episode: str, row: dict | None = None):
    """The clip for `episode`, which is usually NOT named after it.

    The labeller already resolved this and wrote it as `clip`; falling back to a
    fresh time match keeps the UI working on a row that predates that field.
    """
    stem = (row or {}).get("clip") or S.camera_stem(root, episode)
    return root / "Camera" / f"episode_cam2_{stem or episode}.mp4"


def derive_row(root, row: dict) -> dict:
    """Put the clip's real per-frame stamps back on the row.

    `label_episode` places a boundary by comparing a channel time against the
    frame times, and the stored row only keeps each run's first and last stamp.
    Interpolating between those is close but not exact -- the camera's frame
    interval ranges 21 to 46 ms around a 33.6 ms median -- and a re-derivation
    that disagrees with the labeller by a frame would be scored as if the
    constants had moved. So the stamps are read back rather than reconstructed.
    """
    cam = S.read_camera(root, row["episode"])
    return dict(row, times=cam["t"]) if cam is not None else row


def label_episode(row: dict, left: dict | None, right: dict | None,
                  a: argparse.Namespace) -> tuple[np.ndarray, dict]:
    """Per-frame phase over the endoscope timeline, and what it rests on.

    `row` carries the frame count and the clip's first and last unix times;
    `left`/`right` are the grasper and cutter channels. Any of the three
    boundaries may be absent, and an absent boundary truncates the episode
    rather than inventing the phases after it.
    """
    n = int(row["frames"])
    times = np.asarray(row["times"], float) if "times" in row else np.linspace(
        row["steps"][0]["t0"], row["steps"][-1]["t1"], n)

    marks: dict = {}
    have_left = left is not None and len(left["t"]) >= 5 and float(np.std(left["grip"])) >= 2.0
    have_right = right is not None and len(right["t"]) >= 5

    # (1) The grasper's close. `grasp_close_event` finds WHICH close is the
    # grasp -- the earliest one held at least --grasp-hold-ratio as long as the
    # longest in the same episode, because neither "first" nor "longest" alone
    # reproduces a reviewer. `closing_start` then walks that back to where the
    # jaw began to fall, which is the instant the decision was taken.
    stuck = (grasp_close_event(left, a.closed_grip, a.open_grip, a.hold_s,
                               a.grasp_hold_ratio) if have_left else None)
    t_lift = None
    if stuck is not None:
        t_lift = closing_start(left, stuck, a.close_grip, a.close_lead_s,
                               a.cutter_smooth_s, a.open_max_s)

    # (2) The cutter's opening. It cannot use a level crossing: on 260712 the
    # cutter's grip wandered across any fixed line, and 260830's board-11 tops
    # out at 78 with a p95 of 61.7, so the rise is taken on its own size.
    #
    # The search starts at the grasp when there is one, but does NOT require
    # it. Tying the two together cost 260712 thirty-four cuts outright, and the
    # same trap is worse here: the grasper's channel is dead in 139 episodes, so
    # insisting on (1) first would throw away a cutter opening that is plainly
    # in the channel.
    t_cut_approach = None
    if have_right:
        t_cut_approach = cutter_opens(right, t_lift if t_lift is not None else times[0],
                                      a.cutter_open_gain, a.cutter_smooth_s)

    # (3) The cut. Measured, not derived.
    t_cut = row.get("cut_t")
    if t_cut is not None and t_lift is not None and t_cut <= t_lift:
        t_cut = None                      # a pedal press before the grasp is not this cut
    if t_cut is not None and t_cut_approach is not None and t_cut <= t_cut_approach:
        t_cut_approach = None             # the cutter's opening is not after the cut

    labels = np.full(n, "grasper_approach", object)
    pinned = np.zeros(n, bool)
    for when, phase in ((t_lift, "appendix_lift"),
                        (t_cut_approach, "cut_approach"),
                        (t_cut, "appendix_cut")):
        if when is None:
            continue
        sel = times >= when
        if not sel.any():
            continue                      # the boundary falls past the last frame
        labels[sel] = phase
        pinned |= sel

    if a.one_way:
        monotone = one_way(labels, pinned, ORDER)
        if monotone is None:
            marks["one_way"] = False
        else:
            labels = monotone

    marks["detected_t"] = dict(appendix_lift=t_lift, cut_approach=t_cut_approach,
                               appendix_cut=t_cut)
    marks["grasp_stuck_t"] = stuck
    marks["grip_dead"] = dict(grasper=not have_left,
                              cutter=not have_right or S.dead_grip(right))
    covered = have_left or have_right
    ref = left if have_left else right
    marks["uncovered_frames"] = int(np.count_nonzero(
        (times < ref["t"][0]) | (times > ref["t"][-1]))) if covered else n
    return labels, marks


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--boards", type=Path, default=S.BOARDS_JSON)
    p.add_argument("--excluded", type=Path, default=S.EXCLUDED_JSON)
    p.add_argument("--all", action="store_true",
                   help="label every recorded episode, not only the usable ones")
    # Carried over from 260712 and NOT yet refitted on this session; see
    # `manual_labels.py tune`. The grip scale is nominally the same 0-100, but
    # the sensor, the tissue and the operator are all different.
    p.add_argument("--closed-grip", type=float, default=25.0,
                   help="grip %% at or below which a jaw counts as shut")
    p.add_argument("--open-grip", type=float, default=30.0,
                   help="grip %% a jaw must have reached for a close to be a grasp")
    p.add_argument("--hold-s", type=float, default=0.4,
                   help="a close must stay shut this long to count at all")
    p.add_argument("--grasp-hold-ratio", type=float, default=0.3,
                   help="a close counts once held this fraction of the longest one")
    p.add_argument("--close-grip", type=float, default=35.0,
                   help="grip %% the grasper falls through as it closes (refit me)")
    p.add_argument("--close-lead-s", type=float, default=0.30,
                   help="the mark sits this far before that crossing (refit me)")
    p.add_argument("--open-max-s", type=float, default=3.0,
                   help="longest run still read as one jaw gesture")
    p.add_argument("--cutter-smooth-s", type=float, default=0.15,
                   help="smoothing for the cutter grip; its rises are small")
    p.add_argument("--cutter-open-gain", type=float, default=10.0,
                   help="grip points a rise must gain to be the cutter opening")
    p.add_argument("--free-flow", dest="one_way", action="store_false",
                   help="allow labels to run backwards along ORDER (default: not)")
    return p


def tuning_defaults() -> dict:
    """Every knob and its default, read off the parser so the two cannot drift."""
    return {action.dest: action.default for action in build_parser()._actions
            if action.default is not None and action.dest not in
            ("help", "root", "out", "boards", "excluded", "all")}


def main() -> int:
    a = build_parser().parse_args()
    sections = S.load_boards(a.boards)
    excl = S.load_excluded(a.excluded)
    wanted = S.episodes(a.root) if a.all else excl["usable"]
    hand = set(excl.get("hand_label", {}))

    index = S.camera_index(a.root)
    out, seconds, episodes, found = [], Counter(), Counter(), Counter()
    no_camera = no_board = 0
    for ep in wanted:
        cam = S.read_camera(a.root, ep, index)
        if cam is None:
            no_camera += 1
            continue
        left = S.read_board(a.root, "grasper", ep, sections)
        right = S.read_board(a.root, "cutter", ep, sections)
        if left is None and right is None:
            no_board += 1
            continue
        row = dict(session="260830", episode=ep, frames=cam["frames"],
                   fps=cam["fps"], times=cam["t"], cut_t=S.read_cut(a.root, ep))
        labels, marks = label_episode(row, left, right, a)
        steps = runs(labels, cam["t"])
        for s in steps:
            seconds[s["step"]] += s["t1"] - s["t0"]
        for p in set(labels):
            episodes[p] += 1
        for k, v in marks["detected_t"].items():
            found[k] += v is not None
        out.append(dict(session="260830", episode=ep, clip=cam["stem"],
                        frames=cam["frames"],
                        fps=round(cam["fps"], 3), steps=steps,
                        cut_t=row["cut_t"], label_version="260830.1",
                        hand_label=sorted(excl.get("hand_label", {}).get(ep, [])),
                        **{k: v for k, v in marks.items() if k != "detected_t"},
                        detected_t=marks["detected_t"]))

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(r, default=float) + "\n" for r in out))

    total = sum(seconds.values()) or 1.0
    print(f"{len(out)} episode(s) -> {a.out}")
    if no_camera or no_board:
        print(f"  skipped: {no_camera} without a clip, {no_board} without a board")
    print(f"\n{'phase':<20}{'seconds':>10}{'share':>8}{'episodes':>10}")
    for p in ORDER:
        print(f"{p:<20}{seconds[p]:10.0f}{100 * seconds[p] / total:7.1f}%{episodes[p]:10d}")
    print(f"\n{'boundary':<20}{'found':>8}{'missing':>9}")
    for k in ("appendix_lift", "cut_approach", "appendix_cut"):
        print(f"{k:<20}{found[k]:8d}{len(out) - found[k]:9d}")
    if hand:
        got = sum(1 for r in out if r["episode"] in hand)
        print(f"\n{len(hand)} episode(s) have a dead jaw channel. "
              + (f"{got} of them are in this file and their dead boundary is blank "
                 f"until the UI fills it in."
                 if got else
                 "They are deferred to their own pass and are NOT in this file; "
                 "`hand_label` in the exclusion file names them and says which "
                 "boundary each one is missing."))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
