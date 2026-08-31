#!/usr/bin/env python3
"""Decide which 260830 episodes the labelling may use, and record why.

The session report gives the criteria for its exclusions but not the episode
ids, so this reconstructs them rather than transcribing a list -- which also
means the same rules can be re-run when the recording is re-fetched. The
reconstruction reproduces the report exactly: 3 out-of-abdomen, 7
rabbit-preparation, 11 UWB and 67 quality failures, the last split 42/24/1 the
way the report splits them.

Two of the criteria are ours rather than the report's:

    grip      the report counts a dead grip channel on `board-10` only (145
              episodes). Every boundary but the cut is read off a jaw, and the
              two jaws are on different boards, so what matters here is a dead
              channel on EITHER arm.

    cautery   the report counts the 47 episodes with no pedal activation but
              keeps them. `appendix_cut` is read from that pedal, so an episode
              without one cannot carry the phase.

A dead grip channel is not automatically an exclusion. The jaw is still visible
in the clip, so the boundary can be marked by hand -- `hand_label` names the
episodes where that is possible and which boundary each one needs. Only the
ones with no usable video are actually lost.

Every stream is matched to an episode by TIME, never by filename: the MCU,
camera and pedal recorders each name their files from their own clock and those
clocks disagree by a second, so 68 of the 1012 episodes have no
identically-named clip or pedal file. See `session_260830.match_stem`.

    python3 build_exclusions_260830.py --root <session> \
        --out data/step_labels/260830_excluded.json
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import h5py
import numpy as np

import session_260830 as S

# The three episodes recorded outside the abdomen while a capture path was
# being tested. The report says they were deleted; the archive we were given
# predates that, so they are still on disk and have to be dropped here.
OUTSIDE = {"20260830_163143", "20260830_163158", "20260830_163617"}

# Over 60 s each, and the report identifies them as rabbit preparation rather
# than surgery. There is a clean gap between these and the next longest (43 s).
RABBIT_PREP = {"20260830_133550", "20260830_153043", "20260830_145956",
               "20260830_175450", "20260830_193917", "20260830_171445",
               "20260830_171837"}

UWB_FROM, UWB_TO = "211000", "211200"      # S11, collected for UWB research
MAX_FUSED_LOSS = 3.0                       # per cent, the report's threshold
MIN_VIDEO_COVERAGE = 0.9                   # of the episode's own MCU span


def fused_loss(session_json: Path) -> tuple[float, bool]:
    """Worst FUSED packet loss across the episode's boards, and whether a file
    is unreadable or empty.

    Loss is queue overflow, not corruption: the board drops whole packets when
    its send queue backs up, so what survives is exact. That is why 3 % is
    tolerable at all.
    """
    try:
        s = json.loads(session_json.read_text())
    except (OSError, ValueError):
        return 0.0, True
    worst, broken = 0.0, False
    for dev in s.get("devices", []):
        rec, gaps = dev.get("records") or {}, dev.get("seq_gaps") or {}
        got, lost = rec.get("FUSED", 0), gaps.get("FUSED", 0)
        f = session_json.parent / (dev.get("file") or "")
        if not f.exists() or f.stat().st_size < 2048 or got + lost == 0:
            broken = True
            continue
        worst = max(worst, 100.0 * lost / (got + lost))
    return worst, broken


def video_coverage(root: Path, episode: str, span: tuple[float, float],
                   index: list) -> float:
    """Fraction of the episode's MCU span the clip actually covers."""
    cam = S.read_camera(root, episode, index)
    if cam is None or span[1] <= span[0]:
        return 0.0
    a, b = span
    return max(0.0, min(b, cam["t"][-1]) - max(a, cam["t"][0])) / (b - a)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, default=S.EXCLUDED_JSON)
    p.add_argument("--boards", type=Path, default=S.BOARDS_JSON)
    p.add_argument("--with-grip-dead", action="store_true",
                   help="keep the dead-jaw episodes in the review set instead of "
                        "deferring them to their own pass")
    a = p.parse_args()

    sections = S.load_boards(a.boards)
    cam_index, en_index = S.camera_index(a.root), S.energy_index(a.root)
    eps = S.episodes(a.root)

    uwb, quality, no_cautery = set(), set(), set()
    hand: dict[str, list[str]] = {}
    grip_lost: dict[str, str] = {}
    for ep in eps:
        d = a.root / "MCU" / f"episode_{ep}"
        if UWB_FROM <= ep.split("_")[-1] <= UWB_TO:
            uwb.add(ep)
        loss, broken = fused_loss(d / "session.json")
        if broken or loss > MAX_FUSED_LOSS:
            quality.add(ep)
        if S.read_cut(a.root, ep, en_index) is None:
            no_cautery.add(ep)

    already = OUTSIDE | RABBIT_PREP | uwb | quality | no_cautery
    for ep in eps:
        if ep in already:
            continue
        boards = {arm: S.read_board(a.root, arm, ep, sections) for arm in S.ARMS}
        dead = [arm for arm, b in boards.items() if S.dead_grip(b)]
        if not dead:
            continue
        span = [(b["t"][0], b["t"][-1]) for b in boards.values() if b is not None]
        if not span:
            grip_lost[ep] = "no board"
            continue
        short = any(b is not None and len(b["grip"]) < 30 for b in boards.values())
        cov = video_coverage(a.root, ep, (min(x[0] for x in span),
                                          max(x[1] for x in span)), cam_index)
        if short:
            grip_lost[ep] = "mcu samples too short to review against"
        elif cov < MIN_VIDEO_COVERAGE:
            grip_lost[ep] = f"video covers {cov * 100:.0f}% of the episode"
        else:
            hand[ep] = sorted({"boundary_1_lift" if arm == "grasper"
                               else "boundary_2_cut_approach" for arm in dead})

    excl = dict(outside_abdomen=sorted(OUTSIDE & set(eps)),
                rabbit_prep=sorted(RABBIT_PREP & set(eps)),
                uwb=sorted(uwb), quality=sorted(quality),
                no_cautery=sorted(no_cautery), grip_unrecoverable=sorted(grip_lost))
    # A dead jaw channel is held back from the main review rather than mixed
    # into it. Those episodes need a boundary invented from the video alone,
    # which is a different job from checking a boundary the channels already
    # placed -- different pace, different failure mode, and a reviewer who does
    # both in one pass applies the looser standard to all of it. They are still
    # named in `hand_label`, so the separate pass has its list.
    if not a.with_grip_dead:
        excl["grip_dead_deferred"] = sorted(hand)
    dropped = {e for v in excl.values() for e in v}
    usable = sorted(set(eps) - dropped)
    out = dict(session="260830", total=len(eps), criteria=dict(
        max_fused_loss_pct=MAX_FUSED_LOSS, min_video_coverage=MIN_VIDEO_COVERAGE,
        stream_match="nearest stem within 3 s (recorder clocks differ)",
        grip_dead="deferred to a separate pass" if not a.with_grip_dead
                  else "included, to be marked by eye"),
        exclude=excl, grip_unrecoverable_why=grip_lost,
        hand_label=hand, usable=usable)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))

    print(f"{'':28s}{'count':>7}")
    print(f"{'recorded':28s}{len(eps):7d}")
    for k, v in excl.items():
        print(f"{'  - ' + k:28s}{len(v):7d}")
    print(f"{'usable':28s}{len(usable):7d}")
    c = collections.Counter(tuple(v) for v in hand.values())
    where = "in this set" if a.with_grip_dead else "deferred, listed in hand_label"
    print(f"{'  dead jaw, ' + where:28s}{len(hand):7d}")
    for k, n in sorted(c.items()):
        print(f"{'      ' + '+'.join(k):28s}{n:7d}")
    print(f"\n-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
