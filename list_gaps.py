#!/usr/bin/env python3
"""List the episodes whose derived labels are missing an event, and why.

An event is the frame a phase begins on, so a missing event means a missing
phase. Three things cause it, and only one of them is worth a reviewer's time:

    no MCU file      one of the two boards was never recorded. Nothing to
                     review -- there is no channel to read and no signal in
                     the video that would put a frame on it.
    not in the clip  the channel is there and the jaw simply never does it:
                     the grasper never opens, or the cutter never advances.
                     Usually an episode where the procedure did not happen.
    missed           the channel shows the moment and the rule did not find
                     it. THIS is the list to work through.

Writes `<labels>`-adjacent `260712_gaps.json` and prints the same thing, so the
UI and a person reading a terminal see one set of names.

    python3 list_gaps.py --root <session> --labels data/step_labels/260712_step_labels_v3.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from label_steps_v3 import EVENTS, EVENT_BOUNDARY, read_board

REASONS = ("no MCU file", "not in the clip", "missed")


def classify(row: dict, event: str, root: Path, reviewed: set[str]) -> str | None:
    """Why is `event` missing from this episode? None if it is not missing."""
    if row["events"].get(event) is not None:
        return None
    boards = row.get("boards") or {}
    if not (boards.get("left") and boards.get("right")):
        return "no MCU file"
    # The reviewer put a frame on it, so the moment is visible: the rule missed.
    if row["episode"] in reviewed:
        return "missed"
    board = "5_right_cutter" if event == "cut" else "4_left_gripper"
    channel = "dist" if event == "cut" else "grip"
    b = read_board(root, board, row["episode"])
    if b is None:
        return "no MCU file"
    span = float(b[channel].max() - b[channel].min())
    return "not in the clip" if span < (5.0 if event == "cut" else 15.0) else "missed"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--manual", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()

    rows = [json.loads(l) for l in a.labels.read_text().splitlines() if l.strip()]
    reviewed: dict[str, set[str]] = {e: set() for e in EVENTS}
    if a.manual and a.manual.exists():
        for entry in json.loads(a.manual.read_text()):
            if not entry.get("reviewed") or entry.get("excluded"):
                continue
            for event in EVENTS:
                if entry.get("events", {}).get(event) is not None:
                    reviewed[event].add(entry["episode"])

    gaps: dict[str, dict[str, list[str]]] = {
        e: {r: [] for r in REASONS} for e in EVENTS}
    for row in rows:
        for event in EVENTS:
            why = classify(row, event, a.root, reviewed[event])
            if why:
                gaps[event][why].append(row["episode"])

    print(f"{'event':14s}{'missing':>9}" + "".join(f"{r:>18}" for r in REASONS))
    for event in EVENTS:
        counts = {r: len(gaps[event][r]) for r in REASONS}
        print(f"{event:14s}{sum(counts.values()):>9}"
              + "".join(f"{counts[r]:>18}" for r in REASONS))

    worth = sorted({ep for e in EVENTS for ep in gaps[e]["missed"]})
    print(f"\nWORTH REVIEWING -- {len(worth)} episode(s) where the channel shows the "
          f"moment and the rule missed it:\n")
    for episode in worth:
        which = [f"{e} ({EVENT_BOUNDARY[e]})"
                 for e in EVENTS if episode in gaps[e]["missed"]]
        print(f"    {episode}   {', '.join(which)}")

    blocked = sorted({ep for e in EVENTS for ep in gaps[e]["no MCU file"]})
    print(f"\nNOT REVIEWABLE -- {len(blocked)} episode(s) with no MCU recording for "
          f"one of the boards.\nThere is no channel to read, so exclude them rather "
          f"than label them:\n")
    print("    " + "  ".join(blocked[:12])
          + (f"  ... and {len(blocked) - 12} more" if len(blocked) > 12 else ""))

    out = a.out or a.labels.parent / f"{rows[0]['session']}_gaps.json"
    out.write_text(json.dumps(
        dict(worth_reviewing=worth, not_reviewable=blocked,
             by_event={e: gaps[e] for e in EVENTS}), indent=1) + "\n")
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
