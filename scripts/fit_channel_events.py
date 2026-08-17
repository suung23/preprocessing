#!/usr/bin/env python3
"""Fit the channel detector to the reviewed labels, and score it on holdout.

    python scripts/fit_channel_events.py --mcu /home/rosota/MCU

The reviewed set is small -- 55 episodes, of which 32 carry a full grasp and
cut -- so a search over thresholds will happily memorise it. Every number this
prints under HOLDOUT comes from episodes the search never saw, split by a hash
of the episode name so that the split does not move when more reviews arrive.

Scored per boundary, because they fail differently: an event the detector never
proposes and an event it proposes in the wrong place are both wrong, and only
the second one shows up in a mean error.
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from rosota_preprocess.channel_events import (  # noqa: E402
    LEFT_BOARD, RIGHT_BOARD, Params, detect, load_channels,
)
from rosota_preprocess.manual_labels import load_reviewed, split  # noqa: E402

EVENTS = ("grasp_open", "grasp_close", "cut", "cut_approach")


def truth(reviewed):
    """What the reviewer said, in unix time."""
    out = {}
    for name in ("grasp_open", "grasp_close", "cut"):
        out[name] = reviewed.event_time(name)
    out["cut_approach"] = reviewed.mark_time("cut_approach")
    return out


def score(rows, tol_s=0.5):
    """Per-event agreement. rows: list of (truth, detected) dict pairs."""
    table = {}
    for name in EVENTS:
        errs, missed, invented, absent = [], 0, 0, 0
        for t, d in rows:
            have_t, have_d = t.get(name) is not None, d.get(name) is not None
            if not have_t and not have_d:
                absent += 1
            elif have_t and not have_d:
                missed += 1
            elif have_d and not have_t:
                invented += 1
            else:
                errs.append(d[name] - t[name])
        e = np.asarray(errs)
        table[name] = {
            "matched": len(e),
            "missed": missed,
            "invented": invented,
            "agreed_absent": absent,
            "bias_s": round(float(np.median(e)), 3) if len(e) else None,
            "abs_median_s": round(float(np.median(np.abs(e))), 3) if len(e) else None,
            "abs_p90_s": round(float(np.percentile(np.abs(e), 90)), 3) if len(e) else None,
            "within_tol": round(float(np.mean(np.abs(e) <= tol_s)), 3) if len(e) else None,
        }
    return table


def objective(table):
    """One number to search on: events found, and found close.

    Recall first. A boundary the detector declines to place cannot be corrected
    downstream, while one placed 300 ms out can.
    """
    total = 0.0
    for name in EVENTS:
        s = table[name]
        n = s["matched"] + s["missed"]
        if not n:
            continue
        recall = s["matched"] / n
        close = s["within_tol"] or 0.0
        total += recall + close - 0.25 * (s["invented"] / max(n, 1))
    return total


def evaluate(reviewed, channels, p, tol_s):
    rows = []
    for r in reviewed:
        left, right = channels[r.episode]
        if left is None:
            continue
        rows.append((truth(r), detect(left, right, p).as_dict()))
    return score(rows, tol_s), len(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mcu", default="/home/rosota/MCU")
    ap.add_argument("--manual", default="data/step_labels/260712_manual.json")
    ap.add_argument("--steps", default="data/step_labels/260712_step_labels_v3.jsonl")
    ap.add_argument("--tol", type=float, default=0.5, help="seconds counted as agreement")
    ap.add_argument("--holdout", type=float, default=0.4)
    ap.add_argument("--out", default="", help="write the fitted params here as JSON")
    args = ap.parse_args()

    reviewed = load_reviewed(args.manual, args.steps)
    channels = {}
    for r in reviewed:
        channels[r.episode] = (load_channels(args.mcu, r.episode, LEFT_BOARD),
                               load_channels(args.mcu, r.episode, RIGHT_BOARD))
    have = sum(1 for v in channels.values() if v[0] is not None)
    fit, test = split(reviewed, holdout=args.holdout)
    print(f"reviewed {len(reviewed)} episodes, channels for {have}; "
          f"fit on {len(fit)}, holdout {len(test)}")

    grid = {
        "smooth_s": [0.1, 0.25],
        "open_rate": [10.0, 20.0, 40.0],
        "close_rate": [15.0, 25.0, 40.0],
        "hold_s": [0.1, 0.15],
        "open_amplitude": [8.0, 12.0, 20.0],
        "cut_bias_s": [0.0, 0.15, 0.26],
        "approach_rate_mm_s": [0.3, 0.5, 1.0],
        "approach_hold_s": [0.3, 0.4, 0.6],
    }
    keys = list(grid)
    best, best_p = -1e9, Params()
    for combo in itertools.product(*(grid[k] for k in keys)):
        p = Params(**dict(zip(keys, combo)))
        table, _ = evaluate(fit, channels, p, args.tol)
        s = objective(table)
        if s > best:
            best, best_p = s, p

    print(f"\nbest on the fitting set (objective {best:.3f}):")
    for k, v in sorted(best_p.__dict__.items()):
        print(f"  {k:20s} {v}")

    for label, subset in (("FIT", fit), ("HOLDOUT", test)):
        table, n = evaluate(subset, channels, best_p, args.tol)
        print(f"\n== {label}  ({n} episodes, agreement = within {args.tol:.2f} s)")
        print(f"   {'event':14s} {'matched':>7s} {'missed':>6s} {'invented':>8s} "
              f"{'bias':>7s} {'|err| med':>9s} {'p90':>6s} {'within':>6s}")
        for name in EVENTS:
            s = table[name]
            fmt = lambda v, w, d=2: (f"{v:{w}.{d}f}" if isinstance(v, float) else f"{'-':>{w}}")
            print(f"   {name:14s} {s['matched']:7d} {s['missed']:6d} {s['invented']:8d} "
                  f"{fmt(s['bias_s'],7)} {fmt(s['abs_median_s'],9)} {fmt(s['abs_p90_s'],6)} "
                  f"{fmt(s['within_tol'],6)}")

    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(best_p.__dict__, indent=2, sort_keys=True) + "\n")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
