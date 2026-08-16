#!/usr/bin/env python3
"""Label every endoscope frame with the surgical step it belongs to.

Derived from the SurgiTag channels rather than annotated by hand or guessed by
a VLM. The instruments log at 100 Hz on the same clock the camera stamps its
frames with, so what the tools were doing at each frame is recorded, not
inferred:

    grip   jaw openness 0..100 per board (4 = left grasper, 5 = right cutter).
           Measured to hold a clean open->close in 469 of 582 episodes.
    dist   rod insertion depth in mm -- advancing or withdrawing.
    quat   shaft orientation -- moving or parked.

The taxonomy is the one already in use (`VLA/ops/train/phase_label.py`), so
these labels and the VLM's are directly comparable and can be cross-checked
against each other. Two extra steps are split out because the FSM distinguishes
them and they are unambiguous in the channels:

    E  idle          no instrument engaged
    D  reposition    instruments moving, nothing engaged
    B  grasp_retract gripper closed on tissue (and lifting)
    A  cut           cutter closing
    C  expose        gripper holding while the cutter works

    B is split into B.approach / B.close / B.lift, and A into A.approach /
    A.close, because those are the FSM's own states and the split falls out of
    the same signals. Collapse with --coarse for the 5-letter taxonomy.

    python3 tools/label_steps.py --session 260712
    python3 tools/label_steps.py --session 260712 --coarse --review 24

WHAT COMES OUT
    <out>/<session>_steps.jsonl   one row per episode: per-frame step labels
                                  (run-length encoded), plus the channel
                                  evidence each boundary rests on
    <out>/review_<session>.png    a strip per sampled episode, so the labels
                                  can be eyeballed against the video

Runs where the data is. No GPU, no model.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--root", default=os.path.expanduser("~/Datasets"))
ap.add_argument("--session", default="260712")
ap.add_argument("--out", default=os.path.expanduser("~/steps"))
ap.add_argument("--closed", type=float, default=25.0,
                help="grip %% at or below which a jaw counts as closed")
ap.add_argument("--open", type=float, default=55.0,
                help="grip %% above which a jaw counts as open")
ap.add_argument("--move-mm-s", type=float, default=4.0,
                help="insertion rate above which the tool counts as moving")
ap.add_argument("--min-run-s", type=float, default=0.25,
                help="runs shorter than this are absorbed into their neighbour")
ap.add_argument("--coarse", action="store_true",
                help="collapse to the 5-letter taxonomy")
ap.add_argument("--review", type=int, default=16,
                help="episodes to draw into the review sheet (0 = none)")
ap.add_argument("--limit", type=int, default=0)
ARGS = ap.parse_args()

import h5py                                                      # noqa: E402
import cv2                                                       # noqa: E402

ROOT = Path(ARGS.root)
OUT = Path(ARGS.out)
OUT.mkdir(parents=True, exist_ok=True)

# fine label -> coarse letter of the existing taxonomy
COARSE = {"idle": "E", "reposition": "D",
          "grasp_approach": "D", "grasp_close": "B", "lift": "B",
          "hold": "C", "cut_approach": "D", "cut_close": "A",
          "withdraw": "D"}
COLOUR = {"idle": (90, 90, 90), "reposition": (150, 150, 150),
          "grasp_approach": (0, 170, 255), "grasp_close": (0, 90, 255),
          "lift": (60, 200, 80), "hold": (120, 200, 120),
          "cut_approach": (255, 170, 0), "cut_close": (255, 60, 60),
          "withdraw": (170, 120, 200)}


def session_dir():
    for p in ROOT.glob(f"surgilogger_collected_data_{ARGS.session}_*"):
        return p
    raise SystemExit(f"no session {ARGS.session} under {ROOT}")


def layout(sess):
    bm = next((d for d in (sess / "Blackmagic", sess / "blackmagic")
               if d.is_dir()), None)
    cam = bm or next((d for d in (sess / "camera", sess / "Camera")
                      if d.is_dir()), None)
    mcu = next((d for d in (sess / "mcu", sess / "MCU") if d.is_dir()), None)
    boards = {}
    if mcu:
        for d in sorted(mcu.iterdir()):
            if d.is_dir() and d.name and d.name[0] in "45":
                boards[d.name[0]] = d
    return cam, boards, bm is not None


def frame_times(cam_h5, mp4):
    """Per-frame unix times, either stamped or anchored (see
    extract_label_candidates for why the HyperDeck needs the anchor)."""
    with h5py.File(cam_h5, "r") as h:
        if "timestamp" in h:
            ts = np.asarray(h["timestamp"], np.float64)
            fi = (np.asarray(h["frame_index"]) if "frame_index" in h
                  else np.arange(len(ts)))
            if len(ts):
                return np.asarray(fi, int), ts
        t0 = h.attrs.get("start_unix")
        dur = h.attrs.get("duration_sec")
    if t0 is None:
        return None, None
    cap = cv2.VideoCapture(str(mp4))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cap.release()
    if n <= 0 or fps <= 1.0 or (dur and abs(n / fps - float(dur)) > 1.0):
        return None, None
    fi = np.arange(n)
    return fi, float(t0) + fi / fps


def board(bdir, stem):
    f = bdir / f"episode_{stem}.h5"
    if not f.exists():
        return None
    try:
        with h5py.File(f, "r") as h:
            if "grip" not in h or "timestamp" not in h:
                return None
            return dict(t=np.asarray(h["timestamp"], np.float64),
                        grip=np.asarray(h["grip"], np.float32),
                        dist=(np.asarray(h["dist"], np.float32)
                              if "dist" in h else None))
    except Exception:                                   # noqa: BLE001
        return None


def at(b, t):
    """Sample a board's channels at the frame times."""
    if b is None:
        return None, None
    g = np.interp(t, b["t"], b["grip"])
    d = (np.interp(t, b["t"], b["dist"]) if b["dist"] is not None
         else np.zeros_like(g))
    return g, d


def rate(x, t):
    if len(x) < 3:
        return np.zeros_like(x)
    return np.abs(np.gradient(np.asarray(x, float),
                              np.asarray(t, float), edge_order=1))


def sticky_close(t, g, closed, open_, hold_s=0.4):
    """Unix time of the first close that STICKS, or None.

    The same test the event extractor uses, and for the same reason: a jaw
    that is merely SITTING closed carries no information about tissue. Many
    cutter channels sit at 0 for a whole episode -- reading that as "closed on
    the appendix" was what made a first pass label 80 %% of everything a cut.
    An event needs the jaw to have been OPEN first and to stay shut after.
    """
    if len(t) < 5 or float(np.std(g)) < 2.0:
        return None                      # flat channel: no information at all
    shut = g <= closed
    for i in np.flatnonzero(shut[1:] & ~shut[:-1]) + 1:
        if not np.any(g[:i] >= open_):
            continue
        j = np.searchsorted(t, t[i] + hold_s)
        if j > i and np.all(shut[i:min(j, len(shut))]):
            return float(t[i])
    return None


def classify(gL, dL, gR, dR, t, tg, tc):
    """Per-frame step, anchored on the two EVENTS rather than on jaw state.

    `tg` / `tc` are the times the grasper and the cutter actually closed on
    something (None if they never did). Everything else is positioned relative
    to them, which is exactly how the FSM is ordered:

        ... approach ... GRASP ... lift/hold ... cut approach ... CUT ... out

    Reading state instead of events is what collapsed the first attempt: a jaw
    resting shut looks identical to a jaw holding tissue, and most of these
    episodes park the cutter shut.
    """
    n = len(t)
    out = np.empty(n, object)
    vL, vR = rate(dL, t), rate(dR, t)
    CLOSE_S = 1.2                     # how long the closing gesture takes
    for i in range(n):
        ti = t[i]
        after_g = tg is not None and ti >= tg
        after_c = tc is not None and ti >= tc
        if tc is not None and tc <= ti < tc + CLOSE_S:
            out[i] = "cut_close"
        elif after_c:
            out[i] = "withdraw"
        elif tg is not None and tg <= ti < tg + CLOSE_S:
            out[i] = "grasp_close"
        elif after_g:
            # specimen is held: retracting, holding, or the cutter is coming in
            if tc is not None and ti > tc - 3.0:
                out[i] = "cut_approach"
            elif vL[i] > ARGS.move_mm_s:
                out[i] = "lift"
            else:
                out[i] = "hold"
        else:
            if vL[i] > ARGS.move_mm_s:
                out[i] = "grasp_approach"
            elif vR[i] > ARGS.move_mm_s:
                out[i] = "reposition"
            else:
                out[i] = "idle"
    return out


def smooth(lab, t, min_s):
    """Absorb runs shorter than `min_s` into whichever neighbour is longer.

    Raw per-frame decisions flicker at every threshold crossing; a step that
    lasts a tenth of a second is an artefact of the threshold, not a phase of
    an operation."""
    lab = list(lab)
    n = len(lab)
    runs = []
    s = 0
    for i in range(1, n + 1):
        if i == n or lab[i] != lab[s]:
            runs.append([s, i, lab[s]])
            s = i
    changed = True
    while changed and len(runs) > 1:
        changed = False
        for k, (a, b, v) in enumerate(runs):
            if t[min(b, n - 1)] - t[a] >= min_s:
                continue
            left = runs[k - 1] if k > 0 else None
            right = runs[k + 1] if k + 1 < len(runs) else None
            pick = left if (right is None or
                            (left is not None and
                             (left[1] - left[0]) >= (right[1] - right[0]))) \
                else right
            if pick is None:
                continue
            runs[k][2] = pick[2]
            merged = []
            for r in runs:
                if merged and merged[-1][2] == r[2]:
                    merged[-1][1] = r[1]
                else:
                    merged.append(list(r))
            runs = merged
            changed = True
            break
    out = np.empty(n, object)
    for a, b, v in runs:
        out[a:b] = v
    return out, runs


sess = session_dir()
cam_dir, boards, is_scope = layout(sess)
if cam_dir is None or not boards:
    raise SystemExit(f"{sess.name}: no camera/mcu directories")
print(f"{sess.name}  camera={cam_dir.name}"
      f"{'  (ENDOSCOPE)' if is_scope else '  (overhead — not the scope)'}"
      f"  boards={sorted(boards)}")

path = OUT / f"{ARGS.session}_steps.jsonl"
fh_out = path.open("w")          # written AS WE GO: one corrupt file at
#                                  episode 552 of 585 must not cost the other
#                                  551. Nothing here is expensive to redo, but
#                                  losing finished work to an unrelated crash is
#                                  simply a bug.
rows, sheets, bad = [], [], []
stems = []
for h5 in sorted(cam_dir.glob("episode_*.h5")):
    m = re.search(r"episode_(?:cam\d+|hyperdeck)_(\d{8}_\d{6})\.h5$", h5.name)
    if m:
        stems.append((m.group(1), h5))
if ARGS.limit:
    stems = stems[:ARGS.limit]

for k, (stem, h5) in enumerate(stems):
    mp4 = h5.with_suffix(".mp4")
    if not mp4.exists():
        continue
    try:
        fi, ts = frame_times(h5, mp4)
    except Exception as exc:                            # noqa: BLE001
        bad.append(dict(episode=stem, why=f"{type(exc).__name__}: {exc}"))
        continue
    if fi is None:
        bad.append(dict(episode=stem, why="no usable frame times"))
        continue
    bL, bR = board(boards.get("4", Path("/x")), stem), \
        board(boards.get("5", Path("/x")), stem)
    if bL is None and bR is None:
        continue
    gL, dL = at(bL, ts)
    gR, dR = at(bR, ts)
    if gL is None:
        gL, dL = np.full_like(ts, 100.0), np.zeros_like(ts)
    if gR is None:
        gR, dR = np.full_like(ts, 100.0), np.zeros_like(ts)
    tg = sticky_close(bL["t"], bL["grip"], ARGS.closed, ARGS.open) if bL else None
    tc = sticky_close(bR["t"], bR["grip"], ARGS.closed, ARGS.open) if bR else None
    lab = classify(gL, dL, gR, dR, ts, tg, tc)
    lab, runs = smooth(lab, ts, ARGS.min_run_s)
    if ARGS.coarse:
        lab = np.array([COARSE.get(v, "E") for v in lab], object)
        runs = [[a, b, COARSE.get(v, "E")] for a, b, v in runs]
    rle = [dict(f0=int(fi[a]), f1=int(fi[min(b, len(fi) - 1)]),
                t0=float(ts[a]), t1=float(ts[min(b, len(ts) - 1)]),
                step=v) for a, b, v in runs]
    row = dict(session=ARGS.session, episode=stem,
               frames=int(len(fi)), fps=float(
                   len(ts) / max(ts[-1] - ts[0], 1e-6)),
               boards=dict(left=bL is not None, right=bR is not None),
               grasp_event_t=tg, cut_event_t=tc,
               steps=rle)
    rows.append(row)
    fh_out.write(json.dumps(row) + "\n")
    fh_out.flush()
    if k % 25 == 0:
        print(f"  [{k+1}/{len(stems)}] {stem} {len(rle):3d} runs  "
              f"{' '.join(r['step'] for r in rle[:6])}"
              f"{' ...' if len(rle) > 6 else ''}", flush=True)
    if len(sheets) < ARGS.review:
        w, h = 640, 34
        strip = np.zeros((h + 18, w, 3), np.uint8)
        for r in runs:
            x0 = int(w * r[0] / max(len(lab), 1))
            x1 = int(w * r[1] / max(len(lab), 1))
            c = COLOUR.get(r[2], (200, 200, 200)) if not ARGS.coarse else \
                COLOUR.get({v: kk for kk, v in COARSE.items()}.get(r[2], ""),
                           (200, 200, 200))
            cv2.rectangle(strip, (x0, 0), (max(x1, x0 + 1), h), c, -1)
        cv2.putText(strip, f"{stem[-6:]}  {len(runs)} runs", (4, h + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (230, 230, 230), 1,
                    cv2.LINE_AA)
        sheets.append(strip)

fh_out.close()
print(f"\n{len(rows)} episodes labelled -> {path}")
if bad:
    (OUT / f"{ARGS.session}_unreadable.json").write_text(json.dumps(bad, indent=1))
    print(f"{len(bad)} episode(s) unreadable and SKIPPED (not silently: see "
          f"{ARGS.session}_unreadable.json)")
    for b in bad[:5]:
        print(f"    {b['episode']}  {b['why'][:70]}")

tot = {}
for r in rows:
    for s in r["steps"]:
        tot[s["step"]] = tot.get(s["step"], 0.0) + (s["t1"] - s["t0"])
T = sum(tot.values()) or 1.0
print("\nstep                seconds     share")
for kk, v in sorted(tot.items(), key=lambda x: -x[1]):
    print(f"  {kk:<18s} {v:8.0f}   {100*v/T:5.1f}%")

if sheets:
    sheet = np.vstack(sheets)
    p = OUT / f"review_{ARGS.session}.png"
    cv2.imwrite(str(p), sheet)
    print(f"\n-> {p}   (one strip per episode; check the order reads like the "
          f"procedure)")
