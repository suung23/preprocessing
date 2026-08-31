#!/usr/bin/env python3
"""Hand-correct step labels, and let the corrections drive the thresholds.

The derived labels rest on a handful of thresholds. Rather than guess them,
label a few episodes by hand and let `tune` search for the setting that
reproduces them; `score` says where the two disagree, boundary by boundary.

A manual file is a JSON array, one entry per episode, holding MARKS: the frame
each phase starts at. Frames run to the next mark, the last runs to the end of
the episode, so a full episode is a short monotone list -- edit the numbers,
insert or delete a line, and the whole episode is relabelled. Marks must obey
the same one-way rule the deriver does: frames strictly increasing, phases
never moving backwards along ORDER.

    seed    write a starter file, pre-filled with the derived boundaries so
            there is nothing to type from scratch, and optionally render the
            review video for each episode
    check   validate a hand-edited file (frames, vocabulary, one-way order, and
            that every event sits on the phase boundary it names)
    sync-events  put any event that has drifted back onto its boundary
    apply   overwrite the derived labels with the reviewed manual ones
    score   report where the derived labels sit against the manual ones,
            boundary by boundary
    tune    grid-search the thresholds against the manual labels

    python3 manual_labels.py seed  --labels ...v3.jsonl --out ...manual.json -n 12
    python3 manual_labels.py check --manual ...manual.json
    python3 manual_labels.py score --root ... --src ...v1.jsonl --manual ...
    python3 manual_labels.py tune  --root ... --src ...v1.jsonl --manual ...
    python3 manual_labels.py apply --labels ...v3.jsonl --manual ... --out ...v3m.jsonl
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import label_steps_v3                                                    # noqa: E402
from label_steps_v3 import (                                             # noqa: E402
    EVENTS, EVENT_BOUNDARY, ORDER, RANK, label_episode, read_board, runs,
    tuning_defaults,
)

DEFAULTS = tuning_defaults()          # read off the labeller's own parser
TAXONOMY = label_steps_v3
LEFT_KEY, RIGHT_KEY = label_steps_v3.LEFT_KEY, label_steps_v3.RIGHT_KEY

TAXONOMIES = {"v3": "label_steps_v3", "260830": "label_steps_260830"}


def use_taxonomy(name: str):
    """Point this module, and everything importing from it, at one labeller.

    The two sessions do not share a phase list, an arm naming, or an event set,
    but they do share every piece of machinery around them -- the manual file
    format, the one-way validation, the scoring, the review UI. Rebinding the
    handful of names the machinery reads is what lets that machinery stay
    single-copy instead of being forked per session.
    """
    global TAXONOMY, EVENTS, EVENT_BOUNDARY, ORDER, RANK, DEFAULTS
    global label_episode, read_board, LEFT_KEY, RIGHT_KEY, GRID, KNOBS
    mod = __import__(TAXONOMIES.get(name, name))
    TAXONOMY = mod
    EVENTS, EVENT_BOUNDARY = mod.EVENTS, mod.EVENT_BOUNDARY
    ORDER, RANK = mod.ORDER, mod.RANK
    label_episode, read_board = mod.label_episode, mod.read_board
    LEFT_KEY, RIGHT_KEY = mod.LEFT_KEY, mod.RIGHT_KEY
    DEFAULTS = mod.tuning_defaults()
    GRID = dict(mod.TUNE_GRID)
    KNOBS = tuple(GRID)
    return mod
# The searchable knobs come from the labeller, beside the parser they have to
# agree with. The copy that used to live here had drifted: it named two v1/v2
# knobs the current parser no longer has, so `tune` raised before it ran.
GRID = dict(label_steps_v3.TUNE_GRID)
KNOBS = tuple(GRID)


def load_rows(path: Path) -> dict:
    return {r["episode"]: r for r in
            (json.loads(l) for l in path.read_text().splitlines() if l.strip())}


def load_manual(path: Path) -> list[dict]:
    return json.loads(path.read_text())


def dump_manual(entries: list[dict], path: Path) -> None:
    """One mark per line, so the file is edited by moving numbers around."""
    blocks = []
    for e in entries:
        marks = ",\n".join(f'    [{f:5d}, "{step}"]' for f, step in e["marks"])
        events = ", ".join(f'"{k}": {json.dumps(e.get("events", {}).get(k))}'
                           for k in EVENTS)
        blocks.append(
            '  {\n'
            f'    "episode": "{e["episode"]}",\n'
            f'    "reviewed": {json.dumps(e.get("reviewed", False))},\n'
            f'    "excluded": {json.dumps(e.get("excluded", False))},\n'
            f'    "frames": {e["frames"]},\n'
            f'    "note": {json.dumps(e.get("note", ""))},\n'
            f'    "events": {{{events}}},\n'
            f'    "marks": [\n{marks}\n    ]\n'
            '  }')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("[\n" + ",\n".join(blocks) + "\n]\n")


def marks_of(row: dict) -> list[list]:
    return [[s["f0"], s["step"]] for s in row["steps"]]


def events_of(row: dict) -> dict:
    return {k: row.get("events", {}).get(k) for k in EVENTS}


def labels_of(marks: list, frames: int) -> np.ndarray:
    out = np.empty(frames, object)
    for (f0, step), nxt in zip(marks, list(marks[1:]) + [[frames, None]]):
        out[f0:nxt[0]] = step
    return out


def validate(entry: dict) -> list[str]:
    if entry.get("excluded"):
        return []                       # a rejected episode is not held to the order
    problems, marks = [], entry["marks"]
    if not marks or marks[0][0] != 0:
        problems.append("first mark must start at frame 0")
    for (f, step), (g, nxt) in zip(marks, marks[1:]):
        if g <= f:
            problems.append(f"frame {g} does not advance past {f}")
        if RANK.get(nxt, -1) < RANK.get(step, -1):
            problems.append(f"{step} -> {nxt} at frame {g} runs backwards")
    for f, step in marks:
        if step not in RANK:
            problems.append(f"unknown step {step!r}")
        if not 0 <= f < entry["frames"]:
            problems.append(f"frame {f} outside 0..{entry['frames'] - 1}")

    events = entry.get("events") or {}
    if unknown := set(events) - set(EVENTS):
        problems.append(f"unknown event(s) {sorted(unknown)}")
    seen = [(k, events.get(k)) for k in EVENTS if events.get(k) is not None]
    for name, f in seen:
        if not 0 <= f < entry["frames"]:
            problems.append(f"{name} at frame {f} outside 0..{entry['frames'] - 1}")
    for (a_name, a_f), (b_name, b_f) in zip(seen, seen[1:]):
        if b_f < a_f:                   # instants run one way too
            problems.append(f"{a_name} at {a_f} comes after {b_name} at {b_f}")

    # An event IS the frame its phase begins on. The UI keeps the two in step,
    # but entries written before it did can disagree, and a disagreement is not
    # something to pick a side of silently: 112542 has grasp_open at 63 and
    # grasp_approach starting at 350, and only the reviewer knows which they meant.
    starts = {step: f for f, step in reversed(marks)}
    for name, phase in EVENT_BOUNDARY.items():
        at, start = events.get(name), starts.get(phase)
        if at != start:
            problems.append(
                f"{name} is {at} but {phase} begins at {start}; they are the same "
                f"frame — move either in the UI and the other follows")
    return problems


def reviewed(entries: list[dict]) -> list[dict]:
    """Episodes the reviewer accepted -- excluded ones are not ground truth."""
    return [e for e in entries if e.get("reviewed") and not e.get("excluded")]


def derive(row: dict, root: Path, params: dict) -> np.ndarray:
    a = SimpleNamespace(**{**DEFAULTS, **params})
    left = read_board(root, LEFT_KEY, row["episode"])
    right = read_board(root, RIGHT_KEY, row["episode"])
    labels, _ = label_episode(row, left, right, a)
    return labels


def cmd_seed(a: argparse.Namespace) -> int:
    rows = load_rows(a.labels)
    before = load_manual(a.out) if a.out.exists() else []
    # Hand work outlives a re-seed. Re-seeding after a taxonomy change is
    # routine; silently dropping the episodes someone already went through is
    # not, so --fresh keeps them unless --force says otherwise.
    keep = [e for e in before if e.get("reviewed") or e.get("excluded")]
    if a.fresh and keep and not a.force:
        print(f"keeping {len(keep)} reviewed/excluded episode(s) that --fresh would "
              f"have dropped: {', '.join(e['episode'] for e in keep)}")
        print("pass --force to discard them anyway")
    elif a.fresh:
        keep = []
    existing = {e["episode"] for e in (keep if a.fresh else before)}
    picked = a.episode or []
    if not picked:
        keys = sorted(rows)
        # How far the derivation got, read off the labels themselves rather
        # than off a field only one session writes. An episode reaching the
        # last phase exercises every boundary and is the most informative to
        # review; one stuck on the first exercises none and is worth a couple
        # of slots to see WHY.
        reach = {k: {s["step"] for s in rows[k]["steps"]} for k in keys}
        with_cut = [k for k in keys if ORDER[-1] in reach[k]]
        with_grasp = [k for k in keys
                      if ORDER[-1] not in reach[k] and len(reach[k]) > 1]
        without = [k for k in keys if len(reach[k]) <= 1]
        # a spread rather than a prefix: the boundaries differ most between
        # short episodes and long ones
        take = lambda xs, n: [xs[round(i * (len(xs) - 1) / max(n - 1, 1))]
                              for i in range(min(n, len(xs)))]
        picked = with_cut + take(sorted(with_grasp, key=lambda k: rows[k]["frames"]),
                                 max(a.n - len(with_cut) - 2, 1)) + take(without, 2)
    entries = list(keep) if a.fresh else list(before)
    for episode in picked:
        if episode in existing:
            continue
        row = rows[episode]
        entries.append(dict(episode=episode, reviewed=False, excluded=False,
                            frames=int(row["frames"]), note="",
                            events=events_of(row), marks=marks_of(row)))
    dump_manual(entries, a.out)
    print(f"{len(entries)} episodes in {a.out} "
          f"({sum(not e['reviewed'] for e in entries)} awaiting review)")
    if a.render:
        a.render.mkdir(parents=True, exist_ok=True)
        for e in entries:
            out = a.render / f"{e['episode']}_review.mp4"
            if out.exists():
                continue
            subprocess.run([sys.executable, str(Path(__file__).parent /
                                                "visualize_step_labels.py"),
                            "--root", str(a.root), "--labels", str(a.labels),
                            "--episode", e["episode"], "--out", str(out)], check=True)
            print(f"  {out}")
    return 0


def cmd_sync_events(a: argparse.Namespace) -> int:
    """Make each event and its phase boundary the same frame again.

    Entries written before the UI bound the two can disagree. Neither side is
    invented here: whichever exists is kept, and where both exist and differ the
    MARK wins, because the marks are what the label array is built from and the
    event is only a name for one of their frames.
    """
    entries = load_manual(a.manual)
    changed = []
    for entry in entries:
        if entry.get("excluded"):
            continue
        starts = {step: f for f, step in reversed(entry["marks"])}
        events = entry.setdefault("events", {})
        for name, phase in EVENT_BOUNDARY.items():
            at, start = events.get(name), starts.get(phase)
            if at == start:
                continue
            if start is not None:                     # the phase decides
                events[name] = start
                changed.append((entry["episode"], name, at, start, "event moved"))
            else:                                     # no phase: create it
                entry["marks"] = sorted(entry["marks"] + [[at, phase]])
                changed.append((entry["episode"], name, at, at, "boundary added"))
    if not changed:
        print("every event already sits on its own boundary")
        return 0
    for episode, name, was, now, how in changed:
        print(f"  {episode}  {name} {was} -> {now}   ({how})")
    dump_manual(entries, a.manual)
    print(f"{len(changed)} reconciled -> {a.manual}")
    return 0


def cmd_check(a: argparse.Namespace) -> int:
    entries = load_manual(a.manual)
    bad = 0
    for e in entries:
        for problem in validate(e):
            print(f"{e['episode']}: {problem}")
            bad += 1
    print(f"{len(entries)} episodes, {len(reviewed(entries))} reviewed, "
          f"{bad} problem(s)")
    return 1 if bad else 0


def cmd_apply(a: argparse.Namespace) -> int:
    rows = load_rows(a.labels)
    all_entries = load_manual(a.manual)
    entries = {e["episode"]: e for e in reviewed(all_entries)}
    dropped = {e["episode"]: e for e in all_entries if e.get("excluded")}
    for e in entries.values():
        if problems := validate(e):
            raise SystemExit(f"{e['episode']}: {problems[0]}")

    written, out = 0, []
    for episode, row in rows.items():
        if episode in dropped:
            continue                    # rejected by hand: it leaves the dataset
        e = entries.get(episode)
        if e is not None:
            n = int(row["frames"])
            times = np.linspace(row["steps"][0]["t0"], row["steps"][-1]["t1"], n)
            row["steps"] = runs(labels_of(e["marks"], n), times)
            row["events"] = {k: e.get("events", {}).get(k) for k in EVENTS}
            row["label_source"] = "manual"
            row["note"] = e.get("note", "")
            written += 1
        else:
            row["label_source"] = "derived"
        out.append(row)

    a.out.write_text("".join(json.dumps(r) + "\n" for r in out))
    print(f"{written} manual episode(s) merged, {len(dropped)} excluded and dropped"
          f" -> {len(out)} rows in {a.out}")
    if dropped:
        for episode, e in sorted(dropped.items()):
            print(f"    dropped {episode}"
                  f"{'  ' + e['note'] if e.get('note') else ''}")
    return 0


def compare(rows: dict, entries: list[dict], root: Path, params: dict):
    """Per-frame agreement and per-phase onset error against the manual marks."""
    agree = total = 0
    onset = {}
    for e in entries:
        row = rows[e["episode"]]
        n = int(row["frames"])
        truth = labels_of(e["marks"], n)
        got = derive(row, root, params)
        agree += int(np.count_nonzero(truth == got))
        total += n
        fps = float(row["fps"])
        for step in ORDER:
            t = np.flatnonzero(truth == step)
            g = np.flatnonzero(got == step)
            if len(t) and len(g):
                onset.setdefault(step, []).append((g[0] - t[0]) / fps)
            elif len(t) or len(g):
                onset.setdefault(step, []).append(np.nan)
    return agree / max(total, 1), onset


def cmd_score(a: argparse.Namespace) -> int:
    rows = load_rows(a.src)
    entries = reviewed(load_manual(a.manual))
    if not entries:
        raise SystemExit(f"no episode in {a.manual} has \"reviewed\": true")
    acc, onset = compare(rows, entries, a.root, {})
    print(f"{len(entries)} reviewed episode(s); per-frame agreement {100*acc:.1f}%\n")
    print(f"{'phase':<16}{'onset error (s)':>18}{'n':>6}   derived is")
    for step in ORDER:
        if step not in onset:
            continue
        v = np.array(onset[step], float)
        ok = v[np.isfinite(v)]
        if not len(ok):
            print(f"{step:<16}{'never agrees':>18}{len(v):>6}")
            continue
        med = float(np.median(ok))
        print(f"{step:<16}{med:>+11.2f} +- {np.std(ok):4.2f}{len(ok):>6}   "
              f"{'on time' if med == 0 else 'late' if med > 0 else 'early'}"
              f"{f'  ({np.count_nonzero(~np.isfinite(v))} missing)' if len(ok) < len(v) else ''}")
    return 0


def cmd_tune(a: argparse.Namespace) -> int:
    rows = load_rows(a.src)
    entries = reviewed(load_manual(a.manual))
    if not entries:
        raise SystemExit(f"no episode in {a.manual} has \"reviewed\": true")
    knobs = a.knob or KNOBS
    grid = {k: (GRID[k] if k in knobs else [DEFAULTS[k]]) for k in KNOBS}
    combos = [dict(zip(KNOBS, values)) for values in product(*grid.values())
              if dict(zip(KNOBS, values))["move_lo"] < dict(zip(KNOBS, values))["move_hi"]]
    print(f"{len(combos)} settings x {len(entries)} episode(s)")
    scored = []
    for i, params in enumerate(combos):
        acc, _ = compare(rows, entries, a.root, params)
        scored.append((acc, params))
        if i % 25 == 0:
            print(f"  [{i+1}/{len(combos)}] best so far "
                  f"{100*max(s[0] for s in scored):.1f}%", flush=True)
    scored.sort(key=lambda s: -s[0])
    base, _ = compare(rows, entries, a.root, {})
    print(f"\ncurrent defaults: {100*base:.1f}% per-frame agreement\n")
    print(f"{'agreement':>10}   setting")
    for acc, params in scored[:10]:
        flags = " ".join(f"--{k.replace('_', '-')} {v}" for k, v in params.items())
        print(f"{100*acc:>9.1f}%   {flags}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--taxonomy", choices=sorted(TAXONOMIES), default="v3",
                   help="which session's phase list to work in (default: 260712's)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("seed", help="write a starter manual file")
    s.add_argument("--labels", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--root", type=Path)
    s.add_argument("--episode", action="append")
    s.add_argument("-n", type=int, default=12)
    s.add_argument("--fresh", action="store_true",
                   help="rebuild the file, keeping reviewed/excluded episodes")
    s.add_argument("--force", action="store_true",
                   help="with --fresh, discard reviewed/excluded episodes too")
    s.add_argument("--render", type=Path, help="also render a review video per episode")
    s.set_defaults(fn=cmd_seed)

    c = sub.add_parser("check", help="validate a hand-edited manual file")
    c.add_argument("--manual", type=Path, required=True)
    c.set_defaults(fn=cmd_check)

    sy = sub.add_parser("sync-events",
                        help="put every event back on its own phase boundary")
    sy.add_argument("--manual", type=Path, required=True)
    sy.set_defaults(fn=cmd_sync_events)

    ap = sub.add_parser("apply", help="merge reviewed manual labels over derived ones")
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--manual", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.set_defaults(fn=cmd_apply)

    sc = sub.add_parser("score", help="derived vs manual, boundary by boundary")
    sc.add_argument("--root", type=Path, required=True)
    sc.add_argument("--src", type=Path, required=True)
    sc.add_argument("--manual", type=Path, required=True)
    sc.set_defaults(fn=cmd_score)

    t = sub.add_parser("tune", help="grid-search the thresholds against manual labels")
    t.add_argument("--root", type=Path, required=True)
    t.add_argument("--src", type=Path, required=True)
    t.add_argument("--manual", type=Path, required=True)
    t.add_argument("--knob", action="append", choices=KNOBS,
                   help="restrict the search to these (default: all of them)")
    t.set_defaults(fn=cmd_tune)

    a = p.parse_args()
    use_taxonomy(a.taxonomy)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
