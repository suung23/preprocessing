from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np


sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from label_steps_v3 import one_way, runs  # noqa: E402
from label_steps_v3 import EVENT_BOUNDARY  # noqa: E402
from manual_labels import (  # noqa: E402
    cmd_apply,
    cmd_sync_events,
    dump_manual,
    labels_of,
    load_manual,
    marks_of,
    reviewed,
    validate,
)


def _events_for(marks):
    """The events these marks imply: each one IS a phase's first frame."""
    starts = {step: f for f, step in reversed(marks)}
    return {name: starts.get(phase) for name, phase in EVENT_BOUNDARY.items()}


def _entry(marks, frames=100, reviewed=True, events=None, excluded=False):
    """A manual entry. Events default to the ones the marks imply, because an
    entry whose events contradict its marks is invalid and would fail every
    test for an unrelated reason."""
    return dict(episode="20260712_000000", reviewed=reviewed, excluded=excluded,
                frames=frames, note="",
                events=_events_for(marks) if events is None else events,
                marks=marks)


def test_marks_round_trip_through_runs():
    marks = [[0, "preparing"], [10, "grasp_approach"], [40, "lift"], [55, "cut_approach"]]
    labels = labels_of(marks, 100)

    assert labels[0] == "preparing" and labels[9] == "preparing"
    assert labels[10] == "grasp_approach" and labels[39] == "grasp_approach"
    assert labels[99] == "cut_approach"

    rle = runs(labels, np.linspace(0.0, 1.0, 100))
    assert marks_of(dict(steps=rle)) == marks


def test_validate_holds_events_to_the_same_one_way_rule():
    full = [[0, "preparing"], [5, "grasp_approach"], [10, "lift"],
            [20, "cut_approach"], [40, "post_cut_retract"]]
    assert validate(_entry(full)) == []

    backwards = _entry(full, events=dict(grasp_open=30, grasp_close=10, cut=40))
    assert any("comes after" in p for p in validate(backwards))

    outside = _entry(full, events=dict(grasp_open=500, grasp_close=10, cut=40))
    assert any("outside" in p for p in validate(outside))

    # a gap is fine: not every episode reaches every event
    sparse = [[0, "preparing"], [5, "grasp_approach"], [10, "lift"]]
    assert validate(_entry(sparse)) == []
    assert _entry(sparse)["events"]["cut"] is None


def test_validate_requires_each_event_to_sit_on_its_own_boundary():
    marks = [[0, "preparing"], [5, "grasp_approach"], [10, "lift"]]

    drifted = _entry(marks, events=dict(_events_for(marks), grasp_open=4))
    assert any("grasp_approach begins at 5" in p for p in validate(drifted))

    orphan_event = _entry(marks, events=dict(_events_for(marks), cut=40))
    assert any("post_cut_retract begins at None" in p
               for p in validate(orphan_event))

    orphan_boundary = _entry(marks, events=dict(_events_for(marks), grasp_open=None))
    assert any("grasp_open is None" in p for p in validate(orphan_boundary))


def test_excluded_episodes_skip_validation_and_scoring():
    broken = _entry([[0, "lift"], [10, "preparing"]], excluded=True)
    assert validate(broken) == []                  # rejected: not held to the order
    assert reviewed([broken]) == []                # and never used as ground truth


def test_validate_accepts_a_one_way_episode():
    assert validate(_entry([[0, "preparing"], [10, "lift"],
                            [20, "post_cut_retract"]])) == []


def test_validate_rejects_backwards_and_malformed_marks():
    backwards = validate(_entry([[0, "lift"], [10, "grasp_approach"]]))
    assert any("runs backwards" in p for p in backwards)

    assert any("frame 0 does not advance" in p
               for p in validate(_entry([[0, "preparing"], [0, "lift"]])))
    assert any("must start at frame 0" in p
               for p in validate(_entry([[5, "preparing"], [10, "lift"]])))
    assert any("unknown step" in p
               for p in validate(_entry([[0, "preparing"], [10, "grasping_xyz"]])))
    assert any("outside" in p
               for p in validate(_entry([[0, "preparing"], [200, "lift"]])))


def test_one_way_keeps_pins_and_ignores_an_isolated_spike():
    labels = np.array(["preparing"] * 20 + ["lift"] + ["preparing"] * 19 +
                      ["lift"] * 10, object)
    pinned = np.zeros(50, bool)
    pinned[40:] = True

    out = one_way(labels, pinned)

    assert list(out[40:]) == ["lift"] * 10          # pins survive
    assert set(out[:40]) == {"preparing"}                       # the spike loses
    ranks = [["preparing", "lift"].index(v) for v in out]
    assert ranks == sorted(ranks)


def test_one_way_reports_pins_it_cannot_satisfy():
    labels = np.array(["lift"] * 5 + ["preparing"] * 5, object)
    pinned = np.ones(10, bool)

    assert one_way(labels, pinned) is None


def _labels_file(tmp_path, *episodes):
    rows = [dict(episode=e, frames=100, fps=60.0,
                 steps=[dict(f0=0, f1=99, t0=0.0, t1=1.65, step="preparing")])
            for e in episodes]
    path = tmp_path / "labels.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_apply_merges_only_reviewed_episodes(tmp_path):
    labels = _labels_file(tmp_path, "20260712_000000", "20260712_000001")
    manual = tmp_path / "manual.json"
    dump_manual([_entry([[0, "preparing"], [10, "grasp_approach"]],
                        events=dict(grasp_open=10, grasp_close=None, cut=None)),
                 dict(_entry([[0, "lift"]]), episode="20260712_000001",
                      reviewed=False)], manual)

    out = tmp_path / "merged.jsonl"
    cmd_apply(argparse.Namespace(labels=labels, manual=manual, out=out))

    merged = {json.loads(l)["episode"]: json.loads(l)
              for l in out.read_text().splitlines()}
    assert merged["20260712_000000"]["label_source"] == "manual"
    assert [s["step"] for s in merged["20260712_000000"]["steps"]] == \
        ["preparing", "grasp_approach"]
    assert merged["20260712_000000"]["events"]["grasp_open"] == 10
    assert merged["20260712_000001"]["label_source"] == "derived"
    assert [s["step"] for s in merged["20260712_000001"]["steps"]] == ["preparing"]


def test_apply_drops_excluded_episodes(tmp_path):
    labels = _labels_file(tmp_path, "20260712_000000", "20260712_000001")
    manual = tmp_path / "manual.json"
    dump_manual([dict(_entry([[0, "preparing"]], excluded=True),
                      note="tools never engage")], manual)

    out = tmp_path / "merged.jsonl"
    cmd_apply(argparse.Namespace(labels=labels, manual=manual, out=out))

    kept = [json.loads(l)["episode"] for l in out.read_text().splitlines()]
    assert kept == ["20260712_000001"]


def test_sync_events_puts_every_event_back_on_its_boundary(tmp_path):
    marks = [[0, "preparing"], [5, "grasp_approach"], [10, "lift"]]
    manual = tmp_path / "manual.json"
    dump_manual([_entry(marks, events=dict(grasp_open=4, grasp_close=None, cut=40))],
                manual)

    cmd_sync_events(argparse.Namespace(manual=manual))

    entry = load_manual(manual)[0]
    assert entry["events"]["grasp_open"] == 5      # the mark decided
    assert entry["events"]["grasp_close"] == 10    # the missing event was filled
    assert [f for f, s in entry["marks"] if s == "post_cut_retract"] == [40]
    assert validate(entry) == []                   # and the entry is valid now


def test_dump_manual_is_reloadable(tmp_path):
    entries = [_entry([[0, "preparing"], [10, "lift"]], reviewed=False)]
    path = tmp_path / "manual.json"
    dump_manual(entries, path)

    assert load_manual(path) == entries
