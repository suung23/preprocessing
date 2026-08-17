"""The reviewed labels, and the clock that lets them be compared to a signal.

A reviewed episode carries three events and up to five marks:

    events   grasp_open    the left jaw begins to open
             grasp_close   it begins to close again, from its open peak
             cut           the cutter is at its deepest advance
    marks    preparing / grasp_approach / lift / cut_approach / post_cut_retract,
             each as the video frame the phase begins on

The marks are not independent of the events. In the 55 reviewed and kept
episodes of session 260712, ``grasp_approach`` begins at ``grasp_open``, ``lift``
at ``grasp_close`` and ``post_cut_retract`` at ``cut``; only ``cut_approach``
sits on its own, somewhere between the close and the cut. So an automatic
labeller has three events to find and one boundary to place, not five
independent decisions.

Frames are video frames at the episode's own rate (about 60 fps, and it varies
between episodes -- 60.02 to 60.20 in this session). The instrument boards log
on the PC's absolute clock at 60 Hz. The bridge between them is the video's own
start time, which the step-label rows carry as the ``t0`` of their first run;
the boards' ``start_unix`` is a DIFFERENT instant and using it shifts every
comparison by seconds.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib

import numpy as np

MARKS = ("preparing", "grasp_approach", "lift", "cut_approach", "post_cut_retract")

# Which event a mark is defined to sit on, where it sits on one at all.
MARK_EVENT = {
    "grasp_approach": "grasp_open",
    "lift": "grasp_close",
    "post_cut_retract": "cut",
}


@dataclasses.dataclass(frozen=True)
class Reviewed:
    """One human-reviewed episode, with its video clock resolved."""

    episode: str
    frames: int
    fps: float
    t0: float                      # unix time of video frame 0
    events: dict[str, int | None]  # frame index, or None where not marked
    marks: list[tuple[int, str]]
    excluded: bool

    def time_of_frame(self, frame: float) -> float:
        return self.t0 + frame / self.fps

    def frame_of_time(self, t: float) -> float:
        return (t - self.t0) * self.fps

    def event_time(self, name: str) -> float | None:
        f = self.events.get(name)
        return None if f is None else self.time_of_frame(f)

    def mark_time(self, name: str) -> float | None:
        for frame, mark in self.marks:
            if mark == name:
                return self.time_of_frame(frame)
        return None


def load_reviewed(manual_path, step_labels_path, *, keep_excluded: bool = False) -> list[Reviewed]:
    """Reviewed episodes, joined to the video clock in the step-label rows.

    Episodes whose clock cannot be resolved are dropped rather than guessed:
    without ``t0`` a frame index cannot be turned into an instant, and every
    comparison against a channel would be silently wrong instead of missing.
    """
    manual = json.loads(pathlib.Path(manual_path).read_text())
    clock: dict[str, tuple[float, float]] = {}
    for line in pathlib.Path(step_labels_path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("steps"):
            clock[row["episode"]] = (row["steps"][0]["t0"], float(row["fps"]))

    out = []
    for entry in manual:
        if not entry.get("reviewed"):
            continue
        if entry.get("excluded") and not keep_excluded:
            continue
        found = clock.get(entry["episode"])
        if found is None:
            continue
        t0, fps = found
        out.append(Reviewed(
            episode=entry["episode"],
            frames=int(entry["frames"]),
            fps=fps,
            t0=t0,
            events={k: v for k, v in (entry.get("events") or {}).items()},
            marks=[(int(f), str(n)) for f, n in entry.get("marks", [])],
            excluded=bool(entry.get("excluded")),
        ))
    return out


def split(reviewed: list[Reviewed], *, holdout: float = 0.4, seed: int = 0):
    """A fixed, name-hashed split, so refitting cannot quietly move the line.

    Splitting on the episode name rather than on a shuffled index means the
    same episode lands on the same side every time the set grows -- adding the
    next batch of reviews does not silently move episodes into training that
    were previously being scored.
    """
    rng = np.random.default_rng(seed)
    del rng                                   # the split is by name, not by draw
    fit, test = [], []
    for r in sorted(reviewed, key=lambda r: r.episode):
        h = int(__import__("hashlib").sha256(f"{seed}:{r.episode}".encode()).hexdigest()[:8], 16)
        (test if (h % 1000) / 1000.0 < holdout else fit).append(r)
    return fit, test
