# Step labels — 260712 ex vivo rabbit, endoscope view

`260712_step_labels_v3.jsonl` — one row per episode, run-length encoded surgical
phase over the endoscope video timeline, plus the event frames the phases are
anchored on. 564 episodes, 74 minutes.

`260712_step_labels.jsonl` is the v1 file, kept because v3 reads its event times
and frame timing from it. Do not train on v1 or v2: see *What changed* below.

## Phases and events

A phase is a stretch of time the tools spend doing something. Opening or
closing a jaw is an instant, not a stretch, so those are **events** — one frame
each — rather than phases of their own.

    phases, in the only order they may occur

        preparing          before the left jaw opens
        grasp_approach     jaw open, moving in       (jaw_open -> grasp_close)
        lift               specimen taken, raising   (grasp_close -> stationary)
        hold               holding it still
        cut_approach       cutter coming in          (3 s before cut_close)
        post_cut_retract   backing out after the cut

    events, one frame each, null when not in the clip

        jaw_open       start of the rise that carries the left grip open
        grasp_close    first left-jaw close that STICKS
        cut_close      first right-jaw close that STICKS

Labels only ever advance along that order. Per-frame readings are reconciled to
it by isotonic regression on the phase rank, with the event-anchored frames
pinned, so a boundary never lands on the wrong side of an event and no episode
runs backwards.

## Provenance

Derived from the SurgiTag channels, not hand-annotated and not model-inferred.
The instruments log at ~55 Hz on the same unix clock the HyperDeck stamps its
clips with, so what the tools were doing at each frame is recorded rather than
guessed:

    grip           jaw openness 0..100   (board 4 = left grasper, 5 = right cutter)
    rcm_position   tool tip in 3-D, mm

`grasp_close` / `cut_close` are the first close that STICKS (jaw was open, goes
shut, stays shut 0.4 s). Reading jaw state alone labelled 80 % of everything a
cut, because most cutter channels sit parked at 0.

Motion is the 3-D speed of `rcm_position`, box-smoothed over 0.25 s and read
through a Schmitt trigger (on above 5 mm/s, off below 3; the noise floor is
~2 mm/s) with a 0.15 s debounce.

Produced by `scripts/label_steps_v3.py`. Hand corrections go through
`scripts/label_ui.py` (a local web UI) or `scripts/manual_labels.py` (CLI),
both writing `260712_manual.json` under the same one-way rule.

## Coverage

    phase              seconds   share   episodes
    lift                  1868   42.3 %       470
    grasp_approach        1024   23.2 %       470
    preparing              883   20.0 %       535
    hold                   602   13.6 %       470
    post_cut_retract        29    0.7 %         3
    cut_approach             9    0.2 %         3

    event            episodes
    grasp_close           470
    jaw_open              390
    cut_close               3

`jaw_open` is missing on 80 grasping episodes because the clip was already
recording with the jaw open — the opening happened before the first frame.
Those episodes still get `grasp_approach` from frame 0; inventing an event
frame that was never filmed would be worse than reporting none.

12 505 frames (2.6 % of the total) fall outside the MCU log; `uncovered_frames`
records the count per episode.

## Reliability — read before training on this

RELIABLE. `grasp_close` and the phases hanging off it. The event separates by
~30 points of grip, and `lift` / `hold` separate by 5× in 3-D speed (median
15.2 vs 2.9 mm/s).

CHECK BY EYE. `jaw_open` at the 55 % threshold, and therefore the
`preparing` / `grasp_approach` boundary. It is one threshold on one channel.

SPARSE. `cut_approach`, `cut_close`, `post_cut_retract` fire on 3 episodes.
Cutting is genuinely rare in this session, so cut perception cannot be trained
from it. Two more episodes had a cut event that closed *before* the grasp;
those are dropped and flagged in `cut_event_dropped`.

16 % of `hold` seconds have the left hand moving above 5 mm/s: after the first
sustained stop everything is `hold`, so re-manipulation is folded in.

## What changed

v1/v2 tested whether a tool was moving with |d dist/dt| — the rate of change of
rod INSERTION DEPTH, one scalar. Approach and lift are mostly lateral and pivot
motion, so they barely registered: over the 533 episodes with a pre-grasp
region the left hand's median speed there was 2.75 mm/s on `dist` against
17.01 mm/s in 3-D. The 4 mm/s threshold sat ABOVE the motion it was meant to
detect, and the leftover threshold noise (the raw decision flipped ~137 times
per episode) was absorbed by a run-length smoother that cascades: 81 % of
episodes had their whole pre-grasp region collapsed into one label. 96 % of
v2's `idle` seconds have the left hand actually moving.

v2 also began `lift` at a hard-coded grasp + 1.2 s, after the acceleration it
was supposed to be labelling, and ended it on a 2 mm/s test that is the noise
floor — so `lift` never ended, taking 41 % of all labelled time while `hold`
fell to 1.6 %.

## Format

    {"session": "260712", "episode": "20260712_112403",
     "frames": 941, "fps": 60.06,
     "grasp_event_t": 1783823051.85, "cut_event_t": 1783823058.59,
     "events":   {"jaw_open": 189, "grasp_close": 517, "cut_close": 921},
     "event_t":  {"jaw_open": 1783823046.4, ...},
     "steps": [{"f0": 0,   "f1": 189, "t0": ..., "t1": ..., "step": "preparing"},
               {"f0": 189, "f1": 517, "step": "grasp_approach"},
               {"f0": 517, "f1": 666, "step": "lift"},
               {"f0": 666, "f1": 741, "step": "hold"},
               {"f0": 741, "f1": 921, "step": "cut_approach"},
               {"f0": 921, "f1": 940, "step": "post_cut_retract"}],
     "lift_interval_t": [...], "uncovered_frames": 8,
     "label_version": 3, "grounding": {...}}

`f0`/`f1` and the event frames index the Blackmagic mp4 directly. `t0`/`t1` are
unix seconds, so the SurgiTag channels slice with the same numbers.
