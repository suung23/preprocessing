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
        grasp_approach     jaw open, moving in       (grasp_open -> grasp_close)
        lift               specimen taken and held   (grasp_close onward)
        cut_approach       cutter coming in          (last 65 % of
                                                    grasp_close..cut)
        post_cut_retract   backing out after the cut

    events, one frame each, null when not in the clip

        grasp_open     first sample of the rise that opens the left jaw
        grasp_close    first sample of the fall that closes it on tissue
        cut            the cutter's deepest advance, on its own insertion
                       depth: it stops going in and comes back out

An event is when the tool STARTS moving, not when it arrives. The v1 sticking
close is only the anchor `grasp_close` walks back from, and is kept as
`grasp_stuck_t`; the walk-back moves the event a median 0.41 s earlier.

The specimen stays held once raised, so holding is not a phase of its own;
`lift_interval_t` records the stretch that is genuinely still moving.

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

`grasp_close` walks back to where the jaw began to fall from the FIRST close
that is a serious grasp, and `grasp_open` from the last opening before it.
Which close counts is judged inside its own episode: a close qualifies when it
is held at least 30 % as long as the longest close there
(`--grasp-hold-ratio`). Neither "first" nor "longest" works on its own — on
114142 the first close is a 1.06 s squeeze and the real grasp lasts 6.39 s,
while on 122425 the jaw closes six times and the reviewer marked the first at
6.70 s although the longest is 9.72 s near the end. The relative test
reproduces all six reviewed episodes, for any ratio between 0.2 and 0.5. Reading jaw
state alone labelled 80 % of everything a cut, because most cutter channels sit
parked at 0 — which is also why `cut` is no longer read from the cutter's jaw
at all, but from the distance between the two tips.

Motion is the 3-D speed of `rcm_position`, box-smoothed over 0.25 s and read
through a Schmitt trigger (on above 5 mm/s, off below 3; the noise floor is
~2 mm/s) with a 0.15 s debounce.

Produced by `scripts/label_steps_v3.py`. Hand corrections go through
`scripts/label_ui.py` (a local web UI) or `scripts/manual_labels.py` (CLI),
both writing `260712_manual.json` under the same one-way rule.

## Coverage

    phase              seconds   share   episodes
    cut_approach          1540   34.9 %       440
    preparing             1072   24.3 %       541
    lift                  1027   23.3 %       470
    grasp_approach         631   14.3 %       458
    post_cut_retract       145    3.3 %       194

    event            episodes
    grasp_close           470
    cut                   440
    grasp_open            382

`grasp_open` is missing on 88 grasping episodes because the clip was already
recording with the jaw open — the opening happened before the first frame.
Those episodes still get `grasp_approach` from frame 0; inventing an event
frame that was never filmed would be worse than reporting none.

12 505 frames (2.6 % of the total) fall outside the MCU log; `uncovered_frames`
records the count per episode.

## Reliability — read before training on this

RELIABLE. `grasp_close` and the phases hanging off it. The event separates by
~30 points of grip, and the raising inside `lift_interval_t` separates from the
holding after it by 5× in 3-D speed (median 15.2 vs 2.9 mm/s).

CHECK BY EYE. `grasp_open` at the 55 % threshold, and therefore the
`preparing` / `grasp_approach` boundary. It is one threshold on one channel.

MEASURED AGAINST HAND LABELS. Six episodes were reviewed frame by frame in the
UI. The derived labels agree with them on 77 % of frames overall, and the two
grasp events land exactly on four of the six:

    episode   frames   agree    grasp_open   grasp_close   cut
    112403       941     96 %            0             0   +31
    112042       301     96 %            0             0   -11
    155846       399     90 %            0             0   +14
    122425      2086     86 %           -8           +12   -20
    114142       737     82 %          -48           +11    +1
    154802       305     82 %            0             0   +10
    weighted    4769     88 %      (event errors in frames, 60 fps)

Every event lands within half a second and the two grasp events are exact on
four of the six. `cut_approach` is where the rest goes, and it is why the
lead-in is proportional rather than a fixed number of seconds: the reviewer
allows 2.3 s on a 5 s episode and 15.6 s on a 35 s one, but as a share of
`grasp_close..cut` that is a steady 0.46–0.89, median 0.66. A fixed 3 s is
closer in the median (28 frames against 36) but three times worse at its worst
(758 against 253), and it leaves `lift` empty on episodes where the cut comes
quickly. Six episodes is still a thin basis — review more and re-run
`manual_labels.py score`.

CHECK BY EYE. `cut` is a motion turning point, not a cutting action: the cutter
advanced at least 12 mm (`--cut-advance-mm`) and then stopped going in. It
fires on 440 of the 470 grasping episodes. Whether tissue was actually divided
at that instant is not something these channels record, so do not read the
label as proof of a cut.

`lift` runs to the end of the episode, so raising, holding and any
re-manipulation are one label. Use `lift_interval_t` to separate them.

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
was supposed to be labelling, and split it from a `hold` phase on a 2 mm/s
test — the noise floor of the smoothed signal, so the split was meaningless:
`lift` took 41 % of all labelled time and `hold` fell to 1.6 %. v3 records the
grasp as an instant, starts `lift` there, and drops the split.

## Format

    {"session": "260712", "episode": "20260712_112403",
     "frames": 941, "fps": 60.06,
     "grasp_event_t": 1783823051.85, "cut_event_t": 1783823058.59,
     "events":   {"grasp_open": 189, "grasp_close": 517, "cut": 921},
     "event_t":  {"grasp_open": 1783823046.4, ...},
     "steps": [{"f0": 0,   "f1": 189, "t0": ..., "t1": ..., "step": "preparing"},
               {"f0": 189, "f1": 517, "step": "grasp_approach"},
               {"f0": 517, "f1": 741, "step": "lift"},
               {"f0": 741, "f1": 921, "step": "cut_approach"},
               {"f0": 921, "f1": 940, "step": "post_cut_retract"}],
     "lift_interval_t": [...], "uncovered_frames": 8,
     "label_version": 3, "grounding": {...}}

`f0`/`f1` and the event frames index the Blackmagic mp4 directly. `t0`/`t1` are
unix seconds, so the SurgiTag channels slice with the same numbers.
