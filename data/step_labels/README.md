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
        cut_approach       cutter coming in          (right jaw starts opening)
        post_cut_retract   backing out after the cut

    events, one frame each — each IS the frame its phase begins on

        grasp_open     the left jaw starts opening
        grasp_close    the left jaw starts closing on tissue
        cut            the cutter at its deepest advance

Every phase boundary is an instant of a jaw starting to move, and an event is
when the tool STARTS moving, not when it arrives:

    preparing | grasp_approach        left jaw starts OPENING
    grasp_approach | lift             left jaw starts CLOSING
    lift | cut_approach               right jaw starts OPENING
    cut_approach | post_cut_retract   the cut

Three come off the grip channels as threshold crossings on a jaw that is
already moving, with a small lead — the reviewer marks a gesture as it starts,
not where it arrives. The fourth is an extremum, which needs no threshold:

    boundary        channel              rule                   lead
    grasp_open      left grip            last up through 30     0.08 s before
    grasp_close     left grip            last down through 35   0.30 s before
    cut_approach    right grip           first rise of +10      —
    cut             right insertion      deepest advance        0.33 s before

The cutter's grip marks the cut too, and in the middle of the distribution it is
marginally better — a median 10 frames out against insertion's 12. Its tail is
what rules it out: mean 33 frames against 18, worst 812 against 178. A cutter
that opens and half-closes several times has no single plateau to find, while an
extremum cannot be fooled that way.

Every threshold and lead above was fitted on half the reviewed episodes and
scored on the other half; see *Measured against hand labels*. The v1 sticking
close is still the anchor `grasp_close` searches back from, kept as
`grasp_stuck_t`.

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
reproduces all seven reviewed episodes, for any ratio between 0.2 and 0.5.

`cut_approach` starts where the cutter's own grip rises by at least
`--cutter-open-gain` points. It cannot use the 55 % crossing the left jaw uses:
the cutter's grip sits around 45–55 and wobbles across that line — nine
spurious crossings on 112403 alone — and on 112042 the channel spans only 32–46
and never crosses at all.

Motion is the 3-D speed of `rcm_position`, box-smoothed over 0.25 s and read
through a Schmitt trigger (on above 5 mm/s, off below 3; the noise floor is
~2 mm/s) with a 0.15 s debounce.

Produced by `label_steps_v3.py`, which is the only implementation —
a second one under `src/rosota_preprocess/channel_events.py` was folded into it
and removed. Hand corrections go through
`label_ui.py` (a local web UI) or `manual_labels.py` (CLI),
both writing `260712_manual.json` under the same one-way rule.

## Coverage

    phase              seconds   share   episodes
    cut_approach          1813   41.1 %       462
    lift                   909   20.6 %       527
    grasp_approach         852   19.3 %       537
    preparing              492   11.1 %       545
    post_cut_retract       350    7.9 %       525

    event            episodes   missing
    grasp_open            537        27
    grasp_close           527        37
    cut                   525        39

An event and its phase boundary are the same number, read from the same place:
`grasp_open` IS the frame `grasp_approach` begins on, `grasp_close` IS the frame
`lift` begins on, `cut` IS the frame `post_cut_retract` begins on. They cannot
disagree. Where an event is missing its phase is missing too, and it breaks down:

    event          missing   no MCU file   not in the channel   missed
    grasp_open          27            14                    8        5
    grasp_close         37            14                   18        5
    cut                 39            30                    1        8

30 episodes have no MCU recording for one of the two boards, so they can carry no
events at all. The rest is a jaw that never opens or closes in the clip, and a
residue of 5 to 8 per event where the reviewer found the moment and the rule did
not.

12 505 frames (2.6 % of the total) fall outside the MCU log; `uncovered_frames`
records the count per episode.

## Reliability — read before training on this

RELIABLE. `grasp_close` and the phases hanging off it. The event separates by
~30 points of grip, and the raising inside `lift_interval_t` separates from the
holding after it by 5× in 3-D speed (median 15.2 vs 2.9 mm/s).



MEASURED AGAINST HAND LABELS. Seven episodes were reviewed frame by frame in
the UI, and the two grasp boundaries land exactly on four of the seven:

    episode   frames   grasp_open   grasp_close   cut_approach start
    112042       301            0             0    not found
    154802       305            0             0            +1
    155846       399            0             0          -138
    120227       525          +96           -62           -58
    114142       737          -48           +11           -57
    112403       941            0             0           +33
    122425      2086           -8           +12          -103
                                    (errors in frames, 60 fps)

    boundary               mean |error|   median   worst
    grasp_open                     22 f      0 f    96 f
    grasp_close                    12 f      0 f    62 f
    cut_approach start             65 f     58 f   138 f

Both grasp boundaries are exact on four of the seven and inside 0.4 s on
average. The cutter's opening is the weakest of the three: its grip sits around
45–55 and wobbles across any fixed threshold, so the rise is taken on its own
size instead (`--cutter-open-gain`), and on 112042 the whole channel spans only
32–46 and no opening is found at all. Seven episodes is still a thin basis —
review more and re-run `manual_labels.py score`.

DERIVED, BUT STILL NOT PROOF OF A CUT. `cut` is the cutter's deepest advance.
Whether tissue was actually divided at that instant is not something these
channels record.

`lift` runs to `cut_approach` or to the end of the episode, so raising, holding
and any re-manipulation are one label. Use `lift_interval_t` to separate the
part that is genuinely still moving.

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
