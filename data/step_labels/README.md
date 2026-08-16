# Step labels — 260712 ex vivo rabbit, endoscope view

`260712_step_labels.jsonl` — one row per episode, run-length encoded surgical
step over the endoscope video timeline.

## Provenance

Derived from the SurgiTag channels, not hand-annotated and not model-inferred.
The instruments log at 100 Hz on the same unix clock the HyperDeck stamps its
clips with, so what the tools were doing at each frame is recorded rather than
guessed:

    grip (board 4 = left grasper, 5 = right cutter)  jaw openness 0..100
    dist                                             rod insertion depth, mm

Phase boundaries are anchored on EVENTS, not on jaw state: the grasp and cut
times are the first close that STICKS (jaw was open, goes shut, stays shut
0.4 s). Reading state alone labelled 80 % of everything a cut, because most
cutter channels sit parked at 0.

Produced by `tools/label_steps.py` (Rosota-Simulator).

## Coverage

564 of 585 episodes. 3 episodes have corrupt h5 (listed in
`260712_unreadable.json`); the rest lack video or a board file.
74 minutes of endoscope video labelled.

    grasp_close      1535 s   34.8 %   468 episodes
    hold              780 s   17.7 %   326
    grasp_approach    772 s   17.5 %   253
    idle              641 s   14.5 %   223
    reposition        489 s   11.1 %   161
    lift              144 s    3.3 %    40
    withdraw           40 s    0.9 %     3
    cut_approach        9 s    0.2 %     3
    cut_close           5 s    0.1 %     5

## Reliability — read before training on this

Validated two ways: against the channels themselves, and by eye against the
video.

RELIABLE. `grasp_close` and `hold` separate by ~30 percentage points of grip
(15.6 / 18.1 % against 45.4-45.9 % for the open-jaw labels), and `hold` also
has the lowest insertion rate (3.0 mm/s vs 6-9). Spot-checked on 8 random
episodes: the `hold` frames show the grasper holding pale tubular tissue in
every case, and no episode has the steps out of order.

NOT RELIABLE. `idle`, `reposition` and `grasp_approach` do not separate:
45.8 / 45.9 / 45.4 % grip and 6.7 / 6.2 / 8.8 mm/s insertion rate. The
motion test is below the noise floor of the differentiated `dist` signal, so
these three are effectively one label wearing three names — about 44 % of the
labelled time. Treat them as a single "not engaged" class, or re-derive with a
smoothed derivative.

SPARSE AND SUSPECT. `cut_close` fires on 5 episodes; one inspected sample
(114142) is a false positive — the cutter closed clear of tissue on its way
out of frame. Cutting is genuinely rare in this session, so cut perception
cannot be trained from it either way.

## Format

    {"session": "260712",
     "episode": "20260712_110136",
     "frames": 1171, "fps": 60.1,
     "boards": {"left": true, "right": true},
     "grasp_event_t": 1783821722.4,      # unix, null if never
     "cut_event_t": null,
     "steps": [{"f0": 0,    "f1": 322,  "t0": ..., "t1": ..., "step": "idle"},
               {"f0": 322,  "f1": 433,  "step": "grasp_approach"},
               {"f0": 433,  "f1": 698,  "step": "grasp_close"},
               {"f0": 698,  "f1": 1170, "step": "hold"}]}

`f0`/`f1` index the Blackmagic mp4 directly. `t0`/`t1` are unix seconds, so
the SurgiTag channels can be sliced with the same numbers.

Map to the 5-letter taxonomy in `VLA/ops/train/phase_label.py` with:

    idle, reposition, grasp_approach, cut_approach, withdraw -> D/E
    grasp_close, lift -> B      hold -> C      cut_close -> A

so these and the VLM's labels can be cross-checked against each other.
