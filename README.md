# rosota-preprocess

**Preprocessing v1.0** — recorded surgical teleoperation in, a training-ready
dataset out, with the contracts written down so the next stage can refuse to run
on something it does not understand.

This repository holds only preprocessing. It does not train, evaluate, deploy or
talk to a simulator. Its output is a dataset plus a set of machine-checkable
claims about that dataset; what consumes them is not its concern.

## Run these

The files at the top of the tree are the step-label pipeline. They need
`numpy` and `h5py`; the UI also needs `ffmpeg`. Nothing else.

```bash
export ROOT=/data4/.../surgilogger_collected_data_260712_appendectomy_exvivo

# 1. derive the labels from the instrument channels  (30 s, no video needed)
python3 label_steps_v3.py --root $ROOT \
    --src data/step_labels/260712_step_labels.jsonl \
    --out data/step_labels/260712_step_labels_v3.jsonl

# 2. review them by eye and fix what is wrong  -> http://127.0.0.1:8765
python3 label_ui.py --root $ROOT \
    --labels data/step_labels/260712_step_labels_v3.jsonl \
    --manual data/step_labels/260712_manual.json --all

# 3. see how the derivation scores against what you reviewed
python3 manual_labels.py score --root $ROOT \
    --src data/step_labels/260712_step_labels.jsonl \
    --manual data/step_labels/260712_manual.json

# 3b. which episodes are missing an event, and why
python3 list_gaps.py --root $ROOT \
    --labels data/step_labels/260712_step_labels_v3.jsonl \
    --manual data/step_labels/260712_manual.json

# 4. merge the two into the file downstream reads
python3 manual_labels.py apply \
    --labels data/step_labels/260712_step_labels_v3.jsonl \
    --manual data/step_labels/260712_manual.json \
    --out    data/step_labels/260712_step_labels_final.jsonl
```

### The 260830 in-vivo session

A second session, four phases and no events, on its own labeller. The machinery
around it — the manual file, the one-way check, `score`, `tune`, the review UI —
is the same code, pointed at a different taxonomy with `--taxonomy 260830`.

```bash
export R=/data/rabbit_data/surgilogger_collected_data_260830_rabbit

# 1. decide which episodes may be used, and record why  (rebuilds, not a list)
python3 build_exclusions_260830.py --root $R

# 2. derive the four phases                             (~2 min, no video needed)
python3 label_steps_260830.py --root $R \
    --out data/step_labels/260830_step_labels.jsonl

# 3. review by eye  -> http://127.0.0.1:8765  (no transcode: the clips play as recorded)
python3 label_ui.py --taxonomy 260830 --root $R \
    --labels data/step_labels/260830_step_labels.jsonl \
    --manual data/step_labels/260830_manual.json --all

# 4. score the derivation against what you reviewed, then fit the thresholds
python3 manual_labels.py --taxonomy 260830 score --root $R \
    --src data/step_labels/260830_step_labels.jsonl \
    --manual data/step_labels/260830_manual.json
```

    grasper_approach -> appendix_lift -> cut_approach -> appendix_cut
                     (1) grasper grip  (2) cutter grip (3) cautery pedal

882 usable episodes of 1012 recorded, 138.6 minutes. The cut is **read** from
the electrocautery pedal rather than inferred from the cutter's advance, which
is the one boundary 260712 could never ground. Boundaries 1 and 2 still carry
260712's constants and have **not** been fitted on this session —
`data/step_labels/260830_README.md` says what that means before you train on it,
along with the 153 episodes whose jaw sensor died and need a boundary marked by
eye.

| file | what it does |
| --- | --- |
| [`label_steps_v3.py`](label_steps_v3.py) | derives every phase boundary from the two grip channels and the cutter's insertion depth |
| [`label_steps_260830.py`](label_steps_260830.py) | the 260830 four-phase labeller; the cut comes off the cautery pedal |
| [`session_260830.py`](session_260830.py) | that session's layout: episode-first MCU folders, per-section board-to-arm map, time-matched streams |
| [`build_exclusions_260830.py`](build_exclusions_260830.py) | reconstructs the exclusion criteria and writes the usable set |
| [`label_ui.py`](label_ui.py) | local browser UI: drag boundaries and event pins, auto-saving |
| [`manual_labels.py`](manual_labels.py) | `seed` · `check` · `score` · `tune` · `apply` |
| [`list_gaps.py`](list_gaps.py) | names the episodes missing an event, and separates the ones worth reviewing from the ones with no recording |
| [`visualize_step_labels.py`](visualize_step_labels.py) | renders labels over the video as an mp4 |

> **처음 오신 분은 [docs/step-labels-onboarding.ko.md](docs/step-labels-onboarding.ko.md)
> 부터 보세요.** 데이터가 하나도 없는 컴퓨터를 가정해 전 과정을 한국어로 적어
> 두었습니다 — NAS에서 무엇을 얼마나 받아야 하는지, `data/step_labels/`를 어떻게
> 갱신하는지, 검토 UI를 어떻게 띄우는지까지.

## What v1.0 ships

`data/step_labels/260712_step_labels_final.jsonl` — 552 episodes of the 260712
ex-vivo rabbit session, five phases and three event frames each, on the
endoscope's own 60 fps timeline.

    preparing → grasp_approach → lift → cut_approach → post_cut_retract
                    ↑                ↑             ↑            ↑
               grasp_open      grasp_close    (cutter opens)   cut

Every boundary is read off an instrument channel, never guessed, and each of the
three events IS the frame its phase begins on, taken from the same place, so the
two can never disagree. The labels can only advance along that order — zero
backwards transitions in 564 episodes.
198 of them were reviewed frame by frame by hand; the derivation is fitted on
half of those and scored on the other half, agreeing with the reviewer on a
median 87.6 % of frames per episode on the half it never saw.

`data/step_labels/README.md` carries the per-boundary error table, what is
reliable, and what is not. Read it before training on this.

## Why it is a separate thing

A dataset that is nearly right is worse than one that is obviously wrong,
because the training run succeeds and the numbers look reasonable. Every check
in this repository exists because something already got through:

| what happened | what now catches it |
| --- | --- |
| The label `close the jaws on the appendix` was cut from an inherited boundary, not from the jaw. At the moment the jaw actually closed, the sentence in force was `advance the clipper` in **55.7%** of episodes and `close the jaws` in **11.8%**. | Stage 2 grounds the closing phase in `observation.state[9]` itself: a run of four-step windows with at least 3 closing increments and a net close of at least 4 units. |
| The gripper channel is a *measured* aperture. It cannot reach zero with tissue in the jaw, so a policy trained on it never issues the shut command a controller needs to latch. Only **7.3%** of the segments carrying the close sentence ever commanded a shut jaw; the per-episode minimum was 15.0 on a 0–100 scale. | Stage 2 rewrites the gripper channel to a **controller setpoint** and records the rule in `meta/phase_spec.json`. Pose channels stay byte-identical, and a validator proves it. |
| An action chunk that crosses a phase boundary trains the language backbone on a sentence that does not describe its own targets. **99.4%** of anchors crossed one. | Stage 3 filters the anchor population *at the dataset boundary*, before tokenisation, and emits a manifest with sha256s so a training run can prove it sampled the population it claims. |
| A packed model once shipped one checkpoint's weights under another checkpoint's label. | Every stage writes provenance — source path, version, sha256 — and downstream tooling is expected to verify rather than trust. |

## The pipeline

```
raw HDF5 sessions
  │
  │  1. to_lerobot            python -m rosota_preprocess.to_lerobot --extras
  ▼
LeRobot dataset  (observation.state[20], action[20], force[6], gravity[6], endoscope)
  │
  │  2. label_substeps        python scripts/label_substeps.py --src <in> --out <name> \
  │                                  --horizon 4 --missing-close drop
  ▼
labelled dataset  (+ task_index, phase, phase_next, meta/phase_spec.json)
  │
  │  3. phase_anchors         (library) build_phase_anchor_plan(..., horizon, balance)
  ▼
the exact anchor population a training run may sample, with sha256s
  │
  │  4. controller dataset    python scripts/build_controller_dataset.py --src <in>
  ▼
controller-native deltas, retimed to the rig's own envelope
```

Stages 2–4 read parquet directly. Only stage 1 needs LeRobot installed.

### `scripts/label_vla_steps.py` — the v1 labeller, kept for provenance

This is the original rule-based pass, and it is retained for one reason: it
produced `data/step_labels/260712_step_labels.jsonl`, which the current
derivation still reads for each episode's frame count and timing. Run it when a
new session arrives; do not train on its labels. Its nine-step taxonomy and its
`dist`-based motion test were both replaced — see *What changed* in
`data/step_labels/README.md` for the measurements that retired them.

Inputs per episode are the Blackmagic endoscope `.mp4` plus its `.h5` time
anchor, and the MCU board-4 (left gripper) and board-5 (right cutter) `.h5`
files. The script constructs video time as `start_unix + frame / fps`, linearly
interpolates `grip` and insertion `dist` to that timeline, detects the first
open-to-closed jaw transition that remains closed for 0.4 s, assigns the nine
steps (`idle`, `reposition`, `grasp_approach`, `grasp_close`, `lift`, `hold`,
`cut_approach`, `cut_close`, `withdraw`), absorbs runs shorter than 0.25 s, and
writes run-length-encoded JSONL.

```bash
python scripts/label_vla_steps.py \
  --root /home/medisc/Datasets \
  --session 260712 \
  --out ./steps
```

The output is `<out>/260712_steps.jsonl`, with `f0`, `f1`, `t0`, `t1`, and
`step` per contiguous run. `--coarse` maps the fine steps to the VLA A–E
taxonomy. This script does not apply the separately measured Blackmagic
latency correction; use it when reproducing the original VLA labels exactly.

### 1. `to_lerobot` — sessions to a dataset

Reads the recorded HDF5 sessions and writes a LeRobot dataset at 30 fps.
`--extras` adds the force and gravity blocks, which are separate features rather
than extra state dimensions so that a run can be trained without them and the
difference is visible in the config rather than hidden in a slice.

**The action convention is `action[t] == observation.state[t + 1]`.** Everything
downstream depends on it: a target belongs to the phase it *lands in*, which is
why stage 2 emits `phase_next` and not only `phase`.

### 2. `label_substeps` — eight sentences, grounded in what moved

Cuts eight monotone segments per episode from the measured channels:

```
0 approach the appendix          4 advance the clipper
1 line up the jaws on the appendix 5 hold the appendix still
2 close the jaws on the appendix  6 line up the clipper
3 lift the appendix               7 open the clipper
```

The closing phase is found in the jaw channel, not inherited from an earlier
labelling. `--missing-close error` (the default) refuses to build when an
episode has no measured close; `--missing-close drop` rejects those episodes and
records their ids. Episodes with no pre-grasp frames at all are labelled
downstream-only rather than being given invented phases.

It then rewrites the gripper channels to controller setpoints — left to `0.0`
(shut) where `phase_next >= 2`, right to `100.0` (open) where `phase_next == 7`
— and records the rule in `meta/phase_spec.json`:

```json
"action_semantics": {
  "gripper": "controller_setpoint",
  "left":  {"value": 0.0,   "meaning": "shut", "when": "phase_next >= 2"},
  "right": {"value": 100.0, "meaning": "open", "when": "phase_next == 7"},
  "pose": "source_next_state",
  "otherwise": "source action unchanged"
}
```

A consumer that does not understand `action_semantics` must refuse the dataset.
The spec carries its own `sha256`, and `--horizon` is part of it: the v3 close
grounding is defined at horizon 4 and the labeller will not emit a spec for any
other.

### 3. `phase_anchors` — the population, not just the filter

`build_phase_anchor_plan(episode_index, task_index, phase_next, horizon)`
returns the exact rows a training run may use as anchors, having checked that
every episode-clamped destination in the window carries the anchor's own phase.
It verifies the dataset's own invariants first — `phase_next[t] == task_index[t+1]`
inside every episode, self-repeating on the final hold — and refuses rather than
silently producing a smaller population.

`balance="equal"` repeats the survivors of thin phases up to the largest phase.
That is a real intervention and it is recorded: `manifest()` returns per-phase
counts and sha256s of both the unique and the virtual index arrays, so a run can
assert it sampled what it says it sampled.

Balancing amplifies whatever the labels mean. It is worth reading the per-phase
counts before trusting a balanced run.

### 4. controller dataset — deltas the rig can execute

`controller_timeline` and `controller_dataset` turn absolute poses into the
incremental, per-sub-step commands a controller integrates, retimed into the
rig's envelope. Absolute pose in an operator-zeroed frame is not a control
target; the canonical action space cancels the zero.

## Validating a build

```bash
pytest                                   # 29 tests, no dataset required
python scripts/check_action_space.py     # round-trips the action-space maths
python scripts/action_audit.py           # what the actions are, against the envelope
python scripts/controller_timeline_report.py
```

The current build of record:

| | train | val |
| --- | --- | --- |
| episodes | 396 | 43 |
| frames | 89,299 | 8,401 |
| tasks | 8 | 8 |
| labeller | v3 | v3 |
| `phase_spec.sha256` | `6cb745c11071c487` | `ee4e7a402383b62a` |

## What is deliberately not here

Training, checkpoint packing, policy code, simulator adapters, evaluation. They
live in the training repository and depend on this one's *outputs*, never on its
internals. If a change here would break them, it will break them at the contract
— a spec hash that no longer matches, or an `action_semantics` block they refuse
— and not silently.
