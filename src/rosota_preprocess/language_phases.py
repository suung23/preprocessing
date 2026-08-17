"""The five sentences a policy is conditioned on, and what each one commands.

The phases come from ``260712_step_labels_final.jsonl`` -- the reviewed
labelling, 552 episodes, 198 of them corrected frame by frame by hand. This
module does two things and nothing else: it names each phase in the language the
model is trained on, and it says what the two grippers should be COMMANDED to do
under that name.

Why the second part exists
--------------------------
The recorded gripper channel is a measured aperture, not a command. Measured
over the 192 readable episodes of the final labelling, the left jaw reads:

    preparing         11.0     grasp_approach    65.0
    lift              14.5     cut_approach      15.0     post_cut_retract  15.0

"Closed on tissue" reads 14.5, not 0, because the tissue is in the way. A policy
trained on that number learns to ask for 14.5 -- and the rig latches a grasp only
when the COMMANDED fraction is at or below 1e-6, so such a policy can never
close a grasp no matter how well it is placed. That is not a hypothesis: a run
whose minimum command over the whole episode was 4.90 held tissue between its
jaws on 13 steps and latched on none of them.

So the pose channels are left exactly as recorded and the two gripper channels
are replaced by the setpoint the phase implies. The same table, for the right
clipper, is what fixes the other end:

    preparing          0.0     grasp_approach     0.0
    lift               0.0     cut_approach      77.0     post_cut_retract  80.0

The clipper is shut until the cut approach begins and open from there on, which
is what the labeller's own boundary says: cut_approach starts when the cutter
starts opening its jaw.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json

# The labeller's one-way order. A run may stop early but may never go back, so
# the index doubles as "how far the episode got".
PHASES = (
    "preparing",
    "grasp_approach",
    "lift",
    "cut_approach",
    "post_cut_retract",
)

# One imperative per phase, naming the arm and the goal rather than the
# mechanism. The wording keeps the vocabulary the earlier labelling used --
# "the appendix", "the jaws", "the clipper" -- so a model fine-tuned on the old
# eight-sentence set is not being asked to relearn the nouns as well.
PROMPTS = {
    "preparing": "approach the appendix",
    "grasp_approach": "close the jaws on the appendix",
    "lift": "lift the appendix",
    # "open" was in this sentence and came out: the clipper's open state is
    # commanded by the setpoint channel below, not chosen by the model, so
    # naming it describes something the policy neither observes nor controls.
    # The target stays, because that is what the arm is being sent to.
    "cut_approach": "advance the clipper to the appendix",
    "post_cut_retract": "withdraw the clipper",
}

SHUT, OPEN = 0.0, 100.0

# What the controller is told, per phase, on the 0 = shut / 100 = open scale.
# None means "leave the recorded action alone".
#
# The left jaw opens to receive the appendix during grasp_approach and is shut
# from the lift onward -- shut being the exact zero the rig's latch tests for,
# not the 14.5 the sensor reads with tissue between the jaws. The clipper is
# shut until its own approach begins.
SETPOINTS = {
    "preparing":        {"left": None, "right": SHUT},
    "grasp_approach":   {"left": OPEN, "right": SHUT},
    "lift":             {"left": SHUT, "right": SHUT},
    "cut_approach":     {"left": SHUT, "right": OPEN},
    "post_cut_retract": {"left": SHUT, "right": OPEN},
}

# What the measurement above actually was, kept next to the decision it drove so
# that a future reader can check the decision rather than trust it.
MEASURED_MEDIAN_APERTURE = {
    "preparing":        {"left": 11.0, "right": 0.0},
    "grasp_approach":   {"left": 65.0, "right": 0.0},
    "lift":             {"left": 14.5, "right": 0.0},
    "cut_approach":     {"left": 15.0, "right": 77.0},
    "post_cut_retract": {"left": 15.0, "right": 80.0},
}

# The instants the boundaries rest on. They are events, not phases: a jaw
# opening takes one frame, and giving it a phase of its own was what put a
# sentence on frames where nothing was happening.
EVENTS = ("grasp_open", "grasp_close", "cut")
EVENT_STARTS_PHASE = {
    "grasp_open": "grasp_approach",
    "grasp_close": "lift",
    "cut": "post_cut_retract",
}


def index(phase: str) -> int:
    try:
        return PHASES.index(phase)
    except ValueError as exc:
        raise KeyError(f"{phase!r} is not one of {PHASES}") from exc


def prompt(phase: str | int) -> str:
    name = PHASES[phase] if isinstance(phase, int) else phase
    if name not in PROMPTS:
        raise KeyError(f"no prompt for {name!r}")
    return PROMPTS[name]


@dataclasses.dataclass(frozen=True)
class Setpoint:
    left: float | None
    right: float | None


def setpoints(phase_next: str | int) -> Setpoint:
    """What to command for a target that LANDS in ``phase_next``.

    The convention is ``action[t] == state[t + 1]``: a target belongs to the
    phase it lands in, not the one it left. Applying the table to the phase at
    ``t`` instead would command the jaw to shut one step before the reviewer says
    it shut.
    """
    name = PHASES[phase_next] if isinstance(phase_next, int) else phase_next
    if name not in SETPOINTS:
        raise KeyError(f"no setpoint for {name!r}")
    s = SETPOINTS[name]
    return Setpoint(left=s["left"], right=s["right"])


def spec(*, source: str, episodes: int | None = None) -> dict:
    """The contract a consumer must understand before training on this.

    Carries its own sha256. A dataset whose spec does not hash to what it claims
    has been edited by hand, and the training side is expected to refuse it
    rather than interpret it.
    """
    body = {
        "version": 1,
        "source": source,
        "phases": list(PHASES),
        "prompts": [PROMPTS[p] for p in PHASES],
        "events": list(EVENTS),
        "event_starts_phase": dict(EVENT_STARTS_PHASE),
        "gripper": {"zero_is": "shut", "hundred_is": "open"},
        "action_semantics": {
            "gripper": "controller_setpoint",
            "destination_phase_key": "phase_next",
            "pose": "source_next_state",
            "per_phase": {p: SETPOINTS[p] for p in PHASES},
            "otherwise": "source action unchanged",
        },
        "measured_median_aperture": MEASURED_MEDIAN_APERTURE,
        "one_way": " < ".join(PHASES),
    }
    if episodes is not None:
        body["episodes"] = int(episodes)
    body["sha256"] = hashlib.sha256(
        json.dumps(body, indent=2, sort_keys=True).encode()).hexdigest()[:16]
    return body
