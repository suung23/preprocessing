"""The five sentences, and the commands they stand for.

The one thing these must not let through is the failure that made the grasp
impossible: a target that says "close" while carrying the aperture a sensor
reads with tissue in the jaw. The rig latches at a commanded 1e-6, the sensor
reads 14.5, and no amount of training closes that gap.
"""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from rosota_preprocess import language_phases as lp  # noqa: E402


class TestVocabulary:
    def test_five_phases_and_five_sentences(self):
        assert len(lp.PHASES) == 5
        assert [lp.prompt(p) for p in lp.PHASES] == list(lp.PROMPTS[p] for p in lp.PHASES)

    def test_every_phase_has_a_sentence_and_a_setpoint(self):
        assert set(lp.PROMPTS) == set(lp.PHASES)
        assert set(lp.SETPOINTS) == set(lp.PHASES)

    def test_the_sentences_are_distinct(self):
        assert len(set(lp.PROMPTS.values())) == len(lp.PHASES)

    def test_the_order_is_the_labellers_order(self):
        assert lp.PHASES == ("preparing", "grasp_approach", "lift",
                             "cut_approach", "post_cut_retract")
        assert [lp.index(p) for p in lp.PHASES] == [0, 1, 2, 3, 4]

    def test_an_unknown_phase_is_refused_not_guessed(self):
        with pytest.raises(KeyError):
            lp.prompt("hold the appendix still")


class TestSetpoints:
    def test_the_jaw_is_open_while_taking_hold(self):
        assert lp.setpoints("grasp_approach").left == lp.OPEN

    def test_it_is_commanded_fully_shut_from_the_lift_onward(self):
        """Not 14.5, which is what the sensor reads with tissue in the way."""
        for phase in ("lift", "cut_approach", "post_cut_retract"):
            assert lp.setpoints(phase).left == 0.0, phase
            assert lp.MEASURED_MEDIAN_APERTURE[phase]["left"] > 10.0, (
                f"{phase}: the measured aperture is not the command, and this "
                "test exists because they were once the same number")

    def test_the_clipper_is_shut_until_its_own_approach(self):
        for phase in ("preparing", "grasp_approach", "lift"):
            assert lp.setpoints(phase).right == lp.SHUT, phase
        for phase in ("cut_approach", "post_cut_retract"):
            assert lp.setpoints(phase).right == lp.OPEN, phase

    def test_preparing_leaves_the_jaw_as_recorded(self):
        """Nothing has happened yet; inventing a command would be a fourth rule."""
        assert lp.setpoints("preparing").left is None

    def test_setpoints_take_the_phase_the_target_lands_in(self):
        by_name = lp.setpoints("lift")
        by_index = lp.setpoints(lp.index("lift"))
        assert by_name == by_index


class TestEvents:
    def test_each_event_starts_a_phase(self):
        assert set(lp.EVENT_STARTS_PHASE) == set(lp.EVENTS)
        for event, phase in lp.EVENT_STARTS_PHASE.items():
            assert phase in lp.PHASES, event

    def test_the_close_starts_the_lift(self):
        """The boundary and the event are one frame, so they cannot disagree."""
        assert lp.EVENT_STARTS_PHASE["grasp_close"] == "lift"


class TestSpec:
    def test_it_hashes_itself(self):
        s = lp.spec(source="final.jsonl", episodes=552)
        body = {k: v for k, v in s.items() if k != "sha256"}
        import hashlib
        assert s["sha256"] == hashlib.sha256(
            json.dumps(body, indent=2, sort_keys=True).encode()).hexdigest()[:16]

    def test_the_hash_moves_when_a_sentence_moves(self, monkeypatch):
        before = lp.spec(source="x")["sha256"]
        monkeypatch.setitem(lp.PROMPTS, "lift", "raise the appendix")
        assert lp.spec(source="x")["sha256"] != before

    def test_it_states_the_gripper_scale_it_assumes(self):
        s = lp.spec(source="x")
        assert s["gripper"] == {"zero_is": "shut", "hundred_is": "open"}
        assert s["action_semantics"]["gripper"] == "controller_setpoint"
        assert s["action_semantics"]["destination_phase_key"] == "phase_next"

    def test_it_carries_the_measurement_the_decision_rests_on(self):
        s = lp.spec(source="x")
        assert s["measured_median_aperture"]["lift"]["left"] == 14.5
