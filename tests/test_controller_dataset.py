from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot


sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from rosota_preprocess import action_space as A  # noqa: E402
from rosota_preprocess.controller_dataset import (  # noqa: E402
    retime_and_segment,
    valid_native_anchor_indices,
    valid_segment_anchors,
)
from rosota_preprocess.controller_timeline import POSE_INDICES, integrate_rcm_actions  # noqa: E402


def _arm(position, grip):
    return np.concatenate([position, A.rot6d_of(Rot.identity()), [grip]]).astype(np.float32)


def _fixture():
    # Transition 1 crosses phase 0 -> 1 and is deliberately large enough to
    # expand. All of its native ticks must disappear, not merely its last tick.
    state = np.stack(
        [
            np.r_[_arm([130, 0.0, 0], 80), _arm([130, 5, 0], 40)],
            np.r_[_arm([130, 0.2, 0], 75), _arm([130, 5, 0], 40)],
            np.r_[_arm([130, 1.7, 0], 60), _arm([130, 5, 0], 40)],
            np.r_[_arm([130, 1.9, 0], 30), _arm([130, 5, 0], 40)],
            np.r_[_arm([130, 2.1, 0], 20), _arm([130, 5, 0], 40)],
        ]
    ).astype(np.float32)
    action = np.concatenate([state[1:], state[-1:]], axis=0)
    task = np.array([0, 0, 1, 1, 1], dtype=np.int64)
    phase_next = np.r_[task[1:], task[-1]]
    # Explicit v3 destination setpoint: cross transition and all later actions
    # command shut, independently of measured aperture.
    action[phase_next >= 1, 9] = 0.0
    return state, action, task, phase_next


def test_every_expanded_cross_phase_tick_is_excluded_and_segments_hold():
    state, action, task, phase_next = _fixture()
    result = retime_and_segment(state, action, task, phase_next, source_episode=7)

    crossing = 1
    assert result.source_cross_transition.tolist() == [False, True, False, False]
    assert result.expanded_cross_tick.sum() == result.timeline.expansion[crossing]
    assert len(result.segments) == 2
    assert result.manifest()["excluded_expanded_cross_phase_ticks"] == int(
        result.timeline.expansion[crossing]
    )

    emitted_source_transitions = np.concatenate([segment.source_transition for segment in result.segments])
    assert crossing not in emitted_source_transitions
    for index, segment in enumerate(result.segments):
        assert segment.source_episode == 7
        assert np.all(segment.phase_next == segment.task_index)
        assert np.all(segment.action_phase == segment.task_index)
        if index < len(result.segments) - 1:
            assert segment.phase_valid[-1] == 0
            assert not np.any(valid_segment_anchors(segment, 4) >= len(segment.state) - 3)
        else:
            assert np.all(segment.phase_valid == 1)
        reached = integrate_rcm_actions(segment.action, segment.state[0])
        np.testing.assert_allclose(
            reached[:-1, POSE_INDICES], segment.state[:, POSE_INDICES], rtol=0, atol=2e-5
        )
        np.testing.assert_allclose(
            reached[-1, POSE_INDICES], segment.state[-1, POSE_INDICES], rtol=0, atol=2e-5
        )


def test_cross_phase_close_setpoint_never_leaks_under_old_prompt():
    state, action, task, phase_next = _fixture()
    result = retime_and_segment(state, action, task, phase_next)
    before, after = result.segments

    assert before.task_index == 0
    # Only the pre-boundary transition remains; its original measured/open
    # setpoint is retained. The crossing source action's zero never enters it.
    assert np.all(before.action[:, 6] == before.action[0, 6])
    assert before.action[0, 6] != 0.0
    assert after.task_index == 1
    assert np.all(after.action[:, 6] == 0.0)


def test_causal_source_frame_map_survives_episode_split():
    state, action, task, phase_next = _fixture()
    result = retime_and_segment(state, action, task, phase_next)
    for segment in result.segments:
        assert np.all(segment.source_observation <= segment.source_position + 1e-12)
        assert np.all(np.diff(segment.timestamp) > 0)
        np.testing.assert_allclose(np.diff(segment.timestamp), 1 / 30)


def test_bad_source_phase_destination_fails_closed():
    state, action, task, phase_next = _fixture()
    phase_next[0] = 1
    with pytest.raises(ValueError, match=r"phase_next\[t\].*task\[t\+1\]"):
        retime_and_segment(state, action, task, phase_next)


def test_dataset_anchor_contract_rejects_artificial_hold_and_padded_tail():
    state, action, task, phase_next = _fixture()
    result = retime_and_segment(state, action, task, phase_next)
    episode = []
    tasks = []
    action_phase = []
    phase_valid = []
    for index, segment in enumerate(result.segments):
        episode.extend([index] * len(segment.state))
        tasks.extend([segment.task_index] * len(segment.state))
        action_phase.extend(segment.action_phase)
        phase_valid.extend(segment.phase_valid)
    keep = valid_native_anchor_indices(
        episode, tasks, action_phase, phase_valid, horizon=4
    )
    offset = 0
    for segment in result.segments:
        local = keep[(keep >= offset) & (keep < offset + len(segment.state))] - offset
        np.testing.assert_array_equal(local, valid_segment_anchors(segment, 4))
        if segment.phase_valid[-1] == 0:
            assert not np.any(local >= len(segment.state) - 3)
        offset += len(segment.state)
