from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot


sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from rosota_preprocess import action_space as A  # noqa: E402
from rosota_preprocess.controller_timeline import (  # noqa: E402
    POSE_INDICES,
    integrate_rcm_actions,
    native_command_residuals,
    rcm_axis_error_deg,
    retime_episode,
    verify_timeline,
)


def _arm(position, rotation, grip):
    return np.concatenate(
        [np.asarray(position, dtype=np.float32), A.rot6d_of(rotation), [grip]]
    ).astype(np.float32)


def _state(left, right):
    return np.concatenate([left, right]).astype(np.float32)


def _source_fixture():
    identity = Rot.identity()
    # tool_tip rz converted back to the SurgiTag local frame
    roll_st = A.surgitag_to_tip().T @ np.array([0.0, 0.0, 0.009])
    rolled = identity * Rot.from_rotvec(roll_st)
    state = np.stack(
        [
            _state(_arm([130, 0, 0], identity, 100), _arm([130, 5, 0], identity, 40)),
            _state(_arm([130, 1.2, 0], rolled, 10), _arm([130, 5.6, 0], identity, 50)),
            _state(_arm([130, 1.4, 0], rolled, 0), _arm([130, 5.6, 0], identity, 60)),
        ]
    )
    action = np.concatenate([state[1:], state[-1:]], axis=0)
    # v3: these are controller setpoints, deliberately not measured apertures.
    action[:, 9] = 0.0
    action[:, 19] = 100.0
    return state, action


def test_retimes_whole_episode_with_exact_native_integration():
    source, source_action = _source_fixture()
    timeline = retime_episode(source, source_action)

    # First transition needs max(ceil(1.2/.5), ceil(.009/.004)) = 3 ticks;
    # the second is one tick.  One final hold row is then appended.
    assert timeline.expansion.tolist() == [3, 1]
    assert timeline.state.shape == (5, A.OURS_DIM)
    assert timeline.action.shape == (5, A.CTRL_BIMANUAL_DIM)
    verify_timeline(timeline)

    reached = integrate_rcm_actions(timeline.action, timeline.state[0])
    np.testing.assert_allclose(
        reached[:-1, POSE_INDICES], timeline.state[:, POSE_INDICES], rtol=0, atol=2e-5
    )
    np.testing.assert_allclose(
        reached[-1, POSE_INDICES], timeline.state[-1, POSE_INDICES], rtol=0, atol=2e-5
    )

    command = timeline.action[:-1].reshape(-1, 2, A.CTRL_DIM)
    assert np.linalg.norm(command[:, :, :3], axis=-1).max() <= A.CTRL_STEP_M + 1e-8
    assert np.abs(command[:, :, 5]).max() <= A.CTRL_ROLL_RAD + 1e-8
    assert np.count_nonzero(command[:, :, 3:5]) == 0
    np.testing.assert_array_equal(command[:, 0, 6], 0.0)
    np.testing.assert_array_equal(command[:, 1, 6], 100.0)
    np.testing.assert_array_equal(timeline.action[-1, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]], 0)


def test_source_boundaries_hit_position_and_gripper_but_not_rejected_pitch_yaw():
    source, source_action = _source_fixture()
    timeline = retime_episode(source, source_action)
    boundaries = [0, *np.cumsum(timeline.expansion)]

    for source_index, output_index in enumerate(boundaries):
        for arm in (0, 1):
            offset = arm * A.ARM_DIM
            np.testing.assert_allclose(
                timeline.state[output_index, offset : offset + 3],
                source[source_index, offset : offset + 3],
                rtol=0,
                atol=2e-5,
            )
            np.testing.assert_allclose(
                timeline.state[output_index, offset + 9],
                source[source_index, offset + 9],
                rtol=0,
                atol=2e-5,
            )


def test_camera_and_task_mapping_is_causal_zero_order_hold():
    source, source_action = _source_fixture()
    timeline = retime_episode(source, source_action)

    np.testing.assert_allclose(timeline.source_position, [0, 1 / 3, 2 / 3, 1, 2])
    np.testing.assert_array_equal(timeline.source_observation, [0, 0, 0, 1, 2])
    assert np.all(timeline.source_observation <= timeline.source_position + 1e-12)

    task = np.array([10, 20, 30])
    np.testing.assert_array_equal(timeline.causal(task), [10, 10, 10, 20, 30])
    destination = np.array([10, 20, 30])
    np.testing.assert_array_equal(timeline.action_labels(destination), [10, 10, 10, 20, 30])
    # Measured aperture follows exactly the same causal observation lookup;
    # it is neither the 0/100 action setpoint nor a future interpolation.
    np.testing.assert_array_equal(timeline.state[:, 9], [100, 100, 100, 10, 0])
    np.testing.assert_array_equal(timeline.state[:, 19], [40, 40, 40, 50, 60])


def test_uniform_controller_time_is_separate_from_source_time():
    source, source_action = _source_fixture()
    source_time = np.array([4.0, 4.04, 4.09])
    timeline = retime_episode(
        source, source_action, source_timestamp=source_time, control_hz=20.0
    )

    np.testing.assert_allclose(np.diff(timeline.timestamp), 0.05)
    np.testing.assert_allclose(timeline.source_timestamp, [4.0, 4.0 + 0.04 / 3, 4.0 + 0.08 / 3, 4.04, 4.09])


def test_source_one_step_contract_fails_closed():
    source, source_action = _source_fixture()
    source_action[0, 0] += 1e-3
    with pytest.raises(ValueError, match=r"action\[t,pose\].*state\[t\+1,pose\] exactly"):
        retime_episode(source, source_action)


def test_final_source_action_must_be_hold():
    source, source_action = _source_fixture()
    source_action[-1, 0] += 1
    with pytest.raises(ValueError, match="final action pose must be an explicit state hold"):
        retime_episode(source, source_action)


def test_gripper_setpoint_may_differ_from_measured_state():
    source, source_action = _source_fixture()
    # Both differences are semantic, not contract errors.
    assert source_action[0, 9] != source[1, 9]
    assert source_action[-1, 19] != source[-1, 19]
    timeline = retime_episode(source, source_action)
    assert timeline.action[0, 6] == 0.0
    assert timeline.action[-1, 13] == 100.0


def test_rcm_axis_diagnostic_detects_free_se3_off_manifold_state():
    aligned = np.stack(
        [
            _state(_arm([130, 0, 0], Rot.identity(), 10), _arm([120, 0, 0], Rot.identity(), 20)),
            _state(_arm([130, 2, 0], Rot.identity(), 10), _arm([120, 0, 0], Rot.identity(), 20)),
        ]
    )
    error = rcm_axis_error_deg(aligned)
    np.testing.assert_allclose(error[0], 0.0, atol=1e-5)
    assert error[1, 0] > 0.5
    assert error[1, 1] < 1e-5


def _rezero(values: np.ndarray) -> np.ndarray:
    output = values.copy()
    rotations = (
        Rot.from_euler("xyz", [0.4, -0.2, 0.7]),
        Rot.from_euler("xyz", [-0.3, 0.5, -0.6]),
    )
    for arm, zero in enumerate(rotations):
        offset = arm * A.ARM_DIM
        output[:, offset : offset + 3] = zero.apply(output[:, offset : offset + 3])
        measured = A._matrix(output[:, offset + 3 : offset + 9])
        output[:, offset + 3 : offset + 9] = A._rot6d(zero.as_matrix()[None] @ measured)
    return output


def test_native_actions_are_invariant_to_independent_global_rezero():
    state, action = _source_fixture()
    original = retime_episode(state, action)
    rezeroed = retime_episode(_rezero(state), _rezero(action))

    np.testing.assert_array_equal(original.expansion, rezeroed.expansion)
    np.testing.assert_allclose(original.action, rezeroed.action, rtol=0, atol=2e-7)
    np.testing.assert_allclose(original.source_position, rezeroed.source_position, rtol=0, atol=0)


def test_commands_independently_reconstruct_each_next_rcm_pose():
    state, action = _source_fixture()
    timeline = retime_episode(state, action)
    residual = native_command_residuals(timeline.state, timeline.action)

    assert residual["position_mm"].max() < 2e-5
    assert residual["rotation_deg"].max() < 0.03
    assert rcm_axis_error_deg(timeline.state).max() < 0.03


@pytest.mark.parametrize(
    ("dataset", "episode"),
    [("d712phase8v2_train", 215), ("d712phase8v2_val", 30)],
)
def test_real_rcm_reference_regression_if_available(dataset, episode):
    pq = pytest.importorskip("pyarrow.parquet")
    root = pathlib.Path("/data3/in_vivo/split") / dataset
    paths = list(root.glob(f"data/**/episode_{episode:06d}.parquet"))
    if not paths:
        pytest.skip(f"{dataset} episode {episode} is not present")
    table = pq.read_table(paths[0], columns=["observation.state", "action", "timestamp"])
    state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    timestamp = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
    timeline = retime_episode(state, action, source_timestamp=timestamp)
    verify_timeline(timeline)

    command = timeline.action[:-1].reshape(-1, 2, A.CTRL_DIM)
    residual = native_command_residuals(timeline.state, timeline.action)
    assert rcm_axis_error_deg(timeline.state).max() < 0.03
    assert np.linalg.norm(command[:, :, :3], axis=-1).max() <= A.CTRL_STEP_M + 1e-8
    assert np.abs(command[:, :, 5]).max() <= A.CTRL_ROLL_RAD + 1e-8
    assert residual["position_mm"].max() < 1e-3
    assert residual["rotation_deg"].max() < 0.05
    if episode == 215:
        rezeroed = retime_episode(
            _rezero(state), _rezero(action), source_timestamp=timestamp
        )
        np.testing.assert_array_equal(timeline.expansion, rezeroed.expansion)
        np.testing.assert_allclose(timeline.action, rezeroed.action, rtol=0, atol=2e-7)
