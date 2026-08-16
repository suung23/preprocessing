"""Episode-level conversion to the Rosota controller's native action space.

This module deliberately operates on a *whole episode*.  Converting an
``action[t:t+H]`` chunk at every training anchor is not retiming: every anchor
starts from a different pose, fast source transitions are truncated at ``H``,
and overlapping chunks no longer describe one continuous controller timeline.

Source contract
---------------
The d712 LeRobot conversion stores absolute 20-D poses.  Its pose channels have
the exact one-step convention::

    action[t, pose] == observation.state[t + 1, pose]

inside an episode, with the final action pose as an explicit hold.  Gripper is
different on purpose: v3 actions contain the controller setpoint (for example
``0`` means shut), while state contains measured jaw aperture.  Those values
must not be equated.

Native output contract
----------------------
``retime_episode`` expands every one of the ``N-1`` source transitions once.
Its output is ready for a controller-native LeRobot dataset::

    observation.state     (M, 20)  absolute state before this tick
    action                (M, 14)  [left 7, right 7] controller command
    timestamp             (M,)     uniform 1/control_hz retimed time
    source_observation    (M,)     causal source-row lookup
    source_transition     (M,)     source action expanded into this command

The last action is an explicit zero-motion hold, so the state and action
columns have the same length. For every non-final row, the independent RCM
reference integrator gives the pose channels of ``state[j + 1]``: position fixes
the shaft pitch/yaw and only intrinsic ``rz`` is commanded. State gripper
remains a causal measurement, while native action gripper remains an absolute
controller setpoint.

Causal camera and task mapping
------------------------------
Retiming creates intermediate robot states for which no demonstrated image
exists.  A future source image must not be used to hide that fact.  Each
synthetic row therefore uses the newest source observation at or before its
fractional source time (zero-order hold).  For a transition expanded to three
ticks the lookup is ``[t, t, t, t+1]`` at progress
``[0, 1/3, 2/3, 1]``.  Images must consequently be decoded/repeated/re-encoded;
the old episode MP4 cannot be hardlinked because its frame count differs.
Per-frame task labels and any measured auxiliary input use the same causal
lookup. Action destination labels instead map through ``source_transition``:
all substeps expanded from one source action keep that action's ``phase_next``.
The dataset builder excludes the whole expanded transition when that label
differs from the causal prompt.

The repeated image is causal but stale relative to the synthetic intermediate
state.  That is an unavoidable limitation of controller-time resampling a
30 Hz demonstration; it is recorded explicitly in ``source_position`` instead
of silently selecting the destination frame.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from rosota_preprocess import action_space as A


GRIP_INDICES = np.array([9, 19], dtype=np.int64)
POSE_INDICES = np.array([i for i in range(A.OURS_DIM) if i not in GRIP_INDICES], dtype=np.int64)
# Reference integration repeatedly round-trips float32 position/rot6d. On real
# ep0 (1,443 native commands) the worst accumulated position residual is
# 0.000473 mm while the per-step command residual remains near float epsilon.
POSE_INTEGRATION_ATOL = 1e-3


@dataclasses.dataclass(frozen=True)
class ControllerTimeline:
    """Numerical result of one episode-level controller retiming pass."""

    state: np.ndarray
    action: np.ndarray
    timestamp: np.ndarray
    source_position: np.ndarray
    source_timestamp: np.ndarray
    source_observation: np.ndarray
    source_transition: np.ndarray
    expansion: np.ndarray
    control_hz: float

    def causal(self, values: Sequence | np.ndarray) -> np.ndarray:
        """Zero-order-hold a source per-frame column onto this timeline."""
        array = np.asarray(values)
        if len(array) != int(self.expansion.size + 1):
            raise ValueError(
                f"source column has {len(array)} rows, expected "
                f"{self.expansion.size + 1}"
            )
        return array[self.source_observation]

    def action_labels(
        self, source_destination_labels: Sequence[int] | np.ndarray
    ) -> np.ndarray:
        """Map source action labels onto expanded native commands.

        This must use ``source_transition``, not a shift of causal observation
        labels.  If source transition ``t`` crosses phase 1 -> 2 and expands to
        three commands, *all three* commands still belong to the original
        destination phase 2 action.  Shifting repeated observation labels would
        incorrectly call the first two phase-1 actions and leak a close command
        under the lineup prompt.
        """
        labels = np.asarray(source_destination_labels, dtype=np.int64).reshape(-1)
        if len(labels) != int(self.expansion.size + 1):
            raise ValueError(
                f"source destination labels have {len(labels)} rows, expected "
                f"{self.expansion.size + 1}"
            )
        return labels[self.source_transition]


def _validate_source(state: np.ndarray, action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    state = np.asarray(state, dtype=np.float32)
    if state.ndim != 2 or state.shape[1] != A.OURS_DIM or len(state) < 2:
        raise ValueError(
            f"state must have shape (N, {A.OURS_DIM}) with N >= 2, got {state.shape}"
        )
    if not np.isfinite(state).all():
        raise ValueError("state contains non-finite values")
    action = np.asarray(action, dtype=np.float32)
    if action.shape != state.shape:
        raise ValueError(f"action shape {action.shape} != state shape {state.shape}")
    if not np.isfinite(action).all():
        raise ValueError("action contains non-finite values")
    # This is intentionally exact on POSE only.  The source parquet stores
    # these channels as float32 copies.  Grip is an explicit controller
    # setpoint in v3 and is allowed (expected) to differ from measured state.
    if not np.array_equal(action[:-1, POSE_INDICES], state[1:, POSE_INDICES]):
        mismatch = float(
            np.max(np.abs(action[:-1, POSE_INDICES] - state[1:, POSE_INDICES]))
        )
        raise ValueError(
            "source contract violated: action[t,pose] must equal state[t+1,pose] exactly "
            f"(max difference {mismatch:g})"
        )
    if not np.array_equal(action[-1, POSE_INDICES], state[-1, POSE_INDICES]):
        mismatch = float(
            np.max(np.abs(action[-1, POSE_INDICES] - state[-1, POSE_INDICES]))
        )
        raise ValueError(
            "source contract violated: final action pose must be an explicit state hold "
            f"(max difference {mismatch:g})"
        )
    return state, action


def _source_times(n: int, source_timestamp: np.ndarray | None, source_hz: float) -> np.ndarray:
    if source_timestamp is None:
        if not np.isfinite(source_hz) or source_hz <= 0:
            raise ValueError(f"source_hz must be positive, got {source_hz}")
        return np.arange(n, dtype=np.float64) / float(source_hz)
    timestamp = np.asarray(source_timestamp, dtype=np.float64).reshape(-1)
    if len(timestamp) != n:
        raise ValueError(f"source_timestamp has {len(timestamp)} rows, expected {n}")
    if not np.isfinite(timestamp).all() or np.any(np.diff(timestamp) <= 0):
        raise ValueError("source_timestamp must be finite and strictly increasing")
    return timestamp


def _flatten(command: np.ndarray) -> np.ndarray:
    return np.asarray(command, dtype=np.float32).reshape(A.CTRL_BIMANUAL_DIM)


def _unflatten(action: np.ndarray) -> np.ndarray:
    action = np.asarray(action, dtype=np.float32).reshape(-1, 2, A.CTRL_DIM)
    return action.transpose(1, 0, 2)


def integrate_actions(action: np.ndarray, initial_state: np.ndarray) -> np.ndarray:
    """Legacy free-SE(3) integration, retained for wire-format comparisons.

    This is *not* the reference integrator for a trocar-constrained trajectory:
    it does not make pitch/yaw follow the tip position.  Use
    :func:`integrate_rcm_actions` for controller-native dataset validation.
    """
    action = np.asarray(action, dtype=np.float32)
    if action.ndim != 2 or action.shape[1] != A.CTRL_BIMANUAL_DIM:
        raise ValueError(
            f"action must have shape (M, {A.CTRL_BIMANUAL_DIM}), got {action.shape}"
        )
    initial = np.asarray(initial_state, dtype=np.float32).reshape(A.OURS_DIM)
    if not len(action):
        return initial[None]
    after = A.from_controller(_unflatten(action), initial)
    return np.concatenate([initial[None], after], axis=0)


def _minimal_rotation(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Shortest SO(3) rotation taking one unit vector to another."""
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    source = source / np.linalg.norm(source)
    target = target / np.linalg.norm(target)
    cross = np.cross(source, target)
    cosine = float(np.clip(np.dot(source, target), -1.0, 1.0))
    sine = float(np.linalg.norm(cross))
    if sine < 1e-12:
        if cosine > 0.0:
            return np.eye(3)
        raise ValueError("antipodal shaft directions have no unique minimal transport")
    axis = cross / sine
    return Rot.from_rotvec(axis * np.arctan2(sine, cosine)).as_matrix()


def _project_tip_frame(frame: np.ndarray, position: np.ndarray) -> np.ndarray:
    """Project a measured tip frame onto the exact RCM shaft manifold.

    Tip +z points out of the patient, opposite the vector from the trocar to
    the tip.  Preserve the measured tip-y (clevis) direction in the plane
    perpendicular to that shaft, then rebuild x = y cross z.
    """
    frame = np.asarray(frame, dtype=np.float64).reshape(3, 3)
    position = np.asarray(position, dtype=np.float64).reshape(3)
    depth = float(np.linalg.norm(position))
    if depth < 1e-9:
        raise ValueError("cannot define an RCM shaft frame at zero insertion depth")
    z = -position / depth
    y = frame[:, 1] - z * float(np.dot(z, frame[:, 1]))
    norm_y = float(np.linalg.norm(y))
    if norm_y < 1e-9:
        raise ValueError("measured tip-y is parallel to the RCM shaft")
    y /= norm_y
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def _signed_twist(base: np.ndarray, target: np.ndarray, shaft_z: np.ndarray) -> float:
    """Intrinsic rotation from ``base`` to ``target`` about their shared z."""
    x0 = np.asarray(base, dtype=np.float64)[:, 0]
    x1 = np.asarray(target, dtype=np.float64)[:, 0]
    z = np.asarray(shaft_z, dtype=np.float64)
    return float(np.arctan2(np.dot(z, np.cross(x0, x1)), np.dot(x0, x1)))


def _tip_frame(state: np.ndarray, arm: int) -> np.ndarray:
    offset = arm * A.ARM_DIM
    return A._matrix(np.asarray(state)[offset + 3 : offset + 9]) @ A.surgitag_to_tip().T


def _set_tip_frame(state: np.ndarray, arm: int, frame: np.ndarray) -> None:
    offset = arm * A.ARM_DIM
    # R_tip = R_st M.T, hence R_st = R_tip M.
    state[offset + 3 : offset + 9] = A._rot6d(
        np.asarray(frame, dtype=np.float64) @ A.surgitag_to_tip()
    )


def _reference_path(
    position_start: np.ndarray,
    frame_start: np.ndarray,
    position_target: np.ndarray,
    frame_target: np.ndarray,
    steps: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Linear tip positions plus minimally transported, intrinsic-twist frames."""
    position_start = np.asarray(position_start, dtype=np.float64)
    position_target = np.asarray(position_target, dtype=np.float64)
    z_start = -position_start / np.linalg.norm(position_start)
    z_target = -position_target / np.linalg.norm(position_target)
    frame_start = _project_tip_frame(frame_start, position_start)
    frame_target = _project_tip_frame(frame_target, position_target)
    base_target = _minimal_rotation(z_start, z_target) @ frame_start
    twist = _signed_twist(base_target, frame_target, z_target)

    fraction = np.linspace(0.0, 1.0, steps + 1)
    position = (
        position_start[None] + fraction[:, None] * (position_target - position_start)[None]
    )
    frame = np.empty((steps + 1, 3, 3), dtype=np.float64)
    for index, u in enumerate(fraction):
        z = -position[index] / np.linalg.norm(position[index])
        transported = _minimal_rotation(z_start, z) @ frame_start
        frame[index] = transported @ Rot.from_rotvec([0.0, 0.0, u * twist]).as_matrix()
    return position, frame, twist


def integrate_rcm_actions(action: np.ndarray, initial_state: np.ndarray) -> np.ndarray:
    """Independent reference integrator for native RCM commands.

    Translation is integrated in the current tip frame.  The new position fixes
    tip-z, the old frame is minimally transported to that shaft, and only then
    is the commanded intrinsic ``rz`` applied.  ``rx`` and ``ry`` must be zero.
    The result includes the initial state and uses commanded gripper values;
    callers comparing to a dataset should compare pose channels because stored
    gripper is a causal measurement.
    """
    action = np.asarray(action, dtype=np.float32).reshape(-1, A.CTRL_BIMANUAL_DIM)
    current = np.asarray(initial_state, dtype=np.float32).reshape(A.OURS_DIM).copy()
    for arm in (0, 1):
        offset = arm * A.ARM_DIM
        projected = _project_tip_frame(_tip_frame(current, arm), current[offset : offset + 3])
        _set_tip_frame(current, arm, projected)
    output = [current.copy()]
    for flat in action:
        command = flat.reshape(2, A.CTRL_DIM)
        if np.any(np.abs(command[:, 3:5]) > 1e-8):
            raise ValueError("RCM reference integrator requires rx=ry=0")
        next_state = current.copy()
        for arm in (0, 1):
            offset = arm * A.ARM_DIM
            frame0 = _tip_frame(current, arm)
            position0 = current[offset : offset + 3].astype(np.float64)
            position1 = position0 + frame0 @ command[arm, :3] * 1000.0
            z0 = -position0 / np.linalg.norm(position0)
            z1 = -position1 / np.linalg.norm(position1)
            frame1 = (
                _minimal_rotation(z0, z1)
                @ frame0
                @ Rot.from_rotvec([0.0, 0.0, float(command[arm, 5])]).as_matrix()
            )
            next_state[offset : offset + 3] = position1
            _set_tip_frame(next_state, arm, frame1)
            next_state[offset + 9] = command[arm, 6]
        current = next_state
        output.append(current.copy())
    return np.stack(output).astype(np.float32)


def rcm_axis_error_deg(state: np.ndarray) -> np.ndarray:
    """Angle between recorded shaft direction and position-from-RCM, ``(N,2)``.

    A physical recorder state has ``position = depth * R[:, 0]``.  The current
    free-SE(3) :func:`action_space.from_controller` integrator does not update
    pitch/yaw as the tip pivots about the trocar, so this diagnostic makes that
    deployment blocker measurable instead of leaving it in prose.
    """
    state = np.asarray(state, dtype=np.float32).reshape(-1, A.OURS_DIM)
    result = np.empty((len(state), 2), dtype=np.float32)
    for arm in (0, 1):
        offset = arm * A.ARM_DIM
        position = state[:, offset : offset + 3]
        norm = np.linalg.norm(position, axis=-1, keepdims=True)
        if np.any(norm[:, 0] < 1e-6):
            raise ValueError("cannot audit RCM axis at zero insertion depth")
        shaft = A._matrix(state[:, offset + 3 : offset + 9])[:, :, 0]
        cosine = np.sum(position / norm * shaft, axis=-1)
        result[:, arm] = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    return result


def native_command_residuals(state: np.ndarray, action: np.ndarray) -> dict[str, np.ndarray]:
    """Independent per-step geometric residuals for a stored native timeline.

    Unlike cumulative integration, every row starts from the stored state. This
    separates a wrong command from harmless float32 drift accumulated over more
    than a thousand reconstructed frames.
    """
    state = np.asarray(state, dtype=np.float32).reshape(-1, A.OURS_DIM)
    action = np.asarray(action, dtype=np.float32).reshape(-1, A.CTRL_BIMANUAL_DIM)
    if len(state) != len(action):
        raise ValueError("state/action row counts differ")
    n = max(0, len(state) - 1)
    position_mm = np.empty((n, 2), dtype=np.float64)
    rotation_deg = np.empty((n, 2), dtype=np.float64)
    for row in range(n):
        command = action[row].reshape(2, A.CTRL_DIM)
        for arm in (0, 1):
            offset = arm * A.ARM_DIM
            p0 = state[row, offset : offset + 3].astype(np.float64)
            p1 = state[row + 1, offset : offset + 3].astype(np.float64)
            r0 = _tip_frame(state[row], arm)
            r1 = _tip_frame(state[row + 1], arm)
            predicted_p = p0 + r0 @ command[arm, :3] * 1000.0
            position_mm[row, arm] = np.linalg.norm(predicted_p - p1)
            z0 = -p0 / np.linalg.norm(p0)
            z1 = -p1 / np.linalg.norm(p1)
            predicted_r = (
                _minimal_rotation(z0, z1)
                @ r0
                @ Rot.from_rotvec([0.0, 0.0, float(command[arm, 5])]).as_matrix()
            )
            relative = predicted_r.T @ r1
            cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
            rotation_deg[row, arm] = np.degrees(np.arccos(cosine))
    return {"position_mm": position_mm, "rotation_deg": rotation_deg}


def retime_episode(
    state: np.ndarray,
    action: np.ndarray,
    *,
    source_timestamp: np.ndarray | None = None,
    source_hz: float = 30.0,
    control_hz: float = 30.0,
    max_step_m: float = A.CTRL_STEP_M,
    max_roll_rad: float = A.CTRL_ROLL_RAD,
) -> ControllerTimeline:
    """Convert one absolute-pose episode into one continuous native timeline.

    Position and the projected physical tip frame hit every demonstrated source
    boundary. Position determines tip-z through the RCM; the frame is minimally
    transported along that shaft path and the endpoint's intrinsic twist is
    emitted as executable ``rz`` while ``rx=ry=0``. State gripper is causal
    zero-order-held measured aperture, while every expanded native action copies
    the explicit source controller setpoint. This avoids measured-as-command,
    future aperture leakage, and the old off-manifold free-SE(3) state.
    """
    source, source_action = _validate_source(state, action)
    if not np.isfinite(control_hz) or control_hz <= 0:
        raise ValueError(f"control_hz must be positive, got {control_hz}")
    if not np.isfinite(max_step_m) or max_step_m <= 0:
        raise ValueError(f"max_step_m must be positive, got {max_step_m}")
    if not np.isfinite(max_roll_rad) or max_roll_rad <= 0:
        raise ValueError(f"max_roll_rad must be positive, got {max_roll_rad}")
    src_time = _source_times(len(source), source_timestamp, source_hz)

    current = source[0].copy()
    for arm in (0, 1):
        offset = arm * A.ARM_DIM
        projected = _project_tip_frame(_tip_frame(current, arm), current[offset : offset + 3])
        _set_tip_frame(current, arm, projected)
    states: list[np.ndarray] = [current.copy()]
    commands: list[np.ndarray] = []
    source_position: list[float] = [0.0]
    source_transition: list[int] = []
    expansion: list[int] = []

    for index, target in enumerate(source[1:]):
        start = current.copy()
        # Pose comes from the exact one-step target; gripper comes from action,
        # where v3 stores a controller setpoint rather than measured aperture.
        target_action = source_action[index]
        distance = np.empty(2, dtype=np.float64)
        twist = np.empty(2, dtype=np.float64)
        target_frame: list[np.ndarray] = []
        for arm in (0, 1):
            offset = arm * A.ARM_DIM
            p0 = start[offset : offset + 3]
            p1 = target[offset : offset + 3]
            r0 = _tip_frame(start, arm)
            r1 = _project_tip_frame(_tip_frame(target, arm), p1)
            target_frame.append(r1)
            distance[arm] = np.linalg.norm(p1 - p0) / 1000.0
            z0 = -p0 / np.linalg.norm(p0)
            z1 = -p1 / np.linalg.norm(p1)
            twist[arm] = _signed_twist(_minimal_rotation(z0, z1) @ r0, r1, z1)
        n_translation = np.ceil(distance / float(max_step_m)).astype(np.int64)
        n_roll = np.ceil(np.abs(twist) / float(max_roll_rad)).astype(np.int64)
        steps = max(1, int(np.max(np.maximum(n_translation, n_roll))))

        while True:
            paths = []
            max_native_roll = 0.0
            for arm in (0, 1):
                offset = arm * A.ARM_DIM
                path = _reference_path(
                    start[offset : offset + 3],
                    _tip_frame(start, arm),
                    target[offset : offset + 3],
                    target_frame[arm],
                    steps,
                )
                paths.append(path)
                position, frame, _ = path
                for substep in range(1, steps + 1):
                    z0 = -position[substep - 1] / np.linalg.norm(position[substep - 1])
                    z1 = -position[substep] / np.linalg.norm(position[substep])
                    base = _minimal_rotation(z0, z1) @ frame[substep - 1]
                    max_native_roll = max(
                        max_native_roll,
                        abs(_signed_twist(base, frame[substep], z1)),
                    )
            if max_native_roll <= max_roll_rad + 1e-10:
                break
            steps = max(steps + 1, int(np.ceil(steps * max_native_roll / max_roll_rad)))
        expansion.append(steps)

        for substep in range(1, steps + 1):
            command = np.zeros((2, A.CTRL_DIM), dtype=np.float32)
            next_state = current.copy()
            for arm in (0, 1):
                offset = arm * A.ARM_DIM
                position, frame, _ = paths[arm]
                frame0, frame1 = frame[substep - 1], frame[substep]
                command[arm, :3] = (
                    frame0.T @ (position[substep] - position[substep - 1]) / 1000.0
                )
                z0 = -position[substep - 1] / np.linalg.norm(position[substep - 1])
                z1 = -position[substep] / np.linalg.norm(position[substep])
                base = _minimal_rotation(z0, z1) @ frame0
                command[arm, 5] = _signed_twist(base, frame1, z1)
                command[arm, 6] = target_action[offset + 9]
                next_state[offset : offset + 3] = position[substep]
                _set_tip_frame(next_state, arm, frame1)

            current = next_state
            commands.append(_flatten(command))
            states.append(current.copy())
            source_position.append(index + substep / steps)
            source_transition.append(index)

    command_array = np.stack(commands).astype(np.float32)
    state_array = np.stack(states).astype(np.float32)
    expansion_array = np.asarray(expansion, dtype=np.int64)
    source_position_array = np.asarray(source_position, dtype=np.float64)

    # Replace command-following grip with the newest actually measured source
    # aperture.  Synthetic intermediate rows cannot observe how quickly tissue
    # and jaw mechanics respond, and interpolating the destination aperture
    # would leak a future measurement.
    nearest = np.rint(source_position_array)
    causal_position = np.where(
        np.isclose(source_position_array, nearest, rtol=0.0, atol=1e-12),
        nearest,
        np.floor(source_position_array),
    )
    source_observation = np.clip(causal_position.astype(np.int64), 0, len(source) - 1)
    state_array[:, GRIP_INDICES] = source[source_observation[:, None], GRIP_INDICES]

    # The training row at the final observation still needs an action.  It is a
    # genuine controller-native pose hold and preserves v3's final setpoint.
    hold = np.zeros((2, A.CTRL_DIM), dtype=np.float32)
    hold[0, 6] = source_action[-1, 9]
    hold[1, 6] = source_action[-1, 19]
    action_array = np.concatenate([command_array, _flatten(hold)[None]], axis=0)
    source_transition_array = np.asarray(
        [*source_transition, len(source) - 1], dtype=np.int64
    )

    source_time_out = np.interp(
        source_position_array, np.arange(len(source), dtype=np.float64), src_time
    )
    timestamp = src_time[0] + np.arange(len(state_array), dtype=np.float64) / float(control_hz)

    # Fail closed if a future change makes state generation and stored commands
    # diverge.  Position/rot6d pass through float32 in action_space by design.
    rebuilt = integrate_rcm_actions(command_array, state_array[0])
    if not np.allclose(
        rebuilt[:, POSE_INDICES], state_array[:, POSE_INDICES],
        rtol=0.0, atol=POSE_INTEGRATION_ATOL
    ):
        raise AssertionError(
            "controller pose integration mismatch: max |error|="
            f"{np.max(np.abs(rebuilt[:, POSE_INDICES]-state_array[:, POSE_INDICES])):g}"
        )
    translation = np.linalg.norm(command_array.reshape(-1, 2, A.CTRL_DIM)[:, :, :3], axis=-1)
    if np.any(translation > max_step_m + 1e-8):
        raise AssertionError("retimed translation exceeds controller step limit")
    roll = np.abs(command_array.reshape(-1, 2, A.CTRL_DIM)[:, :, 5])
    if np.any(roll > max_roll_rad + 1e-8):
        raise AssertionError("retimed shaft roll exceeds controller step limit")

    return ControllerTimeline(
        state=state_array,
        action=action_array,
        timestamp=timestamp,
        source_position=source_position_array,
        source_timestamp=source_time_out,
        source_observation=source_observation,
        source_transition=source_transition_array,
        expansion=expansion_array,
        control_hz=float(control_hz),
    )


def verify_timeline(timeline: ControllerTimeline) -> None:
    """Validate the row-level native dataset contract, including final hold."""
    if len(timeline.state) != len(timeline.action):
        raise ValueError("controller-native state and action row counts differ")
    if len(timeline.source_observation) != len(timeline.state):
        raise ValueError("source observation map and state row counts differ")
    reached = integrate_rcm_actions(timeline.action, timeline.state[0])
    if not np.allclose(
        reached[:-1, POSE_INDICES], timeline.state[:, POSE_INDICES],
        rtol=0.0, atol=POSE_INTEGRATION_ATOL
    ):
        raise ValueError("action[j] does not integrate to state[j+1] pose")
    if not np.allclose(
        reached[-1, POSE_INDICES], timeline.state[-1, POSE_INDICES],
        rtol=0.0, atol=POSE_INTEGRATION_ATOL
    ):
        raise ValueError("final controller action is not an explicit pose hold")
    if np.any(np.diff(timeline.timestamp) <= 0):
        raise ValueError("retimed timestamps are not strictly increasing")
    if np.any(timeline.source_observation > timeline.source_position + 1e-12):
        raise ValueError("source observation map selects a future frame")
    if np.max(rcm_axis_error_deg(timeline.state)) > 0.05:
        raise ValueError("stored native state leaves the RCM shaft manifold")
    residual = native_command_residuals(timeline.state, timeline.action)
    if residual["position_mm"].size and np.max(residual["position_mm"]) > 1e-3:
        raise ValueError("native translation does not reach the next stored position")
    if residual["rotation_deg"].size and np.max(residual["rotation_deg"]) > 0.05:
        raise ValueError("native intrinsic twist does not reach the next stored frame")
