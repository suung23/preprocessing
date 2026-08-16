"""Split a retimed native timeline into prompt-pure LeRobot episodes.

Every expanded command from a source transition inherits that source action's
``phase_next`` label.  A transition that changes phase cannot be trained under
the causal source observation's old prompt, so all of its expanded ticks are
excluded.  The remaining continuous command runs are emitted as separate
episodes with an explicit controller hold at each end.  Splitting is necessary:
simply deleting rows inside one episode would make the next state jump without
an action, while leaving a mask for a legacy loader could silently re-admit the
bad target.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from rosota_preprocess import action_space as A
from rosota_preprocess.controller_timeline import (
    POSE_INDICES,
    POSE_INTEGRATION_ATOL,
    ControllerTimeline,
    integrate_rcm_actions,
    native_command_residuals,
    rcm_axis_error_deg,
    retime_episode,
)


@dataclasses.dataclass(frozen=True)
class NativeSegment:
    """One emitted prompt-pure LeRobot episode."""

    source_episode: int
    task_index: int
    state: np.ndarray
    action: np.ndarray
    timestamp: np.ndarray
    source_observation: np.ndarray
    source_position: np.ndarray
    source_timestamp: np.ndarray
    source_transition: np.ndarray
    phase_next: np.ndarray
    action_phase: np.ndarray
    phase_valid: np.ndarray


@dataclasses.dataclass(frozen=True)
class SegmentationResult:
    timeline: ControllerTimeline
    segments: tuple[NativeSegment, ...]
    source_cross_transition: np.ndarray
    expanded_cross_tick: np.ndarray

    def manifest(self) -> dict:
        rcm_error = rcm_axis_error_deg(self.timeline.state)
        reached = integrate_rcm_actions(self.timeline.action[:-1], self.timeline.state[0])
        cumulative = np.abs(
            reached[:, POSE_INDICES] - self.timeline.state[:, POSE_INDICES]
        )
        residual = native_command_residuals(self.timeline.state, self.timeline.action)
        return {
            "source_rows": int(self.timeline.expansion.size + 1),
            "retimed_state_rows": int(len(self.timeline.state)),
            "source_cross_phase_transitions": int(np.count_nonzero(self.source_cross_transition)),
            "excluded_expanded_cross_phase_ticks": int(np.count_nonzero(self.expanded_cross_tick)),
            "emitted_segments": int(len(self.segments)),
            "emitted_rows": int(sum(len(segment.state) for segment in self.segments)),
            "expansion_mean": float(np.mean(self.timeline.expansion)),
            "expansion_max": int(np.max(self.timeline.expansion)),
            "rcm_axis_error_deg_p95": float(np.percentile(rcm_error, 95)),
            "rcm_axis_error_deg_max": float(np.max(rcm_error)),
            "reference_cumulative_pose_abs_max": float(np.max(cumulative)),
            "per_step_position_error_mm_max": float(np.max(residual["position_mm"])),
            "per_step_rotation_error_deg_max": float(np.max(residual["rotation_deg"])),
        }


def valid_segment_anchors(segment: NativeSegment, horizon: int) -> np.ndarray:
    """Rows whose full episode-clamped H-step target is explicitly valid.

    Artificial segment-final holds are marked invalid, so this removes the
    final H-1 anchors that would otherwise learn a premature stop at every
    phase boundary.  A true source-episode final hold remains valid.
    """
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    n = len(segment.state)
    query = np.minimum(
        np.arange(n, dtype=np.int64)[:, None] + np.arange(horizon, dtype=np.int64)[None],
        n - 1,
    )
    same_phase = segment.action_phase[query] == segment.task_index
    return np.flatnonzero(np.all((segment.phase_valid[query] == 1) & same_phase, axis=1))


def valid_native_anchor_indices(
    episode_index: np.ndarray,
    task_index: np.ndarray,
    action_phase: np.ndarray,
    phase_valid: np.ndarray,
    horizon: int,
) -> np.ndarray:
    """Dataset-wide anchor contract for native norm/training loaders."""
    episode = np.asarray(episode_index, dtype=np.int64).reshape(-1)
    task = np.asarray(task_index, dtype=np.int64).reshape(-1)
    action_phase = np.asarray(action_phase, dtype=np.int64).reshape(-1)
    valid = np.asarray(phase_valid, dtype=np.int64).reshape(-1)
    if not (len(episode) == len(task) == len(action_phase) == len(valid)) or not len(valid):
        raise ValueError("native anchor columns must have equal non-zero length")
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    starts = np.flatnonzero(np.r_[True, episode[1:] != episode[:-1]])
    ends = np.r_[starts[1:], len(episode)]
    episode_end = np.empty(len(episode), dtype=np.int64)
    for start, end in zip(starts, ends, strict=True):
        episode_end[start:end] = end
    anchor = np.arange(len(episode), dtype=np.int64)
    query = np.minimum(
        anchor[:, None] + np.arange(horizon, dtype=np.int64)[None],
        episode_end[:, None] - 1,
    )
    keep = np.all((valid[query] == 1) & (action_phase[query] == task[:, None]), axis=1)
    return anchor[keep]


def _validate_phase(task: np.ndarray, phase_next: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    task = np.asarray(task, dtype=np.int64).reshape(-1)
    phase_next = np.asarray(phase_next, dtype=np.int64).reshape(-1)
    if len(task) < 2 or len(task) != len(phase_next):
        raise ValueError("task and phase_next must have the same N >= 2 rows")
    if not np.array_equal(phase_next[:-1], task[1:]):
        raise ValueError("source phase_next[t] must equal task[t+1]")
    if phase_next[-1] != task[-1]:
        raise ValueError("source final phase_next must self-repeat")
    return task, phase_next


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous True runs as ``[start, end)`` pairs."""
    padded = np.r_[False, np.asarray(mask, dtype=bool), False]
    edge = np.diff(padded.astype(np.int8))
    return list(zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1), strict=True))


def _hold(last_action: np.ndarray) -> np.ndarray:
    hold = np.zeros(A.CTRL_BIMANUAL_DIM, dtype=np.float32)
    hold[6] = last_action[6]
    hold[13] = last_action[13]
    return hold


def retime_and_segment(
    state: np.ndarray,
    action: np.ndarray,
    task: np.ndarray,
    phase_next: np.ndarray,
    *,
    source_episode: int = 0,
    source_timestamp: np.ndarray | None = None,
    source_hz: float = 30.0,
    control_hz: float = 30.0,
    max_step_m: float = A.CTRL_STEP_M,
    max_roll_rad: float = A.CTRL_ROLL_RAD,
) -> SegmentationResult:
    """Retime one source episode and remove phase-crossing transitions."""
    task, phase_next = _validate_phase(task, phase_next)
    timeline = retime_episode(
        state,
        action,
        source_timestamp=source_timestamp,
        source_hz=source_hz,
        control_hz=control_hz,
        max_step_m=max_step_m,
        max_roll_rad=max_roll_rad,
    )
    if len(task) != timeline.expansion.size + 1:
        raise ValueError(
            f"phase rows {len(task)} != source state rows {timeline.expansion.size + 1}"
        )

    observation_phase = timeline.causal(task).astype(np.int64, copy=False)
    action_phase = timeline.action_labels(phase_next)
    # The last native row is the explicit whole-episode hold.  Each emitted
    # segment gets its own hold instead, so only M-1 motion commands are split.
    motion_rows = len(timeline.action) - 1
    source_cross = phase_next[:-1] != task[:-1]
    expected_cross = np.repeat(source_cross, timeline.expansion)
    expanded_cross = action_phase[:motion_rows] != observation_phase[:motion_rows]
    if not np.array_equal(expanded_cross, expected_cross):
        raise AssertionError("expanded cross-phase mask does not match source transitions")

    segments: list[NativeSegment] = []
    for start, end in _runs(~expanded_cross):
        # Commands [start:end] reach states [start+1:end+1]. One additional
        # state row and a new native hold make a self-contained LeRobot episode.
        state_rows = slice(start, end + 1)
        command = timeline.action[start:end]
        if not len(command):
            continue
        state_out = timeline.state[state_rows].copy()
        action_out = np.concatenate([command, _hold(command[-1])[None]], axis=0)
        task_out = observation_phase[state_rows]
        if not np.all(task_out == task_out[0]):
            raise AssertionError("a supposedly prompt-pure segment changes task")
        phase = int(task_out[0])
        n = len(state_out)
        source_transition = np.concatenate(
            [timeline.source_transition[start:end], timeline.source_transition[end - 1 : end]]
        )

        reached = integrate_rcm_actions(action_out, state_out[0])
        if not np.allclose(
            reached[:-1, POSE_INDICES], state_out[:, POSE_INDICES],
            rtol=0.0, atol=POSE_INTEGRATION_ATOL
        ):
            raise AssertionError("segmented native commands do not reach stored poses")
        if not np.allclose(
            reached[-1, POSE_INDICES], state_out[-1, POSE_INDICES],
            rtol=0.0, atol=POSE_INTEGRATION_ATOL
        ):
            raise AssertionError("segmented native final action does not hold pose")

        artificial_end = end < motion_rows
        phase_valid = np.ones(n, dtype=np.int64)
        if artificial_end:
            phase_valid[-1] = 0
        segments.append(
            NativeSegment(
                source_episode=int(source_episode),
                task_index=phase,
                state=state_out,
                action=action_out,
                timestamp=np.arange(n, dtype=np.float64) / float(control_hz),
                source_observation=timeline.source_observation[state_rows].copy(),
                source_position=timeline.source_position[state_rows].copy(),
                source_timestamp=timeline.source_timestamp[state_rows].copy(),
                source_transition=source_transition,
                phase_next=np.full(n, phase, dtype=np.int64),
                action_phase=np.full(n, phase, dtype=np.int64),
                phase_valid=phase_valid,
            )
        )

    if not segments:
        raise ValueError("no prompt-pure controller commands remain after boundary exclusion")
    return SegmentationResult(
        timeline=timeline,
        segments=tuple(segments),
        source_cross_transition=source_cross,
        expanded_cross_tick=expanded_cross,
    )
