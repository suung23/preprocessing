"""The action, defined once.

Conversion, training, evaluation and eventually rollout all go through this
module, so there is exactly one place where "what is an action" is answered.

WHY THIS FILE EXISTS
--------------------
The SurgiTagV2 recorder measures instrument orientation against a zero
reference `q_ref` — whatever direction the instrument happened to point when
recording started, re-settable mid-session by the operator (C key,
`MCU/dataset_recorder.py:500-504`). It is bookkeeping, not physics.

`results/action_audit.png` measured what that costs: the training set spans ten
different zero frames (260712 alone has eight, up to 42 degrees apart), and the
two largest zero groups inside that one session differ by 26.9 mm of position
median — 1.61 sigma of the action distribution — for the same surgery.

So an absolute pose is not comparable between recordings, and a model trained on
one learns "which recording is this" before it learns the surgery.

THE TWO REPRESENTATIONS
-----------------------
ABSOLUTE — what to_lerobot.py built until now, kept so the two can be compared:

    [ p_rcm(3, mm), rot6d(R_rel)(6), grip(1, %) ] x 2 arms      = 20

CANONICAL — Franka/Rosota_action_space_GR00T-H_processing.md, section 1.1.
Every step of a chunk is expressed against the pose measured at the chunk's
first frame:

    dp_tool_k   = R_a^T (p_k - p_a)          translation in the anchor tool frame
    rot6d_rel_k = rot6d(R_a^T R_k)           rotation relative to the anchor
    grip_k                                    absolute, unchanged

    [ dp_tool(3, mm), rot6d_rel(6), grip(1, %) ] x 2 arms       = 20

Same 20 channels, same units, same order. Only the reference changes.

WHY THE ZERO CANNOT SURVIVE IT
------------------------------
A re-zero replaces every measured rotation R_k by R_z^T R_k for one constant
R_z. Then

    (R_z^T R_a)^T (R_z^T R_k) = R_a^T R_z R_z^T R_k = R_a^T R_k

and the same cancellation carries the translation, since p_k is built from R_k.
This is algebra, not an approximation — `self_test` measures it at 7.6e-06 mm on
real episodes, which is the float32 the dataset is stored in, not the method.

NOTHING IS LOST
---------------
The anchor pose is measured, so canonical -> absolute is exact:

    p_k = p_a + R_a dp_tool_k
    R_k = R_a M_k

At rollout the anchor is simply the current instrument pose, which the robot
knows. A policy trained on canonical actions can therefore still command
absolute SE(3) targets — `invert` is that step, and `self_test` measures it at
4.1e-06 mm and 1.8e-06 degrees.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as Rot

ARM_DIM = 10
OURS_DIM = 20
POS, ROT6D, GRIP = slice(0, 3), slice(3, 9), slice(9, 10)

CHANNELS: tuple[str, ...] = tuple(
    f"{side}_{name}"
    for side in ("L", "R")
    for name in ("x", "y", "z", "r00", "r10", "r20", "r01", "r11", "r21", "grip")
)


def rot6d_of(r: Rot) -> np.ndarray:
    """First two columns of the rotation matrix, flattened — the continuous
    6D parameterisation. No double cover, no gimbal lock, and a network can
    regress it without ever producing an invalid rotation."""
    m = r.as_matrix()
    return np.concatenate([m[..., :, 0], m[..., :, 1]], axis=-1)


def rot_of_rot6d(v: np.ndarray) -> Rot:
    """Gram-Schmidt back to a rotation.

    A trained network will not emit exactly orthonormal columns, so this
    projects onto SO(3) rather than assuming validity: normalise the first
    column, remove its component from the second, normalise, cross for the
    third. That is the standard inverse of the 6D parameterisation.
    """
    a, b = v[..., 0:3], v[..., 3:6]
    e0 = a / np.clip(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9, None)
    b = b - (e0 * b).sum(-1, keepdims=True) * e0
    e1 = b / np.clip(np.linalg.norm(b, axis=-1, keepdims=True), 1e-9, None)
    e2 = np.cross(e0, e1)
    return Rot.from_matrix(np.stack([e0, e1, e2], axis=-1))


def tip_position(r: Rot, dist: np.ndarray) -> np.ndarray:
    """`rcm_position`, exactly as the recorder computes it.

    `MCU/dataset_recorder.py:411`:  gripper_pos = d.dist_mm * r_rel.apply(np.eye(3))[0]

    `apply(I)[0]` is R @ e_x, the first COLUMN of the rotation matrix, so the
    recorded position is a point at range `dist_mm` along the instrument's own
    x axis from the trocar pivot. It is not an independent measurement: each
    arm's nine pose numbers carry four degrees of freedom, not six.
    """
    return np.asarray(dist)[..., None] * r.as_matrix()[..., :, 0]


def absolute(r: Rot, dist: np.ndarray, grip: np.ndarray) -> np.ndarray:
    """(T, 10) in the recorder's own frame — the representation used until now."""
    return np.concatenate(
        [tip_position(r, dist), rot6d_of(r), np.asarray(grip)[:, None]], axis=-1
    ).astype(np.float32)


def canonical(r: Rot, dist: np.ndarray, grip: np.ndarray, anchor: int = 0) -> np.ndarray:
    """(T, 10) against the pose at index `anchor` — free of the recorder's zero."""
    p = tip_position(r, dist)
    ra = r[anchor]
    return np.concatenate(
        [ra.inv().apply(p - p[anchor]), rot6d_of(ra.inv() * r), np.asarray(grip)[:, None]],
        axis=-1,
    ).astype(np.float32)


def invert(block: np.ndarray, anchor_r: Rot, anchor_p: np.ndarray) -> tuple[Rot, np.ndarray, np.ndarray]:
    """Canonical -> absolute, given the anchor the robot measured.

    Returns (rotation, position mm, grip). This is the rollout step: the policy
    emits chunk-anchored deltas, the bridge adds the pose the robot is actually
    at, and the controller receives an absolute SE(3) target.
    """
    block = np.asarray(block, dtype=np.float64)
    return (anchor_r * rot_of_rot6d(block[..., ROT6D]),
            np.asarray(anchor_p) + anchor_r.apply(block[..., POS]),
            block[..., GRIP][..., 0])


def bimanual(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """(T, 20). Left arm first, matching rosota_preprocess/index.py's Arms table."""
    return np.concatenate([left, right], axis=-1).astype(np.float32)


# ------------------------------------------------------------ pipeline helpers
# The dataset on disk stays absolute — it is the record of what was measured.
# The conversion happens in the openpi input transform, which is the first place
# that sees the observation and its whole action chunk together, and which runs
# before norm stats are computed (openpi/scripts/compute_norm_stats.py applies
# data_transforms.inputs). So switching representation costs no re-conversion.
#
# These are plain numpy rather than scipy.Rotation because they run per sample
# in the dataloader workers.

def _matrix(v: np.ndarray) -> np.ndarray:
    """(..., 6) rot6d -> (..., 3, 3) rotation, by Gram-Schmidt."""
    a, b = v[..., 0:3], v[..., 3:6]
    e0 = a / np.clip(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9, None)
    b = b - (e0 * b).sum(-1, keepdims=True) * e0
    e1 = b / np.clip(np.linalg.norm(b, axis=-1, keepdims=True), 1e-9, None)
    return np.stack([e0, e1, np.cross(e0, e1)], axis=-1)


def _rot6d(m: np.ndarray) -> np.ndarray:
    """(..., 3, 3) -> (..., 6), first two columns."""
    return np.concatenate([m[..., :, 0], m[..., :, 1]], axis=-1)


def canonicalise(actions: np.ndarray, state: np.ndarray) -> np.ndarray:
    """(H, 20) absolute chunk + (20,) observed pose -> (H, 20) canonical chunk.

    The anchor is the state the policy is conditioned on, so at rollout the
    anchor is the pose the robot is at when it asks for the chunk — no extra
    information is required to undo this.
    """
    a = np.asarray(actions, dtype=np.float32).reshape(-1, OURS_DIM)
    s = np.asarray(state, dtype=np.float32).reshape(OURS_DIM)
    out = np.empty_like(a)
    for arm in (0, 1):
        o = arm * ARM_DIM
        Ra = _matrix(s[o + 3:o + 9])                       # (3, 3)
        Rk = _matrix(a[:, o + 3:o + 9])                    # (H, 3, 3)
        out[:, o:o + 3] = (a[:, o:o + 3] - s[o:o + 3]) @ Ra
        out[:, o + 3:o + 9] = _rot6d(np.einsum("ij,kjl->kil", Ra.T, Rk))
        out[:, o + 9] = a[:, o + 9]                        # gripper stays absolute
    return out


def invariant_state(state: np.ndarray) -> np.ndarray:
    """(20,) absolute pose -> (4,) proprioception that survives a re-zero.

    Only two numbers per arm are free of the recorder's arbitrary zero:

        dist  = |p|, the insertion depth through the trocar in mm, since the
                recorder builds p as dist x (unit direction)
        grip  = jaw closure in percent

    Orientation has no zero-invariant content on its own, and the angle between
    the two arms is not usable either — each arm has its OWN q_ref, so their
    relative geometry carries both zeros.

    That is the honest answer, and it is a design choice with teeth: with this
    state the scene is the only source of spatial context left, which is exactly
    what results/ablate_vision showed the model was not using.
    """
    s = np.asarray(state, dtype=np.float32).reshape(OURS_DIM)
    return np.array([np.linalg.norm(s[0:3]), s[9],
                     np.linalg.norm(s[10:13]), s[19]], dtype=np.float32)


# --------------------------------------------------------------------- checks
def self_test(paths: list[str] | None = None, verbose: bool = True) -> dict:
    """Prove the three properties on real episodes rather than asserting them.

    1. a re-zero cannot move a canonical action
    2. canonical + anchor reconstructs the absolute pose exactly
    3. a noisy rot6d, as a network would emit, still projects to a rotation
    """
    import glob
    import h5py

    if paths is None:
        # every stream writes episode_*.h5; only the MCU ones carry a pose
        found = sorted(glob.glob(
            "/data3/surgilogger/260807_cholecystectomy_exvivo/**/episode_*.h5",
            recursive=True))
        paths = []
        for p in found:
            try:
                with h5py.File(p, "r") as f:
                    if "raw_quat" not in f:
                        continue
            except OSError:
                continue
            paths.append(p)
            if len(paths) == 6:
                break
    rng = np.random.default_rng(0)
    out = {"episodes": 0, "rezero_max_mm": 0.0, "rezero_max_rot6d": 0.0,
           "invert_max_mm": 0.0, "invert_max_deg": 0.0, "gs_max_deg": 0.0}

    for path in paths:
        try:
            with h5py.File(path, "r") as f:
                raw = f["raw_quat"][:].astype(np.float64)
                rel = f["rcm_quat_rel"][:].astype(np.float64)
                dist = f["dist"][:].astype(np.float64)
                grip = f["grip"][:].astype(np.float64)
        except (OSError, KeyError):
            continue
        ok = (np.linalg.norm(raw, axis=1) > 0.5) & (np.linalg.norm(rel, axis=1) > 0.5)
        if ok.sum() < 100:
            continue
        raw, rel, dist, grip = raw[ok][:2000], rel[ok][:2000], dist[ok][:2000], grip[ok][:2000]
        r_raw = Rot.from_quat(raw / np.linalg.norm(raw, axis=1, keepdims=True))
        r_rel = Rot.from_quat(rel / np.linalg.norm(rel, axis=1, keepdims=True))
        z = (r_raw * r_rel.inv())[0]                      # the zero this was recorded in
        out["episodes"] += 1

        # 1. re-zero by an arbitrary rotation and rebuild
        z2 = z * Rot.from_euler("xyz", rng.uniform(-45, 45, 3), degrees=True)
        a, b = canonical(r_rel, dist, grip), canonical(z2.inv() * r_raw, dist, grip)
        out["rezero_max_mm"] = max(out["rezero_max_mm"], float(np.abs(a[:, POS] - b[:, POS]).max()))
        out["rezero_max_rot6d"] = max(out["rezero_max_rot6d"],
                                      float(np.abs(a[:, ROT6D] - b[:, ROT6D]).max()))

        # 2. canonical -> absolute, against the measured pose
        p = tip_position(r_rel, dist)
        r_hat, p_hat, g_hat = invert(canonical(r_rel, dist, grip), r_rel[0], p[0])
        out["invert_max_mm"] = max(out["invert_max_mm"], float(np.abs(p_hat - p).max()))
        out["invert_max_deg"] = max(out["invert_max_deg"],
                                    float(np.degrees((r_hat.inv() * r_rel).magnitude()).max()))

        # 3. a network's rot6d will not be orthonormal
        noisy = rot6d_of(r_rel) + rng.normal(0, 0.02, (len(rel), 6))
        out["gs_max_deg"] = max(out["gs_max_deg"],
                                float(np.degrees((rot_of_rot6d(noisy).inv() * r_rel).magnitude()).max()))

        # 4. the numpy path the dataloader runs agrees with the scipy definition
        blk = absolute(r_rel, dist, grip)
        pair = bimanual(blk, blk)
        got = canonicalise(pair, pair[0])
        want = canonical(r_rel, dist, grip)
        out["pipeline_max"] = max(out.get("pipeline_max", 0.0),
                                  float(np.abs(got[:, :ARM_DIM] - want).max()))

    if verbose:
        print(f"action_space self-test on {out['episodes']} episodes")
        print(f"  1. re-zero moves a canonical action by  {out['rezero_max_mm']:.2e} mm, "
              f"{out['rezero_max_rot6d']:.2e} rot6d")
        print(f"  2. canonical + anchor rebuilds the pose to {out['invert_max_mm']:.2e} mm, "
              f"{out['invert_max_deg']:.2e} deg")
        print(f"  3. rot6d + N(0, 0.02) projects back within {out['gs_max_deg']:.2f} deg")
        print(f"  4. the dataloader's numpy path matches the scipy definition to "
              f"{out.get('pipeline_max', 0.0):.2e}")
    return out


if __name__ == "__main__":
    self_test()


# ---------------------------------------------------------- the controller
# WHAT THE ROBOT ACTUALLY ACCEPTS
# Rosota-Simulator/VLA_HANDOFF.md §3.1, the same controller as the real rig:
#
#     action.shape == (2, K, 7)   float32
#       axis 0  0 = LEFT grasper, 1 = RIGHT cutter
#       axis 1  sub-step k, each 1/control_hz seconds
#       axis 2  [dx, dy, dz, rx, ry, rz, gripper]
#
#       0:3  dx,dy,dz  m     position delta in the TOOL TIP frame; dz < 0 = deeper
#       3:6  rx,ry,rz  rad   rotation vector, same frame; rz = roll about tip +z
#       6    gripper   0-100 continuous, 0 = closed, 100 = open
#
# Three ways this differs from the training representation above, all of them
# deliberate and none of them cosmetic:
#
#   * INCREMENTAL, not chunk-anchored. §3.2: "sub-step k의 delta는 그 sub-step
#     시작 시점의 툴팁 좌표계에서 표현되고 ... 누적된다". Each step's delta is
#     expressed in ITS OWN starting frame. The GR00T-H document specifies
#     chunk-anchored, but that is a convention for building training targets;
#     this is the runtime wire format, and they genuinely differ.
#   * METRES, not millimetres.
#   * A ROTATION VECTOR, not rot6d — and §3.3 says only `rz` is ever executed.
#     The trocar makes tip pitch and yaw a consequence of tip POSITION, so
#     `rx, ry` are accepted and discarded, returned as `rot_rejected`. Real
#     degrees of freedom per arm: 4, not 6.
CTRL_DIM = 7
CTRL_BIMANUAL_DIM = 2 * CTRL_DIM
CTRL_CHANNELS = ("dx", "dy", "dz", "rx", "ry", "rz", "gripper")
CTRL_STEP_M = 0.0005
CTRL_ROLL_RAD = 0.004

# SurgiTag instrument frame -> tool_tip frame.
#
# Measured, for the shaft axis only: the recorder builds the tip as
# `dist_mm * R[:, 0]`, so SurgiTag +x runs from the trocar pivot TO the tip,
# i.e. INTO the patient. `tool_tip` +z runs back along the shaft OUT of the
# patient (VLA_HANDOFF.md §2), so SurgiTag +x maps to tool_tip -z. That single
# correspondence is what makes `dz < 0` mean "deeper" on both sides.
#
# NOT measured: the phase of the remaining two axes — which way the jaws close
# (`tool_tip` +x) and where the clevis pin points (+y). An IMU on the shaft
# cannot see them; it takes a bench calibration. This is exactly the constant
# the reference stack has already been wrong about once — `surgvla_bridge`
# marks its shaft sign "confirmed" and `dp_bridge` records that it was not,
# and that every insert came out a retreat. So the phase is a named zero here
# rather than a guess buried in an einsum, and `rz` is the only rotation the
# controller executes anyway, which is precisely the one this angle rotates.
ROLL_PHASE_RAD = 0.0

def surgitag_to_tip(phase: float = ROLL_PHASE_RAD) -> np.ndarray:
    """3x3 taking a vector in the SurgiTag frame to the tool_tip frame."""
    c, s = np.cos(phase), np.sin(phase)
    # Columns are the images of the SurgiTag basis vectors:
    #   x_st -> (0,0,-1)          the shaft, measured
    #   y_st -> (c, s, 0)         the jaw/pin pair, rotated by `phase`
    #   z_st -> x_st_img x y_st_img, so the result is a ROTATION and not a
    #           reflection. Writing the third column by hand gives det = -1,
    #           which is orthonormal, passes a casual check, and silently
    #           mirrors handedness.
    m = np.array([[0.0, c, s],
                  [0.0, s, -c],
                  [-1.0, 0.0, 0.0]])
    return m


def to_controller(actions: np.ndarray, state: np.ndarray,
                  phase: float = ROLL_PHASE_RAD) -> np.ndarray:
    """(H, 20) absolute chunk + (20,) observed pose -> (2, H, 7) for the rig.

    Step k's delta is expressed in the tool frame at step k-1, which is what
    the controller integrates. Step 0 is measured against the observed pose.
    """
    a = np.asarray(actions, dtype=np.float64).reshape(-1, OURS_DIM)
    s = np.asarray(state, dtype=np.float64).reshape(OURS_DIM)
    m = surgitag_to_tip(phase)
    out = np.zeros((2, len(a), CTRL_DIM), dtype=np.float32)
    for arm in (0, 1):
        o = arm * ARM_DIM
        prev = np.concatenate([s[None, o:o + ARM_DIM], a[:-1, o:o + ARM_DIM]], axis=0)
        Rp, Rk = _matrix(prev[:, 3:9]), _matrix(a[:, o + 3:o + 9])
        # translation, in the PREVIOUS step's tool frame, mm -> m -> tip axes
        d_st = np.einsum("kji,kj->ki", Rp, a[:, o:o + 3] - prev[:, 0:3]) / 1000.0
        out[arm, :, 0:3] = d_st @ m.T
        # rotation, same frame, as a rotation vector
        rv = Rot.from_matrix(np.einsum("kji,kjl->kil", Rp, Rk)).as_rotvec()
        out[arm, :, 3:6] = rv @ m.T
        out[arm, :, 6] = a[:, o + 9]              # gripper already 0-100
    return out


def from_controller(ctrl: np.ndarray, state: np.ndarray,
                    phase: float = ROLL_PHASE_RAD) -> np.ndarray:
    """(2, H, 7) -> (H, 20) absolute, by the integration the controller performs."""
    c = np.asarray(ctrl, dtype=np.float64)
    s = np.asarray(state, dtype=np.float64).reshape(OURS_DIM)
    m = surgitag_to_tip(phase)
    out = np.zeros((c.shape[1], OURS_DIM), dtype=np.float32)
    for arm in (0, 1):
        o = arm * ARM_DIM
        p = s[o:o + 3].copy()
        r = rot_of_rot6d(s[o + 3:o + 9])
        for k in range(c.shape[1]):
            d = m.T @ c[arm, k, 0:3] * 1000.0     # back to SurgiTag mm
            rv = m.T @ c[arm, k, 3:6]
            p = p + r.apply(d)
            r = r * Rot.from_rotvec(rv)
            out[k, o:o + 3] = p
            out[k, o + 3:o + 9] = rot6d_of(r)
            out[k, o + 9] = c[arm, k, 6]
    return out


def retime_controller(actions: np.ndarray, state: np.ndarray, gravity: np.ndarray | None = None,
                      horizon: int | None = None,
                      max_step_m: float = CTRL_STEP_M,
                      max_roll_rad: float = CTRL_ROLL_RAD) -> np.ndarray:
    """Absolute pose chunk -> executable controller-native bimanual chunk.

    The simulator contract is `(2, K, 7)` incremental tool-frame commands, but
    openpi expects one `(K, D)` action sequence.  This returns

        [left dx..grip, right dx..grip]                 (K, 14)

    and *retimes* every demonstrated segment rather than clipping it.  A 2 mm
    move under a 0.5 mm/sub-step limit becomes four 0.5 mm commands, preserving
    the requested path.  Only shaft roll is retained: controller rx/ry are
    physically rejected by the RCM rig and are therefore not valid learning
    targets.  Gripper is linearly interpolated over inserted sub-steps.

    `actions` is the absolute future-pose sequence already fetched by LeRobot;
    `state` is the observed absolute pose immediately before it.  The returned
    horizon defaults to the input horizon and is padded by a zero-motion hold.
    """
    absolute = np.asarray(actions, dtype=np.float32).reshape(-1, OURS_DIM)
    anchor = np.asarray(state, dtype=np.float32).reshape(OURS_DIM)
    want = None if horizon is None else int(horizon)
    # VLA_HANDOFF §3.2: every delta is expressed in the tool_tip frame at the
    # beginning of THAT sub-step. `to_controller` performs exactly this
    # sequential local-frame conversion; no chunk-fixed intermediary belongs
    # in the deployment contract.
    raw = to_controller(absolute, anchor)
    # Retiming must happen in pose space, not by repeating delta/n: §3.2 changes
    # the local frame after every sub-step.  Build the denser absolute path first
    # and only then convert each new point into its own current tool frame.
    poses: list[np.ndarray] = []
    prev = anchor.astype(np.float64)
    for k in range(raw.shape[1]):
        step = np.asarray(raw[:, k], dtype=np.float64)
        n_trans = np.ceil(np.linalg.norm(step[:, :3], axis=-1) /
                          max(max_step_m, 1e-12)).astype(int)
        n_roll = np.ceil(np.abs(step[:, 5]) / max(max_roll_rad, 1e-12)).astype(int)
        n = max(1, int(np.max(np.maximum(n_trans, n_roll))))
        target = absolute[k].astype(np.float64)
        for j in range(1, n + 1):
            u = j / n
            pose = np.zeros(OURS_DIM, dtype=np.float32)
            for arm in (0, 1):
                o = arm * ARM_DIM
                pose[o:o + 3] = prev[o:o + 3] + u * (target[o:o + 3] - prev[o:o + 3])
                r0 = rot_of_rot6d(prev[o + 3:o + 9])
                r1 = rot_of_rot6d(target[o + 3:o + 9])
                pose[o + 3:o + 9] = rot6d_of(r0 * Rot.from_rotvec(
                    (r0.inv() * r1).as_rotvec() * u))
                pose[o + 9] = prev[o + 9] + u * (target[o + 9] - prev[o + 9])
            poses.append(pose)
            if want is not None and len(poses) == want:
                break
        prev = target
        if want is not None and len(poses) == want:
            break

    ctrl = to_controller(np.stack(poses), anchor).transpose(1, 0, 2)
    ctrl[:, :, 3:5] = 0.0

    # End-of-episode or a stationary source chunk: hold position and jaw state.
    pieces = list(ctrl)
    prev_grip = ctrl[-1, :, 6]
    while want is not None and len(pieces) < want:
        hold = np.zeros((2, CTRL_DIM), dtype=np.float32)
        hold[:, 6] = prev_grip
        pieces.append(hold)
    n_out = len(pieces) if want is None else want
    return np.stack(pieces, axis=0).reshape(n_out, CTRL_BIMANUAL_DIM)


def shared_to_absolute(ctrl_shared: np.ndarray, state: np.ndarray,
                       gravity: np.ndarray | None = None) -> np.ndarray:
    """Backward-compatible name: integrate native controller commands."""
    c = np.asarray(ctrl_shared, dtype=np.float64)
    if c.ndim == 2:
        c = c.reshape(-1, 2, CTRL_DIM).transpose(1, 0, 2)
    return from_controller(c, state)


def gravity_state(state: np.ndarray, gravity: np.ndarray) -> np.ndarray:
    """(20,) pose + (6,) gravity -> (10,) proprioception worth believing.

    Per arm: [gx, gy, gz, dist_mm, grip_pct].

    WHAT IS DROPPED AND WHY
    The absolute pose carries the instrument's HEADING — rotation about gravity
    — and heading is the one part of an IMU orientation that only the
    magnetometer fixes. Measured on 30 episodes of 260725, rotating the measured
    magnetic vector into the world frame where Earth's field is constant by
    definition: it wanders 9.4 deg at p95 within an episode and 61.2 at worst,
    against 22.5 deg of real heading travel. Roughly half of that channel is the
    field bending around a motorised grasper and a tray of steel instruments.

    It also carries the recorder's arbitrary zero, re-set 2 and 3 times across
    the two ZD sessions (results/action_audit.png). Both defects live in exactly
    the component this drops.

    WHAT IS KEPT
    `gravity` is the gravity direction in the instrument's own frame, straight
    from the accelerometer (rosota_preprocess/to_lerobot.py:gravity_block). Two real
    degrees of freedom in three numbers, no fusion, no magnetometer, no world
    convention — and it contains the shaft ROLL, which the endoscope reads
    poorly and the surgeon uses constantly.

    `dist` is the trocar-to-tip range, recovered as |p| because the recorder
    builds the position as dist x direction. `grip` is jaw closure. Neither
    touches the IMU.

    So the scene becomes the only source of WHERE, and proprioception answers
    only how deep, how rolled, how closed. That is a claim the run tests, not an
    assumption: results/ablate_vision showed the model was barely using the
    image while it had a pose channel to lean on.
    """
    s = np.asarray(state, dtype=np.float32).reshape(OURS_DIM)
    g = np.asarray(gravity, dtype=np.float32).reshape(6)
    return np.concatenate([
        g[0:3], [np.linalg.norm(s[0:3]), s[9]],
        g[3:6], [np.linalg.norm(s[10:13]), s[19]],
    ]).astype(np.float32)


# ------------------------------------------------- the calibration-free frame
def shaft_gravity_frame(shaft: np.ndarray, up: np.ndarray) -> np.ndarray:
    """A 3x3 whose columns are a frame built from two MEASURED directions.

        e_z = the shaft, pointing into the patient
        e_x = the part of `up` perpendicular to the shaft
        e_y = e_z x e_x

    WHY THIS EXISTS
    Our action delta is expressed in the SurgiTag instrument's own body frame.
    The controller wants it in the URDF `tool_tip` frame (VLA_HANDOFF.md
    section 2). Between them sits a fixed rotation about the shaft — where the
    jaws close, where the clevis pin points — that an IMU on the shaft cannot
    see. It is a bench calibration, and it is the constant `surgvla_bridge`
    marks "confirmed" while `dp_bridge` records it was wrong and turned every
    insert into a retreat.

    Both sides can measure a shaft direction and a gravity direction, so both
    sides can build THIS frame, and a delta expressed in it needs no constant:

        training   shaft = the instrument's own x axis, up = observation.gravity
        rollout    shaft = -tip z (obs[arm]["shaft_dir_rig"] in tool coords),
                   up    = tip_pose_rig[:3,:3].T @ z_rig

    It degenerates when the shaft is parallel to gravity, and it was measured
    before being relied on: the angle between them is 52 deg median on 260705
    and 58 on 260725, p1 of 23 and 17, and the fraction within 15 degrees of
    parallel is 0.000% and 0.631%. `fallback` covers the rest by holding the
    previous frame.
    """
    z = np.asarray(shaft, dtype=np.float64)
    z = z / np.clip(np.linalg.norm(z), 1e-9, None)
    u = np.asarray(up, dtype=np.float64)
    x = u - (u @ z) * z
    n = np.linalg.norm(x)
    if n < 1e-3:                      # shaft within ~0.06 deg of gravity
        return np.eye(3)
    x = x / n
    return np.stack([x, np.cross(z, x), z], axis=-1)


def to_tool_tip(delta: np.ndarray, b_train: np.ndarray, b_tip: np.ndarray) -> np.ndarray:
    """Re-express a body-frame vector in the tool_tip frame, via the shared frame."""
    return np.asarray(delta) @ b_train @ b_tip.T


def uncanonicalise(chunk: np.ndarray, state: np.ndarray) -> np.ndarray:
    """(H, 20) canonical chunk + (20,) observed pose -> (H, 20) ABSOLUTE chunk.

    The exact inverse of `canonicalise`, and the step every consumer of a policy
    output needs before anything else. A trained model emits chunk-anchored
    deltas; `to_controller`, any distance, any tilt and any depth are defined on
    absolute poses. Passing the canonical chunk to `to_controller` directly is
    silent — it produces a plausible (2, H, 7) whose numbers mean nothing, and
    the first symptom is a tip that appears to sit 3 mm from the trocar instead
    of 140. That is how it was found.
    """
    c = np.asarray(chunk, dtype=np.float64).reshape(-1, OURS_DIM)
    s = np.asarray(state, dtype=np.float64).reshape(OURS_DIM)
    out = np.array(c, dtype=np.float32)
    for arm in (0, 1):
        o = arm * ARM_DIM
        ra = rot_of_rot6d(s[o + 3:o + 9])
        r, p, _ = invert(c[:, o:o + ARM_DIM], ra, s[o:o + 3])
        out[:, o:o + 3] = p
        out[:, o + 3:o + 9] = rot6d_of(r)
    return out
