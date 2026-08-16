"""Convert the indexed ex-vivo sessions to LeRobot, the format openpi loads.

Run: python -m rosota_preprocess.to_lerobot [--limit N] [--sessions A,B]

STATE / ACTION
--------------
20D, bimanual, left arm then right:

    [ pos(3), rot6d(6), grip(1) ] x 2

rot6d is the first two columns of the rotation matrix, which is the continuous
6D parameterisation — quaternions are double-covered (q and -q are the same
rotation) and a network regressing them has to learn to ignore a sign flip it
can never see consistently.

The rotation comes from `rcm_quat_rel`, the pose relative to the trocar's
reference, not from `raw_quat`. Two reasons. The RCM-relative frame is the one
the instrument actually moves in, and — the trap — the two fields do not share
a convention inside the same file:

    rcm_quat_rel   mean|component| = [0.246 0.184 0.038 0.943]   scalar last  -> XYZW

Reading it as wxyz produces a plausible unit quaternion, a plausible rotation
matrix and completely wrong orientations, with nothing to flag it.

`raw_quat` is XYZW too, and an earlier version of this note claimed otherwise on
the strength of its component magnitudes. That reasoning was wrong: mean|q| says
nothing about component ORDER. The recorder settles it — `dataset_recorder.py:396`
builds `quat = [d.qx, d.qy, d.qz, d.qw]` — and so does a measurement: recovering
`q_ref = raw_quat (x) rcm_quat_rel^-1` per episode gives a drift of exactly
0.0000 deg within an episode when raw_quat is read XYZW, and 15-41 deg of noise
when read WXYZ. Nothing here reads `raw_quat`, so no behaviour changed.

Confirmed against the collection source (Rosota-Research/SurgiTagV2,
Annotation/episodes.py): it merges on "마스터 타임라인 = 카메라의 프레임별
절대시간", interpolates with np.interp, and slerps with scipy `R.from_quat`,
which is xyzw. MCU/dataset_recorder.py states `rcm_quat_rel = q_ref⁻¹ ⊗
raw_quat` with `q_ref` declared `[x, y, z, w]`, and separately stores
`imu/rv/quat_wxyz` — so the two conventions really do coexist per file.

One deliberate difference: the official merge keeps the camera's own frames as
the timeline and does not resample. LeRobot needs a fixed fps, so this writes a
uniform 30 Hz grid instead, which duplicates roughly one ZD frame in four.

TIME ALIGNMENT
--------------
NOT by frame rate. The camera h5 carries `timestamp[i]`, the absolute Unix time
that mp4 frame i was captured, and the MCU h5 carries the same clock, and its
own `timestamp_note` says to merge on that. Frame rate would be the wrong tool
even if it were convenient, because the recorded rate does not match the
declared one:

    260705 / 260712    nominal_fps 30.0   measured 22.36     <- 25% drift
    260725 / 260807    nominal_fps 22.46  measured 22.44

The mp4 container inherits the wrong 30/1 for the first two sessions, so
anything trusting ffprobe drifts by over a second across a five-second episode.

CAMERA
------
Per session, and deliberately not uniform:

    260705   ZD cam0        1280x720
    260712   HyperDeck      3840x2160     <- different camera, not a better one
    260725   ZD cam0        1280x720
    260807   ZD cam0        1280x720

260712 ran both a ZD and a HyperDeck simultaneously and we train on the
HyperDeck there. That makes 260712 a different visual domain — circular
vignette, narrower field, warmer colour — so any 260712-vs-other gap mixes a
camera change into whatever else is being measured. It is a real confound and
belongs in the write-up, not in a footnote.

RESAMPLING
----------
Output is 30 Hz. The ZD sessions record at ~22.4 Hz, so those are upsampled and
roughly one frame in four is a repeat. That is the requested rate; the true
source rate is stored per episode in `meta_source_fps` so the duplication is
auditable rather than invisible.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

WORK = pathlib.Path("/data3/in_vivo")
FPS = 30
IMG = (224, 224)          # openpi model.IMAGE_RESOLUTION
CAM_KEY = "observation.images.endoscope"
SUBGOAL_KEY = "observation.subgoal"
# How far ahead the visual subgoal looks. One action chunk: the frame the policy
# is being asked to reach by the end of what it is about to emit.
SUBGOAL_AHEAD = 50

# Which video stream to train on, per session.
VIDEO = {
    "260705_appendectomy": ("Camera", "episode_cam0_"),
    "260712_appendectomy": ("Blackmagic", "episode_hyperdeck_"),
    "260725_appendectomy": ("camera", "episode_cam0_"),
    "260807_cholecystectomy": ("camera", "episode_cam0_"),
}

# Every other session is a 1280x720 ZD scope. 260712's HyperDeck is 3840x2160,
# and going straight from 4K to 224 is not the same operation as going from 720p
# to 224: the kernel averages 17x more pixels per output pixel, so the two
# streams reach the model with different blur and aliasing even though they end
# at identical dimensions. That difference is free to become a session cue, and
# 76% of the training set carries it while no evaluation set does.
#
# So HyperDeck is stepped through the ZD resolution first. This equalises the
# resampling chain. It does NOT equalise the optics — the circular vignette,
# the narrower field and the warmer colour are properties of the scope and
# survive any resize.
ZD_NATIVE = (720, 1280)      # h, w
# Stepping 4K through 720p only existed to make 260712 travel the same
# downsampling path as the ZD sessions it was trained alongside. A 260712-only
# run has no ZD to match, and the step throws away detail for nothing.
MATCH_ZD_CHAIN: set[str] = set()

# Take a centred square crop before the resize. See `read_video`: 260712's
# endoscope fills the full 2160 height and leaves black bars either side, so
# squashing 16:9 into 224x224 turns the circular field into an ellipse and
# wastes 44% of the input on black.
SQUARE_CROP = {"260712_appendectomy"}

# The instruction is the only channel that tells a joint policy which anatomy it
# is looking at. 260712's 533 episodes all carried one constant string and the
# language half of the VLA went inert; two procedures is the first chance to put
# real signal here, so the strings must differ.
TASK = {
    "appendectomy": "grasp the appendix and move the cutter into position",
    "cholecystectomy": "grasp and lift the vessel, then move the cutter into position",
}

# Sub-step language. notes.txt describes the sequence inside an episode but does
# not timestamp it, so these are DERIVED from the instruments, not annotated.
# The rule is below in `phases()`; anything trained on them inherits it.
SUBSTEP = {
    "appendectomy": [
        "approach and grasp the appendix",
        "move the cutter into position",
        "hold the appendix, ready to cut",
    ],
    "cholecystectomy": [
        "approach and grasp the vessel",
        "move the cutter into position",
        "hold the vessel, ready to cut",
    ],
}
FORCE_KEYS = ["bending_gripper_x", "bending_trocar_x", "bending_gripper_y",
              "bending_trocar_y", "gripping", "torsion"]


def quat_xyzw_to_rot6d(q: np.ndarray) -> np.ndarray:
    """(N,4) xyzw -> (N,6): the first two columns of the rotation matrix."""
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    # columns 0 and 1 of R(q)
    c0 = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)], -1)
    c1 = np.stack([2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)], -1)
    return np.concatenate([c0, c1], -1).astype(np.float32)


def slerp(q: np.ndarray, t_src: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    """Resample xyzw quaternions onto t_dst, shortest-arc."""
    idx = np.clip(np.searchsorted(t_src, t_dst) - 1, 0, len(t_src) - 2)
    t0, t1 = t_src[idx], t_src[idx + 1]
    u = np.clip((t_dst - t0) / np.maximum(t1 - t0, 1e-9), 0, 1)[:, None]
    a, b = q[idx], q[idx + 1]
    # double cover: flip b where the dot product is negative, or the
    # interpolation takes the long way round and the arm appears to spin
    dot = np.sum(a * b, axis=1, keepdims=True)
    b = np.where(dot < 0, -b, b)
    dot = np.abs(dot).clip(-1, 1)
    theta = np.arccos(dot)
    small = theta[:, 0] < 1e-6
    sin_t = np.sin(theta)
    out = np.where(
        small[:, None],
        a + u * (b - a),
        (np.sin((1 - u) * theta) * a + np.sin(u * theta) * b) / np.where(sin_t == 0, 1, sin_t),
    )
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def lerp(v: np.ndarray, t_src: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    if v.ndim == 1:
        return np.interp(t_dst, t_src, v).astype(np.float32)
    return np.stack([np.interp(t_dst, t_src, v[:, i]) for i in range(v.shape[1])], -1).astype(np.float32)


def gravity_block(path: str, t_dst: np.ndarray) -> np.ndarray:
    """(T,3) the gravity direction in the instrument's own frame.

    WHY GRAVITY AND NOT THE FULL ORIENTATION
    ----------------------------------------
    The IMU's absolute orientation fuses accelerometer, gyroscope and
    MAGNETOMETER, and only the last fixes heading — rotation about gravity. Near
    a motorised grasper and a tray of steel instruments the field is not
    Earth's. Rotating the measured magnetic vector into the world frame, where
    Earth's field is constant by definition, it wanders 9.4 deg at p95 within an
    episode and 61.2 deg at worst, against 22.5 deg of real heading travel. So
    roughly half of what a heading channel reports is local distortion.

    Gravity has no such problem, and it carries the shaft ROLL — which vision
    reads poorly and the surgeon uses constantly. Heading is absent from it by
    construction, not subtraction. It comes from `raw_quat`, so it is free of
    the operator's arbitrary re-zeroing as well, the defect
    results/action_audit.png measures. Two problems, one channel.

    The ACTION keeps using the whole IMU. Over a 1.67 s chunk the gyro carries
    the rotation and magnetometer drift has no time to accumulate, which is
    exactly the window a chunk-anchored delta is defined over.

    WHY THE FUSED QUATERNION AND NOT THE ACCELEROMETER
    --------------------------------------------------
    The accelerometer measures gravity directly and needs no fusion, and it was
    tried first: |a| is 9.65 and 9.80 m/s^2 per board and varies by only 2.8%
    and 5.1% within an episode, so the linear acceleration of laparoscopic
    motion is small against it.

    But 260705 was recorded by the older firmware and carries NO raw IMU streams
    at all — only the fused quaternion. Deriving this channel one way on 260725
    and another on 260705 would put the two sessions' gravity in different
    frames, which is precisely the session cue this exists to remove. So both
    use the route that both have.

    That comparison is still worth recording, because it found something:
    quaternion-gravity and accelerometer-gravity differ by a PER-BOARD constant,
    7.9 +- 6.3 deg on board 3 and 66.0 +- 13.4 deg on board 4, where one chip's
    own two outputs should agree. A firmware axis remap applied to one stream
    and not the other would explain it. It does not harm this channel — a fixed
    body rotation M leaves M R^T z exactly as heading-free — but it does mean
    the vector sits in the SENSOR's frame rather than the tool's, and closing
    that gap is a bench calibration, not a line of code.
    """
    with h5py.File(path, "r") as f:
        t = f["timestamp"][:].astype(np.float64)
        raw = f["raw_quat"][:].astype(np.float64)      # XYZW, world <- body
    order = np.argsort(t)
    t, raw = t[order], raw[order]
    n = np.linalg.norm(raw, axis=1, keepdims=True)
    ok = n[:, 0] > 0.5
    if ok.sum() < 2:
        return np.zeros((len(t_dst), 3), np.float32)
    q = slerp(raw[ok] / n[ok], t[ok], t_dst)
    m = Rotation.from_quat(q / np.linalg.norm(q, axis=1, keepdims=True)).as_matrix()
    return m[:, 2, :].astype(np.float32)               # third ROW = R^T z


def arm_block(path: str, t_dst: np.ndarray) -> np.ndarray:
    """(T,10) = pos(3) + rot6d(6) + grip(1), resampled onto t_dst."""
    with h5py.File(path, "r") as f:
        t = f["timestamp"][:].astype(np.float64)
        pos = f["rcm_position"][:].astype(np.float64)
        quat = f["rcm_quat_rel"][:].astype(np.float64)   # XYZW — see module docstring
        grip = f["grip"][:].astype(np.float64)
    order = np.argsort(t)
    t, pos, quat, grip = t[order], pos[order], quat[order], grip[order]
    return np.concatenate(
        [lerp(pos, t, t_dst), quat_xyzw_to_rot6d(slerp(quat, t, t_dst)), lerp(grip, t, t_dst)[:, None]],
        axis=-1,
    ).astype(np.float32)


def force_block(path: str, t_dst: np.ndarray) -> np.ndarray:
    """(T,6) calibrated NI6009 channels resampled onto t_dst.

    Newtons for five channels and N·m for torsion, from the decoupled
    calibration the recorder applied. The gauge is on the LEFT gripper only, so
    this says nothing about the cutter.
    """
    with h5py.File(path, "r") as f:
        t = f["timestamp"][:].astype(np.float64)
        forces = f["forces"][:].astype(np.float64)
        keys = [k.decode() if isinstance(k, bytes) else str(k)
                for k in f.attrs.get("force_keys", [])]
    if list(keys) != FORCE_KEYS:
        # Column order is what makes these channels meaningful; a session that
        # reorders them silently would train the model on the wrong quantity.
        raise ValueError(f"unexpected force_keys {keys}")
    order = np.argsort(t)
    return lerp(forces[order], t[order], t_dst)


def phases(force: np.ndarray, right_pos: np.ndarray, fps: int) -> np.ndarray:
    """(T,) sub-step index in {0,1,2}, derived from the instruments.

    notes.txt states the sequence but not when each part happens, so the split
    is read off the signals that define it:

      * gripping force rising and staying up means the tissue is held. Before
        that the arm is still approaching, so phase 0 ends at grasp onset.
      * after the grasp, the cutter is travelling; when its speed settles the
        approach is over and the instruments are in position, which is phase 2.

    Thresholds are fractions of each episode's own p95, not absolutes: force and
    travel scale with the specimen and the operator, and a fixed newton cutoff
    would label whole sessions as one phase.

    This is DERIVED, not annotated. It is a hypothesis about the episode, and
    anything trained on it inherits the hypothesis.
    """
    n = len(force)
    grip = np.abs(force[:, FORCE_KEYS.index("gripping")])
    speed = np.concatenate([[0.0], np.linalg.norm(np.diff(right_pos, axis=0), axis=1)]) * fps

    held = grip > 0.3 * np.percentile(grip, 95)
    onset = int(np.argmax(held)) if held.any() else n // 3

    moving = speed > 0.25 * np.percentile(speed, 95)
    settle = n
    run = max(1, fps // 2)                      # half a second of quiet
    quiet = np.convolve((~moving).astype(int), np.ones(run), "same") >= run
    after = np.where(quiet[onset:])[0]
    if after.size:
        settle = onset + int(after[0])

    out = np.full(n, 2, dtype=np.int64)
    out[:onset] = 0
    out[onset:settle] = 1
    return out


def read_video(mp4: pathlib.Path, want_idx: np.ndarray,
               via: tuple[int, int] | None = None,
               square: bool = False) -> np.ndarray:
    """Decode `mp4` once, keep only the requested frames, resized to IMG.

    `via` inserts an intermediate resolution so a 4K source travels the same
    downsampling path as a 720p one.

    `square` takes a centred square crop FIRST. The model input is 224x224, and
    resizing a 16:9 frame into it squashes the picture. On a ZD scope that costs
    a little aspect; on 260712's HyperDeck it is worse, because the endoscope's
    circular field fills the full 2160 height and leaves black bars either side —
    measured over 8 episodes, the lit field is 3392 of 3840 columns wide and the
    full height tall. Squashing turns that circle into an ellipse and spends 44%
    of the 224x224 on black. A 2160x2160 centre crop keeps 56% of the frame,
    all of it picture, and the circle stays a circle.
    """
    import av
    import cv2

    want = {int(i): k for k, i in enumerate(want_idx)}
    out = np.zeros((len(want_idx), IMG[0], IMG[1], 3), dtype=np.uint8)
    got = np.zeros(len(want_idx), dtype=bool)
    with av.open(str(mp4)) as c:
        for i, frame in enumerate(c.decode(video=0)):
            if i not in want:
                continue
            img = frame.to_ndarray(format="rgb24")
            if square:
                h, w = img.shape[:2]
                side = min(h, w)
                y0, x0 = (h - side) // 2, (w - side) // 2
                img = img[y0:y0 + side, x0:x0 + side]
            if via is not None and img.shape[:2] != via:
                img = cv2.resize(img, (via[1], via[0]), interpolation=cv2.INTER_AREA)
            out[want[i]] = cv2.resize(img, (IMG[1], IMG[0]), interpolation=cv2.INTER_AREA)
            got[want[i]] = True
            if got.all():
                break
    if not got.all():
        # A short decode means the mp4 has fewer frames than the h5 timestamp
        # array claims; hold the last good frame rather than emitting black.
        last = None
        for k in range(len(out)):
            if got[k]:
                last = out[k]
            elif last is not None:
                out[k] = last
    return out


def convert_episode(row: dict, session: str) -> dict | None:
    cam_h5 = pathlib.Path(row["camera_h5"])
    sub, prefix = VIDEO[session]
    eid = row["episode_id"]

    # 260712 trains on the HyperDeck, whose h5 lives beside a different mp4.
    vid_h5 = cam_h5.parent.parent / sub / f"{prefix}{eid}.h5"
    if not vid_h5.exists():
        return None
    mp4 = vid_h5.with_suffix(".mp4")
    if not mp4.exists():
        return None

    with h5py.File(vid_h5, "r") as f:
        if "timestamp" in f:
            t_cam = f["timestamp"][:].astype(np.float64)
            src_fps = float(f.attrs.get("measured_fps", 0.0))
        else:
            # HyperDeck h5 stores only start/stop; frames are evenly spaced.
            n = int(round(float(f.attrs["duration_sec"]) * 60))
            t0 = float(f.attrs["start_unix"])
            t_cam = t0 + np.arange(n) / 60.0
            src_fps = 60.0

    with h5py.File(row["left_path"], "r") as f:
        t_l = f["timestamp"][:].astype(np.float64)
    with h5py.File(row["right_path"], "r") as f:
        t_r = f["timestamp"][:].astype(np.float64)

    lo = max(t_cam.min(), t_l.min(), t_r.min())
    hi = min(t_cam.max(), t_l.max(), t_r.max())
    if hi - lo < 1.0:
        return None
    t_dst = np.arange(lo, hi, 1.0 / FPS)
    if len(t_dst) < 8:
        return None

    state = np.concatenate([arm_block(row["left_path"], t_dst),
                            arm_block(row["right_path"], t_dst)], axis=-1)
    gravity = np.concatenate([gravity_block(row["left_path"], t_dst),
                              gravity_block(row["right_path"], t_dst)], axis=-1)
    # action[t] is where the arms go next; the final frame has no successor and
    # repeats, which is one duplicated sample per episode.
    action = np.concatenate([state[1:], state[-1:]], axis=0)

    # Causal alignment: at time t the policy may only see the newest camera
    # frame captured at or before t.  searchsorted without -1 selected the
    # first frame *after* t and leaked up to one source-frame of the future.
    frame_idx = np.clip(np.searchsorted(t_cam, t_dst, side="right") - 1,
                        0, len(t_cam) - 1)
    images = read_video(mp4, frame_idx,
                        via=ZD_NATIVE if session in MATCH_ZD_CHAIN else None,
                        square=session in SQUARE_CROP)

    force = phase = None
    if row.get("force_path"):
        try:
            force = force_block(row["force_path"], t_dst)
            with h5py.File(row["right_path"], "r") as f:
                rt = f["timestamp"][:].astype(np.float64)
                rp = f["rcm_position"][:].astype(np.float64)
            order = np.argsort(rt)
            phase = phases(force, lerp(rp[order], rt[order], t_dst), FPS)
        except Exception as e:  # noqa: BLE001
            print(f"    [extras] {eid}: {type(e).__name__}: {e}", flush=True)
            force = phase = None

    return {"state": state, "action": action, "gravity": gravity,
            "images": images, "force": force,
            "phase": phase, "n": len(t_dst), "src_fps": src_fps,
            "overlap_s": float(hi - lo)}


def prepared(eps: list[dict], session: str, workers: int, lookahead: int):
    """Yield (i, row, episode-or-exception) IN ORDER, decoding ahead in parallel.

    Decoding is what costs: 260712 is 3840x2160, nine times the pixels of a ZD
    frame, and a single-process conversion of its 477 episodes measured 78 s
    each against 26 s for a ZD session. The writing side cannot be parallelised —
    LeRobotDataset appends episodes in order — but the decode can run ahead of
    it, and this box has 128 cores.

    Bounded on purpose. Each prepared episode holds its frames in memory (about
    45 MB per stream at 300 frames of 224x224), so an unbounded submit would
    decode the whole session into RAM. `lookahead` is how many may be in flight.

    An episode that raises comes back AS the exception, so the caller keeps the
    same per-episode skip behaviour it had when this was a plain loop.
    """
    import collections
    from concurrent.futures import ProcessPoolExecutor

    if workers <= 1:
        for i, row in enumerate(eps, 1):
            try:
                yield i, row, convert_episode(row, session)
            except Exception as e:  # noqa: BLE001, PERF203
                yield i, row, e
        return

    with ProcessPoolExecutor(max_workers=workers) as pool:
        it = enumerate(eps, 1)
        futs: collections.deque = collections.deque()

        def fill() -> None:
            while len(futs) < lookahead:
                nxt = next(it, None)
                if nxt is None:
                    return
                i, row = nxt
                futs.append((i, row, pool.submit(convert_episode, row, session)))

        fill()
        while futs:
            i, row, fut = futs.popleft()
            fill()
            try:
                yield i, row, fut.result()
            except Exception as e:  # noqa: BLE001
                yield i, row, e


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="episodes per session (0 = all)")
    ap.add_argument("--sessions", default="")
    ap.add_argument("--out", default=str(WORK))
    ap.add_argument("--force", action="store_true",
                    help="rebuild the selected converted dataset directories")
    ap.add_argument("--workers", type=int, default=6,
                    help="processes decoding ahead of the writer; 1 = the old serial path")
    ap.add_argument("--lookahead", type=int, default=0,
                    help="episodes allowed in flight, default 2x workers")
    ap.add_argument("--extras", action="store_true",
                    help="add derived sub-step language and a future subgoal image")
    args = ap.parse_args()

    try:
        import pyarrow.parquet as pq

        rows = pq.read_table(WORK / "index.parquet").to_pylist()
    except Exception:
        rows = json.loads((WORK / "index.json").read_text())

    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    wanted = set(args.sessions.split(",")) if args.sessions else set(VIDEO)
    features = {
        CAM_KEY: {"dtype": "video", "shape": (IMG[0], IMG[1], 3),
                  "names": ["height", "width", "channel"]},
        "observation.state": {"dtype": "float32", "shape": (20,), "names": None},
        "action": {"dtype": "float32", "shape": (20,), "names": None},
        # Force is a core observation. Whether a run consumes it remains an
        # explicit model flag, but keeping it on disk prevents --with-force
        # from silently doing nothing because the column was never converted.
        "observation.force": {
            "dtype": "float32", "shape": (6,), "names": FORCE_KEYS},
    }
    if args.extras:
        features["observation.gravity"] = {
            "dtype": "float32", "shape": (6,),
            "names": ["Lgx", "Lgy", "Lgz", "Rgx", "Rgy", "Rgz"]}
        # The subgoal is frame t+SUBGOAL_AHEAD of the same episode, stored as its
        # own stream. It duplicates pixels that are already on disk, which is the
        # price of LeRobot addressing one frame per row; the alternative is
        # teaching the loader to fetch a second offset, which is more moving
        # parts for the same result.
        features[SUBGOAL_KEY] = {"dtype": "video", "shape": (IMG[0], IMG[1], 3),
                                 "names": ["height", "width", "channel"]}

    for session in VIDEO:
        if session not in wanted:
            continue
        eps = [r for r in rows if r["session"] == session and r["usable"]]
        if args.limit:
            eps = eps[: args.limit]
        if not eps:
            print(f"{session}: no usable episodes")
            continue

        root = pathlib.Path(args.out) / f"{session}_lerobot{'_extras' if args.extras else ''}"
        if root.exists() and args.force:
            shutil.rmtree(root)
        if (root / "meta/info.json").exists():
            print(f"{session}: already built at {root} (--force to rebuild)")
            continue
        ds = LeRobotDataset.create(repo_id=f"invivo/{session}", fps=FPS, root=root,
                                   features=features, use_videos=True)
        procedure = eps[0]["procedure"]
        task = TASK[procedure]
        print(f"{session}: {len(eps)} episodes -> {root}\n  task: {task!r}")

        kept = 0
        written: list[str] = []
        look = args.lookahead or max(2, 2 * args.workers)
        for i, row, ep in prepared(eps, session, args.workers, look):
            if isinstance(ep, Exception):
                print(f"  [skip] {row['episode_id']}: {type(ep).__name__}: {ep}")
                continue
            if ep is None:
                print(f"  [skip] {row['episode_id']}: no usable overlap window")
                continue
            if ep["force"] is None:
                print(f"  [skip] {row['episode_id']}: no valid force stream")
                continue
            if args.extras and ep["phase"] is None:
                print(f"  [skip] {row['episode_id']}: no phase, and --extras needs it")
                continue
            for k in range(ep["n"]):
                frame = {
                    CAM_KEY: ep["images"][k],
                    "observation.state": ep["state"][k],
                    "action": ep["action"][k],
                    "observation.force": ep["force"][k],
                    # Per-frame task. LeRobot takes `task` per frame, so the
                    # sub-step language rides the channel the model already
                    # reads as its prompt — no new plumbing, and a run without
                    # --extras still sees exactly one string per procedure.
                    "task": (SUBSTEP[procedure][int(ep["phase"][k])]
                             if args.extras else task),
                }
                if args.extras:
                    frame["observation.gravity"] = ep["gravity"][k]
                    # Clamped at the end: the last frames have no future inside
                    # the episode, so they point at the final one rather than
                    # wrapping into a different episode.
                    frame[SUBGOAL_KEY] = ep["images"][
                        min(k + SUBGOAL_AHEAD, ep["n"] - 1)]
                ds.add_frame(frame)
            ds.save_episode()
            # Record which source episode this became. Conversion drops
            # candidates, so LeRobot's episode_index is NOT the index of the
            # row that produced it — recovering that mapping afterwards cost a
            # provably-safe-but-lossy trim of the 260712 rabbit boundary.
            written.append(row["episode_id"])
            kept += 1
            if i % 10 == 0 or i == len(eps):
                print(f"  [{i}/{len(eps)}] kept={kept} last={ep['n']}f "
                      f"{ep['overlap_s']:.1f}s src_fps={ep['src_fps']:.1f}", flush=True)
        # LeRobotDataset writes meta/info.json when the dataset is CREATED, so
        # that file says "started", not "finished". A run killed halfway leaves
        # a directory indistinguishable from a complete one, and `split` would
        # link it without complaint. The marker is written only here.
        # The mapping from LeRobot episode_index to the episode it came from.
        # Written beside the dataset rather than inside meta/, which LeRobot owns.
        (root / "meta/episode_ids.json").write_text(
            json.dumps({str(i): e for i, e in enumerate(written)}, indent=1))
        (root / ".convert_complete").write_text(
            json.dumps({"kept": kept, "candidates": len(eps)}, indent=1))
        print(f"{session}: wrote {kept}/{len(eps)} episodes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
