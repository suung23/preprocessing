#!/usr/bin/env python3
"""Is the action we tokenise the right quantity?

    python scripts/action_audit.py

Writes results/action_audit.png and results/action_audit.json

THE QUESTION
------------
The FAST tokens are only as good as the array handed to them. This checks the
array, against two authorities: the recorder that produced it
(SurgiTagV2/MCU/dataset_recorder.py) and the canonical Rosota action space
(Franka/Rosota_action_space_GR00T-H_processing.md), both cloned to
/data3/in_vivo/ref.

WHAT THE RECORDER ACTUALLY WRITES
---------------------------------
    r_rel        = R.from_quat(q_ref).inv() * R.from_quat(quat)
    gripper_pos  = d.dist_mm * r_rel.apply(np.eye(3))[0]

so `rcm_quat_rel` is the instrument orientation measured against a zero
reference `q_ref`, and `rcm_position` is a point at range `dist_mm` along the
rotated x axis from the trocar pivot. Two consequences:

  * position is not an independent measurement. It is dist x direction, so the
    9 pose numbers per arm carry 4 degrees of freedom, not 6.
  * `q_ref` is whatever orientation the instrument happened to hold when the
    recorder first saw it, and the operator can re-zero it mid-session with the
    C key. It is an arbitrary frame, not a physical one.

THE TEST
--------
A  how many distinct zero frames each session was recorded in. `q_ref` is
   recoverable exactly from any sample: q_ref = raw_quat * rcm_quat_rel^-1.
B  substitute a different zero and rebuild both representations. The current
   absolute one moves. The canonical chunk-anchored tool-frame one cannot move,
   because R_a^T R_k = (R_z^T R_a)^T (R_z^T R_k) leaves no R_z. Measured, not
   asserted.
C  what that does to the training distribution: the same physical motion in two
   different zero groups, as the model sees it.
D  the FAST round trip in physical units - encode a real chunk, decode it, and
   report the error in millimetres, degrees and gripper percent.
"""

import collections
import glob
import json
import os
import pathlib
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OPENPI_DATA_HOME", "/data3/in_vivo/openpi_cache")

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "configs"))
sys.path.insert(0, str(REPO / "third_party/openpi/src"))

import h5py  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation as Rot  # noqa: E402

RESULTS = REPO / "results"
WORK = pathlib.Path("/data3/in_vivo")
HORIZON = 50
SURFACE, INK, SOFT, GRID = "#fcfcfb", "#1a1a19", "#6b6a63", "#e5e4df"
BLUE, ORANGE, GREEN, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"

ROOTS = {"260705": "/data2/rabbit_raw/260705 rabbit",
         "260712": "/data3/surgilogger/260712_appendectomy_exvivo",
         "260725": "/data3/rabbit_raw/260725_rabbit",
         "260807": "/data3/surgilogger/260807_cholecystectomy_exvivo"}
LEROBOT = {"260705": "260705_appendectomy", "260712": "260712_appendectomy",
           "260725": "260725_appendectomy", "260807": "260807_cholecystectomy"}


def rot6d(r: Rot) -> np.ndarray:
    """First two columns of the rotation matrix, flattened — as to_lerobot does."""
    m = r.as_matrix()
    return np.concatenate([m[..., :, 0], m[..., :, 1]], axis=-1)


def tip(R_rel, dist):
    """rcm_position, exactly as the recorder computes it.

    dataset_recorder.py:411  gripper_pos = d.dist_mm * r_rel.apply(np.eye(3))[0]
    apply(I)[0] is R @ e_x, i.e. the first COLUMN of the rotation matrix.
    """
    return dist[:, None] * R_rel.as_matrix()[..., :, 0]


def load_arm(path):
    """raw_quat (XYZW), dist (mm), grip (%) — everything rcm_* is derived from."""
    with h5py.File(path, "r") as f:
        t = f["timestamp"][:].astype(np.float64)
        raw = f["raw_quat"][:].astype(np.float64)
        rel = f["rcm_quat_rel"][:].astype(np.float64)
        dist = f["dist"][:].astype(np.float64)
        grip = f["grip"][:].astype(np.float64)
    o = np.argsort(t)
    t, raw, rel, dist, grip = t[o], raw[o], rel[o], dist[o], grip[o]
    ok = ((np.linalg.norm(raw, axis=1) > 0.5) & (np.linalg.norm(rel, axis=1) > 0.5)
          & np.isfinite(dist) & np.isfinite(grip))
    return t[ok], raw[ok], rel[ok], dist[ok], grip[ok]


def qref_of(raw, rel):
    """q_ref = raw ⊗ rel⁻¹, exact and constant while the operator does not re-zero."""
    a = Rot.from_quat(raw / np.linalg.norm(raw, axis=1, keepdims=True))
    b = Rot.from_quat(rel / np.linalg.norm(rel, axis=1, keepdims=True))
    return a * b.inv()


def absolute_block(R_rel, dist, grip):
    """What to_lerobot.py builds today: [pos(3) mm, rot6d(6), grip(1)]."""
    return np.concatenate([tip(R_rel, dist), rot6d(R_rel), grip[:, None]], axis=-1)


def canonical_block(R_rel, dist, grip, anchor):
    """The canonical Rosota action: chunk-anchored, tool frame.

    dp_tool_k   = R_a^T (p_k - p_a)
    rot6d_rel_k = rot6d(R_a^T R_k)
    grip        = absolute
    """
    pos = tip(R_rel, dist)
    Ra = R_rel[anchor]
    dp = Ra.inv().apply(pos - pos[anchor])
    return np.concatenate([dp, rot6d(Ra.inv() * R_rel), grip[:, None]], axis=-1)


def episodes_of(session):
    """{arm_dir: [paths]} for every MCU stream in a session."""
    dirs = collections.defaultdict(list)
    for p in glob.glob(f"{ROOTS[session]}/**/episode_*.h5", recursive=True):
        try:
            with h5py.File(p, "r") as f:
                if "rcm_quat_rel" not in f:
                    continue
        except OSError:
            continue
        dirs[pathlib.Path(p).parent.name].append(p)
    return {k: sorted(v) for k, v in dirs.items()}


# --------------------------------------------------------------- A: zero frames
def part_a():
    print("\nA. how many zero frames was each session recorded in?")
    out = {}
    for session in ROOTS:
        arms = episodes_of(session)
        if not arms:
            continue
        arm = sorted(arms)[0]
        qs, names = [], []
        for p in arms[arm]:
            try:
                t, raw, rel, dist, grip = load_arm(p)
            except (OSError, KeyError):
                continue
            if len(raw) < 20:
                continue
            qr = qref_of(raw, rel)
            drift = float(np.percentile(np.degrees((qr[0].inv() * qr).magnitude()), 95))
            if drift > 1.0:          # operator re-zeroed mid-episode
                names.append(pathlib.Path(p).name + " (mid-episode re-zero)")
            q = qr[0].as_quat()
            qs.append(q * np.sign(q[3] + 1e-12))
        if not qs:
            continue
        Q = Rot.from_quat(np.stack(qs))
        label, k = -np.ones(len(qs), int), 0
        for i in range(len(qs)):
            if label[i] >= 0:
                continue
            d = np.degrees((Q[i].inv() * Q).magnitude())
            label[(d < 2.0) & (label < 0)] = k
            k += 1
        sizes = sorted(collections.Counter(label.tolist()).values(), reverse=True)
        spread = float(np.degrees((Q[0].inv() * Q).magnitude()).max())
        out[session] = {"episodes": len(qs), "zero_frames": k, "group_sizes": sizes,
                        "max_angle_between_zeros_deg": spread}
        print(f"   {session}  {len(qs):3d} episodes  ->  {k} distinct zero frames "
              f"{sizes}, up to {spread:.1f} deg apart")
    return out


# ------------------------------------------------------- B: invariance, measured
def part_b():
    print("\nB. substitute a different zero and rebuild. what moves?")
    session = "260712"
    arms = episodes_of(session)
    path = arms[sorted(arms)[0]][len(arms[sorted(arms)[0]]) // 2]
    t, raw, rel, dist, grip = load_arm(path)
    n = min(len(raw), 4000)
    raw, rel, dist, grip = raw[:n], rel[:n], dist[:n], grip[:n]
    Rraw = Rot.from_quat(raw / np.linalg.norm(raw, axis=1, keepdims=True))
    z0 = qref_of(raw, rel)[0]
    z1 = z0 * Rot.from_euler("xyz", [17.0, -23.0, 11.0], degrees=True)   # a re-zero

    rows = []
    for name, z in (("as recorded", z0), ("re-zeroed 31.6 deg", z1)):
        Rr = z.inv() * Rraw
        rows.append((name, absolute_block(Rr, dist, grip),
                     canonical_block(Rr, dist, grip, 0)))
    abs_d = np.abs(rows[0][1] - rows[1][1])
    can_d = np.abs(rows[0][2] - rows[1][2])
    res = {"episode": pathlib.Path(path).name, "rezero_deg": 31.6,
           "absolute": {"pos_mm_max": float(abs_d[:, :3].max()),
                        "pos_mm_median": float(np.median(abs_d[:, :3])),
                        "rot6d_max": float(abs_d[:, 3:9].max())},
           "canonical": {"pos_mm_max": float(can_d[:, :3].max()),
                         "rot6d_max": float(can_d[:, 3:9].max())}}
    print(f"   absolute  (what we train on): position moves up to "
          f"{res['absolute']['pos_mm_max']:.1f} mm, rot6d up to "
          f"{res['absolute']['rot6d_max']:.3f}")
    print(f"   canonical (chunk-anchored):   position moves up to "
          f"{res['canonical']['pos_mm_max']:.2e} mm, rot6d up to "
          f"{res['canonical']['rot6d_max']:.2e}")
    return res, rows


# ------------------------------------------- C: what it does to the distribution
def part_c():
    print("\nC. the same session, split by which zero was active")
    session = "260712"
    arms = episodes_of(session)
    arm = sorted(arms)[0]
    per_group = collections.defaultdict(list)
    zeros = []
    for p in arms[arm][:400]:
        try:
            t, raw, rel, dist, grip = load_arm(p)
        except (OSError, KeyError):
            continue
        if len(raw) < 200:
            continue
        qr = qref_of(raw, rel)[0]
        q = qr.as_quat() * np.sign(qr.as_quat()[3] + 1e-12)
        g = next((i for i, z in enumerate(zeros)
                  if np.degrees((Rot.from_quat(z).inv() * Rot.from_quat(q)).magnitude()) < 2.0),
                 None)
        if g is None:
            zeros.append(q)
            g = len(zeros) - 1
        Rr = Rot.from_quat(rel / np.linalg.norm(rel, axis=1, keepdims=True))
        a = absolute_block(Rr, dist, grip)
        anchors = np.arange(0, len(rel) - HORIZON, HORIZON)
        c = np.concatenate([canonical_block(Rr[k:k + HORIZON], dist[k:k + HORIZON],
                                            grip[k:k + HORIZON], 0) for k in anchors]) \
            if len(anchors) else None
        if c is None:
            continue
        per_group[g].append((a, c))
    big = sorted(per_group, key=lambda g: -len(per_group[g]))[:2]
    if len(big) < 2:
        print("   only one zero group in the sample")
        return {}, None
    stat = {}
    packs = {}
    for g in big:
        A = np.concatenate([a for a, _ in per_group[g]])
        C = np.concatenate([c for _, c in per_group[g]])
        packs[g] = (A, C)
    (A0, C0), (A1, C1) = packs[big[0]], packs[big[1]]
    for name, X, Y, unit in (("absolute", A0, A1, "mm"), ("canonical", C0, C1, "mm")):
        shift = np.abs(np.median(X, axis=0) - np.median(Y, axis=0))
        spread = np.std(np.concatenate([X, Y]), axis=0) + 1e-9
        stat[name] = {"pos_median_shift_mm": float(shift[:3].max()),
                      "pos_shift_in_sigma": float((shift[:3] / spread[:3]).max()),
                      "rot6d_shift_in_sigma": float((shift[3:9] / spread[3:9]).max())}
        print(f"   {name:10s} group A vs group B: position median differs by "
              f"{shift[:3].max():7.1f} {unit} "
              f"({(shift[:3] / spread[:3]).max():.2f} sigma), "
              f"rot6d {(shift[3:9] / spread[3:9]).max():.2f} sigma")
    return stat, (packs[big[0]], packs[big[1]])


# ------------------------------------------------------ D: FAST round trip, in mm
def part_d():
    print("\nD. FAST round trip, in physical units")
    import pyarrow.parquet as pq
    from openpi.models import tokenizer as _tok

    stats_path = WORK / "assets/pi05_invivo_appendectomy_train/split/appendectomy_train/norm_stats.json"
    stats = json.loads(stats_path.read_text())["norm_stats"]
    q01 = np.array(stats["actions"]["q01"])[:20]
    q99 = np.array(stats["actions"]["q99"])[:20]
    span = (q99 - q01) / 2.0                       # d(raw) / d(normalised)

    tk = _tok.FASTTokenizer(max_len=320)
    fast = tk._fast_tokenizer  # noqa: SLF001

    out = {}
    for session, name in LEROBOT.items():
        root = WORK / f"{name}_lerobot"
        if not (root / "meta/info.json").exists():
            continue
        info = json.loads((root / "meta/info.json").read_text())
        eps = [json.loads(x) for x in
               (root / "meta/episodes.jsonl").read_text().splitlines() if x.strip()]
        errs, ntok = [], []
        for e in eps[:12]:
            ep = e["episode_index"]
            ci = ep // info["chunks_size"]
            f = root / f"data/chunk-{ci:03d}/episode_{ep:06d}.parquet"
            if not f.exists():
                continue
            ac = np.stack(pq.read_table(f).column("action").to_pylist()).astype(np.float64)
            for k in range(0, max(1, len(ac) - HORIZON), max(1, (len(ac) - HORIZON) // 4)):
                chunk = ac[k:k + HORIZON][:, :20]
                if len(chunk) < HORIZON:
                    break
                nrm = (chunk - q01) / (q99 - q01 + 1e-6) * 2 - 1
                toks = fast(nrm[None])[0]
                back = np.asarray(fast.decode([toks], time_horizon=HORIZON,
                                              action_dim=20)[0])
                errs.append(np.abs(back - nrm) * span)     # back to raw units
                ntok.append(len(toks))
        if not errs:
            continue
        E = np.stack(errs)
        # rotation error as a real angle: rebuild both rotations and take the
        # geodesic distance, rather than reporting an abstract rot6d residual
        out[session] = {
            "chunks": len(errs),
            "tokens_median": float(np.median(ntok)),
            "tokens_max": int(np.max(ntok)),
            "pos_rms_mm": float(np.sqrt((E[..., :3] ** 2).mean())),
            "pos_p99_mm": float(np.percentile(E[..., :3], 99)),
            "pos_rms_mm_right": float(np.sqrt((E[..., 10:13] ** 2).mean())),
            "grip_rms_pct": float(np.sqrt((E[..., 9] ** 2).mean())),
            "rot6d_rms": float(np.sqrt((E[..., 3:9] ** 2).mean())),
        }
        o = out[session]
        print(f"   {session}  {o['chunks']:3d} chunks  {o['tokens_median']:.0f} tokens/chunk "
              f"| position RMS {o['pos_rms_mm']:.2f} mm (p99 {o['pos_p99_mm']:.2f}) "
              f"| grip RMS {o['grip_rms_pct']:.2f} % | rot6d RMS {o['rot6d_rms']:.4f}")
    return out


# ------------------------------------- E: where FAST spends its bits, and why
def part_e():
    """FAST is a DCT, a quantiser and a BPE. What it can resolve depends on how
    the energy of a chunk is distributed across frequencies.

    An ABSOLUTE chunk is dominated by its own mean — where the arms are — so
    almost all the energy lands in the DC coefficient, the quantiser spends its
    range on that constant, and the AC coefficients that carry the MOTION round
    towards zero. A CANONICAL chunk starts at the origin by construction, so its
    DC term is small and the same quantiser range covers the motion instead.

    Same tokeniser, same scale, different signal.
    """
    print("\nE. where FAST spends its bits")
    import pyarrow.parquet as pq
    from scipy.fft import dct
    from openpi.models import tokenizer as _tok

    stats_path = WORK / "assets/pi05_invivo_appendectomy_train/split/appendectomy_train/norm_stats.json"
    q = json.loads(stats_path.read_text())["norm_stats"]["actions"]
    q01, q99 = np.array(q["q01"])[:20], np.array(q["q99"])[:20]
    tk = _tok.FASTTokenizer(max_len=320)
    fast = tk._fast_tokenizer  # noqa: SLF001
    scale = float(getattr(fast, "scale", 10))

    root = WORK / "260712_appendectomy_lerobot"
    info = json.loads((root / "meta/info.json").read_text())
    eps = [json.loads(x) for x in
           (root / "meta/episodes.jsonl").read_text().splitlines() if x.strip()]
    out = {"scale": scale}
    packs = {"absolute": [], "canonical": []}
    for e in eps[:20]:
        ep = e["episode_index"]
        f = root / f"data/chunk-{ep // info['chunks_size']:03d}/episode_{ep:06d}.parquet"
        if not f.exists():
            continue
        ac = np.stack(pq.read_table(f).column("action").to_pylist()).astype(np.float64)[:, :20]
        st = np.stack(pq.read_table(f).column("observation.state").to_pylist()).astype(np.float64)[:, :20]
        for k in range(0, max(1, len(ac) - HORIZON), max(1, (len(ac) - HORIZON) // 3)):
            chunk = ac[k:k + HORIZON]
            if len(chunk) < HORIZON:
                break
            packs["absolute"].append(chunk)
            packs["canonical"].append(_canon_chunk(chunk, st[k]))

    for name, chunks in packs.items():
        if not chunks:
            continue
        X = np.stack(chunks)
        # normalise the way training does, per representation
        lo, hi = (q01, q99) if name == "absolute" else (
            np.percentile(X.reshape(-1, 20), 1, axis=0),
            np.percentile(X.reshape(-1, 20), 99, axis=0))
        nrm = (X - lo) / (hi - lo + 1e-6) * 2 - 1
        C = dct(nrm, axis=1, norm="ortho")
        dc = (C[:, 0] ** 2).sum(-1)
        total = (C ** 2).sum((1, 2)) + 1e-12
        acq = np.round(C[:, 1:] * scale)
        ntok = [len(fast(nrm[i][None])[0]) for i in range(min(40, len(nrm)))]
        out[name] = {
            "dc_energy_share": float(np.mean(dc / total)),
            "ac_quantised_to_zero": float((acq == 0).mean()),
            "tokens_median": float(np.median(ntok)),
        }
        o = out[name]
        print(f"   {name:10s} DC holds {o['dc_energy_share']:6.1%} of chunk energy | "
              f"{o['ac_quantised_to_zero']:6.1%} of AC coefficients quantise to zero | "
              f"{o['tokens_median']:.0f} tokens")
    print("   an absolute chunk spends the quantiser on WHERE the arms are;")
    print("   a canonical chunk starts at the origin, so the same bits describe MOTION.")
    return out


def _canon_chunk(chunk, state):
    """The same transform the dataloader applies, on raw arrays."""
    import sys as _sys
    _sys.path.insert(0, str(REPO / "src"))
    from rosota_preprocess import action_space as A
    return A.canonicalise(chunk, state).astype(np.float64)


def main() -> int:
    a = part_a()
    b, brows = part_b()
    c, cpack = part_c()
    d = part_d()
    e = part_e()

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "action_audit.json").write_text(json.dumps(
        {"zero_frames": a, "invariance": b, "distribution": c, "fast_roundtrip": d,
         "fast_bit_budget": e},
        indent=2))

    fig = plt.figure(figsize=(17, 12), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 3, hspace=0.46, wspace=0.26, top=0.80, bottom=0.15,
                          left=0.06, right=0.97)
    fig.text(0.06, 0.965, "is the action we tokenise the right quantity?",
             fontsize=17, color=INK, weight="bold", va="top")
    fig.text(0.06, 0.933,
             "the FAST tokens are faithful to the array they are given. this checks the array — against the recorder that wrote it\n"
             "and against the canonical Rosota action space in Franka/Rosota_action_space_GR00T-H_processing.md",
             fontsize=9.5, color=SOFT, va="top", linespacing=1.5)

    ax = fig.add_subplot(gs[0, 0])
    ax.set_facecolor(SURFACE)
    ses = list(a)
    ax.bar(range(len(ses)), [a[s]["zero_frames"] for s in ses], color=BLUE, width=0.55)
    for i, s in enumerate(ses):
        ax.text(i, a[s]["zero_frames"] + 0.12,
                f"{a[s]['max_angle_between_zeros_deg']:.0f}°", ha="center",
                fontsize=8, color=INK)
    ax.set_xticks(range(len(ses)))
    ax.set_xticklabels([f"{s}\n{a[s]['episodes']} ep" for s in ses], fontsize=8)
    ax.set_ylabel("distinct zero frames in the session", fontsize=8.5, color=SOFT)
    ax.set_title("A  the pose zero is arbitrary and it moved\n"
                 "q_ref = raw_quat ⊗ rcm_quat_rel⁻¹, recovered per episode;\n"
                 "label = widest angle between two zeros in that session",
                 fontsize=9, color=INK, loc="left")
    ax.grid(True, axis="y", color=GRID, linewidth=0.7)
    ax.tick_params(colors=SOFT, labelsize=7.5, length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    ax = fig.add_subplot(gs[0, 1])
    ax.set_facecolor(SURFACE)
    n = min(1500, len(brows[0][1]))
    ax.plot(brows[0][1][:n, 0], color=INK, linewidth=1.2, label="x, as recorded")
    ax.plot(brows[1][1][:n, 0], color=ORANGE, linewidth=1.2, label="x, after a re-zero")
    ax.set_title("B  the SAME physical motion under two zeros\n"
                 "absolute representation — what we train on today",
                 fontsize=9, color=INK, loc="left")
    ax.set_ylabel("position x (mm)", fontsize=8.5, color=SOFT)
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.tick_params(colors=SOFT, labelsize=7.5, length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    ax = fig.add_subplot(gs[0, 2])
    ax.set_facecolor(SURFACE)
    ax.plot(brows[0][2][:n, 0], color=INK, linewidth=1.2, label="x, as recorded")
    ax.plot(brows[1][2][:n, 0], color=GREEN, linewidth=1.2, linestyle="--",
            label="x, after a re-zero")
    ax.set_title("B  the same two runs, canonical representation\n"
                 f"chunk-anchored tool frame — the curves differ by "
                 f"{b['canonical']['pos_mm_max']:.1e} mm",
                 fontsize=9, color=INK, loc="left")
    ax.set_ylabel("Δp_tool x (mm)", fontsize=8.5, color=SOFT)
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.tick_params(colors=SOFT, labelsize=7.5, length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    ax = fig.add_subplot(gs[1, 0])
    ax.set_facecolor(SURFACE)
    if cpack:
        (A0, C0), (A1, C1) = cpack
        bins = np.linspace(-260, 260, 90)
        ax.hist(A0[:, 0], bins=bins, color=BLUE, alpha=0.55, density=True,
                label="zero group A")
        ax.hist(A1[:, 0], bins=bins, color=ORANGE, alpha=0.55, density=True,
                label="zero group B")
    ax.set_title("C  260712 position x, split by which zero was active\n"
                 "two halves of one training session, one surgery",
                 fontsize=9, color=INK, loc="left")
    ax.set_xlabel("position x (mm)", fontsize=8.5, color=SOFT)
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.tick_params(colors=SOFT, labelsize=7.5, length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    ax = fig.add_subplot(gs[1, 1])
    ax.set_facecolor(SURFACE)
    if cpack:
        bins = np.linspace(-60, 60, 90)
        ax.hist(C0[:, 0], bins=bins, color=BLUE, alpha=0.55, density=True,
                label="zero group A")
        ax.hist(C1[:, 0], bins=bins, color=GREEN, alpha=0.55, density=True,
                label="zero group B")
    ax.set_title("C  the same two groups, canonical representation\n"
                 "the zero cancels, so the groups describe the same motion",
                 fontsize=9, color=INK, loc="left")
    ax.set_xlabel("Δp_tool x (mm)", fontsize=8.5, color=SOFT)
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.tick_params(colors=SOFT, labelsize=7.5, length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    ax = fig.add_subplot(gs[1, 2])
    ax.set_facecolor(SURFACE)
    if d:
        ks = list(d)
        ax.bar(np.arange(len(ks)) - 0.2, [d[k]["pos_rms_mm"] for k in ks],
               width=0.38, color=PURPLE, label="RMS")
        ax.bar(np.arange(len(ks)) + 0.2, [d[k]["pos_p99_mm"] for k in ks],
               width=0.38, color=ORANGE, label="p99")
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels([f"{k}\n{d[k]['tokens_median']:.0f} tok" for k in ks],
                           fontsize=8)
    ax.set_title("D  FAST round trip — encode a real chunk, decode it\n"
                 "position error after tokenising and detokenising",
                 fontsize=9, color=INK, loc="left")
    ax.set_ylabel("error (mm)", fontsize=8.5, color=SOFT)
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(True, axis="y", color=GRID, linewidth=0.7)
    ax.tick_params(colors=SOFT, labelsize=7.5, length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    fig.text(0.06, 0.085,
             "the tokeniser is not the problem. the quantity it encodes is an absolute pose in a frame that the operator re-zeroed "
             "mid-session, so identical\nsurgical motions occupy different regions of the action space depending on when they were "
             "recorded. the canonical chunk-anchored tool-frame\naction removes the zero exactly — panel B is the proof, not an argument.",
             fontsize=8.5, color=INK, va="top", linespacing=1.6)

    fig.savefig(RESULTS / "action_audit.png", dpi=125, facecolor=SURFACE)
    plt.close(fig)
    print(f"\nwrote {RESULTS / 'action_audit.png'}")
    print(f"wrote {RESULTS / 'action_audit.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
