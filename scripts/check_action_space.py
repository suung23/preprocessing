#!/usr/bin/env python3
"""Does the canonical representation actually reach the model?

    python scripts/check_action_space.py --dataset appendectomy_train

The conversion happens inside an openpi input transform, several layers below
anything we call directly. This pulls real samples through the real data
pipeline in both modes and checks the properties that matter, rather than
trusting that a flag threaded through four files did what it says.

  1. the two modes disagree — otherwise the flag is not wired up at all
  2. the canonical chunk starts at the origin, because its first step is
     measured against the pose the policy was conditioned on
  3. canonical + the observed anchor rebuilds the absolute chunk
  4. the invariant state is depth and grip, and nothing else
  5. how separable the sessions are in each representation — the number the
     whole exercise is about
"""

import argparse
import json
import os
import pathlib
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("HF_LEROBOT_HOME", "/data3/in_vivo")
os.environ.setdefault("OPENPI_DATA_HOME", "/data3/in_vivo/openpi_cache")

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "configs"))
sys.path.insert(0, str(REPO / "third_party/openpi/src"))
sys.path.insert(0, str(REPO / "third_party/openpi/scripts"))

import numpy as np  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="appendectomy_train")
    ap.add_argument("--samples", type=int, default=400)
    args = ap.parse_args()

    from openpi.training import data_loader as _dl
    import pi05_invivo
    from rosota_preprocess import action_space as A

    def pipeline(action_space, state_space):
        cfg = pi05_invivo.train_config(exp_name="check", dataset=args.dataset,
                                       action_space=action_space, state_space=state_space)
        dc = cfg.data.create(cfg.assets_dirs, cfg.model)
        ds = _dl.create_torch_dataset(dc, cfg.model.action_horizon, cfg.model)
        return _dl.TransformedDataset(ds, [*dc.repack_transforms.inputs,
                                           *dc.data_transforms.inputs])

    absol = pipeline("absolute", "absolute")
    canon = pipeline("canonical", "invariant")
    idx = np.linspace(0, len(absol) - 1, args.samples).astype(int)
    print(f"{len(absol)} frames in split/{args.dataset}; checking {len(idx)}")

    d = A.OURS_DIM
    first_step, rebuild_mm, rebuild_deg, differ = [], [], [], []
    inv_ok = True
    A_abs, A_can, S_inv = [], [], []
    for i in idx:
        a, c = absol[int(i)], canon[int(i)]
        aa = np.asarray(a["actions"])[:, :d]
        cc = np.asarray(c["actions"])[:, :d]
        st = np.asarray(a["state"])[:d]
        A_abs.append(aa)
        A_can.append(cc)
        S_inv.append(np.asarray(c["state"])[:4])

        differ.append(float(np.abs(aa - cc).max()))
        # 2. the chunk is anchored on the observation, so step 0 is (almost) the
        #    identity displacement — it is action[t] = state[t+1], one frame on
        first_step.append(float(np.linalg.norm(cc[0, :3])))

        # 3. rebuild the absolute chunk from the canonical one plus the anchor
        for arm in (0, 1):
            o = arm * A.ARM_DIM
            Ra = A.rot_of_rot6d(st[o + 3:o + 9])
            r, p, _ = A.invert(cc[:, o:o + A.ARM_DIM], Ra, st[o:o + 3])
            rebuild_mm.append(float(np.abs(p - aa[:, o:o + 3]).max()))
            want = A.rot_of_rot6d(aa[:, o + 3:o + 9])
            rebuild_deg.append(float(np.degrees((r.inv() * want).magnitude()).max()))

        s_inv, s_abs = np.asarray(c["state"])[:4], st
        inv_ok &= bool(np.allclose(
            s_inv, [np.linalg.norm(s_abs[0:3]), s_abs[9],
                    np.linalg.norm(s_abs[10:13]), s_abs[19]], atol=1e-3))

    print(f"\n1. the two modes differ            max |absolute - canonical| = "
          f"{max(differ):.1f}   {'OK' if max(differ) > 1.0 else 'FLAG NOT WIRED'}")
    print(f"2. chunk anchored on the observation  |dp at step 0| median "
          f"{np.median(first_step):.3f} mm, p99 {np.percentile(first_step, 99):.3f} mm")
    print(f"3. canonical + anchor -> absolute     max {max(rebuild_mm):.2e} mm, "
          f"{max(rebuild_deg):.2e} deg")
    print(f"4. invariant state is depth and grip  {'OK' if inv_ok else 'MISMATCH'}")

    # 5. the point of the exercise: how far apart are the SPLITS in action space?
    #    A model minimising loss will exploit a systematic offset between the
    #    training distribution and a held-out one before it learns anything
    #    about surgery, and that offset is exactly what the recorder's zero
    #    creates. Measured as the gap between per-split channel means in units
    #    of pooled within-split spread.
    print()
    packs = {}
    for split in ("appendectomy_train", "heldout_session", "heldout_procedure"):
        if not (pathlib.Path("/data3/in_vivo/split") / split / "meta/info.json").exists():
            continue
        for mode, (a_sp, s_sp) in (("absolute", ("absolute", "absolute")),
                                   ("canonical", ("canonical", "invariant"))):
            cfg = pi05_invivo.train_config(exp_name="check", dataset=split,
                                           action_space=a_sp, state_space=s_sp)
            dc = cfg.data.create(cfg.assets_dirs, cfg.model)
            ds = _dl.create_torch_dataset(dc, cfg.model.action_horizon, cfg.model)
            ds = _dl.TransformedDataset(ds, [*dc.repack_transforms.inputs,
                                             *dc.data_transforms.inputs])
            ii = np.linspace(0, len(ds) - 1, min(args.samples, len(ds))).astype(int)
            packs[(split, mode)] = np.stack(
                [np.asarray(ds[int(k)]["actions"])[:, :d] for k in ii]).reshape(-1, d)

    train = "appendectomy_train"
    for mode in ("absolute", "canonical"):
        if (train, mode) not in packs:
            continue
        base = packs[(train, mode)]
        for split in ("heldout_session", "heldout_procedure"):
            if (split, mode) not in packs:
                continue
            other = packs[(split, mode)]
            pooled = np.concatenate([base, other]).std(0) + 1e-9
            sep = np.abs(base.mean(0) - other.mean(0)) / pooled
            print(f"5. {mode:10s} train vs {split:18s} "
                  f"mean {sep.mean():.3f} sigma, worst channel {sep.max():.3f}")
    print("   how far the held-out action distribution sits from the training one.")
    print("   this is the offset a model can exploit instead of learning the surgery.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
