"""Phase-consistent, balanced anchor sampling for d712 sub-step training.

Filtering happens at the dataset boundary, before image/action transforms and
before FAST tokenisation. Masking only the flow loss is insufficient for
knowledge insulation because FAST cross-entropy still trains the language
backbone on every sample.

The action convention is ``action[t] == state[t + 1]``. Therefore a target
belongs to the phase it *lands in*, stored as ``phase_next[t]``. An H-step
anchor is valid only when every episode-clamped destination has the same phase
as the scalar prompt at the anchor.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib
from collections.abc import Mapping, Sequence

import numpy as np


BALANCE_EQUAL = "equal"
BALANCE_NONE = "none"
BALANCE_MODES = (BALANCE_EQUAL, BALANCE_NONE)


def _sha256_indices(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


@dataclasses.dataclass(frozen=True)
class PhaseAnchorPlan:
    """Immutable unique and virtual index populations for one dataset."""

    horizon: int
    balance: str
    unique: np.ndarray
    virtual: np.ndarray
    unique_counts: dict[int, int]
    virtual_counts: dict[int, int]
    unique_sha256: str
    virtual_sha256: str

    def manifest(self, *, dataset: str, phase_spec_sha256: str | None) -> dict:
        return {
            "contract_version": 1,
            "dataset": dataset,
            "horizon": self.horizon,
            "balance": self.balance,
            "phase_spec_sha256": phase_spec_sha256,
            "unique_anchor_count": int(len(self.unique)),
            "virtual_anchor_count": int(len(self.virtual)),
            "unique_counts": {str(k): int(v) for k, v in self.unique_counts.items()},
            "virtual_counts": {str(k): int(v) for k, v in self.virtual_counts.items()},
            "unique_sha256": self.unique_sha256,
            "virtual_sha256": self.virtual_sha256,
        }


def _as_i64(values: Sequence[int] | np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.int64).reshape(-1)


def episode_clamped_query(
    episode_index: Sequence[int] | np.ndarray,
    anchors: Sequence[int] | np.ndarray,
    horizon: int,
) -> np.ndarray:
    """Return the exact future row indices LeRobot uses for each anchor."""
    episode = _as_i64(episode_index)
    anchors = _as_i64(anchors)
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    if np.any(anchors < 0) or np.any(anchors >= len(episode)):
        raise IndexError("anchor outside dataset")
    starts = np.flatnonzero(np.r_[True, episode[1:] != episode[:-1]])
    ends = np.r_[starts[1:], len(episode)]
    episode_end = np.empty(len(episode), dtype=np.int64)
    for start, end in zip(starts, ends, strict=True):
        episode_end[start:end] = end
    source = anchors[:, None] + np.arange(horizon, dtype=np.int64)[None, :]
    return np.minimum(source, episode_end[anchors, None] - 1)


def build_phase_anchor_plan(
    episode_index: Sequence[int] | np.ndarray,
    task_index: Sequence[int] | np.ndarray,
    phase_next: Sequence[int] | np.ndarray,
    horizon: int,
    *,
    balance: str = BALANCE_EQUAL,
) -> PhaseAnchorPlan:
    """Build the exact anchor population used by both norm and training.

    LeRobot clamps a future query to the final row of its episode. The converter
    guarantees that the final action is an explicit hold and ``phase_next``
    self-repeats there, so this remains a valid final-phase target.
    """
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    if balance not in BALANCE_MODES:
        raise ValueError(f"balance must be one of {BALANCE_MODES}, got {balance!r}")

    episode = _as_i64(episode_index)
    task = _as_i64(task_index)
    dest = _as_i64(phase_next)
    if not (len(episode) == len(task) == len(dest)) or len(task) == 0:
        raise ValueError("episode_index, task_index and phase_next must have equal non-zero length")

    inside = episode[1:] == episode[:-1]
    if not np.array_equal(dest[:-1][inside], task[1:][inside]):
        raise ValueError("phase_next[t] must equal task_index[t+1] inside every episode")
    episode_final = np.r_[episode[1:] != episode[:-1], True]
    if not np.array_equal(dest[episode_final], task[episode_final]):
        raise ValueError("phase_next must self-repeat on each episode's final explicit hold")

    anchor = np.arange(len(task), dtype=np.int64)
    query = episode_clamped_query(episode, anchor, horizon)
    keep = np.all(dest[query] == task[:, None], axis=1)
    unique = anchor[keep]

    phases = np.unique(task)
    groups = [unique[task[unique] == phase] for phase in phases]
    missing = [int(p) for p, group in zip(phases, groups, strict=True) if not len(group)]
    if missing:
        raise ValueError(f"no valid H={horizon} anchors remain for phases {missing}")

    if balance == BALANCE_EQUAL:
        target = max(len(group) for group in groups)
        # Interleaving makes even an unshuffled inspection exactly balanced.
        virtual = np.stack([np.resize(group, target) for group in groups], axis=1).reshape(-1)
    else:
        virtual = unique.copy()

    unique_counts = {int(p): int(np.count_nonzero(task[unique] == p)) for p in phases}
    virtual_counts = {int(p): int(np.count_nonzero(task[virtual] == p)) for p in phases}
    return PhaseAnchorPlan(
        horizon=int(horizon),
        balance=balance,
        unique=unique,
        virtual=virtual,
        unique_counts=unique_counts,
        virtual_counts=virtual_counts,
        unique_sha256=_sha256_indices(unique),
        virtual_sha256=_sha256_indices(virtual),
    )


def _hf(dataset):
    """Return the LeRobot table under transparent dataset wrappers."""
    seen = 0
    while dataset is not None and seen < 8:
        if hasattr(dataset, "hf_dataset"):
            return dataset.hf_dataset
        dataset = getattr(dataset, "_dataset", None)
        seen += 1
    raise ValueError("no hf_dataset under this dataset")


def plan_for_dataset(dataset, horizon: int, *, balance: str = BALANCE_EQUAL) -> PhaseAnchorPlan:
    hf = _hf(dataset)
    required = ("episode_index", "task_index", "phase_next")
    missing = [name for name in required if name not in hf.column_names]
    if missing:
        raise ValueError(f"dataset is missing {missing}; regenerate it with finer_substeps.py")
    return build_phase_anchor_plan(
        hf["episode_index"], hf["task_index"], hf["phase_next"], horizon, balance=balance
    )


class PhaseAnchorDataset:
    """Pickle-safe virtual index mapping applied before every transform."""

    def __init__(self, dataset, indices: np.ndarray):
        self._dataset = dataset
        self._indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, index):
        return self._dataset[int(self._indices[index])]

    def __getattr__(self, name):
        # During multiprocessing-spawn unpickling, ``_dataset`` is not restored
        # yet. Accessing it through ``self._dataset`` here would recursively call
        # __getattr__ until RecursionError before the first worker batch.
        dataset = self.__dict__.get("_dataset")
        if dataset is None:
            raise AttributeError(name)
        return getattr(dataset, name)


def install_phase_anchor_filter(
    horizon: int,
    *,
    balance: str = BALANCE_EQUAL,
    expected_manifest: Mapping | None = None,
) -> None:
    """Patch OpenPI's dataset factory with a fail-closed anchor filter."""
    from openpi.training import data_loader as _dl

    current = _dl.create_torch_dataset
    installed = getattr(current, "_invivo_phase_anchor_contract", None)
    contract = (
        int(horizon),
        balance,
        None if expected_manifest is None else expected_manifest.get("unique_sha256"),
        None if expected_manifest is None else expected_manifest.get("virtual_sha256"),
    )
    if installed is not None:
        if installed != contract:
            raise RuntimeError(f"phase anchor filter already installed as {installed}, requested {contract}")
        return

    original = current

    def create_torch_dataset(data_config, action_horizon, model_config):
        if action_horizon != horizon:
            raise ValueError(f"phase anchor horizon {horizon} != model horizon {action_horizon}")
        dataset = original(data_config, action_horizon, model_config)
        plan = plan_for_dataset(dataset, horizon, balance=balance)
        if expected_manifest is not None:
            for key in (
                "horizon",
                "balance",
                "unique_anchor_count",
                "virtual_anchor_count",
                "unique_counts",
                "virtual_counts",
                "unique_sha256",
                "virtual_sha256",
            ):
                actual = plan.manifest(
                    dataset=str(expected_manifest.get("dataset", "")),
                    phase_spec_sha256=expected_manifest.get("phase_spec_sha256"),
                )[key]
                if expected_manifest.get(key) != actual:
                    raise ValueError(
                        f"phase sampling manifest mismatch for {key}: "
                        f"{expected_manifest.get(key)!r} != {actual!r}"
                    )
        print(
            f"[phase_anchors] {len(dataset)} frames -> {len(plan.unique)} unique valid "
            f"-> {len(plan.virtual)} {balance}-balanced virtual anchors; "
            f"unique_sha={plan.unique_sha256[:12]} virtual_sha={plan.virtual_sha256[:12]}",
            flush=True,
        )
        return PhaseAnchorDataset(dataset, plan.virtual)

    create_torch_dataset._invivo_phase_anchor_contract = contract
    _dl.create_torch_dataset = create_torch_dataset


def load_phase_spec_sha(dataset_root: pathlib.Path) -> str | None:
    path = dataset_root / "meta" / "phase_spec.json"
    if not path.is_file():
        return None
    spec = json.loads(path.read_text())
    claimed = spec.pop("sha256", None)
    actual = hashlib.sha256(json.dumps(spec, indent=2, sort_keys=True).encode()).hexdigest()[:16]
    if claimed != actual:
        raise ValueError(f"phase_spec sha256 mismatch at {path}: {claimed!r} != {actual!r}")
    return actual
