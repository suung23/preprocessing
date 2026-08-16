from __future__ import annotations

import pathlib
import pickle
import sys

import numpy as np
import pytest


sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from rosota_preprocess.phase_anchors import (  # noqa: E402
    PhaseAnchorDataset,
    build_phase_anchor_plan,
    episode_clamped_query,
    load_phase_spec_sha,
)


def _fixture():
    episode = np.array([0] * 10 + [1] * 8)
    task = np.array([0] * 5 + [1] * 5 + [0] * 4 + [1] * 4)
    phase_next = np.empty_like(task)
    phase_next[:-1] = task[1:]
    phase_next[9] = task[9]
    phase_next[-1] = task[-1]
    return episode, task, phase_next


def test_plan_filters_crossings_and_balances_phases():
    episode, task, phase_next = _fixture()
    plan = build_phase_anchor_plan(episode, task, phase_next, 3)

    query = episode_clamped_query(episode, plan.unique, 3)
    assert np.all(episode[query] == episode[plan.unique, None])
    assert np.all(phase_next[query] == task[plan.unique, None])
    assert plan.unique_counts == {0: 3, 1: 9}
    assert plan.virtual_counts == {0: 9, 1: 9}
    assert len(plan.virtual) == 18


def test_bad_destination_shift_fails_closed():
    episode, task, phase_next = _fixture()
    phase_next[2] = 1
    with pytest.raises(ValueError, match=r"phase_next\[t\]"):
        build_phase_anchor_plan(episode, task, phase_next, 3)


def test_episode_final_destination_must_self_repeat():
    episode, task, phase_next = _fixture()
    phase_next[9] = 0
    with pytest.raises(ValueError, match="self-repeat"):
        build_phase_anchor_plan(episode, task, phase_next, 3)


def test_virtual_dataset_maps_before_underlying_transform():
    base = [{"original": i} for i in range(5)]
    wrapped = PhaseAnchorDataset(base, np.array([4, 1, 1], dtype=np.int64))
    assert len(wrapped) == 3
    assert [wrapped[i]["original"] for i in range(len(wrapped))] == [4, 1, 1]
    restored = pickle.loads(pickle.dumps(wrapped))
    assert restored[0] == {"original": 4}


def test_real_phase8v2_regression_if_available():
    pd = pytest.importorskip("pandas")
    root = pathlib.Path("/data3/in_vivo/split/d712phase8v2_train")
    files = sorted(root.glob("data/**/*.parquet"))
    if not files:
        pytest.skip("d712phase8v2_train is not present on this host")
    frame = pd.concat(
        [
            pd.read_parquet(
                path,
                columns=["episode_index", "task_index", "phase_next"],
            )
            for path in files
        ],
        ignore_index=True,
    )
    plan = build_phase_anchor_plan(
        frame["episode_index"].to_numpy(),
        frame["task_index"].to_numpy(),
        frame["phase_next"].to_numpy(),
        8,
    )
    assert plan.unique_counts == {
        0: 3217,
        1: 570,
        2: 1281,
        3: 4475,
        4: 39723,
        5: 9859,
        6: 15041,
        7: 10707,
    }
    assert plan.virtual_counts == {phase: 39723 for phase in range(8)}
    assert plan.unique_sha256 == "05346d424a5895e3719849e1102ac27b6167e89c867bd872047e0200694ba3ce"
    assert plan.virtual_sha256 == "047723883b7baf6e08c81f172382583d6044af48735eea88032641ca64fd9712"
    assert load_phase_spec_sha(root) == "a672d382048a7450"
