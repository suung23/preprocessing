from __future__ import annotations

import pathlib
import json
import sys

import numpy as np
import pandas as pd
import pytest


sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

import label_substeps as fs  # noqa: E402


def _episode(episode: int = 0, *, close: bool = True) -> pd.DataFrame:
    n = 80
    state = np.zeros((n, 20), dtype=np.float32)
    state[:, 0] = np.linspace(120, 125, n, dtype=np.float32)
    state[:, 10] = np.linspace(110, 116, n, dtype=np.float32)
    state[:, 9] = 70.0
    if close:
        state[30:41, 9] = 70.0 - 3.0 * np.arange(11, dtype=np.float32)
        state[41:, 9] = 40.0
    state[:, 19] = 20.0
    state[65:, 19] = 20.0 + 3.0 * np.arange(15, dtype=np.float32)

    action = np.concatenate([state[1:], state[-1:]], axis=0)
    old = np.zeros(n, dtype=np.int64)
    # Deliberately put the old force-derived transition far before the measured
    # close. A v2 labeler centred phase 2 here; v3 must ignore it.
    old[15:55] = 1
    old[55:] = 2
    return pd.DataFrame({
        "episode_index": np.full(n, episode, dtype=np.int64),
        "frame_index": np.arange(n, dtype=np.int64),
        "index": np.arange(n, dtype=np.int64),
        "task_index": old,
        "observation.state": list(state),
        "action": list(action),
    })


def _arrays(df: pd.DataFrame):
    return (
        np.stack(df["observation.state"].to_numpy()),
        np.stack(df["action"].to_numpy()),
        df["episode_index"].to_numpy(dtype=np.int64),
    )


def test_phase2_is_measured_close_not_old_force_boundary():
    df = _episode()
    result = fs.relabel(df)
    labels = result.labels
    close = np.flatnonzero(labels == 2)

    # Prompt at t precedes action[t] == state[t+1], so it begins one source
    # frame before the first measured decrement.
    assert close[0] == 29
    assert close[-1] == 41
    assert 15 not in close
    assert result.close_segments == {0: (29, 42)}
    runs = labels[np.r_[True, labels[1:] != labels[:-1]]]
    assert np.all(np.diff(runs) > 0)

    state, source, episodes = _arrays(df)
    actions, phase_next = fs.rewrite_gripper_setpoints(source, labels, episodes)
    report = fs.audit(
        labels,
        episodes,
        4,
        state=state,
        actions=actions,
        source_actions=source,
    )
    assert report["phase2_close_contract"]["valid_anchors"] == 9
    assert report["phase2_close_contract"]["strong_fraction"] == 1.0
    assert np.all(actions[phase_next >= 2, 9] == 0)


def test_missing_measured_close_fails_or_drops_whole_episode():
    good = _episode(0, close=True)
    bad = _episode(1, close=False)
    bad["index"] += len(good)
    df = pd.concat([good, bad], ignore_index=True)

    with pytest.raises(fs.MissingCloseError, match="no defensible close segment"):
        fs.relabel(df, missing_close="error")

    result = fs.relabel(df, missing_close="drop")
    assert result.accepted == (0,)
    assert set(result.rejected) == {1}
    assert np.all(result.labels[df["episode_index"].to_numpy() == 1] == -1)


def test_rewrite_uses_destination_phase_and_changes_only_grippers():
    labels = np.array([0, 0, 1, 1, 2, 2, 6, 7, 8], dtype=np.int64)
    episodes = np.zeros(len(labels), dtype=np.int64)
    source = np.arange(len(labels) * 20, dtype=np.float32).reshape(len(labels), 20)
    actions, phase_next = fs.rewrite_gripper_setpoints(source, labels, episodes)

    assert phase_next.tolist() == [0, 1, 1, 2, 2, 6, 7, 8, 8]
    fs.validate_action_rewrite(source, actions, phase_next)
    assert np.array_equal(actions[:3, 9], source[:3, 9])
    assert np.all(actions[3:, 9] == 0)
    assert np.array_equal(actions[:6, 19], source[:6, 19])
    assert actions[6, 19] == 100
    assert np.all(actions[7:, 19] == 0)
    pose = [i for i in range(20) if i not in (9, 19)]
    assert np.array_equal(actions[:, pose], source[:, pose])


def test_clipper_reclose_is_split_from_open_phase():
    grip = np.r_[
        np.full(10, 20.0),
        np.linspace(20.0, 90.0, 15),
        np.full(4, 90.0),
        np.array([86.0, 82.0, 78.0, 74.0, 70.0, 66.0, 62.0, 58.0]),
    ]
    segment = fs._clipper_close_segment(grip, 10)
    assert segment is not None
    start, end = segment
    assert grip[start] >= fs.CLIPPER_CLOSE_OPEN_LEVEL
    assert end > start + fs.CLOSE_HORIZON


def test_audit_rejects_phase2_without_measured_h4_close():
    df = _episode(close=False)
    state, source, episodes = _arrays(df)
    labels = np.full(len(df), 3, dtype=np.int64)
    labels[:20] = 0
    labels[20:30] = 1
    labels[30:42] = 2
    actions, _ = fs.rewrite_gripper_setpoints(source, labels, episodes)

    with pytest.raises(ValueError, match="is not strongly closing"):
        fs.audit(
            labels,
            episodes,
            4,
            state=state,
            actions=actions,
            source_actions=source,
        )


def test_phase_spec_commits_v4_grounding_and_command_semantics():
    spec = fs.phase_spec(pathlib.Path("/fixture"), 4)
    assert spec["action_horizon"] == 4
    assert spec["labeler"] == {
        "version": 4,
        "phase2_grounding": {
            "signal": "observation.state[9]",
            "horizon": 4,
            "negative_steps": 3,
            "net_close": 4.0,
            "min_adjacent_anchors": 2,
        },
        "phase8_grounding": {
            "signal": "observation.state[19]",
            "after_phase": 7,
            "open_level": 68.0,
            "horizon": 4,
            "negative_steps": 3,
            "net_close": 4.0,
            "min_adjacent_anchors": 2,
        },
    }
    assert spec["action_semantics"] == fs.ACTION_SEMANTICS
    assert spec["action_semantics"]["destination_phase_key"] == "phase_next"
    with pytest.raises(ValueError, match="requires action_horizon=4"):
        fs.phase_spec(pathlib.Path("/fixture"), 8)


def test_drop_publish_remaps_parquet_video_metadata_and_action_stats(tmp_path, monkeypatch):
    source = tmp_path / "source"
    (source / "meta").mkdir(parents=True)
    bad = _episode(0, close=False)
    good = _episode(1, close=True)
    good["index"] += len(bad)
    for episode, part in ((0, bad), (1, good)):
        path = source / f"data/chunk-000/episode_{episode:06d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        part.to_parquet(path, index=False)
        video = source / f"videos/chunk-000/observation.images.endoscope/episode_{episode:06d}.mp4"
        video.parent.mkdir(parents=True, exist_ok=True)
        video.write_bytes(f"video-{episode}".encode())

    info = {
        "total_episodes": 2,
        "total_frames": 160,
        "total_tasks": 3,
        "total_videos": 2,
        "total_chunks": 1,
        "chunks_size": 1000,
        "splits": {"train": "0:2"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": (
            "videos/chunk-{episode_chunk:03d}/{video_key}/"
            "episode_{episode_index:06d}.mp4"
        ),
        "features": {
            "observation.images.endoscope": {"dtype": "video"},
            "observation.state": {"dtype": "float32", "shape": [20]},
            "action": {"dtype": "float32", "shape": [20]},
        },
    }
    (source / "meta/info.json").write_text(json.dumps(info))
    (source / "meta/tasks.jsonl").write_text("{}\n")
    (source / "meta/episodes.jsonl").write_text("".join(
        json.dumps({"episode_index": e, "tasks": ["old"], "length": 80}) + "\n"
        for e in (0, 1)
    ))
    (source / "meta/episodes_stats.jsonl").write_text("".join(
        json.dumps({"episode_index": e, "stats": {}}) + "\n" for e in (0, 1)
    ))

    monkeypatch.setattr(fs, "SPLIT", tmp_path / "published")
    monkeypatch.setattr(sys, "argv", [
        "finer_substeps.py",
        "--src", str(source),
        "--out", "v3",
        "--missing-close", "drop",
    ])
    assert fs.main() == 0

    out = tmp_path / "published/v3"
    files = sorted(out.glob("data/**/*.parquet"))
    assert [path.name for path in files] == ["episode_000000.parquet"]
    written = pd.read_parquet(files[0])
    assert np.all(written["episode_index"].to_numpy() == 0)
    assert written["index"].to_list() == list(range(80))
    phase_next = written["phase_next"].to_numpy()
    action = np.stack(written["action"].to_numpy())
    assert np.all(action[phase_next >= 2, 9] == 0)
    assert np.all(action[phase_next == 7, 19] == 100)

    video = out / "videos/chunk-000/observation.images.endoscope/episode_000000.mp4"
    assert video.is_symlink()
    assert video.read_bytes() == b"video-1"
    published_info = json.loads((out / "meta/info.json").read_text())
    assert (published_info["total_episodes"], published_info["total_frames"],
            published_info["total_videos"], published_info["splits"]) == (
                1, 80, 1, {"train": "0:1"})
    stats = json.loads((out / "meta/episodes_stats.jsonl").read_text().splitlines()[0])
    assert stats["episode_index"] == 0
    assert stats["stats"]["action"] == fs._array_stats(action)
    spec = json.loads((out / "meta/phase_spec.json").read_text())
    assert spec["action_semantics"] == fs.ACTION_SEMANTICS
