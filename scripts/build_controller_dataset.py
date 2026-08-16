#!/usr/bin/env python3
"""Build a precomputed controller-native LeRobot dataset.

The source must be a v3-style phase dataset: pose action channels are the next
absolute state, gripper action channels are explicit controller setpoints, and
``phase_next`` names the phase each source action lands in.  Each source episode
is retimed once.  Every expanded tick belonging to a phase-crossing source
transition is excluded, and each remaining prompt-pure run becomes a separate
output episode with its own native hold.

Only the causal endoscope stream is emitted.  Expanded rows repeat the newest
source frame at or before their fractional source time, then encode a new 30 Hz
MP4; source video cannot be hardlinked because the row count changes.  Force and
gravity columns, when present, are copied by the same causal zero-order hold.

Safety of this staging tool is deliberate: writes below /data3 are rejected.
Use --dry-run for a numeric audit or write a one-episode smoke dataset below
/tmp. Full publication remains a separate, reviewed step.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import tempfile
from collections.abc import Iterable

import numpy as np
import pyarrow.parquet as pq

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from rosota_preprocess import action_space as A  # noqa: E402
from rosota_preprocess.controller_dataset import NativeSegment, retime_and_segment  # noqa: E402


FPS = 30
IMAGE_KEY = "observation.images.endoscope"
FORCE_KEY = "observation.force"
GRAVITY_KEY = "observation.gravity"


def _jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _sha256(path: pathlib.Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _episode_path(root: pathlib.Path, info: dict, episode: int) -> pathlib.Path:
    return root / info["data_path"].format(
        episode_chunk=episode // int(info["chunks_size"]),
        episode_index=episode,
    )


def _video_path(root: pathlib.Path, info: dict, episode: int) -> pathlib.Path:
    return root / info["video_path"].format(
        episode_chunk=episode // int(info["chunks_size"]),
        episode_index=episode,
        video_key=IMAGE_KEY,
    )


def _scalar(column) -> np.ndarray:
    return np.asarray(column.to_pylist(), dtype=np.int64).reshape(-1)


def _vectors(column, dtype=np.float32) -> np.ndarray:
    return np.asarray(column.to_pylist(), dtype=dtype)


def _decode_video(path: pathlib.Path, expected: int) -> np.ndarray:
    import av

    frames = []
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
            if len(frames) == expected:
                break
    if len(frames) != expected:
        raise ValueError(f"{path} decoded {len(frames)} frames, expected {expected}")
    output = np.stack(frames)
    if output.ndim != 4 or output.shape[-1] != 3:
        raise ValueError(f"unexpected decoded video shape {output.shape} from {path}")
    return output


def _source_tasks(root: pathlib.Path) -> dict[int, str]:
    rows = _jsonl(root / "meta/tasks.jsonl")
    result = {int(row["task_index"]): str(row["task"]) for row in rows}
    if sorted(result) != list(range(len(result))):
        raise ValueError("source task indices must be contiguous from zero")
    return result


def _features(info: dict, *, with_force: bool, with_gravity: bool) -> dict:
    source_features = info["features"]
    image = source_features[IMAGE_KEY]
    features = {
        IMAGE_KEY: {
            "dtype": "video",
            "shape": tuple(image["shape"]),
            "names": image.get("names"),
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (A.OURS_DIM,),
            "names": list(A.CHANNELS),
        },
        "action": {
            "dtype": "float32",
            "shape": (A.CTRL_BIMANUAL_DIM,),
            "names": [
                f"{side}_{channel}"
                for side in ("left", "right")
                for channel in A.CTRL_CHANNELS
            ],
        },
        "phase": {"dtype": "int64", "shape": (1,), "names": None},
        "phase_next": {"dtype": "int64", "shape": (1,), "names": None},
        "action_phase": {"dtype": "int64", "shape": (1,), "names": None},
        "phase_valid": {"dtype": "int64", "shape": (1,), "names": None},
        "source_episode_index": {"dtype": "int64", "shape": (1,), "names": None},
        "source_observation_index": {"dtype": "int64", "shape": (1,), "names": None},
        "source_transition_index": {"dtype": "int64", "shape": (1,), "names": None},
        "source_position": {"dtype": "float32", "shape": (1,), "names": None},
        "source_timestamp": {"dtype": "float32", "shape": (1,), "names": None},
    }
    if with_force:
        source = source_features[FORCE_KEY]
        features[FORCE_KEY] = {
            "dtype": "float32",
            "shape": tuple(source["shape"]),
            "names": source.get("names"),
        }
    if with_gravity:
        source = source_features[GRAVITY_KEY]
        features[GRAVITY_KEY] = {
            "dtype": "float32",
            "shape": tuple(source["shape"]),
            "names": source.get("names"),
        }
    return features


def _one(value, dtype) -> np.ndarray:
    return np.asarray([value], dtype=dtype)


def _add_segment(
    dataset,
    segment: NativeSegment,
    task_text: str,
    images: np.ndarray,
    force: np.ndarray | None,
    gravity: np.ndarray | None,
) -> None:
    for row in range(len(segment.state)):
        source = int(segment.source_observation[row])
        frame = {
            IMAGE_KEY: images[source],
            "observation.state": segment.state[row].astype(np.float32, copy=False),
            "action": segment.action[row].astype(np.float32, copy=False),
            "phase": _one(segment.task_index, np.int64),
            "phase_next": _one(segment.phase_next[row], np.int64),
            "action_phase": _one(segment.action_phase[row], np.int64),
            "phase_valid": _one(segment.phase_valid[row], np.int64),
            "source_episode_index": _one(segment.source_episode, np.int64),
            "source_observation_index": _one(source, np.int64),
            "source_transition_index": _one(segment.source_transition[row], np.int64),
            "source_position": _one(segment.source_position[row], np.float32),
            "source_timestamp": _one(segment.source_timestamp[row], np.float32),
            "task": task_text,
        }
        if force is not None:
            frame[FORCE_KEY] = force[source]
        if gravity is not None:
            frame[GRAVITY_KEY] = gravity[source]
        dataset.add_frame(frame)
    dataset.save_episode()


def _selected_episodes(root: pathlib.Path, expression: str, limit: int) -> list[int]:
    available = [int(row["episode_index"]) for row in _jsonl(root / "meta/episodes.jsonl")]
    if expression:
        selected = [int(value) for value in expression.split(",") if value.strip()]
        missing = sorted(set(selected) - set(available))
        if missing:
            raise ValueError(f"source episodes do not exist: {missing}")
    else:
        selected = available
    return selected[:limit] if limit else selected


def _sum_manifests(rows: Iterable[dict]) -> dict:
    rows = list(rows)
    return {
        "source_episodes": len(rows),
        "source_rows": sum(row["source_rows"] for row in rows),
        "retimed_state_rows": sum(row["retimed_state_rows"] for row in rows),
        "source_cross_phase_transitions": sum(
            row["source_cross_phase_transitions"] for row in rows
        ),
        "excluded_expanded_cross_phase_ticks": sum(
            row["excluded_expanded_cross_phase_ticks"] for row in rows
        ),
        "emitted_segments": sum(row["emitted_segments"] for row in rows),
        "emitted_rows": sum(row["emitted_rows"] for row in rows),
        "expansion_mean_by_episode": float(np.mean([row["expansion_mean"] for row in rows])),
        "expansion_max": max(row["expansion_max"] for row in rows),
        "rcm_axis_error_deg_p95_by_episode_max": max(
            row["rcm_axis_error_deg_p95"] for row in rows
        ),
        "rcm_axis_error_deg_max": max(row["rcm_axis_error_deg_max"] for row in rows),
        "reference_cumulative_pose_abs_max": max(
            row["reference_cumulative_pose_abs_max"] for row in rows
        ),
        "per_step_position_error_mm_max": max(
            row["per_step_position_error_mm_max"] for row in rows
        ),
        "per_step_rotation_error_deg_max": max(
            row["per_step_rotation_error_deg_max"] for row in rows
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path)
    parser.add_argument("--episodes", default="", help="comma-separated source episode ids")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = args.src.resolve()
    info = json.loads((root / "meta/info.json").read_text())
    if int(info["fps"]) != FPS:
        raise ValueError(f"source fps must be {FPS}, got {info['fps']}")
    if IMAGE_KEY not in info["features"]:
        raise ValueError(f"source has no {IMAGE_KEY}")
    tasks = _source_tasks(root)
    episodes = _selected_episodes(root, args.episodes, args.limit)
    if not episodes:
        raise ValueError("no source episodes selected")
    if not args.dry_run:
        if args.out is None:
            parser.error("--out is required unless --dry-run is used")
        output = args.out.resolve()
        if output == pathlib.Path("/data3") or pathlib.Path("/data3") in output.parents:
            raise ValueError("staging builder refuses writes under /data3")
        if output.exists():
            raise FileExistsError(f"output already exists: {output}")
    else:
        output = None
    build_root = None

    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    with_force = FORCE_KEY in info["features"]
    with_gravity = GRAVITY_KEY in info["features"]
    dataset = None
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        build_root = pathlib.Path(
            tempfile.mkdtemp(prefix=f".{output.name}.building-", dir=output.parent)
        )
        build_root.rmdir()  # LeRobot.create requires a path that does not exist.
        dataset = LeRobotDataset.create(
            repo_id=f"invivo/{build_root.name}",
            fps=FPS,
            root=build_root,
            features=_features(info, with_force=with_force, with_gravity=with_gravity),
            use_videos=True,
            image_writer_threads=4,
        )
        # Preserve the source's task indices even for a one-episode smoke build
        # that happens not to contain every phase.
        for index in range(len(tasks)):
            dataset.meta.add_task(tasks[index])

    episode_reports: list[dict] = []
    output_episode_rows: list[dict] = []
    for source_episode in episodes:
        parquet = _episode_path(root, info, source_episode)
        columns = [
            "observation.state",
            "action",
            "timestamp",
            "task_index",
            "phase_next",
        ]
        if with_force:
            columns.append(FORCE_KEY)
        if with_gravity:
            columns.append(GRAVITY_KEY)
        table = pq.read_table(parquet, columns=columns)
        state = _vectors(table["observation.state"])
        action = _vectors(table["action"])
        source_timestamp = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
        task = _scalar(table["task_index"])
        phase_next = _scalar(table["phase_next"])
        result = retime_and_segment(
            state,
            action,
            task,
            phase_next,
            source_episode=source_episode,
            source_timestamp=source_timestamp,
        )
        report = {"source_episode": source_episode, **result.manifest()}
        episode_reports.append(report)
        print(
            f"source ep {source_episode}: {len(state)} rows -> "
            f"{report['retimed_state_rows']} retimed; exclude "
            f"{report['excluded_expanded_cross_phase_ticks']} cross ticks -> "
            f"{report['emitted_segments']} episodes/{report['emitted_rows']} rows"
        )

        if dataset is None:
            continue
        images = _decode_video(_video_path(root, info, source_episode), len(state))
        force = _vectors(table[FORCE_KEY]) if with_force else None
        gravity = _vectors(table[GRAVITY_KEY]) if with_gravity else None
        for segment in result.segments:
            output_episode = int(dataset.meta.total_episodes)
            _add_segment(
                dataset,
                segment,
                tasks[segment.task_index],
                images,
                force,
                gravity,
            )
            output_episode_rows.append(
                {
                    "episode_index": output_episode,
                    "source_episode_index": source_episode,
                    "task_index": segment.task_index,
                    "source_position_start": float(segment.source_position[0]),
                    "source_position_end": float(segment.source_position[-1]),
                    "rows": len(segment.state),
                }
            )

    totals = _sum_manifests(episode_reports)
    print(json.dumps(totals, indent=2, sort_keys=True))
    if dataset is None:
        return 0

    phase_spec = root / "meta/phase_spec.json"
    manifest = {
        "contract_version": 1,
        "representation": "precomputed_controller_native_episode_timeline",
        "source": str(root),
        "source_phase_spec_sha256": _sha256(phase_spec),
        "control_hz": FPS,
        "action_shape": [A.CTRL_BIMANUAL_DIM],
        "action_layout": "left[dx,dy,dz,rx,ry,rz,gripper], right[...]",
        "limits": {
            "max_translation_m_per_tick": A.CTRL_STEP_M,
            "max_roll_rad_per_tick": A.CTRL_ROLL_RAD,
        },
        "gripper": {
            "action": "source v3 controller setpoint, 0 shut / 100 open",
            "observation": "causal zero-order-held measured aperture",
        },
        "causal_observation": (
            "newest source row at or before fractional source time; video, force, "
            "gravity and measured gripper never use the destination frame early"
        ),
        "phase_boundary": (
            "all expanded commands from a cross-phase source transition are excluded; "
            "remaining prompt-pure runs are separate episodes with native holds"
        ),
        "dropped_source_video_features": sorted(
            key
            for key, feature in info["features"].items()
            if feature.get("dtype") == "video" and key != IMAGE_KEY
        ),
        "rcm_orientation": {
            "model": "intrinsic minimal transport plus endpoint shaft twist",
            "invariant": "tip z == -position/|position| at every native tick",
            "reference_check": "independent position/shaft/twist command integration",
            "status": "numerically validated; Rosota ground-truth rollout remains the publication gate",
        },
        "totals": totals,
        "episodes": episode_reports,
    }
    (build_root / "meta/controller_native.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    (build_root / "meta/controller_native_episodes.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in output_episode_rows)
    )
    (build_root / ".build_complete").write_text(
        json.dumps({"episodes": totals["emitted_segments"], "frames": totals["emitted_rows"]})
        + "\n"
    )
    build_root.rename(output)
    print(f"wrote staged dataset: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
