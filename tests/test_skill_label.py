"""Heuristic skill segmentation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from so101.dataset.reader import SO101Dataset, episode_dir
from so101.dataset.schema import DatasetMeta
from so101.dataset.video import write_mp4
from so101.skill_label import (
    _segments_by_skill,
    export_skill_datasets,
    label_episode_skills,
    merge_segments,
)


def test_merge_segments() -> None:
    segs = merge_segments(["MOVE_LEFT", "MOVE_LEFT", "GRASP", "LIFT", "LIFT", "PLACE"])
    assert [(s.skill, s.start, s.end) for s in segs] == [
        ("MOVE_LEFT", 0, 2),
        ("GRASP", 2, 3),
        ("LIFT", 3, 5),
        ("PLACE", 5, 6),
    ]


def test_segments_by_skill_skips_hold() -> None:
    episodes = [
        {
            "episode": 0,
            "segments": [
                {"skill": "MOVE_FORWARD", "start": 0, "end": 10},
                {"skill": "HOLD", "start": 10, "end": 12},
                {"skill": "GRASP", "start": 12, "end": 20},
            ],
        }
    ]
    by = _segments_by_skill(episodes, include_hold=False)
    assert set(by) == {"GRASP", "MOVE_FORWARD"}
    assert by["GRASP"][0]["n_frames"] == 8


def test_export_skill_datasets_writes_trainable_episodes(tmp_path: Path) -> None:
    root = tmp_path
    src_name = "toy_skills_src"
    src = SO101Dataset.create(
        root / "data" / "datasets" / src_name,
        DatasetMeta(
            name=src_name,
            fps=15,
            joint_names=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"],
            camera_name="wrist",
            camera_width=8,
            camera_height=6,
            task="toy",
            episode_count=1,
            camera_names=["wrist"],
            use_depth=False,
        ),
    )
    folder = episode_dir(src.root, 0)
    folder.mkdir(parents=True)
    t = 40
    state = np.zeros((t, 6), dtype=np.float32)
    action = np.zeros((t, 6), dtype=np.float32)
    state[:, 5] = 55.0
    state[20:, 5] = 12.0
    np.save(folder / "state.npy", state)
    np.save(folder / "action.npy", action)
    np.save(folder / "timestamps.npy", np.arange(t, dtype=np.float64) / 15.0)
    write_mp4(folder / "wrist.mp4", [np.zeros((6, 8, 3), dtype=np.uint8) for _ in range(t)], 15)
    (folder / "episode.json").write_text(
        json.dumps(
            {
                "index": 0,
                "num_frames": t,
                "task": "toy",
                "source": "teleop",
                "intervention": False,
                "tags": [],
            },
            indent=2,
        )
        + "\n"
    )

    labels_dir = root / "data" / "datasets" / f"{src_name}_skills"
    labels_dir.mkdir(parents=True)
    (labels_dir / "skill_labels.json").write_text(
        json.dumps(
            {
                "source_dataset": src_name,
                "n_episodes": 1,
                "episodes": [
                    {
                        "episode": 0,
                        "segments": [
                            {"skill": "MOVE_FORWARD", "start": 0, "end": 12},
                            {"skill": "GRASP", "start": 12, "end": 22},
                            {"skill": "LIFT", "start": 22, "end": 30},
                            {"skill": "PLACE", "start": 30, "end": 40},
                            {"skill": "MOVE_RIGHT", "start": 5, "end": 7},  # too short
                        ],
                    }
                ],
            },
            indent=2,
        )
        + "\n"
    )

    result = export_skill_datasets(
        src_name,
        root=root,
        labels_path=labels_dir / "skill_labels.json",
        min_frames=8,
        skills={"MOVE_FORWARD", "GRASP", "LIFT", "PLACE", "MOVE_RIGHT"},
    )
    assert "MOVE_FORWARD" in result
    assert "GRASP" in result
    assert "MOVE_RIGHT" not in result  # filtered by min_frames
    grasp = SO101Dataset(result["GRASP"])
    assert grasp.meta.episode_count == 1
    ep = grasp.load_episode(0)
    assert ep.num_frames == 10
    assert ep.task == "skill:GRASP"
    assert "skill:GRASP" in ep.tags


def test_label_synthetic_grasp_lift_place() -> None:
    # Synthetic: hover, move +x, close gripper, raise z via lift joint, open-ish place.
    t = 80
    state = np.zeros((t, 6), dtype=np.float64)
    state[:, 1] = -60.0
    state[:, 2] = 40.0
    state[:, 5] = 55.0  # open
    # approach frames 10..40: pan left-ish / tip motion via pan
    for i in range(10, 40):
        state[i, 0] = (i - 10) * 0.8
    # grasp close
    for i in range(40, 50):
        state[i, 5] = 55.0 - (i - 40) * 5.0
    state[50:, 5] = 12.0
    # lift: change shoulder_lift upward-ish
    for i in range(50, 65):
        state[i, 1] = -60.0 + (i - 50) * 2.0
        state[i, 2] = 40.0 - (i - 50) * 1.0
    labels, segments, meta = label_episode_skills(state)
    assert "GRASP" in labels
    assert meta["grasp_frame"] >= 35
    skills = {s.skill for s in segments}
    assert "GRASP" in skills
    assert "PLACE" in skills or "LIFT" in skills
