"""Stack two demo datasets without dagger rewriting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from so101.dataset.combine import merge_demo_datasets
from so101.dataset.reader import SO101Dataset, episode_dir
from so101.dataset.schema import DatasetMeta
from so101.dataset.video import write_mp4


def _make_toy(root: Path, name: str, n: int, *, source: str) -> Path:
    ds = SO101Dataset.create(
        root / "data" / "datasets" / name,
        DatasetMeta(
            name=name,
            fps=15,
            joint_names=[
                "shoulder_pan",
                "shoulder_lift",
                "elbow_flex",
                "wrist_flex",
                "wrist_roll",
                "gripper",
            ],
            camera_name="wrist",
            camera_width=8,
            camera_height=6,
            task="toy",
            episode_count=n,
            camera_names=["wrist", "base"],
            use_depth=False,
        ),
    )
    for i in range(n):
        folder = episode_dir(ds.root, i)
        folder.mkdir(parents=True)
        t = 4
        np.save(folder / "state.npy", np.zeros((t, 6), dtype=np.float32))
        np.save(folder / "action.npy", np.zeros((t, 6), dtype=np.float32))
        np.save(folder / "timestamps.npy", np.arange(t, dtype=np.float64) / 15.0)
        frame = np.zeros((6, 8, 3), dtype=np.uint8)
        write_mp4(folder / "wrist.mp4", [frame] * t, 15)
        write_mp4(folder / "base.mp4", [frame] * t, 15)
        (folder / "episode.json").write_text(
            json.dumps(
                {
                    "index": i,
                    "num_frames": t,
                    "task": "toy",
                    "source": source,
                    "intervention": False,
                    "tags": [],
                },
                indent=2,
            )
            + "\n"
        )
    return ds.root


def test_merge_demo_datasets_preserves_source(tmp_path: Path) -> None:
    a = _make_toy(tmp_path, "demo_a", 2, source="teleop")
    b = _make_toy(tmp_path, "demo_b", 3, source="teleop")
    dest = tmp_path / "data" / "datasets" / "merged"
    result = merge_demo_datasets(a, b, dest)
    assert result.episode_count == 5
    out = SO101Dataset(dest)
    assert out.meta.episode_count == 5
    assert out.load_episode(0).source == "teleop"
    assert out.load_episode(4).source == "teleop"
    mapping = json.loads((dest / "merge.json").read_text())
    assert mapping["n_a"] == 2
    assert mapping["n_b"] == 3
