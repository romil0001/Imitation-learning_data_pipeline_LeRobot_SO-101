"""Export sim residual episodes so ``so101 replay`` can run them on the real arm."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from so101.dataset.schema import JOINT_NAMES, DatasetMeta


def open_sim_replay_dataset(
    *,
    name: str = "sim_bag_clip_replay",
    fps: int = 15,
    width: int = 640,
    height: int = 480,
    task: str = "so101_bag_clip_bowl",
    root: Path | None = None,
) -> Any:
    """Create/resume a wrist-only dataset for open-loop real-robot replay."""
    from so101.config import project_root
    from so101.dataset import SO101Dataset

    proj = Path(root) if root is not None else project_root()
    dest_name = (name or "").strip() or "sim_bag_clip_replay"
    dest = proj / "data" / "datasets" / dest_name
    fresh = DatasetMeta(
        name=dest_name,
        fps=int(fps),
        joint_names=list(JOINT_NAMES),
        camera_name="wrist",
        camera_names=("wrist",),
        camera_width=int(width),
        camera_height=int(height),
        task=str(task),
        episode_count=0,
        use_depth=False,
        depth_camera_name="wrist",
        depth_camera_names=(),
    )
    if (dest / "meta.json").is_file():
        dataset = SO101Dataset(dest)
        if dataset.meta.episode_count == 0:
            return SO101Dataset.create(dest, fresh)
        if dataset.meta.names() != ("wrist",):
            raise ValueError(
                f"Sim replay dataset {dest} cameras={list(dataset.meta.names())} "
                f"(expected wrist-only). Pick a new --replay-dataset name."
            )
        if (
            dataset.meta.camera_width != fresh.camera_width
            or dataset.meta.camera_height != fresh.camera_height
            or int(dataset.meta.fps) != int(fresh.fps)
        ):
            raise ValueError(
                f"Sim replay dataset {dest} meta "
                f"{dataset.meta.camera_width}x{dataset.meta.camera_height}@{dataset.meta.fps} "
                f"!= {fresh.camera_width}x{fresh.camera_height}@{fresh.fps}"
            )
        print(
            f"Resuming sim→real replay dataset {dest} "
            f"({dataset.meta.episode_count} episodes)",
            flush=True,
        )
        return dataset
    print(f"Creating sim→real replay dataset {dest}", flush=True)
    return SO101Dataset.create(dest, fresh)

