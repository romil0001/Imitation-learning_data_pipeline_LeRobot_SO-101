"""Distill tags + dataset naming (no hardware)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from so101.dataset import JOINT_NAMES, DatasetMeta, SO101Dataset, distill_tags, effective_tags
from so101.rl.distill_collect import open_distill_dataset


def test_distill_tags() -> None:
    tags = distill_tags("phase-mix")
    assert "method_distill" in tags
    assert "teacher_phase-mix" in tags
    assert "policy_phase-mix" in tags
    assert "framework_so101" in tags


def test_derived_tags_distill_source() -> None:
    tags = effective_tags(None, source="distill", intervention=False)
    assert "method_distill" in tags


def test_open_distill_dataset_name(tmp_path: Path) -> None:
    base = SO101Dataset.create(
        tmp_path / "data" / "datasets" / "unit_base",
        DatasetMeta(
            name="unit_base",
            fps=15,
            joint_names=list(JOINT_NAMES),
            camera_name="wrist",
            camera_names=["wrist"],
            camera_width=32,
            camera_height=24,
            task="task",
            episode_count=0,
            use_depth=True,
            depth_camera_name="wrist",
            depth_camera_names=["wrist"],
        ),
    )
    assert base.meta.episode_count == 0
    ds = open_distill_dataset(base_dataset_name="unit_base", root=tmp_path)
    assert ds.root.name == "unit_base_phase_mix_distill"
    assert ds.meta.use_depth is True
    named = open_distill_dataset(
        base_dataset_name="unit_base",
        distill_dataset_name="custom_distill",
        root=tmp_path,
    )
    assert named.root.name == "custom_distill"


def test_distill_collect_stops_without_confirm(tmp_path: Path) -> None:
    """Smoke: wiring reaches confirm gate without loading real hardware."""
    SO101Dataset.create(
        tmp_path / "data" / "datasets" / "unit_base",
        DatasetMeta(
            name="unit_base",
            fps=15,
            joint_names=list(JOINT_NAMES),
            camera_name="wrist",
            camera_names=["wrist"],
            camera_width=32,
            camera_height=24,
            task="task",
            episode_count=0,
        ),
    )
    fake_cam = MagicMock(name="wrist", height=24, width=32, fps=15, zmq_host="127.0.0.1", zmq_port=5555)
    fake_cam.name = "wrist"

    with (
        patch("so101.config.project_root", return_value=tmp_path),
        patch("so101.config.load_ports", return_value={"follower": "/dev/null"}),
        patch("so101.config.load_cameras", return_value=[fake_cam]),
        patch("so101.eval._checkpoint_camera_names", return_value=["wrist"]),
        patch("so101.eval._load_eval_policy") as load_pol,
        patch("so101.train.detect_device", return_value="cpu"),
        patch("builtins.input", side_effect=KeyboardInterrupt),
    ):
        load_pol.return_value = MagicMock(cfg=MagicMock(use_depth=False, depth_camera_name="wrist"))
        from so101.rl.distill_collect import distill_collect_from_env

        try:
            distill_collect_from_env(
                dataset_name="unit_base",
                checkpoint=str(tmp_path / "ckpt"),
                confirm=True,
                num_episodes=1,
            )
            raised = False
        except KeyboardInterrupt:
            raised = True
        assert raised
        load_pol.assert_called_once()
