"""Tests for the Real-to-Sim-to-Real grasp & force-proxy pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from so101.depth_grasp import DepthGraspConfig, DepthGraspController
from so101.hybrid_policy import HybridGraspPolicy
from so101.real2sim.grasp_opt import (
    GraspOptConfig,
    analytic_fallback_plan,
    export_synthetic_rollout,
    optimize_grasp,
)
from so101.real2sim.segment import (
    CameraIntrinsics,
    ObjectBBox3D,
    VLMBoxResult,
    estimate_bbox_3d,
    extract_masked_point_cloud,
    parse_vlm_box_json,
    segment_and_reconstruct,
)
from so101.real2sim.sim_env import cam_to_base_xyz, verify_extrinsics


def test_parse_vlm_box_json_supports_1000_scale_and_fences() -> None:
    raw = """```json
    {"box_2d": [200, 300, 600, 700], "label": "rubiks cube", "material": "rigid_plastic", "confidence": 0.92}
    ```"""
    res = parse_vlm_box_json(raw)
    assert res.box_norm == pytest.approx((0.2, 0.3, 0.6, 0.7))
    assert res.label == "rubiks cube"
    assert res.material == "rigid_plastic"
    assert res.confidence == pytest.approx(0.92)


def test_extract_masked_point_cloud_and_bbox_3d() -> None:
    intr = CameraIntrinsics(fx=400.0, fy=400.0, cx=320.0, cy=240.0, width=640, height=480)
    depth = np.zeros((480, 640), dtype=np.uint16)
    # Place a 60x40 pixel patch at 150 mm, plus one outlier at 450 mm.
    depth[210:270, 300:340] = 150
    depth[210, 300] = 450

    pts = extract_masked_point_cloud(depth, (200 / 480, 290 / 640, 280 / 480, 350 / 640), intr)
    assert len(pts) > 100
    # Outlier at 0.45 m should be rejected by MAD filter.
    assert float(pts[:, 2].max()) < 0.20

    bbox = estimate_bbox_3d(pts, material="soft", label="sponge")
    assert bbox.center_xyz[2] == pytest.approx(0.15, abs=0.005)
    assert bbox.prior.max_contact_force_n == pytest.approx(15.0)
    assert bbox.estimated_mass_kg() >= 0.015


def test_real_dataset_wrist_depth_projection() -> None:
    eps_dir = Path("data/datasets/so101_rubiks_cube_bowl/episodes")
    ep_depths = sorted(eps_dir.glob("*/wrist_depth.npy"))
    if not ep_depths:
        pytest.skip("Real dataset not present")
    arr = np.load(ep_depths[0])
    frame = arr[len(arr) // 2]
    pts = extract_masked_point_cloud(frame, (0.3, 0.3, 0.7, 0.7))
    assert len(pts) > 50
    bbox = estimate_bbox_3d(pts, material="rigid_plastic", label="cube")
    assert 0.04 < float(bbox.center_xyz[2]) < 0.65


def test_cam_to_base_and_verify_extrinsics() -> None:
    from so101.kinematics import ee_xyz_mm

    q = np.array([0.0, -30.0, 20.0, 40.0, 0.0, 8.0], dtype=np.float32)
    fk_m = np.asarray(ee_xyz_mm(q), dtype=np.float64) / 1000.0
    t = np.eye(4, dtype=np.float64)
    t[:3, 3] = fk_m
    # Point at camera origin should map to FK EE position.
    assert cam_to_base_xyz(np.zeros(3), t) == pytest.approx(fk_m)
    assert verify_extrinsics(q, np.zeros(3), t) == pytest.approx(0.0, abs=1e-7)


def test_optimize_grasp_with_mock_sim_env_enforces_force_limit() -> None:
    class _MockSimEnv:
        def __init__(self) -> None:
            self._z = 0.03
            self._closed = 8.0

        def spawn_object_from_bbox(self, *args: Any, **kwargs: Any) -> None:
            self._z = 0.03

        def set_arm(self, qpos_deg: np.ndarray) -> None:
            self._closed = float(qpos_deg[5])

        def step_to(self, qpos_deg: np.ndarray, n_steps: int = 80) -> float:
            g = float(qpos_deg[5])
            if g >= 78.0:
                self._z = 0.12
                return 25.0  # exceeds soft max_contact_force_n=15.0
            if g >= 72.0:
                self._z = 0.12
                return 8.5  # safe & lifts
            self._z = 0.03
            return 0.5

        def object_pos(self) -> np.ndarray:
            return np.array([0.27, 0.0, self._z], dtype=np.float64)

    bbox = ObjectBBox3D(
        center_xyz=np.array([0.0, 0.0, 0.15], dtype=np.float32),
        extent_whd=np.array([0.055, 0.055, 0.055], dtype=np.float32),
        yaw_rad=0.0,
        n_points=200,
        material="soft",
        label="foam_cube",
    )
    cfg = GraspOptConfig(
        gripper_closed_candidates=(65.0, 72.0, 80.0),
        lateral_offsets_m=((0.0, 0.0),),
        yaw_offsets_rad=(0.0,),
    )
    plan = optimize_grasp(bbox, sim_env=_MockSimEnv(), cfg=cfg)  # type: ignore[arg-type]
    assert plan.success is True
    assert plan.gripper_closed == pytest.approx(72.0)
    assert plan.peak_contact_force_n <= 15.0
    assert plan.lift_rise_m >= 0.04


def test_analytic_fallback_plan_and_export_synthetic_rollout(tmp_path: Path) -> None:
    bbox = ObjectBBox3D(
        center_xyz=np.array([0.0, 0.0, 0.16], dtype=np.float32),
        extent_whd=np.array([0.057, 0.057, 0.057], dtype=np.float32),
        yaw_rad=0.25,
        n_points=100,
        material="rigid_plastic",
        label="cube",
    )
    plan = analytic_fallback_plan(bbox)
    assert 80.0 <= plan.target_mm <= 185.0
    assert 60.0 <= plan.gripper_closed <= 85.0

    ep_dir = export_synthetic_rollout(
        tmp_path / "ep000",
        states=np.zeros((10, 6), dtype=np.float32),
        actions=np.ones((10, 6), dtype=np.float32),
        wrist_depth=np.full((10, 32, 32), 150, dtype=np.uint16),
    )
    assert (ep_dir / "state.npy").is_file()
    assert (ep_dir / "action.npy").is_file()
    assert (ep_dir / "wrist_depth.npy").is_file()
    meta = json.loads((ep_dir / "episode.json").read_text())
    assert meta["n_frames"] == 10
    assert meta["synthetic"] is True


def test_depth_grasp_override_and_hybrid_policy_plan_grasp() -> None:
    class _DummyBase:
        def reset(self) -> None:
            pass

        def select_action(self, image_rgb: Any, state: np.ndarray) -> np.ndarray:
            return np.asarray(state, dtype=np.float32)

    ctrl = DepthGraspController(DepthGraspConfig(target_mm=95.0, gripper_closed=15.0))
    policy = HybridGraspPolicy(_DummyBase(), grasp=ctrl)

    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    depth = np.zeros((480, 640), dtype=np.uint16)
    depth[200:280, 280:360] = 160

    def _mock_vlm(_img: np.ndarray, _target: str) -> VLMBoxResult:
        return VLMBoxResult(box_norm=(0.4, 0.4, 0.6, 0.6), label="cube", material="rigid_plastic")

    plan = policy.plan_grasp(rgb, depth, "cube", _mock_vlm)
    assert policy.grasp.cfg.target_mm == pytest.approx(plan.target_mm)
    assert policy.grasp.cfg.gripper_closed == pytest.approx(plan.gripper_closed)

    policy.reset()
    assert policy.grasp.cfg.target_mm == pytest.approx(95.0)
    assert policy.grasp.cfg.gripper_closed == pytest.approx(15.0)


def test_real2sim_eval_protocol_yaml_valid() -> None:
    p = Path("config/eval/real2sim_grasp.yaml")
    data = yaml.safe_load(p.read_text())
    assert data["policy_mode"] == "real2sim_hybrid"
    splits = {c["split"] for c in data["conditions"]}
    assert splits == {"id", "ood"}


def test_ik_waypoint_base_with_hybrid_policy() -> None:
    from so101.real2sim.ik_hybrid import IKWaypointBasePolicy, build_ik_waypoints

    seed = np.array([-2.725, -104.22, 13.978, 106.681, -4.703, 8.0], dtype=np.float32)
    waypoints = build_ik_waypoints((270.0, 0.0), (270.0, 100.0), seed)
    assert len(waypoints) == 7
    base = IKWaypointBasePolicy(waypoints)
    policy = HybridGraspPolicy(base, grasp=DepthGraspController(DepthGraspConfig()))
    policy.reset()
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    depth = np.full((480, 640), 250, dtype=np.uint16)
    out = policy.select_action(rgb, seed, depth_u16=depth)
    assert out.shape == (6,)
