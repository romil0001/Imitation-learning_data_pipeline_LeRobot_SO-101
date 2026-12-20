"""Unit tests for zero-API-key agy CLI VLM and calibrated MuJoCo IK pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from so101 import agy_vlm
from so101.agy_vlm_ik import (
    build_calibrated_world,
    fit_urdf_fk_calibration,
    pixel_to_urdf_grasp_z_mm,
    pixel_uv_to_world_xyz,
    plan_dexterous_pnp_trajectory,
    plan_real_urdf_pnp_trajectory,
)
from so101.config import project_root
from so101.gemini_client import GeminiTaskClient
from so101.ik_pick import pixel_to_xy
from so101.sim.view_match import _project


def test_resolve_agy_binary_finds_explicit_and_bundled(tmp_path: Path) -> None:
    fake_bin = tmp_path / "agy"
    fake_bin.write_text("#!/bin/sh\nexit 0\n")
    fake_bin.chmod(0o755)
    assert agy_vlm.resolve_agy_binary(str(fake_bin)) == fake_bin
    if agy_vlm.BUNDLED_AGY_PATH.is_file():
        assert agy_vlm.resolve_agy_binary().is_file()


def test_run_agy_vision_json_parses_structured_output(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_bin = tmp_path / "agy"
    fake_bin.write_text("#!/bin/sh\nexit 0\n")
    fake_bin.chmod(0o755)
    img = tmp_path / "over.jpg"
    img.write_bytes(b"fake")

    seen_cmd: list[str] = []

    def fake_run(cmd, **_kwargs):
        seen_cmd.extend(cmd)
        payload = {
            "status": "SUCCESS",
            "duration_seconds": 1.85,
            "structured_output": {
                "pick_yx": [430, 430],
                "place_yx": [835, 410],
                "pick_label": "Rubik's cube",
                "place_label": "white bowl",
                "elevated_est_mm": 0,
                "reason": "cube near center",
            },
        }
        return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")

    monkeypatch.setattr(agy_vlm.subprocess, "run", fake_run)
    data, dur = agy_vlm.run_agy_vision_json(
        [img],
        "Locate cube and bowl",
        {"type": "object"},
        model="gemini-3.5-flash-lite",
        agy_bin=str(fake_bin),
        cwd=tmp_path,
    )
    assert data["pick_yx"] == [430, 430]
    assert data["place_yx"] == [835, 410]
    assert dur == pytest.approx(1.85)
    assert "--output-format" in seen_cmd
    assert "--json-schema" in seen_cmd
    assert "--disable-slash-commands" in seen_cmd


def test_gemini_task_client_agy_backend_needs_no_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("so101.gemini_client._load_dotenv_key", lambda _var: "")
    monkeypatch.setattr(
        "so101.agy_vlm.run_agy_vision_json",
        lambda *_a, **_kw: ({"skill": "GRASP", "task": "Close gripper", "reason": "centered"}, 1.5),
    )

    client = GeminiTaskClient(backend="agy", model="gemini-3.5-flash-lite")
    assert client.api_key == ""
    plan = client.generate_plan([np.zeros((16, 16, 3), dtype=np.uint8)], prompt="Pick cube")
    assert plan.skill == "GRASP"
    assert plan.task == "Close gripper"


def test_pixel_uv_to_world_xyz_exact_roundtrip() -> None:
    world = build_calibrated_world()
    try:
        for pt in (
            np.array([0.22, 0.04, 0.0], dtype=np.float64),
            np.array([0.30, -0.08, 0.015], dtype=np.float64),
            np.array([0.18, 0.12, 0.040], dtype=np.float64),
            np.array([0.38, -0.02, 0.060], dtype=np.float64),
        ):
            uv = _project(world, "overhead", pt, 640, 480)
            assert uv is not None
            rec = pixel_uv_to_world_xyz(world, "overhead", uv[0], uv[1], target_z_m=float(pt[2]))
            np.testing.assert_allclose(rec, pt, atol=1e-5)
    finally:
        world.close()


def test_plan_dexterous_pnp_trajectory_collision_free() -> None:
    world = build_calibrated_world(stand_h_m=0.0)
    try:
        cx, cy = 0.25, 0.05
        bx, by = 0.26, -0.10
        traj, metrics = plan_dexterous_pnp_trajectory(
            world,
            cube_xy=(cx, cy),
            bowl_xy=(bx, by),
            stand_h_m=0.0,
        )
        assert len(traj) > 50
        assert metrics["bowl_contacts"] == 0
        assert metrics["table_contacts"] == 0
        assert 13.0 <= metrics["closed_jaw_z_mm"] <= 17.5
        arr = np.asarray(traj, dtype=np.float32)
        assert np.all(np.isfinite(arr))
        assert float(np.max(np.abs(np.diff(arr[:, :5], axis=0)))) < 8.0

        from so101.sim.cube_bowl import CUBE_HALF_M

        world.set_bowl_xy(np.array([bx, by], dtype=np.float64))
        world.set_cube(np.array([cx, cy, CUBE_HALF_M], dtype=np.float64), yaw_deg=0.0)
        world.set_arm(traj[0])
        for cmd in traj:
            world.step_toward(cmd, steps=6)
        dist_xy = float(np.linalg.norm(world.cube_pos()[:2] - world.bowl_pos()[:2]))
        assert dist_xy <= 0.06
    finally:
        world.close()


def test_verify_task_done_prevents_contradiction(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        agy_vlm,
        "run_agy_vision_json",
        lambda *_a, **_kw: (
            {
                "reason": "The Rubik's cube is still sitting on the table and the bowl is empty.",
                "cube_in_bowl": False,
                "bowl_empty": True,
                "arm_clear": True,
                "success": True,
            },
            1.2,
        ),
    )
    res = agy_vlm.verify_task_done(
        np.zeros((32, 32, 3), dtype=np.uint8),
        work_dir=tmp_path,
    )
    assert res["success"] is False
    assert res["cube_in_bowl"] is False
    assert res["bowl_empty"] is True


def test_plan_real_urdf_pnp_trajectory_elbow_up() -> None:
    traj, metrics = plan_real_urdf_pnp_trajectory(
        (291.8, 102.9),
        (338.6, -85.7),
        stand_h_mm=0.0,
        yaw_deg=0.0,
    )
    assert metrics["planner"] == "urdf"
    assert metrics["max_ik_err_mm"] < 5.0
    assert len(traj) == 200
    assert float(traj[metrics["grasp_step_idx"]][2]) > 0.0
    assert float(traj[metrics["grasp_step_idx"]][5]) == pytest.approx(8.0)
    assert float(traj[metrics["close_step_idx"]][5]) == pytest.approx(78.0)
    assert metrics["max_step_deg"] < 6.0


def test_urdf_fk_calibration_reduces_real_grasp_error(tmp_path: Path) -> None:
    if not (project_root() / "data" / "datasets" / "so101_rubiks_cube_bowl" / "episodes").is_dir():
        pytest.skip("Teleop dataset not present")
    calib_path = tmp_path / "urdf_fk_calib.npz"
    calib = fit_urdf_fk_calibration(calib_path)
    assert calib_path.is_file()
    for key in ("cube_coef", "cube_z_coef", "bowl_coef", "place_z_mm"):
        assert key in calib

    gx, gy = pixel_to_xy((366.0, 163.0), calib["cube_coef"])
    bx, by = pixel_to_xy((404.0, 308.0), calib["bowl_coef"])
    grasp_z = pixel_to_urdf_grasp_z_mm((366.0, 163.0), calib["cube_z_coef"])
    assert 275.0 <= gx <= 298.0
    assert 80.0 <= gy <= 105.0
    assert 34.0 <= grasp_z <= 42.0

    traj, metrics = plan_real_urdf_pnp_trajectory(
        (gx, gy),
        (bx, by),
        stand_h_mm=0.0,
        yaw_deg=0.0,
        grasp_z_mm=grasp_z,
        place_z_mm=float(calib["place_z_mm"][0]),
    )
    assert metrics["max_ik_err_mm"] < 5.0
    assert metrics["grasp_z_mm"] == pytest.approx(round(grasp_z, 1))
    assert len(traj) == 200


def test_compensate_overhead_parallax_uv() -> None:
    from so101.agy_vlm_ik import _compensate_overhead_parallax_uv

    assert _compensate_overhead_parallax_uv((382.0, 89.0), 0.0) == (382.0, 89.0)
    ux, uy = _compensate_overhead_parallax_uv((382.0, 89.0), 25.0)
    assert 320.0 < ux < 382.0
    assert 89.0 < uy < 240.0


def test_container_height_scaling_and_ik_reach() -> None:
    from so101.agy_vlm_ik import _compute_container_place_heights

    for rim_mm, diam_mm in ((60.0, 120.0), (100.0, 85.0), (165.0, 120.0), (190.0, 75.0)):
        pz, cz = _compute_container_place_heights(97.3, rim_mm, diam_mm)
        assert pz >= 97.0
        assert cz >= pz + 50.0
        traj, metrics = plan_real_urdf_pnp_trajectory(
            (300.0, 150.0),
            (290.0, -70.0),
            place_z_mm=pz,
            carry_z_mm=cz,
        )
        assert metrics["max_ik_err_mm"] < 5.0
        assert metrics["place_z_mm"] == pytest.approx(round(pz, 1))
        assert metrics["lift_z_mm"] >= metrics["place_z_mm"] + 20.0
        assert metrics["carry_z_mm"] >= metrics["place_z_mm"] + 20.0
        assert len(traj) == 200


def test_estimate_multicam_projections_stereo_roundtrip() -> None:
    from so101.agy_vlm_ik import _estimate_multicam_projections, build_calibrated_world, pixel_uv_to_world_xyz
    from so101.sim.view_match import _project

    mproj = _estimate_multicam_projections({"pick": (332.0, 124.0), "place": (356.0, 328.0)})
    assert "pick" in mproj and "place" in mproj
    pk = mproj["pick"]
    assert pk["base_u"] is not None and pk["base_v_table"] is not None
    assert pk["base_dv_dz"] is not None and pk["base_dv_dz"] > 1.0
    assert pk["stereo_z_fn"] is not None

    world = build_calibrated_world(stand_h_m=0.0)
    try:
        p55 = pixel_uv_to_world_xyz(world, "overhead", 332.0, 124.0, target_z_m=0.055, width=640, height=480)
        uv55 = _project(world, "base", p55, 640, 480)
        assert uv55 is not None
        z_rec = pk["stereo_z_fn"](uv55[1])
        assert abs(z_rec - 55.0) <= 1.5
    finally:
        world.close()


def test_episode_writer_per_episode_task_and_open_dataset(tmp_path: Path) -> None:
    from so101.agy_vlm_ik import _open_or_create_vlm_dataset
    from so101.dataset import EpisodeWriter, SO101Dataset

    ds_dir = tmp_path / "multiprop_ds"
    ds = _open_or_create_vlm_dataset(ds_dir, fps=10.0, task="Place the Rubik's cube in the bowl")
    assert ds.meta.names() == ("wrist", "overhead", "base")
    assert ds.meta.depth_names() == ("wrist", "base")

    tasks = ("Place the Rubik's cube on the pink box", "Place the pink box in the bowl")
    for idx, ep_task in enumerate(tasks):
        w = EpisodeWriter(ds, ds.next_episode_index(), source="vlm_ik", task=ep_task)
        for t in range(4):
            imgs = {
                "wrist": np.full((480, 640, 3), 20 + idx, dtype=np.uint8),
                "overhead": np.full((480, 640, 3), 40 + idx, dtype=np.uint8),
                "base": np.full((480, 640, 3), 60 + idx, dtype=np.uint8),
            }
            depths = {
                "wrist": np.full((480, 640), 250 + idx, dtype=np.uint16),
                "base": np.full((480, 640), 150 + idx, dtype=np.uint16),
            }
            w.add_frame(
                state=np.zeros(6, dtype=np.float32),
                action=np.ones(6, dtype=np.float32) * float(idx),
                timestamp=0.1 * t,
                images=imgs,
                depths=depths,
            )
        w.save()

    reloaded = SO101Dataset(ds_dir)
    assert reloaded.meta.episode_count == 2
    for idx, expected_task in enumerate(tasks):
        ep = reloaded.load_episode(idx)
        assert ep.task == expected_task
        assert ep.num_frames == 4
        assert set(ep.video_paths.keys()) == {"wrist", "overhead", "base"}
        assert set(ep.depth_paths.keys()) == {"wrist", "base"}
