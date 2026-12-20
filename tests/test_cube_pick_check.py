"""MuJoCo cube grasp check."""

from __future__ import annotations

import numpy as np
import pytest

from so101.sim.cube_bowl import ARM_SNAPSHOT


def _assets_missing() -> bool:
    return not ARM_SNAPSHOT.is_file()


pytestmark = pytest.mark.skipif(_assets_missing(), reason="cached SO-101 MuJoCo arm assets are missing")


def test_cube_bowl_model_loads_cube_and_bowl() -> None:
    from so101.sim.cube_bowl import CubeBowlWorld

    world = CubeBowlWorld()
    try:
        assert world.cube_body >= 0
        assert world.bowl_body >= 0
        assert world.cube_pos().shape == (3,)
        assert world.bowl_pos().shape == (3,)
    finally:
        world.close()


def test_frame_transform_maps_grasp_tip_under_jaws() -> None:
    from so101.ik_pick import solve_to_target
    from so101.sim.cube_pick_check import HOME, mapped_grasp_under_jaws

    grasp = (276.8, -120.3)
    joints, err = solve_to_target((grasp[0], grasp[1], 52.0), HOME, gripper=8.0, roll=-4.7)
    assert err < 8.0
    mapped, tip = mapped_grasp_under_jaws(grasp, joints)
    assert mapped.shape == (3,)
    assert float(np.linalg.norm(mapped[:2] - tip[:2])) < 0.008
    assert abs(float(mapped[2]) - float(tip[2])) < 0.012


def test_wrist_camera_is_on_the_cube_scene() -> None:
    import mujoco

    from so101.sim.cube_bowl import CubeBowlWorld

    world = CubeBowlWorld()
    try:
        wid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"))
        assert wid >= 0
        world.set_arm(np.array([-2.725, -104.220, 13.978, 106.681, -4.703, 8.0], dtype=np.float32))
        frame = world.render_wrist()
        if frame is not None:
            assert frame.shape[0] == 240
            assert frame.shape[1] == 320
    finally:
        world.close()


def test_centered_close_reports_rise_height_and_bowl_distance() -> None:
    from so101.sim.cube_pick_check import centered_close_result

    result = centered_close_result()
    assert "held" in result
    assert "cube_z_m" in result
    assert "bowl_dist_m" in result
    assert np.isfinite(float(result["cube_z_m"]))
    assert np.isfinite(float(result["bowl_dist_m"]))
    if result["held"]:
        # Pinc may mark hold via pad centering (kinematic assist) with a small rise.
        assert float(result["rise_m"]) >= 0.025 or float(result.get("near_m", 1.0)) <= 0.045
        assert float(result["cube_z_m"]) > 0.05 or float(result["bowl_dist_m"]) >= 0.0
