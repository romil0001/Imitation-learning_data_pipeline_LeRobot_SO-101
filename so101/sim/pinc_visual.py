"""Visual-only PincOpen gripper meshes on SO-101 (control stays LeRobot jaw degrees).

Meshes from CNURobotics/pinc_open_driver (Pollen PincOpen). Collision / actuators
remain the Menagerie SO-101 jaw; these geoms are contype=0 render-only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from so101.sim.follower import DEFAULT_HUB_PATH

# mm→m (same as pinc_open_driver URDF mesh_scale).
_PINC_SCALE = np.array([0.001, 0.001, 0.001], dtype=np.float64)

# Orange PLA to match demos / recolored arm.
_PINC_ORANGE = np.array([0.95, 0.45, 0.12, 1.0], dtype=np.float64)
_PINC_TIP = np.array([0.15, 0.15, 0.15, 1.0], dtype=np.float64)

# Visual meshes (simple STL where available).
_MESHES = (
    ("pinc_palm", "gripper_hand_w_motor_simple.stl"),
    ("pinc_left_finger", "gripper_left_finger_simple.stl"),
    ("pinc_right_finger", "gripper_right_finger_simple.stl"),
)

# Hide these Menagerie visual mesh names (keep collision boxes/spheres).
_HIDE_VISUAL_MESHES = {
    "wrist_roll_follower_so101_v1",
    "wrist_roll_follower_so101_gripper_part0_v1",
    "moving_jaw_so101_v1",
    "moving_jaw_so101_gripper_part0_v1",
    "moving_jaw_so101_gripper_part1_v1",
}


def pinc_mesh_dir(root: Path | None = None) -> Path:
    from so101.config import project_root

    base = Path(root) if root is not None else project_root()
    return base / "assets" / "sim" / "bag_clip_bowl" / "meshes" / "pinc"


def _hub_build_model(hub_path: str = DEFAULT_HUB_PATH):
    from lerobot.envs.utils import _download_hub_file, _import_hub_module

    repo_id, _revision, local_file, _ = _download_hub_file(hub_path, True, None)
    mod = _import_hub_module(local_file, repo_id)
    return Path(mod.repo_root()), mod.build_model, mod


def _hide_so101_jaw_visuals(arm_spec: Any) -> None:
    import mujoco

    for body_name in ("gripper", "moving_jaw_so101_v1"):
        try:
            body = arm_spec.body(body_name)
        except Exception:  # noqa: BLE001
            continue
        for geom in body.geoms:
            if geom.type != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            if (geom.meshname or "") in _HIDE_VISUAL_MESHES:
                rgba = np.asarray(geom.rgba, dtype=np.float64).copy()
                rgba[3] = 0.0
                geom.rgba = rgba
                geom.group = 3  # skip default free camera visuals if grouped


def _add_pinc_meshes(arm_spec: Any, mesh_dir: Path) -> None:
    import mujoco

    mesh_dir = Path(mesh_dir)
    if not mesh_dir.is_dir():
        print(f"[sim] PincOpen meshes missing at {mesh_dir} — keeping SO-101 jaw visuals", flush=True)
        return

    # Absolute paths — do not change arm_spec.meshdir (Menagerie STLs live there).
    for name, fname in _MESHES:
        path = (mesh_dir / fname).resolve()
        if not path.is_file():
            print(f"[sim] skip missing Pinc mesh {path}", flush=True)
            continue
        mesh = arm_spec.add_mesh()
        mesh.name = name
        mesh.file = str(path)
        mesh.scale = _PINC_SCALE.copy()

    # Palm on gripper body — oriented toward fingertip (−Z in Menagerie gripper frame).
    # Quat rotates Pinc +X “forward” into SO-101 −Z tip direction (≈90° about Y).
    try:
        gripper = arm_spec.body("gripper")
    except Exception as exc:  # noqa: BLE001
        print(f"[sim] no gripper body for Pinc visuals: {exc}", flush=True)
        return

    def _visual(body: Any, meshname: str, pos: list[float], quat: list[float], rgba: np.ndarray) -> None:
        import mujoco as mj

        g = body.add_geom()
        g.name = f"visual_{meshname}"
        g.type = mj.mjtGeom.mjGEOM_MESH
        g.meshname = meshname
        g.pos = np.asarray(pos, dtype=np.float64)
        g.quat = np.asarray(quat, dtype=np.float64)
        g.contype = 0
        g.conaffinity = 0
        g.group = 2
        g.rgba = rgba.copy()

    # Palm shell (simple hand mesh).
    if any(m.name == "pinc_palm" for m in arm_spec.meshes):
        _visual(
            gripper,
            "pinc_palm",
            pos=[0.0, 0.0, -0.02],
            quat=[0.7071, 0.0, 0.7071, 0.0],  # +X → −Z
            rgba=_PINC_ORANGE,
        )

    # Fixed finger (Pinc left) on gripper / fixed jaw side.
    if any(m.name == "pinc_left_finger" for m in arm_spec.meshes):
        _visual(
            gripper,
            "pinc_left_finger",
            pos=[0.0, 0.018, -0.07],
            quat=[0.7071, 0.0, 0.7071, 0.0],
            rgba=_PINC_TIP,
        )

    # Moving finger (Pinc right) rides SO-101 moving jaw → opens/closes with control.
    try:
        moving = arm_spec.body("moving_jaw_so101_v1")
    except Exception:  # noqa: BLE001
        moving = None
    if moving is not None and any(m.name == "pinc_right_finger" for m in arm_spec.meshes):
        _visual(
            moving,
            "pinc_right_finger",
            pos=[0.0, -0.01, 0.02],
            quat=[0.7071, 0.0, 0.7071, 0.0],
            rgba=_PINC_TIP,
        )

    print("[sim] PincOpen visual meshes attached (SO-101 jaw control unchanged)", flush=True)


def build_model_with_pinc_visuals(
    scene: Path,
    *,
    hub_path: str = DEFAULT_HUB_PATH,
    project_root: Path | None = None,
) -> Any:
    """Compile scene + Menagerie arm with PincOpen render meshes on the EE."""
    import xml.etree.ElementTree as ET  # nosec B405

    import mujoco

    hub_root, _hub_build, mod = _hub_build_model(hub_path)
    scene = Path(scene)
    mesh_dir = pinc_mesh_dir(project_root)

    spec = mujoco.MjSpec.from_file(str(scene))
    arm = mujoco.MjSpec.from_file(str(hub_root / "robotstudio_so101" / "so101.xml"))

    # Match HubEnv turquoise then our orange recolor path still runs after compile.
    arm_color = getattr(mod, "ARM_COLOR", (0.30, 0.62, 0.68))
    for material in arm.materials:
        if not material.name.startswith("sts3215"):
            material.rgba = [*arm_color, 1.0]

    _hide_so101_jaw_visuals(arm)
    _add_pinc_meshes(arm, mesh_dir)
    from so101.sim.camera_layout import attach_base_camera

    attach_base_camera(arm)

    mount = getattr(mod, "MOUNT_SITE", "so101_mount")
    if ET.parse(scene).getroot().find("option") is None:  # nosec B314
        for name in dir(arm.option):
            if not name.startswith("_"):
                setattr(spec.option, name, getattr(arm.option, name))
    if spec.site(mount) is not None:
        spec.attach(arm, site=mount, prefix="")
    else:
        spec.attach(arm, frame=spec.worldbody.add_frame(), prefix="")
    return spec.compile()
