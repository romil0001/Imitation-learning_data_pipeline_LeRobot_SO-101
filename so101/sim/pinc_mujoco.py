"""Attach vyeevani PincOpen MuJoCo EE (physics) onto Menagerie SO-101.

Replaces the stock jaw for control: LeRobot ``gripper`` % drives the Pinc
``left_proximal`` hinge; equality constraints mirror the parallel linkage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from so101.sim.follower import DEFAULT_HUB_PATH

# Orange PLA / dark tips (match demos).
_PINC_ORANGE = np.array([0.95, 0.45, 0.12, 1.0], dtype=np.float64)
_PINC_TIP = np.array([0.18, 0.18, 0.18, 1.0], dtype=np.float64)

# Attach pose: Pinc +X forward → SO-101 gripper −Z (tips). 90° about Y.
_ATTACH_POS = np.array([0.0, 0.0, -0.01], dtype=np.float64)
_ATTACH_QUAT = np.array([0.70710678, 0.0, 0.70710678, 0.0], dtype=np.float64)

# Proximal hinge limits from vyeevani eef.xml.
_PROX_LO = -0.77
_PROX_HI = 0.77

_MESH_FILES = (
    ("pinc_base", "base.stl"),
    ("pinc_left_proximal", "left-proximal.stl"),
    ("pinc_left_distal", "left-distal.stl"),
    ("pinc_right_proximal", "right-proximal.stl"),
    ("pinc_right_distal", "right-distal.stl"),
)


def pinc_mujoco_dir(root: Path | None = None) -> Path:
    from so101.config import project_root

    base = Path(root) if root is not None else project_root()
    return base / "assets" / "sim" / "bag_clip_bowl" / "pinc_mujoco"


def _hub_build_model(hub_path: str = DEFAULT_HUB_PATH):
    from lerobot.envs.utils import _download_hub_file, _import_hub_module

    repo_id, _revision, local_file, _ = _download_hub_file(hub_path, True, None)
    mod = _import_hub_module(local_file, repo_id)
    return Path(mod.repo_root()), mod


def _disable_so101_jaw(arm: Any) -> None:
    """Hide stock jaw visuals, zero collision, freeze SO-101 gripper joint."""
    import mujoco

    for body_name in ("gripper", "moving_jaw_so101_v1"):
        try:
            body = arm.body(body_name)
        except Exception:  # noqa: BLE001
            continue
        for geom in body.geoms:
            rgba = np.asarray(geom.rgba, dtype=np.float64).copy()
            rgba[3] = 0.0
            geom.rgba = rgba
            geom.contype = 0
            geom.conaffinity = 0
            geom.group = 3

    # Rename stock gripper joint/actuator so we can reuse the name ``gripper``.
    try:
        j = arm.joint("gripper")
        j.name = "gripper_so101_fixed"
        j.limited = True
        # Tiny non-empty range (MuJoCo rejects range[0]==range[1]).
        j.range = np.array([-1e-4, 1e-4], dtype=np.float64)
    except Exception:  # noqa: BLE001
        pass
    try:
        a = arm.actuator("gripper")
        a.name = "gripper_so101_unused"
        a.gainprm[0] = 0.0
        a.biasprm[:] = 0.0
        a.ctrllimited = True
        a.ctrlrange = np.array([-1e-4, 1e-4], dtype=np.float64)
    except Exception:  # noqa: BLE001
        pass


def _add_mesh_assets(arm: Any, mesh_dir: Path) -> list[str]:
    added: list[str] = []
    for name, fname in _MESH_FILES:
        path = (mesh_dir / "assets" / fname).resolve()
        if not path.is_file():
            print(f"[sim] missing Pinc MuJoCo mesh {path}", flush=True)
            continue
        mesh = arm.add_mesh()
        mesh.name = name
        mesh.file = str(path)
        # STLs already in metres in vyeevani export.
        mesh.scale = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        added.append(name)
    return added


def _set_inertial(body: Any, mass: float = 0.05) -> None:
    """Give the body a non-zero inertia (mesh density=0 visuals would leave mass 0)."""
    body.mass = float(mass)
    # Diagonal inertia for a small ~4cm cube proxy.
    i = max(1e-6, 0.4 * mass * (0.04**2))
    body.inertia = np.array([i, i, i], dtype=np.float64)


def _add_geom(
    body: Any,
    *,
    name: str,
    meshname: str,
    rgba: np.ndarray,
    collide: bool,
) -> None:
    import mujoco as mj

    g = body.add_geom()
    g.name = name
    g.type = mj.mjtGeom.mjGEOM_MESH
    g.meshname = meshname
    g.rgba = rgba.copy()
    if collide:
        g.contype = 1
        g.conaffinity = 1
        g.condim = 4
        g.friction = np.array([1.5, 0.005, 0.0001], dtype=np.float64)
        g.group = 3
    else:
        g.contype = 0
        g.conaffinity = 0
        g.group = 2
        g.density = 0.0


def _attach_pinc_ee(arm: Any, mesh_dir: Path) -> None:
    """Build parallel-finger tree under body ``gripper``; joint/actuator name ``gripper``."""
    import mujoco

    added = _add_mesh_assets(arm, mesh_dir)
    if len(added) < 5:
        raise FileNotFoundError(
            f"Pinc MuJoCo meshes incomplete under {mesh_dir / 'assets'} "
            f"(found {added}). Re-download from PincOpen PR #6."
        )

    try:
        gripper = arm.body("gripper")
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("SO-101 arm has no gripper body to attach Pinc EE") from exc

    # Palm / base (fixed to gripper frame).
    base = gripper.add_body()
    base.name = "pinc_base"
    base.pos = _ATTACH_POS.copy()
    base.quat = _ATTACH_QUAT.copy()
    _set_inertial(base, 0.12)
    _add_geom(base, name="pinc_base_visual", meshname="pinc_base", rgba=_PINC_ORANGE, collide=False)
    # Lightweight box collision on palm (mesh hulls are huge / convex).
    box = base.add_geom()
    box.name = "pinc_palm_collision"
    box.type = mujoco.mjtGeom.mjGEOM_BOX
    box.size = np.array([0.035, 0.03, 0.012], dtype=np.float64)
    box.pos = np.array([0.04, 0.0, 0.0], dtype=np.float64)
    box.contype = 1
    box.conaffinity = 1
    box.group = 3
    box.rgba = np.array([0.9, 0.5, 0.2, 0.0], dtype=np.float64)

    # Left proximal → distal (driven).
    left_p = base.add_body()
    left_p.name = "pinc_left_proximal"
    left_p.pos = np.array([0.053492, 0.0325, -0.005], dtype=np.float64)
    _set_inertial(left_p, 0.04)
    j_grip = left_p.add_joint()
    j_grip.name = "gripper"
    j_grip.type = mujoco.mjtJoint.mjJNT_HINGE
    j_grip.axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    j_grip.limited = True
    j_grip.range = np.array([_PROX_LO, _PROX_HI], dtype=np.float64)
    _add_geom(
        left_p,
        name="pinc_left_prox_visual",
        meshname="pinc_left_proximal",
        rgba=_PINC_ORANGE,
        collide=False,
    )

    left_d = left_p.add_body()
    left_d.name = "pinc_left_distal"
    left_d.pos = np.array([0.037848, 0.012944, -0.001], dtype=np.float64)
    _set_inertial(left_d, 0.02)
    j_ld = left_d.add_joint()
    j_ld.name = "pinc_left_distal"
    j_ld.type = mujoco.mjtJoint.mjJNT_HINGE
    j_ld.axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    _add_geom(
        left_d,
        name="pinc_left_dist_visual",
        meshname="pinc_left_distal",
        rgba=_PINC_TIP,
        collide=False,
    )
    tip_l = left_d.add_geom()
    tip_l.name = "pinc_left_pad"
    tip_l.type = mujoco.mjtGeom.mjGEOM_BOX
    tip_l.size = np.array([0.012, 0.006, 0.01], dtype=np.float64)
    tip_l.pos = np.array([0.025, 0.0, 0.0], dtype=np.float64)
    tip_l.contype = 1
    tip_l.conaffinity = 1
    tip_l.condim = 4
    tip_l.friction = np.array([1.8, 0.005, 0.0001], dtype=np.float64)
    tip_l.group = 3
    tip_l.rgba = np.array([0.1, 0.1, 0.1, 0.0], dtype=np.float64)

    # Right proximal → distal (mirrored via equality).
    right_p = base.add_body()
    right_p.name = "pinc_right_proximal"
    right_p.pos = np.array([0.053492, -0.0325, -0.005], dtype=np.float64)
    _set_inertial(right_p, 0.04)
    j_rp = right_p.add_joint()
    j_rp.name = "pinc_right_proximal"
    j_rp.type = mujoco.mjtJoint.mjJNT_HINGE
    j_rp.axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    _add_geom(
        right_p,
        name="pinc_right_prox_visual",
        meshname="pinc_right_proximal",
        rgba=_PINC_ORANGE,
        collide=False,
    )

    right_d = right_p.add_body()
    right_d.name = "pinc_right_distal"
    right_d.pos = np.array([0.037848, -0.012944, -0.001], dtype=np.float64)
    _set_inertial(right_d, 0.02)
    j_rd = right_d.add_joint()
    j_rd.name = "pinc_right_distal"
    j_rd.type = mujoco.mjtJoint.mjJNT_HINGE
    j_rd.axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    _add_geom(
        right_d,
        name="pinc_right_dist_visual",
        meshname="pinc_right_distal",
        rgba=_PINC_TIP,
        collide=False,
    )
    tip_r = right_d.add_geom()
    tip_r.name = "pinc_right_pad"
    tip_r.type = mujoco.mjtGeom.mjGEOM_BOX
    tip_r.size = np.array([0.012, 0.006, 0.01], dtype=np.float64)
    tip_r.pos = np.array([0.025, 0.0, 0.0], dtype=np.float64)
    tip_r.contype = 1
    tip_r.conaffinity = 1
    tip_r.condim = 4
    tip_r.friction = np.array([1.8, 0.005, 0.0001], dtype=np.float64)
    tip_r.group = 3
    tip_r.rgba = np.array([0.1, 0.1, 0.1, 0.0], dtype=np.float64)

    # Parallel linkage equalities (same as vyeevani eef.xml): q2 = -q1.
    poly = np.array([0.0, -1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    for n1, n2 in (
        ("gripper", "pinc_left_distal"),
        ("pinc_right_proximal", "pinc_right_distal"),
        ("gripper", "pinc_right_proximal"),
    ):
        eq = arm.add_equality()
        eq.type = mujoco.mjtEq.mjEQ_JOINT
        eq.name1 = n1
        eq.name2 = n2
        eq.data[:5] = poly

    # Position actuator reusing LeRobot name ``gripper``.
    act = arm.add_actuator()
    act.name = "gripper"
    act.set_to_position(kp=100.0, dampratio=1.0)
    act.trntype = mujoco.mjtTrn.mjTRN_JOINT
    act.target = "gripper"
    act.ctrllimited = True
    act.ctrlrange = np.array([_PROX_LO, _PROX_HI], dtype=np.float64)
    act.forcelimited = True
    act.forcerange = np.array([-2.0, 2.0], dtype=np.float64)

    # TCP site between fingertips for IK / grasp helpers.
    site = base.add_site()
    site.name = "pinc_tcp"
    site.pos = np.array([0.095, 0.0, 0.0], dtype=np.float64)
    site.size = np.array([0.005, 0.005, 0.005], dtype=np.float64)


def _nudge_wrist_cam_on_pinc(arm: Any) -> None:
    """Place wrist_cam on Pinc base looking along +X (after attach quat → world −Z tips)."""
    try:
        cam = arm.camera("wrist_cam")
    except Exception:  # noqa: BLE001
        # Camera may live on a child body — try body camera_mount via geoms; skip if absent.
        return
    # If camera is not under gripper, leave bag_clip_env FOV nudges to handle it.
    _ = cam


def build_model_with_pinc_mujoco(
    scene: Path,
    *,
    hub_path: str = DEFAULT_HUB_PATH,
    project_root: Path | None = None,
) -> Any:
    """Compile bag-clip scene + SO-101 with physical PincOpen EE."""
    import xml.etree.ElementTree as ET  # nosec B405

    import mujoco

    hub_root, mod = _hub_build_model(hub_path)
    scene = Path(scene)
    mesh_dir = pinc_mujoco_dir(project_root)
    if not (mesh_dir / "assets" / "base.stl").is_file():
        raise FileNotFoundError(f"Pinc MuJoCo assets missing under {mesh_dir}")

    spec = mujoco.MjSpec.from_file(str(scene))
    arm = mujoco.MjSpec.from_file(str(hub_root / "robotstudio_so101" / "so101.xml"))

    arm_color = getattr(mod, "ARM_COLOR", (0.30, 0.62, 0.68))
    for material in arm.materials:
        if not material.name.startswith("sts3215"):
            material.rgba = [*arm_color, 1.0]

    _disable_so101_jaw(arm)
    _attach_pinc_ee(arm, mesh_dir)
    _nudge_wrist_cam_on_pinc(arm)
    from so101.sim.camera_layout import attach_base_camera

    attach_base_camera(arm)

    mount = getattr(mod, "MOUNT_SITE", "so101_mount")
    if ET.parse(scene).getroot().find("option") is None:  # nosec B314
        for name in dir(arm.option):
            if not name.startswith("_"):
                setattr(spec.option, name, getattr(arm.option, name))
    # Harder contacts for thin fingertip pads.
    try:
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = 10.0
    except Exception:  # noqa: BLE001
        pass

    if spec.site(mount) is not None:
        spec.attach(arm, site=mount, prefix="")
    else:
        spec.attach(arm, frame=spec.worldbody.add_frame(), prefix="")

    model = spec.compile()
    print("[sim] PincOpen MuJoCo EE attached (parallel fingers + gripper actuator)", flush=True)
    return model
