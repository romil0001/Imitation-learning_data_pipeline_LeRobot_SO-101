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
_PROX_LO = -0.90
_PROX_HI = -0.10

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
    tip_l.size = np.array([0.014, 0.006, 0.015], dtype=np.float64)
    tip_l.pos = np.array([0.022, -0.0065, 0.0], dtype=np.float64)
    tip_l.contype = 1
    tip_l.conaffinity = 1
    tip_l.condim = 6
    tip_l.friction = np.array([4.5, 0.25, 0.05], dtype=np.float64)
    tip_l.solref = np.array([0.006, 1.0], dtype=np.float64)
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
    tip_r.size = np.array([0.014, 0.006, 0.015], dtype=np.float64)
    tip_r.pos = np.array([0.022, 0.0065, 0.0], dtype=np.float64)
    tip_r.contype = 1
    tip_r.conaffinity = 1
    tip_r.condim = 6
    tip_r.friction = np.array([4.5, 0.25, 0.05], dtype=np.float64)
    tip_r.solref = np.array([0.006, 1.0], dtype=np.float64)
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
    act.set_to_position(kp=250.0, dampratio=1.0)
    act.trntype = mujoco.mjtTrn.mjTRN_JOINT
    act.target = "gripper"
    act.ctrllimited = True
    act.ctrlrange = np.array([_PROX_LO, _PROX_HI], dtype=np.float64)
    act.forcelimited = True
    act.forcerange = np.array([-8.0, 8.0], dtype=np.float64)

    # TCP site between fingertips for IK / grasp helpers (hidden from cameras).
    site = base.add_site()
    site.name = "pinc_tcp"
    site.pos = np.array([0.095, 0.0, 0.0], dtype=np.float64)
    site.size = np.array([0.005, 0.005, 0.005], dtype=np.float64)
    site.rgba = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    for b1 in ("upper_arm", "lower_arm"):
        for b2 in ("pinc_base", "pinc_left_distal", "pinc_right_distal"):
            ex = arm.add_exclude()
            ex.bodyname1 = b1
            ex.bodyname2 = b2


# D405-over-Pinc wrist framing, fit pixel-to-pixel against live rest/hover wrist
# (outputs/ik_pick/view_train/rest_wrist.jpg and hover_cube_wrist.jpg).
# Mounted on top of the back servo on pinc_base; palm stays below bottom edge.
_PINC_WRIST_POS = np.array([0.010, 0.005, 0.080], dtype=np.float64)
_PINC_WRIST_QUAT = np.array([0.577664, 0.415522, -0.374369, -0.594553], dtype=np.float64)
_PINC_WRIST_FOVY_DEG = 58.0


def _nudge_wrist_cam_on_pinc(arm: Any) -> None:
    """Remount wrist_cam on ``pinc_base`` over the back servo (D405 mount).

    Removes the stock Menagerie ``camera_mount`` side bracket/lens geoms and adds
    a silver D405 body on top of ``pinc_base`` over the back servo.
    """
    import mujoco

    try:
        cm = arm.body("camera_mount")
        for g in cm.geoms:
            rgba = np.asarray(g.rgba, dtype=np.float64).copy()
            rgba[3] = 0.0
            g.rgba = rgba
            g.contype = 0
            g.conaffinity = 0
            g.group = 3
    except Exception:  # noqa: BLE001
        pass
    try:
        old = arm.camera("wrist_cam")
    except Exception:  # noqa: BLE001
        return
    try:
        base = arm.body("pinc_base")
    except Exception:  # noqa: BLE001
        return
    old.name = "wrist_cam_stock_unused"
    riser = base.add_geom()
    riser.name = "pinc_d405_bracket"
    riser.type = mujoco.mjtGeom.mjGEOM_BOX
    riser.size = np.array([0.005, 0.011, 0.026], dtype=np.float64)
    riser.pos = np.array([0.000, 0.0, 0.056], dtype=np.float64)
    riser.quat = np.array([0.991, 0.0, 0.131, 0.0], dtype=np.float64)
    riser.rgba = _PINC_ORANGE.copy()
    riser.contype = 0
    riser.conaffinity = 0
    riser.group = 2
    d405 = base.add_geom()
    d405.name = "pinc_d405_body"
    d405.type = mujoco.mjtGeom.mjGEOM_BOX
    d405.size = np.array([0.010, 0.021, 0.016], dtype=np.float64)
    d405.pos = np.array([-0.002, 0.0, 0.090], dtype=np.float64)
    d405.quat = np.array([0.979046, 0.0, 0.203642, 0.0], dtype=np.float64)
    d405.rgba = np.array([0.78, 0.80, 0.82, 1.0], dtype=np.float64)
    d405.contype = 0
    d405.conaffinity = 0
    d405.group = 2
    cam = base.add_camera()
    cam.name = "wrist_cam"
    cam.pos = _PINC_WRIST_POS.copy()
    cam.quat = _PINC_WRIST_QUAT.copy()
    cam.fovy = float(_PINC_WRIST_FOVY_DEG)
    print(
        f"[sim] wrist_cam remounted on pinc_base (dataset pixel match, fovy={_PINC_WRIST_FOVY_DEG})",
        flush=True,
    )


# Shoulder-mounted base camera: shoulder has world quat (0,0,-1,0) -> +X_world=-X_sh, +Y_world=+Y_sh, +Z_world=-Z_sh.
_SHOULDER_BASE_POS = np.array([-0.084, 0.0135, 0.023], dtype=np.float64)
_SHOULDER_BASE_QUAT: np.ndarray | None = np.array([-0.484179, 0.501866, -0.51955, 0.49373], dtype=np.float64)
_SHOULDER_BASE_FOVY_DEG = 56.5


def _attach_shoulder_base_cam(arm: Any) -> None:
    """Attach the front/base camera and its silver D405 housing onto ``shoulder``."""
    import mujoco

    try:
        sh = arm.body("shoulder")
    except Exception:  # noqa: BLE001
        return
    sh_brk = sh.add_geom()
    sh_brk.name = "shoulder_d405_bracket"
    sh_brk.type = mujoco.mjtGeom.mjGEOM_BOX
    sh_brk.size = np.array([0.010, 0.012, 0.004], dtype=np.float64)
    sh_brk.pos = np.array([-0.048, 0.000, 0.018], dtype=np.float64)
    sh_brk.rgba = _PINC_ORANGE.copy()
    sh_brk.contype = 0
    sh_brk.conaffinity = 0
    sh_brk.group = 2
    sh_cam = sh.add_geom()
    sh_cam.name = "shoulder_d405_body"
    sh_cam.type = mujoco.mjtGeom.mjGEOM_BOX
    sh_cam.size = np.array([0.008, 0.020, 0.012], dtype=np.float64)
    sh_cam.pos = np.array([-0.062, 0.000, 0.014], dtype=np.float64)
    sh_cam.rgba = np.array([0.78, 0.80, 0.82, 1.0], dtype=np.float64)
    sh_cam.contype = 0
    sh_cam.conaffinity = 0
    sh_cam.group = 2
    R = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, R.ravel())
    cam = sh.add_camera()
    cam.name = "base"
    cam.pos = _SHOULDER_BASE_POS.copy()
    cam.quat = _SHOULDER_BASE_QUAT.copy() if _SHOULDER_BASE_QUAT is not None else q
    cam.fovy = float(_SHOULDER_BASE_FOVY_DEG)


def _widen_wrist_flex_range(arm: Any, rad_limit: float = 2.80) -> None:
    """Expand wrist_flex limits so REST_Q + real homing offset never clips."""
    lim = np.array([-float(rad_limit), float(rad_limit)], dtype=np.float64)
    try:
        j = arm.joint("wrist_flex")
        j.limited = True
        j.range = lim.copy()
    except Exception:  # noqa: BLE001
        pass
    try:
        a = arm.actuator("wrist_flex")
        a.ctrllimited = True
        a.ctrlrange = lim.copy()
    except Exception:  # noqa: BLE001
        pass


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
    _widen_wrist_flex_range(arm)
    _attach_pinc_ee(arm, mesh_dir)
    _nudge_wrist_cam_on_pinc(arm)
    _attach_shoulder_base_cam(arm)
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
