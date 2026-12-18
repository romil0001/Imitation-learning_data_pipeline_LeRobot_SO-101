"""Real-to-Sim Step 2: MuJoCo SO-101 twin and dynamic object spawner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from so101.dataset.schema import JOINT_NAMES
from so101.kinematics import ee_xyz_mm
from so101.sim.cube_bowl import (
    GRIPPER_CLOSE_CMD,
    GRIPPER_OPEN_CMD,
    arm_xml_path,
    joints_to_ctrl,
)

ObjectShape = Literal["box", "cylinder"]


def cam_to_base_xyz(point_cam_m: np.ndarray, t_base_cam: np.ndarray) -> np.ndarray:
    """Transform a 3D point from camera frame (m) to robot base frame (m) via 4x4 SE(3)."""
    p = np.asarray(point_cam_m, dtype=np.float64).reshape(3)
    t = np.asarray(t_base_cam, dtype=np.float64).reshape(4, 4)
    hom = np.array([p[0], p[1], p[2], 1.0], dtype=np.float64)
    return (t @ hom)[:3]


def verify_extrinsics(
    qpos_deg: np.ndarray,
    obs_point_cam_m: np.ndarray,
    t_base_cam: np.ndarray,
) -> float:
    """Return Euclidean residual (m) between FK EE position and transformed D405 point."""
    fk_m = np.asarray(ee_xyz_mm(qpos_deg), dtype=np.float64) / 1000.0
    obs_base_m = cam_to_base_xyz(obs_point_cam_m, t_base_cam)
    return float(np.linalg.norm(fk_m - obs_base_m))


@dataclass
class SpawnedObjectSpec:
    """Specification of a reconstructed object spawned into MuJoCo."""

    extent_whd: tuple[float, float, float]
    pose_xyz: tuple[float, float, float]
    yaw_rad: float = 0.0
    friction: float = 1.0
    mass: float = 0.05
    shape: ObjectShape = "box"
    rgba: tuple[float, float, float, float] = (0.2, 0.65, 0.9, 1.0)


class Real2SimEnv:
    """Dynamic MuJoCo SO-101 twin that spawns reconstructed objects from 3D bboxes."""

    def __init__(self, *, timestep: float = 0.004) -> None:
        self.timestep = float(timestep)
        self.model: Any | None = None
        self.data: Any | None = None
        self.qadr: np.ndarray | None = None
        self.actuators: np.ndarray | None = None
        self.lo: np.ndarray | None = None
        self.hi: np.ndarray | None = None
        self.obj_body_id: int = -1
        self.obj_geom_id: int = -1
        self.obj_qadr: int = -1
        self.last_spec: SpawnedObjectSpec | None = None

    def spawn_object_from_bbox(
        self,
        extent_whd: np.ndarray | tuple[float, float, float],
        pose_xyz: np.ndarray | tuple[float, float, float],
        *,
        yaw_rad: float = 0.0,
        friction: float = 1.0,
        mass: float = 0.05,
        shape: ObjectShape = "box",
        rgba: tuple[float, float, float, float] = (0.2, 0.65, 0.9, 1.0),
    ) -> Any:
        """Build & compile an MjSpec containing the SO-101 arm and the target object."""
        import mujoco

        ext = tuple(float(v) for v in np.asarray(extent_whd, dtype=np.float64).reshape(3))
        pos = tuple(float(v) for v in np.asarray(pose_xyz, dtype=np.float64).reshape(3))
        spec_obj = SpawnedObjectSpec(
            extent_whd=ext,
            pose_xyz=pos,
            yaw_rad=float(yaw_rad),
            friction=float(friction),
            mass=float(mass),
            shape=shape,
            rgba=rgba,
        )
        self.last_spec = spec_obj

        spec = mujoco.MjSpec()
        spec.option.timestep = self.timestep
        spec.option.gravity = [0.0, 0.0, -9.81]

        # Tabletop plane at z = 0
        floor = spec.worldbody.add_geom()
        floor.name = "table_plane"
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.size = [1.0, 1.0, 0.01]
        floor.rgba = [0.85, 0.85, 0.85, 1.0]
        floor.friction = [1.0, 0.02, 0.005]

        # Mount SO-101 arm at origin
        mount = spec.worldbody.add_site()
        mount.name = "so101_mount"
        mount.pos = [0.0, 0.0, 0.0]
        arm = mujoco.MjSpec.from_file(str(arm_xml_path()))
        spec.attach(arm, site="so101_mount", prefix="")

        # Spawn target object with freejoint
        half = [max(0.005, 0.5 * v) for v in ext]
        obj_body = spec.worldbody.add_body()
        obj_body.name = "target_object"
        # Ensure object sits above table
        z_center = max(pos[2], half[2] + 0.001)
        obj_body.pos = [pos[0], pos[1], z_center]
        half_yaw = 0.5 * float(yaw_rad)
        obj_body.quat = [np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)]
        obj_body.add_freejoint(name="target_freejoint")

        geom = obj_body.add_geom()
        geom.name = "target_geom"
        if shape == "cylinder":
            geom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            geom.size = [max(half[0], half[1]), half[2], 0.0]
        else:
            geom.type = mujoco.mjtGeom.mjGEOM_BOX
            geom.size = half
        geom.mass = float(max(0.005, mass))
        geom.rgba = list(rgba)
        geom.friction = [float(friction), 0.05, 0.01]
        geom.condim = 4

        model = spec.compile()
        for i in range(model.ngeom):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
            if "jaw" in name:
                model.geom_friction[i] = np.array([float(friction), 0.08, 0.01], dtype=np.float64)
                model.geom_condim[i] = 4

        self.model = model
        self.data = mujoco.MjData(model)
        self.qadr = np.array([model.joint(name).qposadr[0] for name in JOINT_NAMES], dtype=np.int32)
        self.actuators = np.array([model.actuator(name).id for name in JOINT_NAMES], dtype=np.int32)
        self.lo, self.hi = model.actuator_ctrlrange[self.actuators].T.copy()
        self.obj_body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_object"))
        self.obj_geom_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "target_geom"))
        self.obj_qadr = int(model.jnt_qposadr[model.body_jntadr[self.obj_body_id]])
        mujoco.mj_forward(model, self.data)
        return model

    def set_arm(self, qpos_deg: np.ndarray) -> None:
        """Set arm joint positions & controls immediately (LeRobot degrees)."""
        if self.model is None or self.data is None or self.qadr is None:
            raise RuntimeError("Call spawn_object_from_bbox() before set_arm()")
        import mujoco

        ctrl = joints_to_ctrl(qpos_deg, self.lo, self.hi)
        self.data.qpos[self.qadr] = ctrl
        self.data.ctrl[self.actuators] = ctrl
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def step_to(self, qpos_deg: np.ndarray, n_steps: int = 80) -> float:
        """Step physics toward ``qpos_deg`` and return peak contact force (N) on target_geom."""
        if self.model is None or self.data is None or self.actuators is None:
            raise RuntimeError("Call spawn_object_from_bbox() before step_to()")
        import mujoco

        target = joints_to_ctrl(qpos_deg, self.lo, self.hi)
        start = np.asarray(self.data.ctrl[self.actuators], dtype=np.float64).copy()
        steps = max(1, int(n_steps))
        peak_force = 0.0
        c_force = np.zeros(6, dtype=np.float64)
        for i in range(1, steps + 1):
            alpha = i / steps
            self.data.ctrl[self.actuators] = (1.0 - alpha) * start + alpha * target
            mujoco.mj_step(self.model, self.data)
            for c_idx in range(int(self.data.ncon)):
                con = self.data.contact[c_idx]
                if con.geom1 == self.obj_geom_id or con.geom2 == self.obj_geom_id:
                    mujoco.mj_contactForce(self.model, self.data, c_idx, c_force)
                    f_mag = float(np.linalg.norm(c_force[:3]))
                    if f_mag > peak_force:
                        peak_force = f_mag
        return peak_force

    def object_pos(self) -> np.ndarray:
        """Return current (3,) world position of the spawned object (m)."""
        if self.data is None or self.obj_qadr < 0:
            raise RuntimeError("Object not spawned")
        return np.asarray(self.data.qpos[self.obj_qadr : self.obj_qadr + 3], dtype=np.float64).copy()

    def jaw_center(self) -> np.ndarray:
        """Return (3,) world position (m) of the MuJoCo jaw fingertip midpoint."""
        if self.model is None or self.data is None:
            raise RuntimeError("Model not compiled")
        import mujoco

        fixed: list[np.ndarray] = []
        moving: list[np.ndarray] = []
        for gid in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if name.startswith("fixed_jaw_sph_tip"):
                fixed.append(np.asarray(self.data.geom_xpos[gid], dtype=np.float64).copy())
            elif name.startswith("moving_jaw_sph_tip"):
                moving.append(np.asarray(self.data.geom_xpos[gid], dtype=np.float64).copy())
        if fixed and moving:
            return 0.5 * (np.mean(fixed, axis=0) + np.mean(moving, axis=0))
        return np.zeros(3, dtype=np.float64)

    def gripper_limits(self) -> tuple[float, float]:
        return float(GRIPPER_OPEN_CMD), float(GRIPPER_CLOSE_CMD)
