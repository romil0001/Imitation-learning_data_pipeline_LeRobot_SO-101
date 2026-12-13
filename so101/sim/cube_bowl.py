"""MuJoCo cube-and-bowl scene for checking an SO-101 cube grasp."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from so101.config import project_root
from so101.dataset.schema import JOINT_NAMES

ARM_SNAPSHOT = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--lerobot--so101-tabletop-mujoco"
    / "snapshots"
    / "4684f500b94d07194f2c860314c4e27cb9349e8c"
    / "robotstudio_so101"
    / "so101.xml"
)

CUBE_BODY = "cube"
BOWL_BODY = "bowl"
CUBE_HALF_M = 0.0285
BOWL_INNER_RADIUS_M = 0.060
TABLE_Z_M = 0.0

# Same wrist-roll offset used by the bag-clip MuJoCo scene.
_JOINT_OFFSET_DEG = np.array([0.0, 0.0, 0.0, 0.0, -90.0, 0.0], dtype=np.float64)

GRIPPER_OPEN_CMD = 8.0
GRIPPER_CLOSE_CMD = 78.0
# Higher Menagerie gripper angle opens the jaws. Closed stays slightly open
# so the jaws press the cube instead of passing through it.
GRIPPER_OPEN_RAD = 1.15
GRIPPER_CLOSE_RAD = 0.18


def arm_xml_path() -> Path:
    """Return the cached SO-101 MJCF, or raise if the arm assets are missing."""
    if ARM_SNAPSHOT.is_file():
        return ARM_SNAPSHOT
    raise FileNotFoundError(f"SO-101 MuJoCo arm assets missing: {ARM_SNAPSHOT}")


def scene_xml_path() -> Path:
    return project_root() / "assets" / "sim" / "cube_bowl" / "so101_cube_bowl.xml"


def gripper_command_to_rad(command: float) -> float:
    """Map a live gripper command onto the Menagerie jaw angle."""
    alpha = (float(command) - GRIPPER_OPEN_CMD) / (GRIPPER_CLOSE_CMD - GRIPPER_OPEN_CMD)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return float((1.0 - alpha) * GRIPPER_OPEN_RAD + alpha * GRIPPER_CLOSE_RAD)


def joints_to_ctrl(values: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """LeRobot degrees and live gripper command to MuJoCo actuator controls."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)[:6].copy()
    ctrl = np.zeros(6, dtype=np.float64)
    arm = v[:5] + _JOINT_OFFSET_DEG[:5]
    ctrl[:5] = np.deg2rad(arm)
    ctrl[5] = gripper_command_to_rad(float(v[5]))
    return np.clip(ctrl, lo, hi)


def build_cube_bowl_model() -> Any:
    """Compile the cube-and-bowl scene with the cached SO-101 arm."""
    import mujoco

    scene = scene_xml_path()
    if not scene.is_file():
        raise FileNotFoundError(f"cube scene missing: {scene}")
    spec = mujoco.MjSpec.from_file(str(scene))
    arm = mujoco.MjSpec.from_file(str(arm_xml_path()))
    if spec.site("so101_mount") is not None:
        spec.attach(arm, site="so101_mount", prefix="")
    else:
        spec.attach(arm, frame=spec.worldbody.add_frame(), prefix="")
    model = spec.compile()
    # Jaw pads need enough friction to keep a 57 mm cube held.
    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if "jaw" in name or name == "cube_geom":
            model.geom_friction[i] = np.array([2.4, 0.08, 0.01], dtype=np.float64)
            model.geom_condim[i] = 4
    return model


class CubeBowlWorld:
    """Compiled cube scene with joint control and object placement."""

    def __init__(self, apply_saved_match: bool = True) -> None:
        import mujoco

        self.model = build_cube_bowl_model()
        self.data = mujoco.MjData(self.model)
        self.qadr = np.array(
            [self.model.joint(name).qposadr[0] for name in JOINT_NAMES],
            dtype=np.int32,
        )
        self.actuators = np.array(
            [self.model.actuator(name).id for name in JOINT_NAMES],
            dtype=np.int32,
        )
        self.lo, self.hi = self.model.actuator_ctrlrange[self.actuators].T.copy()
        self.cube_body = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, CUBE_BODY))
        self.bowl_body = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, BOWL_BODY))
        if self.cube_body < 0 or self.bowl_body < 0:
            raise ValueError("cube scene must define cube and bowl bodies")
        self.cube_qadr = int(self.model.jnt_qposadr[self.model.body_jntadr[self.cube_body]])
        self.cube_geom = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom"))
        self._renderer: Any | None = None
        self._apply_wrist_camera()
        if apply_saved_match:
            from so101.sim.view_match import apply_match

            apply_match(self)

    def _apply_wrist_camera(self) -> None:
        import mujoco

        wid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"))
        if wid < 0:
            return
        self.model.cam_fovy[wid] = 65.0
        quat = np.asarray(self.model.cam_quat[wid], dtype=np.float64).copy()
        pitch = float(np.deg2rad(-22.0))
        half = 0.5 * pitch
        qx = np.array([np.cos(half), np.sin(half), 0.0, 0.0], dtype=np.float64)
        w1, x1, y1, z1 = quat
        w2, x2, y2, z2 = qx
        quat = np.array(
            [
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ],
            dtype=np.float64,
        )
        quat /= max(float(np.linalg.norm(quat)), 1e-12)
        self.model.cam_quat[wid] = quat
        w, x, y, z = (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
        z_axis = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], dtype=np.float64)
        y_axis = np.array([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], dtype=np.float64)
        look = -z_axis
        norm = float(np.linalg.norm(look))
        if norm > 1e-8:
            look /= norm
        self.model.cam_pos[wid] = (
            np.asarray(self.model.cam_pos[wid], dtype=np.float64) + look * -0.08 + y_axis * 0.035
        )

    def set_arm(self, joints: np.ndarray) -> None:
        import mujoco

        ctrl = joints_to_ctrl(joints, self.lo, self.hi)
        self.data.qpos[self.qadr] = ctrl
        self.data.ctrl[self.actuators] = ctrl
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def jaw_midpoint(self) -> np.ndarray:
        import mujoco

        gid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "gripper"))
        jid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1"))
        if gid < 0 or jid < 0:
            raise RuntimeError("gripper bodies missing from the cube scene")
        return 0.5 * (
            np.asarray(self.data.xpos[gid], dtype=np.float64)
            + np.asarray(self.data.xpos[jid], dtype=np.float64)
        )

    def fingertip(self) -> np.ndarray:
        import mujoco

        sid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe"))
        if sid < 0:
            return self.jaw_midpoint()
        return np.asarray(self.data.site_xpos[sid], dtype=np.float64).copy()

    def set_cube(self, xyz: np.ndarray, yaw_deg: float = 0.0) -> None:
        import mujoco

        a = self.cube_qadr
        p = np.asarray(xyz, dtype=np.float64).reshape(3)
        self.data.qpos[a : a + 3] = p
        half = 0.5 * float(np.deg2rad(yaw_deg))
        self.data.qpos[a + 3 : a + 7] = [np.cos(half), 0.0, 0.0, np.sin(half)]
        dof = int(self.model.jnt_dofadr[self.model.body_jntadr[self.cube_body]])
        self.data.qvel[dof : dof + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def set_bowl_xy(self, xy: np.ndarray) -> None:
        import mujoco

        pos = np.asarray(xy, dtype=np.float64).reshape(2)
        self.model.body_pos[self.bowl_body][0] = float(pos[0])
        self.model.body_pos[self.bowl_body][1] = float(pos[1])
        mujoco.mj_forward(self.model, self.data)

    def cube_pos(self) -> np.ndarray:
        return np.asarray(self.data.xpos[self.cube_body], dtype=np.float64).copy()

    def bowl_pos(self) -> np.ndarray:
        return np.asarray(self.data.xpos[self.bowl_body], dtype=np.float64).copy()

    def step_toward(self, joints: np.ndarray, steps: int = 12) -> None:
        import mujoco

        target = joints_to_ctrl(joints, self.lo, self.hi)
        start = np.asarray(self.data.ctrl[self.actuators], dtype=np.float64).copy()
        steps = max(1, int(steps))
        for i in range(1, steps + 1):
            alpha = i / steps
            ctrl = (1.0 - alpha) * start + alpha * target
            self.data.ctrl[self.actuators] = ctrl
            for _ in range(8):
                mujoco.mj_step(self.model, self.data)

    def render_camera(self, camera: str) -> np.ndarray | None:
        import mujoco

        try:
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, 240, 320)
            self._renderer.update_scene(self.data, camera=camera)
            return np.asarray(self._renderer.render())
        except Exception:
            return None

    def render_overhead(self) -> np.ndarray | None:
        return self.render_camera("overhead")

    def render_wrist(self) -> np.ndarray | None:
        return self.render_camera("wrist_cam")

    def wrist_cube_pixels(self) -> int:
        """Count cube pixels in the wrist view. Returns -1 if rendering is unavailable."""
        import mujoco

        renderer = None
        try:
            renderer = mujoco.Renderer(self.model, 240, 320)
            renderer.enable_segmentation_rendering()
            renderer.update_scene(self.data, camera="wrist_cam")
            seg = np.asarray(renderer.render())
            if seg.ndim == 3:
                geom = seg[:, :, 0]
            else:
                geom = seg
            return int(np.count_nonzero(geom == self.cube_geom))
        except Exception:
            return -1
        finally:
            if renderer is not None:
                try:
                    renderer.close()
                except Exception:
                    pass

    def close(self) -> None:
        renderer = self._renderer
        self._renderer = None
        if renderer is not None:
            try:
                renderer.close()
            except Exception:
                pass
