"""MuJoCo cube-and-bowl scene for checking an SO-101 cube grasp."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from so101.config import project_root
from so101.dataset.schema import JOINT_NAMES
from so101.sim.follower import DEFAULT_HUB_PATH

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
CUBE_HALF_M = 0.015
BOWL_INNER_RADIUS_M = 0.050
TABLE_Z_M = 0.0
# Ceramic bowl rim height (12 cm dia x 6 cm tall).
DEFAULT_BOWL_RIM_HEIGHT_M = 0.060

# Wrist-roll offset for the cube scene. The bag-clip scene needs -90 deg, but
# the live cube pick runs at roll ~ -4.7 with the jaws horizontal, so the sim
# must not add a quarter turn here.
_JOINT_OFFSET_DEG = np.array([-1.74, -0.2, -1.2, 47.6, -2.33, 0.0], dtype=np.float64)

# Gravity-torque horizontal sag delta on (lift, elbow, wrist_flex) relative to
# zero-torque vertical straight-up (IMG_8796 / straight_up.json):
#   c = cos(deg2rad(lift + elbow - 13.4)) -> 0 at vertical straight-up, ~1 in horizontal workspace.
_JOINT_SAG_DELTA_DEG = np.array([0.0, 1.4, 10.6, 8.5, 0.0, 0.0], dtype=np.float64)
_SAG_ZERO_SUM_DEG = 13.4


def effective_joint_offset_deg(q_live_deg: np.ndarray) -> np.ndarray:
    """Return per-joint live->sim degree offset including forearm gravity sag."""
    q = np.asarray(q_live_deg, dtype=np.float64).reshape(-1)
    c = float(np.cos(np.deg2rad(float(q[1]) + float(q[2]) - _SAG_ZERO_SUM_DEG)))
    return _JOINT_OFFSET_DEG[:5] - (1.0 - c) * _JOINT_SAG_DELTA_DEG[:5]


def sim_arm_to_live_deg(q_sim_deg: np.ndarray) -> np.ndarray:
    """Fixed-point inverse of q_sim = q_live + effective_joint_offset_deg(q_live)."""
    q_sim = np.asarray(q_sim_deg, dtype=np.float64).reshape(-1)[:5]
    q_live = q_sim - _JOINT_OFFSET_DEG[:5]
    for _ in range(6):
        q_live = q_sim - effective_joint_offset_deg(q_live)
    return q_live

GRIPPER_OPEN_CMD = 8.0
GRIPPER_CLOSE_CMD = 78.0
# Physical closed-jaw encoder % measured with pads touching in straight_up calibration.
_PINC_CLOSED_CMD = 57.0
# Stock Menagerie jaw (fallback when Pinc is off).
GRIPPER_OPEN_RAD = 1.15
GRIPPER_CLOSE_RAD = 0.18
# Pinc proximal hinge: higher q = wider tip gap. Live high % = closed → invert.
_PINC_GRIPPER_INVERT = True


def arm_xml_path() -> Path:
    """Return the cached SO-101 MJCF, or raise if the arm assets are missing."""
    if ARM_SNAPSHOT.is_file():
        return ARM_SNAPSHOT
    raise FileNotFoundError(f"SO-101 MuJoCo arm assets missing: {ARM_SNAPSHOT}")


def scene_xml_path() -> Path:
    return project_root() / "assets" / "sim" / "cube_bowl" / "so101_cube_bowl.xml"


def gripper_command_to_rad(command: float) -> float:
    """Map a live gripper command onto the Menagerie jaw angle (stock jaw only)."""
    alpha = (float(command) - GRIPPER_OPEN_CMD) / (GRIPPER_CLOSE_CMD - GRIPPER_OPEN_CMD)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return float((1.0 - alpha) * GRIPPER_OPEN_RAD + alpha * GRIPPER_CLOSE_RAD)


def joints_to_ctrl(
    values: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    pinc: bool = True,
) -> np.ndarray:
    """LeRobot degrees and live gripper command to MuJoCo actuator controls."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)[:6].copy()
    ctrl = np.zeros(6, dtype=np.float64)
    arm = v[:5] + effective_joint_offset_deg(v)
    ctrl[:5] = np.deg2rad(arm)
    g = float(v[5])
    if pinc:
        g_frac = float(np.clip(g / _PINC_CLOSED_CMD, 0.0, 1.0))
        if not _PINC_GRIPPER_INVERT:
            g_frac = 1.0 - g_frac
        ctrl[5] = float(hi[5]) - g_frac * (float(hi[5]) - float(lo[5]))
    else:
        ctrl[5] = gripper_command_to_rad(g)
    return np.clip(ctrl, lo, hi)


def build_cube_bowl_model(*, pinc_mujoco: bool = True) -> Any:
    """Compile the cube-and-bowl scene with SO-101 (+ optional PincOpen EE)."""
    import mujoco

    scene = scene_xml_path()
    if not scene.is_file():
        raise FileNotFoundError(f"cube scene missing: {scene}")
    if pinc_mujoco:
        from so101.sim.pinc_mujoco import build_model_with_pinc_mujoco

        model = build_model_with_pinc_mujoco(
            scene,
            hub_path=DEFAULT_HUB_PATH,
            project_root=project_root(),
        )
    else:
        spec = mujoco.MjSpec.from_file(str(scene))
        arm = mujoco.MjSpec.from_file(str(arm_xml_path()))
        if spec.site("so101_mount") is not None:
            spec.attach(arm, site="so101_mount", prefix="")
        else:
            spec.attach(arm, frame=spec.worldbody.add_frame(), prefix="")
        model = spec.compile()
    # Finger pads / cube need enough friction to keep a 57 mm cube held.
    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if (
            "jaw" in name
            or "pinc_" in name and ("pad" in name or "collision" in name)
            or name == "cube_geom"
        ):
            model.geom_friction[i] = np.array([4.0, 0.25, 0.05], dtype=np.float64)
            model.geom_condim[i] = 6
    # Match real orange 3D-printed SO-101 arm links (keep motors dark).
    for i in range(model.nmat):
        mname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, i) or ""
        if "so101" in mname and "sts3215" not in mname:
            model.mat_rgba[i] = np.array([0.92, 0.45, 0.22, 1.0], dtype=np.float32)
    return model


class CubeBowlWorld:
    """Compiled cube scene with joint control and object placement."""

    def __init__(
        self,
        apply_saved_match: bool = True,
        *,
        pinc_mujoco: bool = True,
        bowl_rim_height_m: float = DEFAULT_BOWL_RIM_HEIGHT_M,
        wrist_perpendicular: bool = True,
    ) -> None:
        import mujoco

        self.pinc_mujoco = bool(pinc_mujoco)
        self.model = build_cube_bowl_model(pinc_mujoco=self.pinc_mujoco)
        self.data = mujoco.MjData(self.model)
        self.qadr = np.array(
            [self.model.joint(name).qposadr[0] for name in JOINT_NAMES],
            dtype=np.int32,
        )
        self._pinc_coupled_qadr: list[tuple[int, float]] = []
        if self.pinc_mujoco:
            for jname, sign in (
                ("pinc_left_distal", -1.0),
                ("pinc_right_proximal", -1.0),
                ("pinc_right_distal", 1.0),
            ):
                jid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname))
                if jid >= 0:
                    self._pinc_coupled_qadr.append((int(self.model.jnt_qposadr[jid]), sign))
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
        self.bowl_geom_start = int(self.model.body_geomadr[self.bowl_body])
        self.bowl_geom_count = int(self.model.body_geomnum[self.bowl_body])
        self._bowl_geom_size0 = np.asarray(
            self.model.geom_size[self.bowl_geom_start : self.bowl_geom_start + self.bowl_geom_count],
            dtype=np.float64,
        ).copy()
        self._bowl_geom_pos0 = np.asarray(
            self.model.geom_pos[self.bowl_geom_start : self.bowl_geom_start + self.bowl_geom_count],
            dtype=np.float64,
        ).copy()
        self.bowl_rim_height_m = self._baseline_bowl_rim_height()
        self._renderer: Any | None = None
        # XML wrist default (before demo framing) for Pinc-aware view_match replay.
        wid0 = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"))
        if wid0 >= 0:
            self._wrist_base_pos = np.asarray(self.model.cam_pos[wid0], dtype=np.float64).copy()
            self._wrist_base_quat = np.asarray(self.model.cam_quat[wid0], dtype=np.float64).copy()
        else:
            self._wrist_base_pos = None
            self._wrist_base_quat = None
        if bowl_rim_height_m is not None and float(bowl_rim_height_m) > 0:
            self.set_bowl_rim_height(float(bowl_rim_height_m))
        applied_match = False
        fitted = None
        if apply_saved_match:
            from so101.sim.view_match import apply_match, load_match

            # Overhead (+ stock wrist) from view_match; Pinc keeps pinc_base remount unless pinc_wrist_* saved.
            fitted = load_match()
            applied_match = apply_match(self, fitted)
            if not applied_match and not self.pinc_mujoco:
                self._apply_wrist_camera()
        elif not self.pinc_mujoco:
            self._apply_wrist_camera()
        # Pinc: wrist_cam already remounted in pinc_mujoco (D405-over-gripper).

        # Skip overwriting calibrated pinc_wrist_quat if apply_match loaded one.
        has_cal_pinc_wrist = bool(applied_match and fitted is not None and "pinc_wrist_quat" in fitted)
        if wrist_perpendicular and not (self.pinc_mujoco and has_cal_pinc_wrist):
            from so101.sim.view_match import align_wrist_to_jaws

            align_wrist_to_jaws(self)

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

    def _baseline_bowl_rim_height(self) -> float:
        import mujoco

        h = DEFAULT_BOWL_RIM_HEIGHT_M
        for i in range(self.bowl_geom_count):
            gid = self.bowl_geom_start + i
            if int(self.model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_BOX):
                h = float(self._bowl_geom_pos0[i, 2] + self._bowl_geom_size0[i, 2])
                break
        return float(h)

    def set_bowl_rim_height(self, height_m: float) -> None:
        """Scale bowl wall edge height (meters) to match the real ceramic rim."""
        import mujoco

        height_m = float(np.clip(height_m, 0.02, 0.12))
        for i in range(self.bowl_geom_count):
            gid = self.bowl_geom_start + i
            if int(self.model.geom_type[gid]) != int(mujoco.mjtGeom.mjGEOM_BOX):
                continue
            wall_bottom = float(self._bowl_geom_pos0[i, 2] - self._bowl_geom_size0[i, 2])
            wall_h = max(0.01, height_m - wall_bottom)
            self.model.geom_size[gid, 2] = 0.5 * wall_h
            self.model.geom_pos[gid, 2] = wall_bottom + 0.5 * wall_h
        self.bowl_rim_height_m = height_m
        mujoco.mj_forward(self.model, self.data)

    def set_arm(self, joints: np.ndarray) -> None:
        import mujoco

        ctrl = joints_to_ctrl(joints, self.lo, self.hi, pinc=self.pinc_mujoco)
        self.data.qpos[self.qadr] = ctrl
        for qadr, sign in self._pinc_coupled_qadr:
            self.data.qpos[qadr] = sign * float(ctrl[5])
        self.data.ctrl[self.actuators] = ctrl
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def jaw_midpoint(self) -> np.ndarray:
        import mujoco

        if self.pinc_mujoco:
            lid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pinc_left_distal"))
            rid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pinc_right_distal"))
            if lid >= 0 and rid >= 0:
                return 0.5 * (
                    np.asarray(self.data.xpos[lid], dtype=np.float64)
                    + np.asarray(self.data.xpos[rid], dtype=np.float64)
                )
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

        for site_name in ("pinc_tcp", "gripperframe"):
            sid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, site_name))
            if sid >= 0:
                return np.asarray(self.data.site_xpos[sid], dtype=np.float64).copy()
        return self.jaw_midpoint()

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

        target = joints_to_ctrl(joints, self.lo, self.hi, pinc=self.pinc_mujoco)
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

    def render_base(self) -> np.ndarray | None:
        return self.render_camera("base")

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