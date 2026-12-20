"""Local MuJoCo bag-clip → bowl env (rigid proxies + Hub SO-101 arm)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from so101.dataset.schema import JOINT_NAMES
from so101.home import load_home_qpos
from so101.sim.milestone_reward import GRASP_CLOSED_PCT, StageTracker

# Same pin as so101.sim.follower (defined locally so bag_clip_env imports without follower.py).
DEFAULT_HUB_PATH = (
    "lerobot/so101-tabletop-mujoco@4684f500b94d07194f2c860314c4e27cb9349e8c"
)

SCENE_REL = Path("assets/sim/bag_clip_bowl/so101_bag_clip_bowl.xml")
CLIP_BODY = "bag_clip"
BOWL_BODY = "bowl"
INSTRUCTION_TEXT = "instruction"

# Protocol pen slots in table frame. Overhead cam: +Y = image-left, −Y = image-right
# (matches real demos: clip left, bowl right).
CLIP_SLOTS: dict[str, np.ndarray] = {
    "left": np.array([0.23, 0.10, 0.006], dtype=np.float64),
    "center": np.array([0.23, 0.02, 0.006], dtype=np.float64),
    "right": np.array([0.23, -0.06, 0.006], dtype=np.float64),
}

# Wrist-only for sim residual / depth / domain match.
# MJCF also defines overhead/base; teleop recording uses TELEOP_CAMERAS.
DEFAULT_CAMERAS: dict[str, str] = {
    "wrist": "wrist_cam",
}
TELEOP_CAMERAS: dict[str, str] = {
    "wrist": "wrist_cam",
    "overhead": "overhead",
    "base": "base",
}

# RealSense D405 vertical FOV is ~58°, but demo wrist frames are tighter
# (mount + crop). 48° matches real home framing better than raw D405.
# Demo-matched D405-over-gripper framing (so101_bag_clip_bowl_trimmed wrist).
WRIST_CAM_FOVY_DEG = 65.0
# Negative = sit back toward the wrist so jaws enter at the bottom of frame.
WRIST_CAM_FORWARD_M = -0.08
# Raise slightly in camera-up so the table/horizon matches real wrist.
WRIST_CAM_UP_M = 0.035
# Pitch down (negative) so clip/bowl stay in FOV at episode home.
WRIST_CAM_PITCH_UP_DEG = -22.0

# Bowl inner half-extents / max height for success (meters).
BOWL_INNER_HALF = 0.048
IN_BOWL_MAX_HEIGHT = 0.055
DEFAULT_BOWL_HEIGHT_RANGE: tuple[float, float] = (0.025, 0.085)
DEFAULT_BOWL_RADIUS_RANGE: tuple[float, float] = (0.045, 0.072)

# Demo-matched defaults (config/camera.env).
DEFAULT_FPS = 15
DEFAULT_HEIGHT = 480
DEFAULT_WIDTH = 640

# Menagerie wrist_roll zero is ~90° off LeRobot SO-101 follower degrees
# (real D405 looks down at the table; raw mapping rolls the wrist cam onto its side).
# Applied only inside MuJoCo ctrl ↔ LeRobot degree conversion.
_JOINT_OFFSET_DEG = np.array([0.0, 0.0, 0.0, 0.0, -90.0, 0.0], dtype=np.float64)

# Demo / real follower: high gripper % = CLOSED (Pinc/Feetech on this arm).
# Menagerie hinge: higher q = wider tip gap. Invert so action.npy replays match wrist video.
_GRIPPER_INVERT = True

# Fallback home if config/home_qpos.yaml missing (HubEnv default-ish).
_FALLBACK_HOME = np.array([0.0, -60.0, 60.0, 35.0, 0.0, 30.0], dtype=np.float32)

# Hub paints turquoise; demos use orange 3D-printed parts.
_ARM_ORANGE = np.array([0.95, 0.45, 0.12, 1.0], dtype=np.float64)
_ARM_TURQUOISE = np.array([0.30, 0.62, 0.68], dtype=np.float64)


def _expand_limits_for_home(model: Any, home_deg: np.ndarray, margin_deg: float = 8.0) -> None:
    """Widen joint/actuator ranges so captured home_qpos is reachable (Menagerie clips ~±100°)."""
    import mujoco

    margin = float(np.deg2rad(margin_deg))
    home = np.asarray(home_deg, dtype=np.float64).reshape(-1)[:6]
    # Expand around the MuJoCo targets (LeRobot degrees + joint offsets).
    targets = np.deg2rad(home + _JOINT_OFFSET_DEG[:6])
    for i, name in enumerate(JOINT_NAMES):
        if name == "gripper":
            continue
        jnt = model.joint(name)
        target = float(targets[i])
        lo, hi = float(model.jnt_range[jnt.id, 0]), float(model.jnt_range[jnt.id, 1])
        model.jnt_range[jnt.id, 0] = min(lo, target - margin)
        model.jnt_range[jnt.id, 1] = max(hi, target + margin)
        act = model.actuator(name)
        clo, chi = float(model.actuator_ctrlrange[act.id, 0]), float(model.actuator_ctrlrange[act.id, 1])
        model.actuator_ctrlrange[act.id, 0] = min(clo, target - margin)
        model.actuator_ctrlrange[act.id, 1] = max(chi, target + margin)


def _recolor_arm_orange(model: Any) -> None:
    """Match demo SO-101 orange PLA instead of Hub turquoise (materials, not geoms)."""
    import mujoco

    for i in range(model.nmat):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, i) or ""
        if name.startswith("sts3215"):
            continue
        c = model.mat_rgba[i, :3]
        if float(np.linalg.norm(c - _ARM_TURQUOISE)) < 0.12:
            model.mat_rgba[i, :] = _ARM_ORANGE


def scene_xml_path(root: Path | None = None) -> Path:
    from so101.config import project_root

    base = Path(root) if root is not None else project_root()
    return base / SCENE_REL


def resolve_home_joints(root: Path | None = None) -> np.ndarray:
    q = load_home_qpos(root)
    if q is None:
        return _FALLBACK_HOME.copy()
    out = np.asarray(q, dtype=np.float32).reshape(-1)[:6].copy()
    if out.shape[0] < 6:
        return _FALLBACK_HOME.copy()
    return out


def _hub_root_and_build(
    hub_path: str = DEFAULT_HUB_PATH,
    *,
    project_root: Path | None = None,
    pinc_visuals: bool = False,
    pinc_mujoco: bool = False,
) -> tuple[Path, Any]:
    """Download HubEnv pin and return (repo_root, build_model).

    ``pinc_mujoco`` attaches physical PincOpen parallel fingers (preferred for
    sim teleop). ``pinc_visuals`` only swaps render meshes on the stock jaw.
    """
    from lerobot.envs.utils import _download_hub_file, _import_hub_module

    repo_id, _revision, local_file, _ = _download_hub_file(hub_path, True, None)
    mod = _import_hub_module(local_file, repo_id)
    root = Path(mod.repo_root())
    if pinc_mujoco:
        from so101.sim.pinc_mujoco import build_model_with_pinc_mujoco

        def build_model(scene: Path, hub_root: Path) -> Any:
            _ = hub_root
            return build_model_with_pinc_mujoco(
                scene, hub_path=hub_path, project_root=project_root
            )

        return root, build_model
    if pinc_visuals:
        from so101.sim.pinc_visual import build_model_with_pinc_visuals

        def build_model(scene: Path, hub_root: Path) -> Any:
            _ = hub_root
            return build_model_with_pinc_visuals(
                scene, hub_path=hub_path, project_root=project_root
            )

        return root, build_model

    # Default Hub build + base camera on the robot base body.
    from so101.sim.camera_layout import attach_base_camera

    def build_model(scene: Path, hub_root: Path) -> Any:
        import xml.etree.ElementTree as ET  # nosec B405

        import mujoco

        scene = Path(scene)
        spec = mujoco.MjSpec.from_file(str(scene))
        arm = mujoco.MjSpec.from_file(str(Path(hub_root) / "robotstudio_so101" / "so101.xml"))
        arm_color = getattr(mod, "ARM_COLOR", (0.30, 0.62, 0.68))
        for material in arm.materials:
            if not material.name.startswith("sts3215"):
                material.rgba = [*arm_color, 1.0]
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

    return root, build_model


class _BagClipWorld:
    """Compiled model + render/control helpers for bag-clip scene."""

    def __init__(
        self,
        scene: Path,
        hub_root: Path,
        build_model: Any,
        fps: int,
        height: int,
        width: int,
        joint_noise: float,
        bowl_pos_noise: np.ndarray,
        clip_pos_noise: np.ndarray,
        clip_yaw_noise: float,
        camera_pos_noise: np.ndarray,
        bowl_height_range: tuple[float, float] | None = None,
        bowl_radius_range: tuple[float, float] | None = None,
        bowl_color_jitter: bool = False,
    ) -> None:
        import mujoco

        # ``build_model`` may be HubEnv's or our PincOpen-visual wrapper (same signature).
        self.model = build_model(scene, hub_root)
        self.substeps = max(1, round(1 / (fps * self.model.opt.timestep)))
        self.model.opt.timestep = 1 / (fps * self.substeps)
        # Wrist cam: demo-matched FOV / pitch / forward nudge (see WRIST_CAM_*).
        wid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
        if wid >= 0:
            self.model.cam_fovy[wid] = float(WRIST_CAM_FOVY_DEG)
            quat = np.asarray(self.model.cam_quat[wid], dtype=np.float64).copy()
            pitch = float(np.deg2rad(WRIST_CAM_PITCH_UP_DEG))
            if abs(pitch) > 1e-8:
                # Local +X pitch-up: q' = q ⊗ quat(pitch around X).
                half = 0.5 * pitch
                qx = np.array([np.cos(half), np.sin(half), 0.0, 0.0], dtype=np.float64)
                # Hamilton product (w,x,y,z).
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
            # Camera −Z is look, +Y is up; nudge in body-local cam frame.
            w, x, y, z = (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
            z_axis = np.array(
                [
                    2 * (x * z + w * y),
                    2 * (y * z - w * x),
                    1 - 2 * (x * x + y * y),
                ],
                dtype=np.float64,
            )
            y_axis = np.array(
                [
                    2 * (x * y - w * z),
                    1 - 2 * (x * x + z * z),
                    2 * (y * z + w * x),
                ],
                dtype=np.float64,
            )
            look = -z_axis
            n = float(np.linalg.norm(look))
            if n > 1e-8:
                look = look / n
            nu = float(np.linalg.norm(y_axis))
            up = y_axis / nu if nu > 1e-8 else y_axis
            delta = np.zeros(3, dtype=np.float64)
            if abs(WRIST_CAM_FORWARD_M) > 1e-9:
                delta = delta + float(WRIST_CAM_FORWARD_M) * look
            if abs(WRIST_CAM_UP_M) > 1e-9:
                delta = delta + float(WRIST_CAM_UP_M) * up
            if float(np.linalg.norm(delta)) > 1e-9:
                self.model.cam_pos[wid] = self.model.cam_pos[wid] + delta
        _recolor_arm_orange(self.model)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height, width)
        self.qadr = np.array([self.model.joint(name).qposadr[0] for name in JOINT_NAMES])
        self.actuators = np.array([self.model.actuator(name).id for name in JOINT_NAMES])
        # Expanded after home is known in BagClipBowlEnv._ensure_world.
        self.lo, self.hi = self.model.actuator_ctrlrange[self.actuators].T.copy()
        self.clip_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, CLIP_BODY)
        self.bowl_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, BOWL_BODY)
        if self.clip_body < 0 or self.bowl_body < 0:
            raise ValueError(f"Scene must define bodies {CLIP_BODY!r} and {BOWL_BODY!r}")
        self.clip_qadr = self._free_qadr(self.clip_body)
        if self.clip_qadr is None:
            raise ValueError(f"{CLIP_BODY!r} must have a freejoint")

        text = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_TEXT, INSTRUCTION_TEXT)
        self.instruction = "Place bag clip in bowl."
        if text >= 0:
            start, size = self.model.text_adr[text], self.model.text_size[text]
            self.instruction = self.model.text_data[start : start + size - 1].decode()

        self.joint_noise = float(joint_noise)
        self.bowl_pos_noise = np.asarray(bowl_pos_noise, dtype=np.float64).reshape(3)
        self.clip_pos_noise = np.asarray(clip_pos_noise, dtype=np.float64).reshape(3)
        self.clip_yaw_noise = float(clip_yaw_noise)
        self.camera_pos_noise = np.asarray(camera_pos_noise, dtype=np.float64).reshape(3)

        self.body_pos0 = self.model.body_pos.copy()
        self.body_quat0 = self.model.body_quat.copy()
        self.cam_pos0 = self.model.cam_pos.copy()
        self.geom_size0 = self.model.geom_size.copy()
        self.geom_pos0 = self.model.geom_pos.copy()
        self.mat_rgba0 = self.model.mat_rgba.copy()
        self.clip_qpos0 = self.model.qpos0[self.clip_qadr : self.clip_qadr + 7].copy()

        self.bowl_height_range = self._validate_range(bowl_height_range, "bowl_height_range")
        self.bowl_radius_range = self._validate_range(bowl_radius_range, "bowl_radius_range")
        self.bowl_color_jitter = bool(bowl_color_jitter)
        self.bowl_geom_start = int(self.model.body_geomadr[self.bowl_body])
        self.bowl_geom_count = int(self.model.body_geomnum[self.bowl_body])
        self.bowl_mat_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "bowl"))
        self.bowl_inner_mat_id = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "bowl_inner")
        )
        self._bowl_r0, self._bowl_h0 = self._baseline_bowl_dims()
        self.current_bowl_radius = self._bowl_r0
        self.current_bowl_height = self._bowl_h0

        # Expose cube_bodies alias empty so legacy helpers fail soft.
        self.cube_bodies: list[int] = []

        self._stage_tracker = StageTracker()

    @staticmethod
    def _validate_range(
        bounds: tuple[float, float] | None, name: str
    ) -> tuple[float, float] | None:
        if bounds is None:
            return None
        lo, hi = float(bounds[0]), float(bounds[1])
        if lo <= 0.0 or hi < lo:
            raise ValueError(f"{name} must satisfy 0 < lo <= hi, got {bounds!r}")
        return (lo, hi)

    def _baseline_bowl_dims(self) -> tuple[float, float]:
        import mujoco

        r0 = 0.055
        h0 = 0.040
        for gid in range(self.bowl_geom_start, self.bowl_geom_start + self.bowl_geom_count):
            gtype = int(self.model.geom_type[gid])
            if gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                r0 = float(self.geom_size0[gid, 0])
            elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                h0 = 2.0 * float(self.geom_size0[gid, 2])
        return r0, h0

    def _free_qadr(self, body: int) -> int | None:
        import mujoco

        model = self.model
        if (
            model.body_jntnum[body] == 1
            and model.jnt_type[model.body_jntadr[body]] == mujoco.mjtJoint.mjJNT_FREE
        ):
            return int(model.jnt_qposadr[model.body_jntadr[body]])
        return None

    def to_ctrl(self, values: np.ndarray) -> np.ndarray:
        """LeRobot degrees / gripper% → MuJoCo actuator ctrl (with wrist_roll offset)."""
        v = np.asarray(values, dtype=np.float64).reshape(-1).copy()
        v[:6] = v[:6] + _JOINT_OFFSET_DEG
        ctrl = np.deg2rad(v)
        g = float(values[5])
        if _GRIPPER_INVERT:
            g = 100.0 - g
        ctrl[5] = self.lo[5] + g / 100.0 * (self.hi[5] - self.lo[5])
        return np.clip(ctrl, self.lo, self.hi)

    def joint_state(self) -> np.ndarray:
        """MuJoCo qpos → LeRobot degrees / gripper% (undo wrist_roll offset)."""
        q = self.data.qpos[self.qadr]
        state = np.rad2deg(q)
        state[:6] = state[:6] - _JOINT_OFFSET_DEG
        g = (q[5] - self.lo[5]) / (self.hi[5] - self.lo[5]) * 100.0
        if _GRIPPER_INVERT:
            g = 100.0 - g
        state[5] = g
        return state.astype(np.float32)

    def clip_pos(self) -> np.ndarray:
        return np.asarray(self.data.xpos[self.clip_body], dtype=np.float64).copy()

    def bowl_pos(self) -> np.ndarray:
        return np.asarray(self.data.xpos[self.bowl_body], dtype=np.float64).copy()

    def gripper_body_id(self) -> int:
        import mujoco

        return int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "gripper"))

    def set_arm_qpos(self, joints_lerobot: np.ndarray) -> None:
        """Write LeRobot joint command into qpos/ctrl and FK."""
        import mujoco

        q = self.to_ctrl(np.asarray(joints_lerobot, dtype=np.float64).reshape(-1)[:6])
        self.data.qpos[self.qadr] = q
        self.data.ctrl[self.actuators] = q
        mujoco.mj_forward(self.model, self.data)

    def gripper_xpos(self) -> np.ndarray:
        gid = self.gripper_body_id()
        if gid < 0:
            raise RuntimeError("MuJoCo body 'gripper' not found")
        return np.asarray(self.data.xpos[gid], dtype=np.float64).copy()

    def jaw_midpoint(self) -> np.ndarray:
        """World XYZ between jaws / Pinc fingertips (grasp center)."""
        import mujoco

        # Prefer Pinc distal pads when the physical EE is attached.
        lid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pinc_left_distal"))
        rid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pinc_right_distal"))
        if lid >= 0 and rid >= 0:
            return 0.5 * (
                np.asarray(self.data.xpos[lid], dtype=np.float64)
                + np.asarray(self.data.xpos[rid], dtype=np.float64)
            )
        gid = self.gripper_body_id()
        jid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1"))
        if gid < 0 or jid < 0:
            return self.gripper_xpos()
        return 0.5 * (
            np.asarray(self.data.xpos[gid], dtype=np.float64)
            + np.asarray(self.data.xpos[jid], dtype=np.float64)
        )

    def gripperframe_xpos(self) -> np.ndarray:
        """TCP site near the fingertips (falls back to jaw midpoint)."""
        import mujoco

        for site_name in ("pinc_tcp", "gripperframe"):
            sid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, site_name))
            if sid >= 0:
                return np.asarray(self.data.site_xpos[sid], dtype=np.float64).copy()
        return self.jaw_midpoint()

    def set_clip_pose(
        self,
        xyz: np.ndarray | tuple[float, float, float],
        *,
        yaw: float = 0.0,
        quat: np.ndarray | None = None,
    ) -> None:
        """Teleport bag_clip freejoint (table-frame xyz + yaw or full quat wxyz)."""
        import mujoco

        a = self.clip_qadr
        p = np.asarray(xyz, dtype=np.float64).reshape(3)
        self.data.qpos[a : a + 3] = p
        if quat is not None:
            self.data.qpos[a + 3 : a + 7] = np.asarray(quat, dtype=np.float64).reshape(4)
        else:
            half = 0.5 * float(yaw)
            self.data.qpos[a + 3 : a + 7] = [
                np.cos(half),
                0.0,
                0.0,
                np.sin(half),
            ]
        self.data.qvel[a : a + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def attach_clip_to_gripper(self, *, z_offset: float = 0.0) -> None:
        """Kinematic weld: put clip between the jaws (upright for wrist visibility)."""
        tip = self.jaw_midpoint().copy()
        tip[2] = float(tip[2]) + float(z_offset)
        # Keep clip upright (yaw=0) so the red geom stays readable in wrist FOV;
        # matching gripper quat often turns the thin clip edge-on / invisible.
        self.set_clip_pose(tip, yaw=0.0)

    def clip_in_bowl(self) -> bool:
        center = self.data.xpos[self.bowl_body]
        rotation = self.data.xmat[self.bowl_body].reshape(3, 3)
        local = (self.data.xpos[self.clip_body] - center) @ rotation
        inner_r = max(0.01, self.current_bowl_radius - 0.007)
        max_z = self.current_bowl_height + 0.015
        return bool(float(np.linalg.norm(local[:2])) < inner_r and 0.0 <= local[2] < max_z)

    def _gripper_closed(self) -> bool:
        return float(self.joint_state()[5]) >= GRASP_CLOSED_PCT

    def _clip_jaw_xy_dist(self) -> float:
        c, j = self.clip_pos(), self.jaw_midpoint()
        return float(np.linalg.norm(c[:2] - j[:2]))

    def _stage_bonuses_this_step(self) -> float:
        """Sparse milestone bump this step (tests / debugging)."""
        return self._stage_tracker.reward_delta(
            clip_pos=self.clip_pos(),
            jaw_pos=self.jaw_midpoint(),
            bowl_pos=self.bowl_pos(),
            gripper_pct=float(self.joint_state()[5]),
            in_bowl=self.clip_in_bowl(),
        )

    def shaped_reward(self) -> float:
        """Dense shaping + one-shot milestone bonuses; 1.0 on in-bowl (no double-count)."""
        return self._stage_tracker.terminal_or_shaped(
            clip_pos=self.clip_pos(),
            jaw_pos=self.jaw_midpoint(),
            bowl_pos=self.bowl_pos(),
            gripper_pct=float(self.joint_state()[5]),
            in_bowl=self.clip_in_bowl(),
        )

    def render(self, camera: str) -> np.ndarray:
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render().copy()

    def _apply_bowl_randomization(self, rng: np.random.Generator) -> None:
        import mujoco

        model = self.model
        bowl_h = (
            float(rng.uniform(*self.bowl_height_range))
            if self.bowl_height_range is not None
            else self._bowl_h0
        )
        bowl_r = (
            float(rng.uniform(*self.bowl_radius_range))
            if self.bowl_radius_range is not None
            else self._bowl_r0
        )
        scale_r = bowl_r / max(self._bowl_r0, 1e-6)
        for gid in range(self.bowl_geom_start, self.bowl_geom_start + self.bowl_geom_count):
            gtype = int(model.geom_type[gid])
            if gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                model.geom_size[gid, 0] = bowl_r
            elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                model.geom_size[gid, 1] = self.geom_size0[gid, 1] * scale_r
                model.geom_size[gid, 2] = 0.5 * bowl_h
                model.geom_pos[gid, 0] = self.geom_pos0[gid, 0] * scale_r
                model.geom_pos[gid, 1] = self.geom_pos0[gid, 1] * scale_r
                wall_bottom_z = float(self.geom_pos0[gid, 2] - self.geom_size0[gid, 2])
                model.geom_pos[gid, 2] = wall_bottom_z + 0.5 * bowl_h

        self.current_bowl_height = bowl_h
        self.current_bowl_radius = bowl_r

        if self.bowl_color_jitter:
            rgb = rng.uniform(0.15, 0.92, size=3)
            if self.bowl_mat_id >= 0:
                model.mat_rgba[self.bowl_mat_id, :3] = rgb
            if self.bowl_inner_mat_id >= 0:
                model.mat_rgba[self.bowl_inner_mat_id, :3] = np.clip(rgb + 0.08, 0.0, 1.0)

    def reset(
        self,
        rng: np.random.Generator,
        initial_joints: np.ndarray,
        slot: str | None = None,
    ) -> None:
        import mujoco

        model, data = self.model, self.data
        model.body_pos[:] = self.body_pos0
        model.body_quat[:] = self.body_quat0
        model.cam_pos[:] = self.cam_pos0
        model.geom_size[:] = self.geom_size0
        model.geom_pos[:] = self.geom_pos0
        model.mat_rgba[:] = self.mat_rgba0
        mujoco.mj_resetData(model, data)

        joints = initial_joints + rng.uniform(
            -self.joint_noise, self.joint_noise, len(JOINT_NAMES)
        )
        data.qpos[self.qadr] = self.to_ctrl(joints)
        data.ctrl[self.actuators] = data.qpos[self.qadr]

        # Bowl static jitter + optional height/radius/color randomization.
        bowl_off = rng.uniform(-self.bowl_pos_noise, self.bowl_pos_noise)
        model.body_pos[self.bowl_body] = self.body_pos0[self.bowl_body] + bowl_off
        self._apply_bowl_randomization(rng)

        # Clip slot + noise.
        keys = list(CLIP_SLOTS.keys())
        chosen = slot if slot in CLIP_SLOTS else keys[int(rng.integers(0, len(keys)))]
        base = CLIP_SLOTS[chosen].copy()
        base = base + rng.uniform(-self.clip_pos_noise, self.clip_pos_noise)
        yaw = float(rng.uniform(-self.clip_yaw_noise, self.clip_yaw_noise))
        a = self.clip_qadr
        data.qpos[a : a + 3] = base
        data.qpos[a + 3 : a + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]

        # Small jitter on fixed scene cameras (wrist rides the arm).
        if np.any(self.camera_pos_noise > 0):
            for name in ("overhead", "base", "front", "top"):
                cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
                if cam >= 0:
                    model.cam_pos[cam] = self.cam_pos0[cam] + rng.uniform(
                        -self.camera_pos_noise, self.camera_pos_noise
                    )

        mujoco.mj_forward(model, data)
        self.last_slot = chosen
        self._stage_tracker.reset(clip_z0=float(self.clip_pos()[2]))


def _retarget_wrist_cam_for_pinc(model: Any) -> None:
    """No-op when wrist_cam already lives on ``pinc_base`` (see pinc_mujoco remount).

    Legacy path: small body-frame nudge if the stock camera_mount cam is still used.
    """
    import mujoco

    wid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"))
    if wid < 0:
        return
    body = int(model.cam_bodyid[wid])
    body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or ""
    if body_name == "pinc_base":
        return
    model.cam_fovy[wid] = float(WRIST_CAM_FOVY_DEG)
    base = np.asarray(model.cam_pos[wid], dtype=np.float64).copy()
    model.cam_pos[wid] = base + np.array([0.0, 0.028, 0.022], dtype=np.float64)
    print("[sim] wrist_cam retargeted for Pinc + D405-over-gripper framing", flush=True)


class BagClipBowlEnv:
    """Gym-like env matching HubEnv obs/action contract for SimFollower."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        *,
        hub_path: str = DEFAULT_HUB_PATH,
        scene: str | Path | None = None,
        project_root: Path | None = None,
        episode_length: int = 900,
        observation_height: int = DEFAULT_HEIGHT,
        observation_width: int = DEFAULT_WIDTH,
        fps: int = DEFAULT_FPS,
        initial_joints: np.ndarray | None = None,
        joint_noise: float = 1.5,
        bowl_pos_noise: tuple[float, float, float] = (0.02, 0.015, 0.0),
        clip_pos_noise: tuple[float, float, float] = (0.02, 0.02, 0.0),
        clip_yaw_noise: float = 0.5,
        camera_pos_noise: tuple[float, float, float] = (0.01, 0.01, 0.01),
        cameras: dict[str, str] | None = None,
        trust_remote_code: bool = True,
        clip_slot: str | None = None,
        # Visual-only Pinc STLs on stock jaw (legacy). Prefer pinc_mujoco for teleop.
        pinc_visuals: bool = False,
        # Physical PincOpen parallel-finger EE (vyeevani MJCF).
        pinc_mujoco: bool = False,
        randomize_bowl: bool = False,
        bowl_height_range: tuple[float, float] | None = None,
        bowl_radius_range: tuple[float, float] | None = None,
        bowl_color_jitter: bool | None = None,
    ) -> None:
        _ = trust_remote_code  # Hub download always requires trust for arm assets.
        from so101.config import project_root as _project_root

        self._root = Path(project_root) if project_root is not None else _project_root()
        self.scene = Path(scene) if scene is not None else scene_xml_path(self._root)
        if not self.scene.is_file():
            raise FileNotFoundError(f"Bag-clip scene missing: {self.scene}")
        self.hub_path = hub_path
        self.pinc_visuals = bool(pinc_visuals) and not bool(pinc_mujoco)
        self.pinc_mujoco = bool(pinc_mujoco)
        self.fps = int(fps)
        self._max_episode_steps = int(episode_length)
        self._steps = 0
        self.height = int(observation_height)
        self.width = int(observation_width)
        self.cameras = dict(cameras or DEFAULT_CAMERAS)
        home = (
            np.asarray(initial_joints, dtype=np.float32).reshape(-1)[:6]
            if initial_joints is not None
            else resolve_home_joints(self._root)
        )
        if home.shape[0] != 6:
            raise ValueError("initial_joints must have 6 values")
        self.initial_joints = home.astype(np.float32)
        self.joint_noise = float(joint_noise)
        self.bowl_pos_noise = np.asarray(bowl_pos_noise, dtype=np.float64)
        self.clip_pos_noise = np.asarray(clip_pos_noise, dtype=np.float64)
        self.clip_yaw_noise = float(clip_yaw_noise)
        self.camera_pos_noise = np.asarray(camera_pos_noise, dtype=np.float64)
        if randomize_bowl:
            if bowl_height_range is None:
                bowl_height_range = DEFAULT_BOWL_HEIGHT_RANGE
            if bowl_radius_range is None:
                bowl_radius_range = DEFAULT_BOWL_RADIUS_RANGE
            if bowl_color_jitter is None:
                bowl_color_jitter = True
        self.bowl_height_range = _BagClipWorld._validate_range(
            bowl_height_range, "bowl_height_range"
        )
        self.bowl_radius_range = _BagClipWorld._validate_range(
            bowl_radius_range, "bowl_radius_range"
        )
        self.bowl_color_jitter = bool(bowl_color_jitter) if bowl_color_jitter is not None else False
        self.clip_slot = clip_slot
        self._world: _BagClipWorld | None = None
        self.np_random = np.random.default_rng()
        self.task = "so101_bag_clip_bowl"
        self.action_space = type("A", (), {"shape": (6,)})()

    def _ensure_world(self) -> _BagClipWorld:
        if self._world is None:
            hub_root, build_model = _hub_root_and_build(
                self.hub_path,
                project_root=self._root,
                pinc_visuals=self.pinc_visuals,
                pinc_mujoco=self.pinc_mujoco,
            )
            self._world = _BagClipWorld(
                self.scene,
                hub_root,
                build_model,
                self.fps,
                self.height,
                self.width,
                self.joint_noise,
                self.bowl_pos_noise,
                self.clip_pos_noise,
                self.clip_yaw_noise,
                self.camera_pos_noise,
                bowl_height_range=self.bowl_height_range,
                bowl_radius_range=self.bowl_radius_range,
                bowl_color_jitter=self.bowl_color_jitter,
            )
            if self.pinc_mujoco:
                _retarget_wrist_cam_for_pinc(self._world.model)
            from so101.sim.camera_layout import apply_demo_cameras

            apply_demo_cameras(self._world.model)
            # Allow captured home_qpos (Menagerie ranges clip shoulder_lift/wrist_flex).
            _expand_limits_for_home(self._world.model, self.initial_joints)
            self._world.lo, self._world.hi = self._world.model.actuator_ctrlrange[
                self._world.actuators
            ].T.copy()
        return self._world

    def _obs(self, world: _BagClipWorld) -> dict[str, Any]:
        return {
            "agent_pos": world.joint_state(),
            "pixels": {key: world.render(camera) for key, camera in self.cameras.items()},
        }

    def reset(
        self, seed: int | None = None, **kwargs: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        _ = kwargs
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        world = self._ensure_world()
        world.reset(self.np_random, self.initial_joints, slot=self.clip_slot)
        self._steps = 0
        success = world.clip_in_bowl()
        return self._obs(world), {
            "is_success": success,
            "clip_in_bowl": success,
            "clip_slot": getattr(world, "last_slot", None),
            "bowl_height": world.current_bowl_height,
            "bowl_radius": world.current_bowl_radius,
        }

    def step(
        self, action: np.ndarray
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        import mujoco

        world = self._ensure_world()
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape[0] != 6:
            raise ValueError(f"Expected action of shape (6,), got {action.shape}")
        world.data.ctrl[world.actuators] = world.to_ctrl(action)
        mujoco.mj_step(world.model, world.data, nstep=world.substeps)
        self._steps += 1
        success = world.clip_in_bowl()
        reward = world.shaped_reward()
        truncated = self._steps >= self._max_episode_steps
        info = {
            "is_success": success,
            "clip_in_bowl": success,
            "clip_slot": getattr(world, "last_slot", None),
            "bowl_height": world.current_bowl_height,
            "bowl_radius": world.current_bowl_radius,
        }
        return self._obs(world), float(reward), bool(success), truncated, info

    def close(self) -> None:
        if self._world is not None:
            self._world.renderer.close()
            self._world = None


def make_bag_clip_env(**kwargs: Any) -> BagClipBowlEnv:
    return BagClipBowlEnv(**kwargs)
