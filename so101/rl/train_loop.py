"""Online residual SAC on the follower: ACT base + dense depth reward (+ phase-mix)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

from so101.hardware import action_dict_from_qpos, qpos_from_obs, rgbs_from_obs
from so101.live_viz import publish_live_joints
from so101.rl.dense_reward import DenseDepthReward, DenseDepthRewardConfig
from so101.rl.residual_policy import ResidualRLPolicy
from so101.rl.residual_sac import ResidualSAC, ResidualSACConfig


def _load_rl_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    raw = yaml.safe_load(path.read_text()) or {}
    return raw if isinstance(raw, dict) else {}


def _should_learn(policy: Any, prev_phase: str | None) -> bool:
    """Phase-mix: only mid-band steps enter the SAC buffer. Plain residual: always."""
    if not hasattr(policy, "last_phase"):
        return True
    return prev_phase == "mid"


def run_residual_rl_loop(
    *,
    follower: Any,
    policy: Any,
    agent: ResidualSAC,
    reward_fn: DenseDepthReward,
    camera_names: list[str],
    fps: float,
    depth_source: Any,
    depth_camera_name: str = "wrist",
    keys: Any | None = None,
    num_episodes: int = 20,
    episode_duration_s: float = 45.0,
    output_dir: Path,
    sleep: Callable[[float], None] = time.sleep,
    home_fn: Callable[[], None] | None = None,
    replay_dataset: Any | None = None,
    replay_tags: list[str] | tuple[str, ...] | None = None,
) -> int:
    """Collect online transitions and update residual SAC. Returns episodes run."""
    from so101.dataset import EpisodeWriter

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    dt = 1.0 / max(1e-3, float(fps))
    completed = 0
    phase_mix = hasattr(policy, "last_phase")
    tags = list(replay_tags or ())

    print(
        f"{'Phase-mix' if phase_mix else 'Residual'} RL: {num_episodes} episodes × "
        f"{episode_duration_s:.0f}s  max_delta=±{agent.cfg.max_delta_deg}°  "
        f"buffer→{agent.cfg.buffer_size}",
        flush=True,
    )
    if phase_mix:
        print(
            f"Learn mid-band only  far>{getattr(policy, 'far_enter_mm', '?')}mm  "
            f"near≤{getattr(policy, 'near_enter_mm', '?')}mm",
            flush=True,
        )
    if replay_dataset is not None:
        print(
            f"Saving sim episodes → {replay_dataset.root} "
            f"(open-loop real replay via: DATASET_NAME={replay_dataset.meta.name} "
            f"bash scripts/12_replay.sh)",
            flush=True,
        )
    print("Keys: Space/e=end episode  A/q=quit", flush=True)

    for ep in range(num_episodes):
        if home_fn is not None:
            home_fn()
        policy.reset()
        ep_ret = 0.0
        steps = 0
        mid_steps = 0
        t0 = time.perf_counter()
        prev_prop: np.ndarray | None = None
        prev_res: np.ndarray | None = None
        prev_phase: str | None = None
        prev_image: Any = None
        writer: EpisodeWriter | None = None
        if replay_dataset is not None:
            idx = replay_dataset.next_episode_index()
            writer = EpisodeWriter(
                replay_dataset,
                idx,
                source="sim_replay",
                tags=tags,
            )
        print(f"Episode {ep + 1}/{num_episodes} — exploring", flush=True)
        if getattr(agent.cfg, "use_rgb", False):
            print("Residual obs: depth props + wrist RGB embedding", flush=True)

        while time.perf_counter() - t0 < episode_duration_s:
            key = keys.poll() if keys is not None else None
            if key in {"q", "a"}:
                print("Quit", flush=True)
                if writer is not None:
                    writer.abort()
                agent.save(output_dir)
                return completed
            if key in {"e", " "}:
                break

            loop_t = time.perf_counter()
            obs = follower.get_observation()
            images = rgbs_from_obs(obs, camera_names)
            image = images[0] if len(images) == 1 else images
            depth_u16 = depth_source.latest_depth(depth_camera_name)
            if depth_u16 is None:
                raise RuntimeError(f"No depth frame for {depth_camera_name!r}")
            qpos = qpos_from_obs(obs)
            action = policy.select_action(image, qpos, depth_u16=depth_u16)
            follower.send_action(action_dict_from_qpos(action))
            if writer is not None:
                # Wrist-only export (LeRobot degrees — real follower units).
                if "wrist" not in camera_names:
                    raise RuntimeError("sim replay export needs camera_names including 'wrist'")
                wrist = images[camera_names.index("wrist")]
                writer.add_frame(
                    state=qpos,
                    action=action,
                    timestamp=float(steps) / max(1e-3, float(fps)),
                    images={"wrist": np.asarray(wrist, dtype=np.uint8)},
                )
            try:
                publish_live_joints(qpos, action, step=steps)
            except Exception:  # noqa: BLE001
                pass

            rs = reward_fn.step(qpos, depth_u16, done=False)
            r = float(rs.reward)
            if prev_prop is not None and prev_res is not None and _should_learn(policy, prev_phase):
                agent.push(
                    prev_prop,
                    prev_res,
                    r,
                    rs.features,
                    done=False,
                    image_rgb=prev_image,
                    next_image_rgb=image,
                    camera_names=camera_names,
                )
                if agent._steps % max(1, agent.cfg.update_every) == 0:
                    agent.update()
            if steps % 25 == 0:
                phase_s = getattr(policy, "last_phase", "-")
                d_mm = rs.depth_mm if rs.depth_mm is not None else float("nan")
                ox = rs.offset_xy[0] if rs.offset_xy is not None else float("nan")
                print(
                    f"  step={steps} R_ep={ep_ret:.2f} r={r:.3f} "
                    f"d={d_mm:.0f} ox={ox:+.2f} phase={phase_s} mid={mid_steps}",
                    flush=True,
                )
            ep_ret += r
            prev_prop = rs.features
            prev_image = image
            prev_res = (
                policy.last_residual
                if policy.last_residual is not None
                else np.zeros(agent.cfg.act_dim, dtype=np.float32)
            )
            prev_phase = getattr(policy, "last_phase", None)
            if prev_phase == "mid":
                mid_steps += 1
            steps += 1
            leftover = dt - (time.perf_counter() - loop_t)
            if leftover > 0:
                sleep(leftover)

        # bootstrap terminal transition
        if prev_prop is not None and prev_res is not None and _should_learn(policy, prev_phase):
            obs = follower.get_observation()
            images = rgbs_from_obs(obs, camera_names)
            image = images[0] if len(images) == 1 else images
            qpos = qpos_from_obs(obs)
            depth_u16 = depth_source.latest_depth(depth_camera_name)
            rs = reward_fn.step(qpos, depth_u16, done=True)
            agent.push(
                prev_prop,
                prev_res,
                rs.reward,
                rs.features,
                done=True,
                image_rgb=prev_image,
                next_image_rgb=image,
                camera_names=camera_names,
            )
            agent.update()
            ep_ret += float(rs.reward)

        saved_idx: int | None = None
        if writer is not None:
            if steps < 2:
                writer.abort()
                print("  replay export skipped (too few frames)", flush=True)
            else:
                folder = writer.save()
                saved_idx = writer.index
                print(
                    f"  sim→real episode {writer.index:06d} → {folder}",
                    flush=True,
                )

        completed += 1
        row = {
            "episode": ep,
            "return": ep_ret,
            "steps": steps,
            "mid_steps": mid_steps if phase_mix else steps,
            "buffer": agent.buffer.size,
            "replay_episode": saved_idx,
        }
        with metrics_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        mid_msg = f"  mid={mid_steps}" if phase_mix else ""
        print(
            f"Episode {ep + 1} done  return={ep_ret:.2f}  steps={steps}{mid_msg}",
            flush=True,
        )
        if (ep + 1) % 2 == 0:
            agent.save(output_dir)
            print(f"  checkpoint → {output_dir}", flush=True)

    agent.save(output_dir)
    print(f"Saved residual SAC → {output_dir}", flush=True)
    if replay_dataset is not None:
        print(
            f"Replay on real arm: DATASET_NAME={replay_dataset.meta.name} "
            f"EPISODE=0 bash scripts/12_replay.sh",
            flush=True,
        )
    return completed


def residual_rl_from_env(
    *,
    dataset_name: str = "so101_bag_clip_bowl",
    checkpoint: str = "",
    residual_checkpoint: str = "",
    output_dir: str = "",
    config_path: str = "",
    grasp_config: str = "",
    num_episodes: int = 20,
    episode_duration_s: float = 45.0,
    policy: str = "act",
    confirm: bool = True,
    explore: bool = True,
    device: str = "",
    n_action_steps: int | None = None,
    recipe: str = "",
    sim: bool = False,
    base: str = "act",
    hub_path: str = "",
    trust_remote_code: bool = True,
    sim_viewer: bool = False,
    sim_task: str = "bag_clip",
    save_replay: bool = False,
    replay_dataset: str = "",
) -> int:
    """Hardware or MuJoCo-sim entry: base policy + residual SAC."""
    from so101.config import load_cameras, load_ports, project_root
    from so101.dataset.tags import sim_replay_tags
    from so101.eval import _dataset_home_qpos, _load_eval_policy
    from so101.hardware import make_follower
    from so101.home import interpolate_to_qpos, move_to_rest, resolve_rest_qpos, safe_power_down
    from so101.keys import OperatorKeys
    from so101.train import detect_device
    from so101.zmq_rgbd import LatestZMQRGBD

    root = project_root()
    sim = bool(sim)
    base_kind = (base or "act").strip().lower()
    want_replay = bool(save_replay)
    if want_replay and not sim:
        raise ValueError("--save-replay only works with --sim (then replay on real via scripts/12_replay.sh)")
    replay_ds: Any | None = None
    replay_tag_list: list[str] = []
    if sim:
        # Wrist-only in sim (depth + residual + domain match). Res/fps from camera.env.
        names = ["wrist"]
        try:
            cameras = load_cameras()
            cam0 = next((c for c in cameras if c.name == "wrist"), cameras[0] if cameras else None)
            if cam0 is not None:
                cam_h, cam_w, cam_fps = cam0.height, cam0.width, cam0.fps
            else:
                cam_h, cam_w, cam_fps = 480, 640, 15
        except Exception:  # noqa: BLE001
            cam_h, cam_w, cam_fps = 480, 640, 15
            cameras = None
            cam0 = None
        ports = None
    else:
        ports = load_ports()
        cameras = load_cameras()
        cam0 = cameras[0]
        names = [c.name for c in cameras]
        cam_h, cam_w, cam_fps = cam0.height, cam0.width, cam0.fps
    default_cfg = "residual_rl_sim.yaml" if sim else "phase_mix.yaml"
    cfg_path = (
        Path(config_path)
        if config_path.strip()
        else root / "config" / default_cfg
    )
    raw = _load_rl_config(cfg_path)
    reward_cfg = DenseDepthRewardConfig.from_dict(raw.get("reward") or {})
    sac_cfg = ResidualSACConfig.from_dict(raw.get("sac") or {})
    ctrl = raw.get("control") or {}
    phases = raw.get("phases") or {}
    use_phase_mix = bool(phases) or "phase_mix" in cfg_path.name
    base_scale = float(ctrl.get("base_scale", 1.0))
    residual_scale = float(ctrl.get("residual_scale", 1.0))
    low_pass_alpha = float(ctrl.get("low_pass_alpha", 0.0))
    auto_close = bool(ctrl.get("auto_close", True))
    far_enter_mm = float(phases.get("far_enter_mm", 280.0))
    near_enter_mm = float(phases.get("near_enter_mm", 180.0))
    dev = device.strip() or detect_device()
    sac_cfg.device = "mps" if dev == "mps" else ("cuda" if dev == "cuda" else "cpu")

    from so101.grasp_config import load_grasp_config

    # Same grasp YAML as hybrid eval (CLI/GRASP_CONFIG wins over residual_rl.yaml).
    grasp_path = (grasp_config or "").strip() or str(
        raw.get("grasp_config") or "config/hybrid_grasp.yaml"
    )
    if grasp_path and not Path(grasp_path).is_file():
        alt = root / grasp_path
        if alt.is_file():
            grasp_path = str(alt)
    grasp_cfg = load_grasp_config(grasp_path or None) if grasp_path else None
    # hybrid_grasp.yaml is the source of truth for depth target / jaws / tol.
    if grasp_cfg is not None:
        reward_cfg.apply_grasp(grasp_cfg)
        print(
            f"Grasp YAML: {grasp_path}  target={grasp_cfg.target_mm:.0f}±"
            f"{grasp_cfg.tol_mm:.0f}mm stall≥{grasp_cfg.stall_gap} "
            f"closed={grasp_cfg.gripper_closed}",
            flush=True,
        )
    auto_close_tol_mm = float(
        ctrl.get(
            "auto_close_tol_mm",
            getattr(grasp_cfg, "tol_mm", reward_cfg.grasp_depth_tol_mm) if grasp_cfg else 40.0,
        )
    )
    gripper_closed = float(
        getattr(grasp_cfg, "gripper_closed", None)
        if grasp_cfg is not None
        else ctrl.get("gripper_closed", reward_cfg.gripper_closed)
    )
    gripper_open = float(
        getattr(grasp_cfg, "gripper_open", None)
        if grasp_cfg is not None
        else ctrl.get("gripper_open", reward_cfg.gripper_open)
    )
    stall_gap = float(
        getattr(grasp_cfg, "stall_gap", None)
        if grasp_cfg is not None
        else ctrl.get("stall_gap", reward_cfg.stall_gap)
    )
    hold_close_frames = int(
        getattr(grasp_cfg, "hold_close_frames", None)
        if grasp_cfg is not None
        else ctrl.get("hold_close_frames", 20)
    )

    default_out = (
        "residual_rl_sim"
        if sim
        else ("phase_mix_act" if use_phase_mix else "residual_rl_act")
    )
    out = Path(output_dir) if output_dir.strip() else root / "outputs" / "train" / default_out
    ckpt = checkpoint.strip()
    if base_kind == "scripted":
        ckpt = ckpt or "(scripted)"
        base_policy = None  # wired after SimFollower exists
    else:
        if not ckpt:
            if sim:
                trimmed = root / "outputs" / "train" / f"act_{dataset_name}_trimmed"
                v2 = root / "outputs" / "train" / f"act_{dataset_name}_v2"
                plain = root / "outputs" / "train" / f"act_{dataset_name}"
                if trimmed.is_dir():
                    ckpt = str(trimmed)
                elif v2.is_dir():
                    ckpt = str(v2)
                else:
                    ckpt = str(plain)
            else:
                v2 = root / "outputs" / "train" / f"act_{dataset_name}_v2"
                ckpt = str(
                    v2 if v2.is_dir() else root / "outputs" / "train" / f"act_{dataset_name}"
                )
        base_policy = _load_eval_policy(
            policy_kind=policy,
            policy_base="act",
            checkpoint=ckpt,
            dataset_name=dataset_name,
            root=root,
            device=dev,
            task="",
            camera_names=names,
            image_height=cam_h,
            image_width=cam_w,
            grasp_config="",
            n_action_steps=n_action_steps if n_action_steps is not None else 25,
            recipe=recipe or "",
            low_pass_alpha=0.3,
        )

    if residual_checkpoint.strip():
        agent = ResidualSAC.load(residual_checkpoint.strip(), device=sac_cfg.device)
        # keep buffer empty for new run but reuse weights
        agent.empty_buffer()
        # Prefer YAML max_delta for safety even when warm-starting
        agent.cfg.max_delta_deg = sac_cfg.max_delta_deg
        agent.cfg.alpha = sac_cfg.alpha
        if bool(sac_cfg.use_rgb) != bool(agent.cfg.use_rgb):
            print(
                f"Warning: YAML use_rgb={sac_cfg.use_rgb} vs checkpoint "
                f"use_rgb={agent.cfg.use_rgb} — keeping checkpoint layout.",
                flush=True,
            )
    else:
        agent = ResidualSAC(sac_cfg)

    reward_fn = DenseDepthReward(reward_cfg)

    def _make_policy(base: Any) -> Any:
        if use_phase_mix:
            from so101.rl.phase_mix_policy import PhaseMixPolicy

            return PhaseMixPolicy(
                base,
                agent,
                reward_fn,
                grasp_cfg=grasp_cfg,
                explore=explore,
                far_enter_mm=far_enter_mm,
                near_enter_mm=near_enter_mm,
                base_scale=base_scale,
                residual_scale=residual_scale,
                low_pass_alpha=low_pass_alpha,
                approach_dampen_mm=float(ctrl.get("approach_dampen_mm", 260.0)),
                approach_dampen_scale=float(ctrl.get("approach_dampen_scale", 0.35)),
                auto_close=auto_close,
                auto_close_tol_mm=auto_close_tol_mm,
                gripper_closed=gripper_closed,
                gripper_open=gripper_open,
                stall_gap=stall_gap,
                hold_close_frames=hold_close_frames,
                camera_names=names,
            )
        return ResidualRLPolicy(
            base,
            agent,
            reward_fn,
            explore=explore,
            base_scale=base_scale,
            residual_scale=residual_scale,
            low_pass_alpha=low_pass_alpha,
            auto_close=auto_close,
            auto_close_tol_mm=auto_close_tol_mm,
            gripper_closed=gripper_closed,
            gripper_open=gripper_open,
            stall_gap=stall_gap,
            hold_close_frames=hold_close_frames,
            grasp_cfg=grasp_cfg,
            camera_names=names,
        )

    print(
        f"Control: base_scale={base_scale} residual_scale={residual_scale} "
        f"low_pass={low_pass_alpha} auto_close={auto_close}@{auto_close_tol_mm:.0f}mm "
        f"stall={stall_gap} "
        f"max_delta=±{agent.cfg.max_delta_deg}°",
        flush=True,
    )
    if use_phase_mix:
        print(
            f"Phases: far d>{far_enter_mm:.0f}mm  mid  near d≤{near_enter_mm:.0f}mm",
            flush=True,
        )

    label = "Phase-mix" if use_phase_mix else "Residual RL"
    if sim:
        task_label = (sim_task or "bag_clip").strip().lower()
        print(f"{label} — SIM ({task_label}, no USB/Omen).")
        print(f"Base:     {base_kind}  {ckpt}")
    else:
        print(f"{label} — FOLLOWER + Omen RGB-D (leader OFF).")
        print(f"Base ACT: {ckpt}")
    print(f"Config:   {cfg_path}")
    print(f"Output:   {out}")
    if confirm and not sim:
        input("Confirm hardware, then press Enter (Ctrl-C to abort) ")

    follower: Any
    depth_source: Any
    rest: Any = None
    home_fn: Callable[[], None] | None

    if sim:
        import os
        import sys

        # Viewer / GL:
        # - Linux headless → egl; --sim-viewer needs glfw (egl has no window).
        # - macOS: leave MUJOCO_GL unset (CGL). Forcing glfw under mjpython makes
        #   offscreen Renderer create NSWindows off the Cocoa main thread → abort.
        # - macOS launch_passive still needs the mjpython trampoline.
        if bool(sim_viewer):
            if sys.platform.startswith("linux"):
                if os.environ.get("MUJOCO_GL", "").lower() == "egl":
                    print("[sim] MUJOCO_GL=egl → glfw (required for --sim-viewer)", flush=True)
                os.environ["MUJOCO_GL"] = "glfw"
            from so101.sim.follower import ensure_mjpython_for_viewer

            ensure_mjpython_for_viewer()  # may os.execv; does not return on Darwin
        elif "MUJOCO_GL" not in os.environ and sys.platform.startswith("linux"):
            os.environ["MUJOCO_GL"] = "egl"
        from so101.sim.depth import SimDepthSource
        from so101.sim.follower import DEFAULT_HUB_PATH, SimFollower
        from so101.sim.scripted_base import ScriptedClipReachPolicy, ScriptedCubeReachPolicy

        hub = (hub_path or "").strip() or DEFAULT_HUB_PATH
        task = (sim_task or "bag_clip").strip().lower()
        print(f"Sim task: {task}", flush=True)
        print(f"Hub arm:  {hub}", flush=True)
        follower = SimFollower(
            sim_task=task,
            hub_path=hub,
            episode_length=max(60, int(episode_duration_s * cam_fps) + 30),
            height=cam_h,
            width=cam_w,
            fps=int(cam_fps),
            trust_remote_code=bool(trust_remote_code),
        )
        follower.connect()
        if bool(sim_viewer):
            follower.open_viewer()
        depth_source = SimDepthSource(
            follower, height=cam_h, width=cam_w, max_mm=float(reward_cfg.max_mm)
        )
        depth_source.wait_for_depth("wrist")
        if base_kind == "scripted":
            if task in ("tabletop", "cubes", "cube"):
                base_policy = ScriptedCubeReachPolicy(follower)
            else:
                base_policy = ScriptedClipReachPolicy(follower)
        assert base_policy is not None
        policy_obj = _make_policy(base_policy)

        if want_replay:
            from so101.sim.replay_export import open_sim_replay_dataset

            rname = (replay_dataset or "").strip() or "sim_bag_clip_replay"
            replay_ds = open_sim_replay_dataset(
                name=rname,
                fps=int(cam_fps),
                width=int(cam_w),
                height=int(cam_h),
                root=root,
            )
            replay_tag_list = sim_replay_tags(base_kind)

        def _go_home() -> None:
            print("Sim reset", flush=True)
            follower.reset()

        home_fn = _go_home
        loop_fps = float(cam_fps)
        use_keys = False
    else:
        assert base_policy is not None
        policy_obj = _make_policy(base_policy)
        follower = make_follower(ports, cameras, with_cameras=True)
        follower.connect()
        depth_source = LatestZMQRGBD(cam0.zmq_host, cam0.zmq_port)
        depth_source.wait_for_depth("wrist", timeout_s=20.0)
        home = _dataset_home_qpos(root, dataset_name)
        rest = move_to_rest(follower, root, fallback=home, sleep=time.sleep)
        if rest is None:
            rest = home

        def _go_home() -> None:
            print(f"Home {list(home)}", flush=True)
            interpolate_to_qpos(follower, home, n_steps=80, dt=0.04, sleep=time.sleep)

        home_fn = _go_home
        loop_fps = float(cam0.fps)
        use_keys = True

    try:
        home_fn()
        if use_keys:
            with OperatorKeys(allowed={"a", "q", "e", " "}) as op_keys:
                return run_residual_rl_loop(
                    follower=follower,
                    policy=policy_obj,
                    agent=agent,
                    reward_fn=reward_fn,
                    camera_names=names,
                    fps=loop_fps,
                    depth_source=depth_source,
                    depth_camera_name="wrist",
                    keys=op_keys,
                    num_episodes=num_episodes,
                    episode_duration_s=episode_duration_s,
                    output_dir=out,
                    home_fn=home_fn,
                    replay_dataset=replay_ds,
                    replay_tags=replay_tag_list,
                )
        return run_residual_rl_loop(
            follower=follower,
            policy=policy_obj,
            agent=agent,
            reward_fn=reward_fn,
            camera_names=names,
            fps=loop_fps,
            depth_source=depth_source,
            depth_camera_name="wrist",
            keys=None,
            num_episodes=num_episodes,
            episode_duration_s=episode_duration_s,
            output_dir=out,
            home_fn=home_fn,
            replay_dataset=replay_ds,
            replay_tags=replay_tag_list,
        )
    except KeyboardInterrupt:
        print("\nCtrl-C — parking.", flush=True)
        raise SystemExit(130) from None
    finally:
        try:
            if not sim and rest is not None:
                safe_power_down(
                    follower, resolve_rest_qpos(root, rest), sleep=time.sleep
                )
        finally:
            depth_source.close()
            try:
                follower.disconnect()
            except Exception as exc:  # noqa: BLE001
                print(f"follower disconnect: {exc}", flush=True)
