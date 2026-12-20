"""Run a trained ACT policy on the follower. Omen D405 publisher must be up."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from so101.depth_grasp import format_joint_angles
from so101.hardware import action_dict_from_qpos, qpos_from_obs, rgbs_from_obs


def open_success_dataset(
    *,
    base_dataset_name: str,
    success_dataset_name: str = "",
    root: Path | None = None,
) -> Any:
    """Create or resume ``{base}_eval`` for autonomous success trajectories."""
    from so101.config import project_root
    from so101.dataset import JOINT_NAMES, DatasetMeta, SO101Dataset

    proj = Path(root) if root is not None else project_root()
    base = SO101Dataset(proj / "data" / "datasets" / base_dataset_name)
    name = (success_dataset_name or "").strip() or f"{base_dataset_name}_eval"
    dest = proj / "data" / "datasets" / name
    fresh = DatasetMeta(
        name=name,
        fps=base.meta.fps,
        joint_names=list(JOINT_NAMES),
        camera_name=base.meta.camera_name,
        camera_names=base.meta.names(),
        camera_width=base.meta.camera_width,
        camera_height=base.meta.camera_height,
        task=base.meta.task,
        episode_count=0,
        use_depth=base.meta.use_depth,
        depth_camera_name=base.meta.depth_camera_name,
        depth_camera_names=base.meta.depth_names(),
    )
    if (dest / "meta.json").is_file():
        dataset = SO101Dataset(dest)
        if dataset.meta.episode_count == 0:
            return SO101Dataset.create(dest, fresh)
        if dataset.meta.names() != fresh.names() or bool(dataset.meta.use_depth) != bool(fresh.use_depth):
            raise ValueError(
                f"Success dataset at {dest} cameras={list(dataset.meta.names())} "
                f"use_depth={dataset.meta.use_depth} does not match {base_dataset_name}."
            )
        if (
            dataset.meta.camera_width != fresh.camera_width
            or dataset.meta.camera_height != fresh.camera_height
        ):
            raise ValueError(
                f"Success dataset at {dest} resolution "
                f"{dataset.meta.camera_width}x{dataset.meta.camera_height} "
                f"!= {fresh.camera_width}x{fresh.camera_height}"
            )
        print(f"Resuming success demos {dest} with {dataset.meta.episode_count} episodes", flush=True)
        return dataset
    print(f"Creating success demo dataset {dest}", flush=True)
    return SO101Dataset.create(dest, fresh)


def _dataset_home_qpos(
    root: Path,
    dataset_name: str,
    *,
    protocol_path: str | Path | None = None,
) -> tuple[float, ...]:
    """Episode start / between-episode pose.

    Order: ``config/home_qpos.yaml`` → protocol ``home_qpos`` → mean demo
    start (named dataset → strip ``_eval``).
    """
    from so101.dataset import SO101Dataset
    from so101.home import load_home_qpos, mean_start_qpos

    root = Path(root)
    configured = load_home_qpos(root)
    if configured is not None:
        print(
            "Home: using config/home_qpos.yaml "
            f"{[round(float(x), 3) for x in configured]}",
            flush=True,
        )
        return tuple(float(x) for x in configured)

    proto = protocol_path
    if proto is None:
        candidate = root / "config" / "eval" / "bag_clip_in_bowl.yaml"
        if candidate.is_file():
            proto = candidate
    if proto:
        from so101.eval_protocol import load_protocol

        loaded = load_protocol(proto)
        if loaded.home_qpos is not None:
            print(
                f"Home: using protocol home_qpos ({proto})",
                flush=True,
            )
            return tuple(float(x) for x in loaded.home_qpos)

    candidates: list[str] = [dataset_name]
    if dataset_name.endswith("_eval"):
        candidates.append(dataset_name[: -len("_eval")])
    # Common mistake: pick trimmed_eval / bag_clip_eval as the "dataset" in the menu.
    if dataset_name.endswith("_trimmed_eval"):
        candidates.append(dataset_name.replace("_trimmed_eval", "_trimmed"))
    tried: list[str] = []
    for name in candidates:
        if not name or name in tried:
            continue
        tried.append(name)
        path = root / "data" / "datasets" / name
        if not (path / "meta.json").is_file():
            continue
        ds = SO101Dataset(path)
        if ds.meta.episode_count < 1:
            continue
        print(f"Home: mean of episode starts in dataset {name!r}", flush=True)
        return tuple(float(x) for x in mean_start_qpos(ds))

    raise ValueError(
        f"No home pose for dataset {dataset_name!r}. "
        "Run: python -m so101 capture-home   "
        "or set config/home_qpos.yaml / protocol home_qpos."
    )


def _checkpoint_camera_names(checkpoint: str, root: Path) -> list[str] | None:
    """Read ``camera_names`` from a train-run ``config.json``, if present."""
    import json

    raw = (checkpoint or "").strip()
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = root / path
    for cand in (path / "config.json", path.parent / "config.json"):
        if not cand.is_file():
            continue
        try:
            data = json.loads(cand.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        cams = data.get("camera_names")
        if isinstance(cams, list) and cams:
            return [str(c) for c in cams]
    return None


def run_eval_loop(
    *,
    follower: Any,
    policy: Any,
    camera_name: str | None = None,
    camera_names: list[str] | None = None,
    fps: int,
    duration_s: float,
    max_steps: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.perf_counter,
    should_stop: Callable[[], bool] | None = None,
    depth_source: Any | None = None,
    depth_camera_name: str = "wrist",
    writer: Any | None = None,
) -> int:
    names = list(camera_names) if camera_names else [str(camera_name)]
    policy.reset()
    t0 = now()
    steps = 0
    use_depth = bool(getattr(getattr(policy, "cfg", None), "use_depth", False))
    record_depth_names: tuple[str, ...] = ()
    if writer is not None:
        record_depth_names = tuple(writer.dataset.meta.depth_names())
        # Writer cameras are the source of truth for saved frames.
        names = list(writer.dataset.meta.names())
    while True:
        if max_steps is not None and steps >= max_steps:
            break
        if now() - t0 >= duration_s:
            break
        if should_stop is not None and should_stop():
            break
        loop_t = now()
        obs = None
        last_cam_err: BaseException | None = None
        for _attempt in range(40):
            try:
                obs = follower.get_observation()
                break
            except TimeoutError as e:
                # Wi-Fi ZMQ can briefly exceed the 1s read_latest age limit.
                last_cam_err = e
                sleep(0.05)
        if obs is None:
            assert last_cam_err is not None
            raise last_cam_err
        images = rgbs_from_obs(obs, names)
        image = images[0] if len(images) == 1 else images
        depth_u16 = None
        depths: dict[str, Any] | None = None
        if use_depth or record_depth_names:
            if depth_source is None:
                raise RuntimeError("depth_source required when policy/dataset uses depth")
            if record_depth_names:
                depths = {}
                for dname in record_depth_names:
                    z = depth_source.latest_depth(dname)
                    if z is None and hasattr(depth_source, "wait_for_depth"):
                        z = depth_source.wait_for_depth(dname, timeout_s=8.0)
                    if z is None:
                        raise RuntimeError(f"No depth frame yet for {dname!r}")
                    depths[dname] = z
                depth_u16 = depths.get(depth_camera_name)
                if depth_u16 is None:
                    depth_u16 = next(iter(depths.values()))
            else:
                depth_u16 = depth_source.latest_depth(depth_camera_name)
                if depth_u16 is None and hasattr(depth_source, "wait_for_depth"):
                    depth_u16 = depth_source.wait_for_depth(depth_camera_name, timeout_s=8.0)
                if depth_u16 is None:
                    raise RuntimeError(f"No depth frame yet for {depth_camera_name!r}")
        qpos = qpos_from_obs(obs)
        action = policy.select_action(image, qpos, depth_u16=depth_u16)
        follower.send_action(action_dict_from_qpos(action))
        # Periodic joint dump (default ~1 Hz at 15 fps). LOG_JOINTS=0 disables.
        try:
            every = int(os.environ.get("LOG_JOINTS", "15"))
        except ValueError:
            every = 15
        if every > 0 and steps % every == 0:
            print(
                f"[joints] step={steps} qpos | {format_joint_angles(qpos)} "
                f"|| cmd | {format_joint_angles(action)}",
                flush=True,
            )
        if writer is not None:
            writer.add_frame(
                state=qpos,
                action=np.asarray(action, dtype=np.float32).reshape(-1),
                timestamp=time.time(),
                images={name: img for name, img in zip(names, images, strict=True)},
                depths=depths,
                depth_u16=None if depths is not None else depth_u16,
            )
        try:
            from so101.live_viz import publish_live_joints

            skill = getattr(policy, "last_skill_probs", None)
            phase = getattr(policy, "last_phase", None)
            payload = None
            if isinstance(skill, dict):
                payload = {"phase": phase, "probs": skill}
            publish_live_joints(qpos, action, step=steps, skill=payload)
        except Exception:
            pass
        steps += 1
        leftover = (1.0 / fps) - (now() - loop_t)
        if leftover > 0:
            sleep(leftover)
    return steps


def _load_eval_policy(
    *,
    policy_kind: str,
    policy_base: str,
    checkpoint: str,
    dataset_name: str,
    root: Path,
    device: str,
    task: str,
    camera_names: list[str],
    image_height: int,
    image_width: int,
    grasp_config: str,
    recipe: str = "",
    n_action_steps: int | None = None,
    async_replan: bool | None = None,
    replan_threshold: int | None = None,
    low_pass_alpha: float | None = None,
    max_delta_deg: float | None = None,
    gripper_max_delta_deg: float | None = None,
    freespace_scale: float | None = None,
    residual_checkpoint: str = "",
    gemini_config: str = "",
    hl_policy: str = "",
    clear_prompt: str = "",
    gemini_model: str = "",
    gemini_poll_s: float | None = None,
    target_name: str = "",
) -> Any:
    from so101.algorithms import LoadContext, load_policy
    from so101.recipe import default_gemfuse_recipe_path, default_smolvla_recipe_path

    recipe_path = (recipe or "").strip()
    policy_l = policy_kind.strip().lower()
    if not recipe_path and policy_l == "gemfuse":
        default = default_gemfuse_recipe_path(root)
        if default.is_file():
            recipe_path = str(default)
    elif not recipe_path and low_pass_alpha is None and (
        policy_l == "smolvla" or (policy_l == "hybrid" and policy_base.strip().lower() == "smolvla")
    ):
        default = default_smolvla_recipe_path(root)
        if default.is_file():
            recipe_path = str(default)

    ctx = LoadContext(
        checkpoint=checkpoint,
        dataset_name=dataset_name,
        root=root,
        device=device,
        task=task,
        camera_names=tuple(camera_names),
        image_height=image_height,
        image_width=image_width,
        grasp_config=grasp_config,
        policy_base=policy_base,
        recipe=recipe_path,
        n_action_steps=n_action_steps,
        async_replan=async_replan,
        replan_threshold=replan_threshold,
        low_pass_alpha=low_pass_alpha,
        max_delta_deg=max_delta_deg,
        gripper_max_delta_deg=gripper_max_delta_deg,
        freespace_scale=freespace_scale,
        residual_checkpoint=residual_checkpoint,
        gemini_config=gemini_config,
        hl_policy=hl_policy,
        clear_prompt=clear_prompt,
        gemini_model=gemini_model,
        gemini_poll_s=gemini_poll_s,
        target_name=target_name,
    )
    return load_policy(policy_kind, ctx)


def _parse_home_qpos_override(raw: str) -> tuple[float, ...] | None:
    """Parse 6 comma-separated joint angles (deg) from CLI arg or SO101_EVAL_HOME_QPOS."""
    text = (raw or os.environ.get("SO101_EVAL_HOME_QPOS", "")).strip()
    if not text:
        return None
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) != 6:
        raise ValueError(f"--home-qpos requires 6 comma-separated floats (deg), got {raw!r}")
    return tuple(float(p) for p in parts)


def eval_from_env(
    *,
    checkpoint: str = "",
    dataset_name: str = "so101_bag_clip_bowl",
    duration_s: float = 60.0,
    confirm: bool = True,
    protocol: str = "",
    n_trials: int | None = None,
    keys: Any | None = None,
    reset_confirm: Callable[..., None] | None = None,
    output_dir: Path | None = None,
    policy: str = "act",
    policy_base: str = "smolvla",
    grasp_config: str = "",
    task: str = "",
    recipe: str = "",
    n_action_steps: int | None = None,
    async_replan: bool | None = None,
    replan_threshold: int | None = None,
    low_pass_alpha: float | None = None,
    max_delta_deg: float | None = None,
    fps: int | None = None,
    freespace_scale: float | None = None,
    residual_checkpoint: str = "",
    gemini_config: str = "",
    save_successes: bool = True,
    success_dataset: str = "",
    hl_policy: str = "",
    clear_prompt: str = "",
    gemini_model: str = "",
    gemini_poll_s: float | None = None,
    target_name: str = "",
    home_qpos: str = "",
) -> int:
    from dataclasses import replace

    from so101.config import load_cameras, load_ports, project_root
    from so101.hardware import make_follower
    from so101.home import interpolate_to_qpos, move_to_rest, resolve_rest_qpos, safe_power_down
    from so101.keys import OperatorKeys
    from so101.train import detect_device

    root = project_root()
    ports = load_ports()
    cameras = load_cameras()
    cam0 = cameras[0]
    names = [c.name for c in cameras]
    # Prefer cameras the checkpoint was trained on (e.g. overhead,base only).
    ckpt_cams = _checkpoint_camera_names(checkpoint, root)
    if ckpt_cams:
        available = {c.name for c in cameras}
        missing = [n for n in ckpt_cams if n not in available]
        if missing:
            raise ValueError(
                f"Checkpoint cameras {ckpt_cams} missing from camera.env {[c.name for c in cameras]} "
                f"(missing {missing})"
            )
        names = list(ckpt_cams)
        print(f"Using checkpoint cameras: {names}", flush=True)
    device = detect_device()
    eval_fps = int(fps) if (fps is not None and int(fps) > 0) else cam0.fps
    proto_path = protocol.strip()
    task_text = task.strip()
    if not task_text and proto_path:
        from so101.eval_protocol import load_protocol

        task_text = load_protocol(proto_path).task
    if not task_text:
        task_text = "Place bag clip in bowl"

    policy_obj = _load_eval_policy(
        policy_kind=policy,
        policy_base=policy_base,
        checkpoint=checkpoint,
        dataset_name=dataset_name,
        root=root,
        device=device,
        task=task_text,
        camera_names=names,
        image_height=cam0.height,
        image_width=cam0.width,
        grasp_config=grasp_config,
        recipe=recipe,
        n_action_steps=n_action_steps,
        async_replan=async_replan,
        replan_threshold=replan_threshold,
        low_pass_alpha=low_pass_alpha,
        max_delta_deg=max_delta_deg,
        freespace_scale=freespace_scale,
        residual_checkpoint=residual_checkpoint,
        gemini_config=gemini_config,
        hl_policy=hl_policy,
        clear_prompt=clear_prompt,
        gemini_model=gemini_model,
        gemini_poll_s=gemini_poll_s,
        target_name=target_name,
    )
    use_depth = bool(getattr(getattr(policy_obj, "cfg", None), "use_depth", False))
    depth_name = getattr(getattr(policy_obj, "cfg", None), "depth_camera_name", "wrist")
    ckpt_label = checkpoint or f"{policy}/{policy_base if policy == 'hybrid' else policy}"
    print("EVAL: follower USB + 12V ON. Leader can be OFF. Omen publisher must be streaming.")
    policy_l = policy.strip().lower()
    print(f"Policy kind: {policy}" + (f"  base={policy_base}" if policy_l == "hybrid" else ""))
    if (residual_checkpoint or "").strip() or policy_l in {
        "residual-rl",
        "residual_rl",
        "phase-mix",
        "phase_mix",
    }:
        default_res = (
            "outputs/train/phase_mix_act"
            if policy_l in {"phase-mix", "phase_mix"}
            else "outputs/train/residual_rl_act"
        )
        print(f"Residual: {residual_checkpoint or default_res}")
    if policy_l in {"phase-mix", "phase_mix"}:
        far = getattr(policy_obj, "far_enter_mm", 280.0)
        near = getattr(policy_obj, "near_enter_mm", 180.0)
        print(f"Phases: far d>{far:.0f}mm  mid  near d≤{near:.0f}mm")
    effective_recipe = recipe.strip()
    if not effective_recipe and low_pass_alpha is None and (
        policy_l == "smolvla" or (policy_l == "hybrid" and policy_base.strip().lower() == "smolvla")
    ):
        cand_smol = root / "config" / "recipes" / "smolvla_smooth.yaml"
        if cand_smol.is_file():
            effective_recipe = f"{cand_smol} (default)"
    if effective_recipe or any(
        v is not None
        for v in (n_action_steps, async_replan, replan_threshold, low_pass_alpha, max_delta_deg, freespace_scale)
    ):
        print(
            "Recipe:"
            + (f" path={effective_recipe}" if effective_recipe else " (CLI overrides)")
            + (f" n_action_steps={n_action_steps}" if n_action_steps is not None else "")
            + (f" async_replan={async_replan}" if async_replan is not None else "")
            + (f" replan_threshold={replan_threshold}" if replan_threshold is not None else "")
            + (f" low_pass={low_pass_alpha}" if low_pass_alpha is not None else "")
            + (f" max_delta_deg={max_delta_deg}" if max_delta_deg is not None else "")
            + (f" freespace={freespace_scale}" if freespace_scale is not None else "")
        )
    if ckpt_cams:
        use_depth = bool(getattr(getattr(policy_obj, "cfg", None), "use_depth", False))
    if use_depth:
        print(f"Depth: {depth_name} uint16 from ZMQ (Omen publisher must not use --no-depth)")
        if policy_l in {
            "hybrid",
            "phase-mix",
            "phase_mix",
            "depth-only",
            "depth_only",
            "center-depth",
            "center_depth",
        }:
            print(f"Depth grasp: {grasp_config or 'defaults (config/hybrid_grasp.yaml recommended)'}")
    cam_label = ",".join(names)
    if proto_path:
        print(f"Policy {ckpt_label}  camera={cam_label}  {cam0.width}x{cam0.height}@{eval_fps}Hz  protocol={proto_path}")
    else:
        print(f"Policy {ckpt_label}  camera={cam_label}  {cam0.width}x{cam0.height}@{eval_fps}Hz  duration={duration_s}s")
    if confirm:
        input("Confirm hardware, then press Enter (Ctrl-C to abort) ")

    follower = make_follower(ports, cameras, with_cameras=True)
    follower.connect()
    depth_source = None
    rest_pose = None
    if use_depth:
        from so101.zmq_rgbd import LatestZMQRGBD

        from so101.config import resolve_depth_zmq_host

        depth_host = resolve_depth_zmq_host(cam0.zmq_host, cam0.zmq_port)
        if depth_host != cam0.zmq_host:
            print(f"Depth: reading from {depth_host}:{cam0.zmq_port} because {cam0.zmq_host} has no depth", flush=True)
        depth_source = LatestZMQRGBD(depth_host, cam0.zmq_port)
    explicit_home = _parse_home_qpos_override(home_qpos)
    try:
        if explicit_home is not None:
            home = explicit_home
            print(f"Home: using explicit --home-qpos {list(home)}", flush=True)
            interpolate_to_qpos(follower, home, n_steps=80, dt=0.04, sleep=time.sleep)
            rest_pose = np.asarray(home, dtype=np.float32)
        else:
            home = _dataset_home_qpos(root, dataset_name)
            rest_pose = move_to_rest(follower, root, fallback=home, sleep=time.sleep)
            if rest_pose is None:
                rest_pose = np.asarray(home, dtype=np.float32)
        if proto_path:
            from so101.eval_protocol import load_protocol, run_protocol

            loaded = load_protocol(proto_path)
            # Prefer the resolved episode home (config/home_qpos.yaml wins).
            loaded = replace(loaded, home_qpos=home)
            print(f"Home qpos={list(loaded.home_qpos)}  steps={loaded.home_steps}  dt={loaded.home_dt}s")
            run_id = time.strftime("%Y%m%d_%H%M%S")
            safe_name = Path(str(ckpt_label).replace("/", "_")).name
            run_dir = Path(output_dir) if output_dir else root / "outputs" / "eval" / safe_name / run_id
            success_ds = None
            if save_successes:
                success_ds = open_success_dataset(
                    base_dataset_name=dataset_name,
                    success_dataset_name=success_dataset,
                    root=root,
                )
            if (
                depth_source is None
                and success_ds is not None
                and success_ds.meta.depth_names()
            ):
                from so101.zmq_rgbd import LatestZMQRGBD

                print(
                    "Depth: saving success trials from ZMQ "
                    f"({', '.join(success_ds.meta.depth_names())})",
                    flush=True,
                )
                from so101.config import resolve_depth_zmq_host

                depth_host = resolve_depth_zmq_host(cam0.zmq_host, cam0.zmq_port)
                print(
                    f"Depth: reading from {depth_host}:{cam0.zmq_port} (cameras on {cam0.zmq_host})",
                    flush=True,
                )
                depth_source = LatestZMQRGBD(depth_host, cam0.zmq_port)
            kw = dict(
                protocol=loaded,
                follower=follower,
                policy=policy_obj,
                camera_names=names,
                fps=eval_fps,
                run_dir=run_dir,
                n_trials=n_trials,
                reset_confirm=reset_confirm,
                depth_source=depth_source,
                depth_camera_name=depth_name,
                success_dataset=success_ds,
                policy_tag=policy if policy != "hybrid" else f"hybrid-{policy_base}",
            )
            if keys is not None:
                summary = run_protocol(keys=keys, **kw)
            else:
                with OperatorKeys(
                    allowed={
                        " ",
                        "\n",
                        "\r",
                        "a",
                        "b",
                        "c",
                        "y",
                        "n",
                        "s",
                        "f",
                        "0",
                        "1",
                        "3",
                        "5",
                        "7",
                        "9",
                    }
                ) as op_keys:
                    summary = run_protocol(keys=op_keys, **kw)
            return int(summary["n_success"])
        if policy_l in {"depth-only", "depth_only"}:
            # Demo home aims the wrist away from the table mark; depth-only has no
            # RGB approach, so staying at rest (or current pose) is required.
            print(
                "Depth-only: skipping demo-home. Wrist D405 must see the object "
                "(overhead depth on the dashboard is not enough).",
                flush=True,
            )
            if depth_source is not None:
                from so101.depth_grasp import nearest_depth_blob

                grasp = getattr(policy_obj, "grasp", None)
                cfg = getattr(grasp, "cfg", None)
                deadline = time.perf_counter() + 45.0
                print("Waiting for a wrist depth blob… (teleop over the clip if needed)", flush=True)
                while time.perf_counter() < deadline:
                    z = depth_source.latest_depth(depth_name)
                    if z is not None and cfg is not None:
                        blob = nearest_depth_blob(
                            z,
                            roi_frac=float(cfg.track_roi_frac),
                            min_mm=float(cfg.min_mm),
                            max_mm=float(cfg.max_mm),
                            band_mm=float(cfg.track_band_mm),
                        )
                        if blob is not None:
                            print(
                                f"Wrist blob at {blob[2]:.0f}mm ox={blob[0]:+.2f} — starting",
                                flush=True,
                            )
                            break
                    time.sleep(0.1)
                else:
                    print(
                        "No wrist blob yet — starting anyway (arm will hold until depth appears).",
                        flush=True,
                    )
        else:
            print(f"Home qpos={list(home)}")
            interpolate_to_qpos(follower, home, n_steps=80, dt=0.04, sleep=time.sleep)
        return run_eval_loop(
            follower=follower,
            policy=policy_obj,
            camera_names=names,
            fps=eval_fps,
            duration_s=duration_s,
            depth_source=depth_source,
            depth_camera_name=depth_name,
        )
    except KeyboardInterrupt:
        print("\nCtrl-C — parking arm before disconnect.", flush=True)
        raise SystemExit(130) from None
    finally:
        try:
            park_pose = (
                rest_pose
                if explicit_home is not None
                else resolve_rest_qpos(root, rest_pose)
            )
            safe_power_down(follower, park_pose, sleep=time.sleep)
        finally:
            if depth_source is not None:
                depth_source.close()
            if hasattr(policy_obj, "close"):
                try:
                    policy_obj.close()
                except Exception:  # noqa: BLE001
                    pass
            try:
                follower.disconnect()
            except Exception as exc:  # noqa: BLE001
                print(f"disconnect: {exc}", flush=True)
