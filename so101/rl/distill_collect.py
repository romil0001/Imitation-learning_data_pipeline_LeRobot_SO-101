"""Roll out phase-mix (or hybrid) and log teacher actions for ACT distillation.

Phase-mix specialists + router are the teacher. ``select_action`` returns are
written to ``action.npy`` so a single ACT can behaviour-clone the mixture.
Gripper stays whatever the teacher commanded (discrete close/open — not averaged).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from so101.dataset.tags import distill_tags
from so101.eval import open_success_dataset, run_eval_loop


def open_distill_dataset(
    *,
    base_dataset_name: str,
    distill_dataset_name: str = "",
    root: Path | None = None,
) -> Any:
    """Create or resume ``{base}_phase_mix_distill`` (same schema as demos)."""
    name = (distill_dataset_name or "").strip() or f"{base_dataset_name}_phase_mix_distill"
    return open_success_dataset(
        base_dataset_name=base_dataset_name,
        success_dataset_name=name,
        root=root,
    )


def distill_collect_from_env(
    *,
    dataset_name: str = "so101_bag_clip_bowl",
    distill_dataset: str = "",
    checkpoint: str = "",
    residual_checkpoint: str = "",
    grasp_config: str = "config/hybrid_grasp.yaml",
    policy: str = "phase-mix",
    num_episodes: int = 20,
    episode_duration_s: float = 60.0,
    confirm: bool = True,
    task: str = "Place bag clip in bowl",
) -> int:
    """Collect teacher rollouts. Keys: Space/e=save episode  n=discard  q=quit."""
    from so101.config import load_cameras, load_ports, project_root
    from so101.dataset import EpisodeWriter, compute_stats, write_stats
    from so101.eval import _checkpoint_camera_names, _dataset_home_qpos, _load_eval_policy
    from so101.hardware import make_follower
    from so101.home import interpolate_to_qpos, move_to_rest, resolve_rest_qpos, safe_power_down
    from so101.keys import OperatorKeys
    from so101.train import detect_device

    root = project_root()
    ports = load_ports()
    cameras = load_cameras()
    cam0 = cameras[0]
    names = [c.name for c in cameras]
    ckpt = (checkpoint or "").strip() or str(root / "outputs" / "train" / f"act_{dataset_name}")
    ckpt_cams = _checkpoint_camera_names(ckpt, root)
    if ckpt_cams:
        available = {c.name for c in cameras}
        missing = [n for n in ckpt_cams if n not in available]
        if missing:
            raise ValueError(
                f"Checkpoint cameras {ckpt_cams} missing from camera.env "
                f"(missing {missing})"
            )
        names = list(ckpt_cams)
        print(f"Using checkpoint cameras: {names}", flush=True)

    residual = (residual_checkpoint or "").strip()
    if not residual and policy.strip().lower() in {"phase-mix", "phase_mix"}:
        residual = str(root / "outputs" / "train" / "phase_mix_act")

    device = detect_device()
    policy_obj = _load_eval_policy(
        policy_kind=policy,
        policy_base="act",
        checkpoint=ckpt,
        dataset_name=dataset_name,
        root=root,
        device=device,
        task=task,
        camera_names=names,
        image_height=cam0.height,
        image_width=cam0.width,
        grasp_config=grasp_config,
        residual_checkpoint=residual,
    )
    use_depth = bool(getattr(getattr(policy_obj, "cfg", None), "use_depth", False))
    depth_name = str(getattr(getattr(policy_obj, "cfg", None), "depth_camera_name", "wrist"))

    ds = open_distill_dataset(
        base_dataset_name=dataset_name,
        distill_dataset_name=distill_dataset,
        root=root,
    )
    tags = distill_tags(policy)

    print("DISTILL: follower USB + 12V ON. Leader OFF. Omen streaming.")
    print(f"Teacher: {policy}  checkpoint={ckpt}")
    if residual:
        print(f"Residual: {residual}")
    print(f"Dest: {ds.root}  episodes×{num_episodes}  duration={episode_duration_s:.0f}s")
    print(
        "Keys: C=save teacher episode  B=discard  A=quit\n"
        "Episodes start on their own; score with C/B/A (during or after the rollout).",
        flush=True,
    )
    if confirm:
        input("Confirm hardware, then press Enter (Ctrl-C to abort) ")

    follower = make_follower(ports, cameras, with_cameras=True)
    follower.connect()
    depth_source = None
    if use_depth or ds.meta.depth_names():
        from so101.zmq_rgbd import LatestZMQRGBD

        depth_source = LatestZMQRGBD(cam0.zmq_host, cam0.zmq_port)
        use_depth = True
    rest_pose = None
    saved = 0
    try:
        home = _dataset_home_qpos(root, dataset_name)
        rest_pose = move_to_rest(follower, root, fallback=home, sleep=time.sleep)
        if rest_pose is None:
            rest_pose = np.asarray(home, dtype=np.float32)

        with OperatorKeys(allowed={"a", "b", "c"}) as keys:
            for ep_i in range(int(num_episodes)):
                if keys.poll() == "a":
                    print("Quit", flush=True)
                    break
                interpolate_to_qpos(follower, home, n_steps=40, dt=0.04, sleep=time.sleep)
                idx = ds.next_episode_index()
                writer = EpisodeWriter(
                    ds,
                    idx,
                    source="distill",
                    intervention=False,
                    tags=tags,
                )
                print(
                    f"Episode {ep_i + 1}/{num_episodes} → {idx:06d}  "
                    f"(C=save  B=discard  A=quit)",
                    flush=True,
                )

                # None = not scored yet (must press C/B after timeout).
                outcome: dict[str, bool | None] = {"save": None, "quit": False}

                def should_stop() -> bool:
                    k = keys.poll()
                    if k == "c":
                        outcome["save"] = True
                        print("[distill] C — save", flush=True)
                        return True
                    if k == "b":
                        outcome["save"] = False
                        print("[distill] B — discard", flush=True)
                        return True
                    if k == "a":
                        outcome["save"] = False
                        outcome["quit"] = True
                        print("[distill] A — quit", flush=True)
                        return True
                    return False

                steps = run_eval_loop(
                    follower=follower,
                    policy=policy_obj,
                    camera_names=names,
                    fps=cam0.fps,
                    duration_s=float(episode_duration_s),
                    should_stop=should_stop,
                    depth_source=depth_source,
                    depth_camera_name=depth_name,
                    writer=writer,
                )
                if outcome["quit"]:
                    writer.abort()
                    print("Quit", flush=True)
                    break
                if outcome["save"] is None:
                    print(
                        f"Episode ended ({steps} steps) — score: C=save  B=discard  A=quit",
                        flush=True,
                    )
                    while outcome["save"] is None and not outcome["quit"]:
                        should_stop()
                        time.sleep(0.05)
                if outcome["quit"]:
                    writer.abort()
                    print("Quit", flush=True)
                    break
                if not outcome["save"] or steps < 2:
                    writer.abort()
                    print(f"Discarded episode ({steps} steps)", flush=True)
                    continue
                folder = writer.save()
                saved += 1
                print(f"Saved teacher episode {idx:06d}  steps={steps} → {folder}", flush=True)

        if saved > 0:
            print("Computing dataset stats…", flush=True)
            write_stats(ds.root, compute_stats(ds))
        print(f"Distill collect done  saved={saved}  dest={ds.root}", flush=True)
        return saved
    finally:
        safe_power_down(follower, resolve_rest_qpos(root, rest_pose), sleep=time.sleep)
        follower.disconnect()
        if depth_source is not None and hasattr(depth_source, "close"):
            try:
                depth_source.close()
            except Exception:
                pass
