"""python -m so101 {record,dagger,pseudo-dagger,residual-rl,distill,train,eval,replay,replay-capture,sim-copy,inspect,qa,demo-score,convert,algorithms,capture-home,link-check,remote-cam}"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _dataset_dir(name: str) -> Path:
    from so101.config import project_root

    return project_root() / "data" / "datasets" / name


def cmd_train_ik(args: argparse.Namespace) -> int:
    from so101.config import project_root
    from so101.ik_learner import default_checkpoint, train_ik_learner

    root = None
    if args.dataset_dir:
        root = Path(args.dataset_dir)
    elif str(args.dataset or "").strip():
        root = _dataset_dir(str(args.dataset).strip())
    model, metrics = train_ik_learner(
        samples=int(args.samples),
        epochs=int(args.epochs),
        seed=int(args.seed),
        dataset_root=root,
    )
    out = Path(args.output) if str(args.output or "").strip() else default_checkpoint()
    if not out.is_absolute():
        out = project_root() / out
    model.save(out)
    print(json.dumps({"checkpoint": str(out), **metrics}, indent=2))
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    from so101.dataset import SO101Dataset

    root = Path(args.dataset_dir) if args.dataset_dir else _dataset_dir(args.dataset)
    ds = SO101Dataset(root)
    print(json.dumps(ds.meta.to_dict(), indent=2))
    stats_path = root / "stats.json"
    if stats_path.is_file():
        print("stats.json:")
        print(stats_path.read_text())
    for i in range(ds.meta.episode_count):
        ep = ds.load_episode(i)
        from so101.dataset.tags import effective_tags

        tags = effective_tags(ep.tags, source=ep.source, intervention=ep.intervention)
        print(
            f"episode {i:06d}  frames={ep.num_frames}  "
            f"source={ep.source}  intervention={ep.intervention}  "
            f"tags={tags}  "
            f"videos={sorted((ep.video_paths or {ep.camera_name: ep.video_path}).keys())}"
            + (f"  depth={ep.depth_path.name}" if ep.depth_path else "")
        )
    return 0


def cmd_qa(args: argparse.Namespace) -> int:
    """Idle-trim + grasp/release/home QA; optionally write a filtered dataset copy."""
    from so101.dataset import QaConfig, SO101Dataset, analyze_dataset, report_table, write_filtered_dataset
    from so101.dataset.quality import load_home_qpos

    root = Path(args.dataset_dir) if args.dataset_dir else _dataset_dir(args.dataset)
    ds = SO101Dataset(root)
    protocol = (args.protocol or "").strip()
    home = load_home_qpos(Path(protocol)) if protocol else None
    cfg = QaConfig(
        gripper_closed=float(args.gripper_closed),
        gripper_open=float(args.gripper_open),
        idle_speed_deg_s=float(args.idle_speed),
        min_idle_len=int(args.min_idle_len),
        home_tol_deg=float(args.home_tol),
        duration_min_s=float(args.duration_min),
        duration_max_s=float(args.duration_max),
        require_start_open=not args.allow_start_closed,
        require_grasp=not args.allow_no_grasp,
        require_release=not args.allow_no_release,
        trim_mid_idle=not args.no_mid_idle_trim,
    )
    reports = analyze_dataset(ds, cfg=cfg, home_qpos=home)
    print(report_table(reports))
    n_pass = sum(1 for r in reports if r.passed)
    home_list = None if home is None else [round(float(x), 3) for x in home]
    print(f"QA summary: {n_pass}/{len(reports)} passed  home={home_list}")

    if args.write_filtered:
        dest_name = (args.output_dataset or "").strip() or f"{args.dataset}_trimmed"
        dest = Path(args.output_dir) if args.output_dir else _dataset_dir(dest_name)
        exclude = frozenset(
            s.strip() for s in (args.exclude_sources or "").split(",") if s.strip()
        )
        # Never pull distill / broken pseudo into the BC corpus by default.
        if not exclude:
            exclude = frozenset({"distill", "pseudo_dagger"})
        summary = write_filtered_dataset(
            root,
            dest,
            cfg=cfg,
            home_qpos=home,
            only_passing=not args.keep_failing,
            exclude_sources=exclude,
        )
        print(
            f"Wrote filtered dataset {dest}  "
            f"{summary['n_written']}/{summary['n_source']} episodes  "
            f"(qa_pass={summary['n_passed_qa']})"
        )
        print(f"Filter log: {dest / 'qa_filter.json'}")
    # Always exit 0 so scripts can report then write; callers inspect the table.
    return 0


def cmd_demo_score(args: argparse.Namespace) -> int:
    from so101.dataset import DemoScoreConfig, write_demo_scored_dataset

    src = Path(args.dataset_dir) if args.dataset_dir else _dataset_dir(args.dataset)
    dest_name = (args.output_dataset or "").strip() or f"{Path(src).name}_demo_score"
    dest = Path(args.output_dir) if args.output_dir else _dataset_dir(dest_name)
    eval_ds = None
    if args.eval_dataset:
        eval_ds = (
            Path(args.eval_dataset)
            if Path(args.eval_dataset).is_dir()
            else _dataset_dir(args.eval_dataset)
        )
    summary = write_demo_scored_dataset(
        src,
        dest,
        eval_success_dataset=eval_ds,
        cfg=DemoScoreConfig(keep_frac=float(args.keep_frac)),
        keep_frac=float(args.keep_frac),
    )
    print(
        f"Demo-SCORE kept {summary['n_written']}/{summary['n_source']} → {dest}  "
        f"(keep_frac={summary['keep_frac']})"
    )
    print(f"Log: {dest / 'demo_score.json'}")
    return 0


def cmd_record(args: argparse.Namespace) -> int:
    if bool(getattr(args, "sim", False)):
        from so101.record import record_from_sim

        ds = str(args.dataset or "").strip()
        if not ds or ds == "so101_bag_clip_bowl":
            ds = "so101_bag_clip_sim_teleop"
        record_from_sim(
            dataset_name=ds,
            num_episodes=args.num_episodes,
            task=args.task,
            condition=getattr(args, "condition", "") or "",
            confirm=not args.yes,
            sim_viewer=bool(getattr(args, "sim_viewer", False)),
            use_depth=not bool(getattr(args, "no_depth", False)),
            cameras=str(getattr(args, "cameras", "") or "wrist,overhead,base"),
            mock_leader=bool(getattr(args, "mock_leader", False)),
            hub_path=str(getattr(args, "hub_path", "") or ""),
            auto_frames=getattr(args, "auto_frames", None),
            use_ik=not bool(getattr(args, "no_ik", False)),
        )
        return 0

    from so101.record import record_from_env

    record_from_env(
        dataset_name=args.dataset,
        num_episodes=args.num_episodes,
        task=args.task,
        condition=getattr(args, "condition", "") or "",
        confirm=not args.yes,
        use_ik=not bool(getattr(args, "no_ik", False)),
    )
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    from so101.sim.replay import replay_from_env

    replay_from_env(
        dataset_name=args.dataset,
        episode=args.episode,
        confirm=not args.yes,
        sim=bool(getattr(args, "sim", False)),
        all_episodes=bool(getattr(args, "all", False)),
        max_episodes=getattr(args, "max_episodes", None),
        viewer=bool(getattr(args, "sim_viewer", False)),
        realtime=not bool(getattr(args, "fast", False)),
        save_videos=not bool(getattr(args, "no_videos", False)),
        sim_task=str(getattr(args, "sim_task", "bag_clip") or "bag_clip"),
        hub_path=str(getattr(args, "hub_path", "") or ""),
    )
    return 0


def cmd_sim_copy(args: argparse.Namespace) -> int:
    from so101.sim.copy_dataset import copy_dataset_to_sim

    n = copy_dataset_to_sim(
        source=args.source,
        dest=args.dest,
        max_episodes=args.max_episodes,
        hub_path=args.hub_path,
        sim_task=args.sim_task,
        include_depth=bool(args.depth),
        cameras=str(getattr(args, "cameras", "") or ""),
        use_ik=not bool(getattr(args, "no_ik", False)),
    )
    print(f"Wrote {n} sim episode(s)", flush=True)
    return 0 if n > 0 else 1


def cmd_replay_capture(args: argparse.Namespace) -> int:
    from so101.replay_capture import replay_capture_from_env

    saved = replay_capture_from_env(
        source_dataset=args.source,
        dest_dataset=args.dest,
        task=args.task,
        episode=args.episode,
        max_episodes=args.max_episodes,
        confirm=not args.yes,
    )
    print(f"Captured {saved} episode(s) → {args.dest}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from so101.algorithms import TrainContext, train_algorithm

    train_algorithm(
        TrainContext(
            algo=args.algo,
            dataset_name=args.dataset,
            steps=args.steps,
            batch_size=args.batch_size,
            output_dir=args.output_dir,
            val_frac=args.val_frac,
            seed=args.seed,
            eval_every=args.eval_every,
            backend=args.backend,
            corrections_name=args.corrections,
            init_checkpoint=args.init_checkpoint,
            cameras=args.cameras,
        )
    )
    return 0


def cmd_dagger(args: argparse.Namespace) -> int:
    from so101.dagger import dagger_from_env

    dagger_from_env(
        dataset_name=args.dataset,
        corrections_name=args.corrections,
        checkpoint=args.checkpoint,
        num_episodes=args.num_episodes,
        confirm=not args.yes,
        policy=args.policy,
        policy_base=args.policy_base,
        grasp_config=args.grasp_config,
        task=args.task,
        sync_steps=args.sync_steps,
        sync_dt=args.sync_dt,
    )
    return 0


def cmd_pseudo_dagger(args: argparse.Namespace) -> int:
    from so101.pseudo_dagger import pseudo_dagger_from_env

    pseudo_dagger_from_env(
        dataset_name=args.dataset,
        corrections_name=args.corrections,
        checkpoint=args.checkpoint,
        num_episodes=args.num_episodes,
        confirm=not args.yes,
        policy=args.policy,
        config_path=args.config,
        task=args.task,
        episode_duration_s=args.duration,
        min_log_frames=args.min_log_frames,
        save_all_frames=args.save_all,
        n_action_steps=args.n_action_steps,
        recipe=args.recipe,
    )
    return 0


def cmd_residual_rl(args: argparse.Namespace) -> int:
    from so101.rl.train_loop import residual_rl_from_env

    residual_rl_from_env(
        dataset_name=args.dataset,
        checkpoint=args.checkpoint,
        residual_checkpoint=args.residual_checkpoint,
        output_dir=args.output_dir,
        config_path=args.config,
        grasp_config=args.grasp_config,
        num_episodes=args.num_episodes,
        episode_duration_s=args.duration,
        policy=args.policy,
        confirm=not args.yes,
        explore=not args.deterministic,
        n_action_steps=args.n_action_steps,
        recipe=args.recipe,
        sim=bool(getattr(args, "sim", False)),
        base=str(getattr(args, "base", "act") or "act"),
        hub_path=str(getattr(args, "hub_path", "") or ""),
        trust_remote_code=not bool(getattr(args, "no_trust_remote_code", False)),
        sim_viewer=bool(getattr(args, "sim_viewer", False)),
        sim_task=str(getattr(args, "sim_task", "bag_clip") or "bag_clip"),
        save_replay=bool(getattr(args, "save_replay", False)),
        replay_dataset=str(getattr(args, "replay_dataset", "") or ""),
    )
    return 0


def cmd_distill(args: argparse.Namespace) -> int:
    from so101.rl.distill_collect import distill_collect_from_env

    return distill_collect_from_env(
        dataset_name=args.dataset,
        distill_dataset=args.distill_dataset,
        checkpoint=args.checkpoint,
        residual_checkpoint=args.residual_checkpoint,
        grasp_config=args.grasp_config,
        policy=args.policy,
        num_episodes=args.num_episodes,
        episode_duration_s=args.duration,
        confirm=not args.yes,
        task=args.task,
    )


def cmd_compare_eval(args: argparse.Namespace) -> int:
    from so101.compare_eval import compare_summaries, format_comparison, load_summary

    report = compare_summaries(load_summary(args.baseline), load_summary(args.candidate))
    text = format_comparison(report)
    print(text, end="")
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
        print(f"Wrote {args.output}")
    return 0


def cmd_algorithms(args: argparse.Namespace) -> int:
    from so101.algorithms import format_catalog

    print(format_catalog(args.family), end="")
    return 0


def cmd_remote_cam(args: argparse.Namespace) -> int:
    from so101.remote_cam.cli import dispatch

    return dispatch(args)


def cmd_eval(args: argparse.Namespace) -> int:
    from so101.eval import eval_from_env

    policy = args.policy
    policy_base = args.policy_base
    # residual-rl / phase-mix were trained on ACT; don't inherit eval's default policy_base=smolvla
    if str(policy).strip().lower() in {
        "residual-rl",
        "residual_rl",
        "phase-mix",
        "phase_mix",
    } and str(policy_base).strip().lower() == "smolvla":
        policy_base = "act"
    if str(policy).strip().lower() == "gemini":
        policy_base = "smolvla"

    eval_from_env(
        checkpoint=args.checkpoint,
        dataset_name=args.dataset,
        duration_s=args.duration,
        confirm=not args.yes,
        protocol=args.protocol,
        n_trials=args.n_trials,
        policy=policy,
        policy_base=policy_base,
        grasp_config=args.grasp_config,
        task=args.task,
        recipe=args.recipe,
        n_action_steps=args.n_action_steps,
        async_replan=args.async_replan,
        replan_threshold=args.replan_threshold,
        low_pass_alpha=args.low_pass,
        max_delta_deg=args.max_delta_deg,
        fps=args.fps,
        freespace_scale=args.freespace_scale,
        residual_checkpoint=args.residual_checkpoint,
        gemini_config=getattr(args, "gemini_config", "") or "",
        save_successes=bool(args.save_successes),
        success_dataset=args.success_dataset,
        hl_policy=args.hl_policy,
        clear_prompt=args.clear_prompt,
        gemini_model=args.gemini_model,
        gemini_poll_s=args.gemini_poll_s,
        target_name=args.target_name,
        home_qpos=getattr(args, "home_qpos", "") or "",
    )
    return 0


def cmd_capture_home(args: argparse.Namespace) -> int:
    from so101.capture_home import capture_home_from_env

    capture_home_from_env(
        protocol=args.protocol,
        confirm=not args.yes,
        write=not args.print_only,
        as_rest=bool(getattr(args, "rest", False)),
    )
    return 0



def cmd_label_skills(args: argparse.Namespace) -> int:
    from so101.skill_label import label_dataset_skills

    label_dataset_skills(
        str(args.dataset),
        out_name=str(args.out or ""),
        max_episodes=args.max_episodes,
    )
    return 0


def cmd_export_skill_datasets(args: argparse.Namespace) -> int:
    from so101.skill_label import export_skill_datasets

    skills = None
    raw = (getattr(args, "skills", "") or "").strip()
    if raw:
        skills = {s.strip().upper() for s in raw.split(",") if s.strip()}
    export_skill_datasets(
        str(args.dataset),
        labels_path=Path(args.labels) if args.labels else None,
        out_prefix=str(args.out_prefix or ""),
        min_frames=int(args.min_frames),
        skills=skills,
        include_hold=bool(args.include_hold),
    )
    return 0

def cmd_convert(args: argparse.Namespace) -> int:
    from so101.config import project_root
    from so101.convert_lerobot import convert_so101_to_lerobot

    root = project_root()
    src = Path(args.dataset_dir) if args.dataset_dir else _dataset_dir(args.dataset)
    dest = Path(args.output_dir) if args.output_dir else root / "data" / "lerobot" / args.dataset
    meta = convert_so101_to_lerobot(
        src,
        dest,
        repo_id=args.repo_id or f"local/{args.dataset}",
        max_episodes=args.max_episodes,
        cameras=str(getattr(args, "cameras", "") or "") or None,
    )
    print(json.dumps(meta, indent=2))
    return 0


def cmd_merge_datasets(args: argparse.Namespace) -> int:
    from so101.dataset.combine import merge_demo_datasets

    dest_name = (args.out or "").strip() or f"{args.a}_plus_{args.b}"
    result = merge_demo_datasets(
        _dataset_dir(args.a),
        _dataset_dir(args.b),
        _dataset_dir(dest_name),
    )
    print(
        json.dumps(
            {
                "out": str(result.root),
                "n_a": result.n_a,
                "n_b": result.n_b,
                "episode_count": result.episode_count,
            },
            indent=2,
        )
    )
    return 0


def cmd_link_check(args: argparse.Namespace) -> int:
    from so101.link_check import format_report, link_check_from_env, probe_zmq_stream

    dump_dir = Path(args.dump_dir) if args.dump_dir else None
    if args.host:
        report = probe_zmq_stream(
            args.host,
            args.port,
            seconds=args.seconds,
            expected_images=[n.strip() for n in args.expect.split(",") if n.strip()],
            expect_depth=not args.no_depth,
            depth_name=args.depth_name,
            dump_dir=dump_dir,
            min_frames=args.min_frames,
        )
    else:
        report = link_check_from_env(
            seconds=args.seconds,
            dump=not args.no_dump and dump_dir is None,
            min_frames=args.min_frames,
        )
        if dump_dir is not None and report.tcp_ok:
            # User asked for a specific dump path; re-sample once into it.
            report = probe_zmq_stream(
                report.host,
                report.port,
                seconds=args.seconds,
                expected_images=report.expected_images,
                expect_depth=report.expect_depth,
                depth_name=report.depth_name,
                dump_dir=dump_dir,
                min_frames=args.min_frames,
            )
    print(format_report(report), end="")
    return 0 if report.ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="so101",
        description=(
            "SO-101 visuomotor manipulation — record, DAgger, ACT/SmolVLA train, "
            "hybrid eval, replay"
        ),
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    rec = sub.add_parser("record", help="Collect teleop episodes (real or --sim)")
    rec.add_argument("--dataset", default="so101_bag_clip_bowl")
    rec.add_argument("--num-episodes", type=int, default=50)
    rec.add_argument("--task", default="Place bag clip in bowl")
    rec.add_argument(
        "--condition",
        default="",
        help="Pose/layout tag stamped on episodes (e.g. clip=left). Stored as condition=<value>.",
    )
    rec.add_argument(
        "--no-ik",
        action="store_true",
        help="Do not log learned IK joints during collection",
    )
    rec.add_argument(
        "--sim",
        action="store_true",
        help="Record into MuJoCo with PincOpen EE (leader USB or --mock-leader)",
    )
    rec.add_argument(
        "--sim-viewer",
        action="store_true",
        help="With --sim: open MuJoCo viewer (mjpython on macOS)",
    )
    rec.add_argument(
        "--cameras",
        default="wrist,overhead,base",
        help="With --sim: comma-separated MuJoCo cams (default wrist,overhead,base)",
    )
    rec.add_argument(
        "--no-depth",
        action="store_true",
        help="With --sim: skip synthetic wrist depth",
    )
    rec.add_argument(
        "--mock-leader",
        action="store_true",
        help="With --sim: scripted leader (no USB) for smoke tests",
    )
    rec.add_argument(
        "--auto-frames",
        type=int,
        default=None,
        help="With --sim: auto-save after N frames then quit (smoke/CI)",
    )
    rec.add_argument("--hub-path", default="", help="With --sim: Hub arm pin override")
    rec.add_argument("-y", "--yes", action="store_true", help="Skip hardware confirm prompt")
    rec.set_defaults(func=cmd_record)

    tr = sub.add_parser("train", help="Train a registered ML algorithm (default: act)")
    tr.add_argument(
        "--algo",
        default="act",
        help="ML algorithm name (python -m so101 algorithms --family ml). act-jax forces the Flax trainer.",
    )
    tr.add_argument("--dataset", default="so101_bag_clip_bowl")

    tr.add_argument("--steps", type=int, default=40_000)
    tr.add_argument("--batch-size", type=int, default=0, help="0 = auto (2 on mps/cpu, 8 on cuda)")
    tr.add_argument("--output-dir", default="")
    tr.add_argument("--val-frac", type=float, default=0.2, help="Episode-level holdout fraction")
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--eval-every", type=int, default=1000, help="Offline val L1 interval (steps)")
    tr.add_argument(
        "--backend",
        choices=("torch", "jax"),
        default="torch",
        help="torch (PyTorch/MPS/CUDA, resnet18) or jax (Flax, tiny backbone)",
    )
    tr.add_argument(
        "--corrections",
        default="",
        help="DAgger dataset name under data/datasets/ (merged into train; val stays on demos)",
    )
    tr.add_argument(
        "--init-checkpoint",
        default="",
        help="ACT weights to fine-tune (file or directory with best_val/model.pt)",
    )
    tr.add_argument(
        "--cameras",
        default="",
        help="Comma-separated subset of dataset cameras (e.g. overhead,base). Default: all.",
    )
    tr.set_defaults(func=cmd_train)

    dg = sub.add_parser(
        "dagger",
        help="Human-gated DAgger: pause, match leader to follower, record corrections",
    )
    dg.add_argument("--dataset", default="so101_bag_clip_bowl", help="Demo dataset (cameras, home pose, task)")

    dg.add_argument(
        "--corrections",
        default="",
        help="Where to store corrections (default <dataset>_dagger)",
    )
    dg.add_argument("--checkpoint", default="", help="ACT / SmolVLA / hybrid checkpoint directory")
    dg.add_argument("--num-episodes", type=int, default=10)
    dg.add_argument("--policy", choices=("act", "smolvla", "hybrid"), default="act")
    dg.add_argument("--policy-base", choices=("act", "smolvla"), default="smolvla")
    dg.add_argument("--grasp-config", default="")
    dg.add_argument("--task", default="")
    dg.add_argument(
        "--sync-steps",
        type=int,
        default=40,
        help="Leader interpolation steps on pause (~1.6s at dt=0.04)",
    )
    dg.add_argument("--sync-dt", type=float, default=0.04)
    dg.add_argument("-y", "--yes", action="store_true")
    dg.set_defaults(func=cmd_dagger)

    pdg = sub.add_parser(
        "pseudo-dagger",
        help="Depth pseudo-DAgger: auto-correct approach from wrist depth (no leader)",
    )
    pdg.add_argument("--dataset", default="so101_bag_clip_bowl")
    pdg.add_argument(
        "--corrections",
        default="",
        help="Where to store corrections (default <dataset>_pseudo_dagger)",
    )
    pdg.add_argument("--checkpoint", default="", help="ACT checkpoint directory")
    pdg.add_argument("--num-episodes", type=int, default=10)
    pdg.add_argument("--policy", choices=("act", "act-jax"), default="act")
    pdg.add_argument(
        "--config",
        default="",
        help="YAML config (default config/pseudo_dagger.yaml)",
    )
    pdg.add_argument("--task", default="")
    pdg.add_argument("--duration", type=float, default=45.0, help="Seconds per collection episode")
    pdg.add_argument(
        "--min-log-frames",
        type=int,
        default=8,
        help="Minimum corrected frames required to auto-save an episode",
    )
    pdg.add_argument(
        "--save-all",
        action="store_true",
        help="Log every frame (hybrid-style rollout) instead of only nudged frames",
    )
    pdg.add_argument(
        "--n-action-steps",
        type=int,
        default=5,
        help="Base ACT queue length while collecting (5 = more reactive)",
    )
    pdg.add_argument("--recipe", default="", help="Optional inference recipe YAML")
    pdg.add_argument("-y", "--yes", action="store_true")
    pdg.set_defaults(func=cmd_pseudo_dagger)

    rrl = sub.add_parser(
        "residual-rl",
        help="Online residual SAC on ACT with dense wrist-depth rewards",
    )
    rrl.add_argument("--dataset", default="so101_bag_clip_bowl")
    rrl.add_argument("--checkpoint", default="", help="Base ACT checkpoint directory")
    rrl.add_argument(
        "--residual-checkpoint",
        default="",
        help="Warm-start residual weights (outputs/train/residual_rl_act)",
    )
    rrl.add_argument("--output-dir", default="", help="Where to save residual_sac.pt")
    rrl.add_argument(
        "--config",
        default="",
        help="YAML (default config/phase_mix.yaml; use config/residual_rl.yaml for plain residual)",
    )
    rrl.add_argument("--num-episodes", type=int, default=20)
    rrl.add_argument("--duration", type=float, default=45.0)
    rrl.add_argument("--policy", default="act", help="Base ML policy (usually act)")
    rrl.add_argument(
        "--grasp-config",
        default="config/hybrid_grasp.yaml",
        help="Same hybrid_grasp.yaml as hybrid eval (depth target / close)",
    )
    rrl.add_argument(
        "--n-action-steps",
        type=int,
        default=None,
        help="ACT chunk length (default 25 = act25, same as hybrid eval)",
    )
    rrl.add_argument(
        "--recipe",
        default="",
        help="Optional control recipe YAML (e.g. config/recipes/act25.yaml)",
    )
    rrl.add_argument(
        "--deterministic",
        action="store_true",
        help="No exploration noise (eval-style); default explores while learning",
    )
    rrl.add_argument(
        "--sim",
        action="store_true",
        help="Train in MuJoCo (no USB/Omen); default bag-clip→bowl; see config/residual_rl_sim.yaml",
    )
    rrl.add_argument(
        "--sim-task",
        default="bag_clip",
        choices=("bag_clip", "tabletop"),
        help="Sim scene: bag_clip (default, uses home_qpos + follower cal) or Hub cubes tabletop",
    )
    rrl.add_argument(
        "--base",
        default="act",
        choices=("act", "scripted"),
        help="Base policy for residual (scripted = clip/cube reach heuristic; default act)",
    )
    rrl.add_argument(
        "--hub-path",
        default="",
        help="EnvHub path pin for SO-101 arm assets (default lerobot/so101-tabletop-mujoco@4684f500…)",
    )
    rrl.add_argument(
        "--no-trust-remote-code",
        action="store_true",
        help="Refuse HubEnv remote env.py (sim will fail until reviewed/trusted)",
    )
    rrl.add_argument(
        "--sim-viewer",
        action="store_true",
        help="With --sim: open a MuJoCo GLFW window synced to the arm",
    )
    rrl.add_argument(
        "--save-replay",
        action="store_true",
        help="With --sim: write each episode to a wrist-only dataset for open-loop real replay",
    )
    rrl.add_argument(
        "--replay-dataset",
        default="sim_bag_clip_replay",
        help="Dataset name under data/datasets/ when --save-replay (default sim_bag_clip_replay)",
    )
    rrl.add_argument("-y", "--yes", action="store_true")
    rrl.set_defaults(func=cmd_residual_rl)

    dist = sub.add_parser(
        "distill",
        help="Roll out phase-mix / hybrid and log teacher actions for ACT distillation",
    )
    dist.add_argument("--dataset", default="so101_bag_clip_bowl", help="Base demo dataset (meta/home)")
    dist.add_argument(
        "--distill-dataset",
        default="",
        help="Dest name (default: {dataset}_phase_mix_distill)",
    )
    dist.add_argument("--checkpoint", default="", help="Base ACT checkpoint")
    dist.add_argument(
        "--residual-checkpoint",
        default="",
        help="phase-mix residual dir (residual_sac.pt)",
    )
    dist.add_argument("--grasp-config", default="config/hybrid_grasp.yaml")
    dist.add_argument("--policy", default="phase-mix", help="Teacher policy (phase-mix or hybrid)")
    dist.add_argument("--num-episodes", type=int, default=20)
    dist.add_argument("--duration", type=float, default=60.0)
    dist.add_argument("--task", default="Place bag clip in bowl")
    dist.add_argument("-y", "--yes", action="store_true")
    dist.set_defaults(func=cmd_distill)

    cmp = sub.add_parser("compare-eval", help="Diff two protocol summary.json files")
    cmp.add_argument("--baseline", required=True, help="summary.json or eval run directory")
    cmp.add_argument("--candidate", required=True)
    cmp.add_argument("--output", default="", help="Optional JSON report path")
    cmp.set_defaults(func=cmd_compare_eval)

    ev = sub.add_parser(
        "eval",
        help="Run a registered ML policy, hybrid, residual-rl, or phase-mix",
    )
    ev.add_argument("--dataset", default="so101_bag_clip_bowl")

    ev.add_argument("--checkpoint", default="")
    ev.add_argument("--duration", type=float, default=60.0, help="Unscored timed run if --protocol is omitted")
    ev.add_argument(
        "--protocol",
        default="",
        help="YAML/JSON protocol: condition grid, repeated trials, binary y/n success (see docs/outcomes.md)",
    )
    ev.add_argument("--n-trials", type=int, default=None, help="Override protocol n_trials_per_condition")
    ev.add_argument(
        "--policy",
        default="act",
        help="ML algorithm, hybrid, residual-rl, or phase-mix. Names: python -m so101 algorithms",
    )
    ev.add_argument(
        "--policy-base",
        default="smolvla",
        help="For --policy hybrid / gemini: ML base to wrap (gemini requires smolvla; unused by gemini-skills)",
    )
    ev.add_argument(
        "--grasp-config",
        default="",
        help="YAML/JSON for depth grasp (hybrid / phase-mix / gemini-skills; recommend config/hybrid_grasp.yaml)",
    )
    ev.add_argument(
        "--gemini-config",
        default="",
        help="YAML/JSON for Gemini planner (gemini → config/gemini_hl.yaml; "
        "gemini-skills → config/gemini_skills.yaml)",
    )
    ev.add_argument("--task", default="", help="Language task for SmolVLA (defaults to protocol.task)")
    ev.add_argument(
        "--recipe",
        default="",
        help="Inference recipe YAML/JSON (act5, async replan, low-pass, freepace). "
        "gemfuse defaults to config/recipes/gemfuse_1p3b_r18.yaml when omitted.",
    )
    ev.add_argument("--n-action-steps", type=int, default=None, help="Override recipe actN (e.g. 5)")
    ev.set_defaults(async_replan=None)
    ev.add_argument("--async-replan", action="store_true", dest="async_replan", help="Enable async chunk replan")
    ev.add_argument("--no-async-replan", action="store_false", dest="async_replan", help="Disable async replan")
    ev.add_argument("--replan-threshold", type=int, default=None, help="Replan when queue length ≤ N (e.g. 25)")
    ev.add_argument("--low-pass", type=float, default=None, dest="low_pass", help="EMA alpha in (0,1]; 0 disables")
    ev.add_argument(
        "--max-delta-deg",
        type=float,
        default=None,
        help="Max per-step joint change in degrees (e.g. 1.5; 0 disables)",
    )
    ev.add_argument(
        "--fps",
        type=int,
        default=None,
        help="Eval control rate in Hz (defaults to camera FPS from config/camera.env)",
    )
    ev.add_argument("--freespace-scale", type=float, default=None, help="Scale free-space joint deltas (e.g. 2.0)")
    ev.add_argument(
        "--residual-checkpoint",
        default="",
        help="For --policy residual-rl / phase-mix: directory with residual_sac.pt",
    )
    ev.add_argument(
        "--save-successes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="On protocol eval, save y=success rollouts into a dataset for fine-tune "
        "(default: on → data/datasets/<dataset>_eval)",
    )
    ev.add_argument(
        "--success-dataset",
        default="",
        help="Dataset name for eval successes (default: <dataset>_eval)",
    )
    ev.add_argument(
        "--hl-policy",
        default="",
        help="Optional high-level VLM wrapper ('gemini') for two-stage language chaining",
    )
    ev.add_argument(
        "--target-name",
        default="",
        help="Short target object name for Gemini occlusion check (defaults to --task)",
    )
    ev.add_argument(
        "--clear-prompt",
        default="",
        help='Clearing prompt template with {occluder} (default: "pick up the {occluder} and place it to the left")',
    )
    ev.add_argument("--gemini-model", default="", help="Gemini model name (default: gemini-2.5-flash)")
    ev.add_argument("--gemini-poll-s", type=float, default=None, help="Seconds between Gemini overhead polls")
    ev.add_argument(
        "--home-qpos",
        default="",
        help="Optional 6 comma-separated joint angles (deg) overriding home/rest pose for eval",
    )
    ev.add_argument("-y", "--yes", action="store_true")
    ev.set_defaults(func=cmd_eval)

    conv = sub.add_parser("convert", help="Convert local SO101 dataset → LeRobot (for SmolVLA)")
    conv.add_argument("--dataset", default="so101_bag_clip_bowl")
    conv.add_argument("--dataset-dir", default="")
    conv.add_argument("--output-dir", default="", help="Default: data/lerobot/<dataset>")
    conv.add_argument("--repo-id", default="", help="LeRobot repo_id (default local/<dataset>)")
    conv.add_argument("--max-episodes", type=int, default=None)
    conv.add_argument(
        "--cameras",
        default="",
        help="Comma-separated RGB subset to export (e.g. wrist,base). Default: all.",
    )
    conv.set_defaults(func=cmd_convert)

    md = sub.add_parser(
        "merge-datasets",
        help="Stack two local demo datasets end-to-end (preserves source/tags)",
    )
    md.add_argument("--a", required=True, help="First dataset name under data/datasets/")
    md.add_argument("--b", required=True, help="Second dataset name under data/datasets/")
    md.add_argument(
        "--out",
        default="",
        help="Dest dataset name (default: <a>_plus_<b>)",
    )
    md.set_defaults(func=cmd_merge_datasets)

    rp = sub.add_parser(
        "replay",
        help="Open-loop replay of episode actions (real follower, or --sim MuJoCo first)",
    )
    rp.add_argument("--dataset", default="so101_bag_clip_bowl")
    rp.add_argument("--episode", type=int, default=0, help="Episode index (ignored with --all)")
    rp.add_argument("--all", action="store_true", help="Replay every episode in the dataset")
    rp.add_argument("--max-episodes", type=int, default=None, help="Cap when using --all")
    rp.add_argument(
        "--sim",
        action="store_true",
        help="Replay in MuJoCo first (no USB); writes wrist videos under outputs/sim_replay/",
    )
    rp.add_argument(
        "--sim-task",
        default="bag_clip",
        choices=("bag_clip", "tabletop"),
        help="Sim scene when --sim",
    )
    rp.add_argument("--sim-viewer", action="store_true", help="With --sim: MuJoCo GLFW window")
    rp.add_argument(
        "--fast",
        action="store_true",
        help="With --sim: skip realtime sleep (render as fast as possible)",
    )
    rp.add_argument("--no-videos", action="store_true", help="With --sim: do not write wrist mp4s")
    rp.add_argument("--hub-path", default="", help="Hub arm pin for --sim")
    rp.add_argument("-y", "--yes", action="store_true")
    rp.set_defaults(func=cmd_replay)

    sc = sub.add_parser(
        "sim-copy",
        help="Open-loop replay a real dataset in MuJoCo into a multi-cam sim twin dataset",
    )
    sc.add_argument(
        "--source",
        default="so101_bag_clip_bowl_trimmed",
        help="Source dataset under data/datasets/",
    )
    sc.add_argument(
        "--dest",
        default="",
        help="Dest name (default: {source}_sim)",
    )
    sc.add_argument("--max-episodes", type=int, default=None)
    sc.add_argument(
        "--sim-task",
        default="bag_clip",
        choices=("bag_clip", "tabletop"),
    )
    sc.add_argument("--hub-path", default="")
    sc.add_argument(
        "--cameras",
        default="",
        help="Comma-separated cams (default: source ∩ wrist,overhead,base)",
    )
    sc.add_argument(
        "--no-ik",
        action="store_true",
        help="Disable IK retarget (open-loop joints only)",
    )
    sc.add_argument(
        "--depth",
        action="store_true",
        help="Also write synthetic wrist depth (uint16 mm)",
    )
    sc.set_defaults(func=cmd_sim_copy)

    rc = sub.add_parser(
        "replay-capture",
        help="Replay source actions while recording live multi-cam (+depth) into a new dataset",
    )
    rc.add_argument("--source", default="so101_bag_clip_bowl", help="Existing demo dataset to replay")
    rc.add_argument("--dest", default="so101_bag_clip_bowl_capture", help="New dataset name to write")
    rc.add_argument("--task", default="Place bag clip in bowl", help="Language/task string for dest meta")
    rc.add_argument("--episode", type=int, default=None, help="Replay only this source episode index")
    rc.add_argument("--max-episodes", type=int, default=None, help="Cap number of source episodes")
    rc.add_argument("-y", "--yes", action="store_true")
    rc.set_defaults(func=cmd_replay_capture)

    cap = sub.add_parser(
        "capture-home",
        help="Capture episode start/end pose into config/home_qpos.yaml (+ protocols/rest); --rest = Ctrl-C only",
    )
    cap.add_argument(
        "--protocol",
        default="config/eval/bag_clip_in_bowl.yaml",
        help="Protocol YAML to update (default: config/eval/bag_clip_in_bowl.yaml)",
    )
    cap.add_argument(
        "--rest",
        action="store_true",
        help="Write config/rest_qpos.yaml only (Ctrl-C / power-down park pose)",
    )
    cap.add_argument(
        "--print-only",
        action="store_true",
        help="Print the pose but do not modify the YAML",
    )
    cap.add_argument("-y", "--yes", action="store_true", help="Skip the pose-confirm prompt")
    cap.set_defaults(func=cmd_capture_home)

    insp = sub.add_parser("inspect", help="Print local dataset meta")
    insp.add_argument("--dataset", default="so101_bag_clip_bowl")
    insp.add_argument("--dataset-dir", default="")
    insp.set_defaults(func=cmd_inspect)

    qa = sub.add_parser(
        "qa",
        help="Idle-trim + grasp/release/home QA; optionally write a filtered dataset copy",
    )
    qa.add_argument("--dataset", default="so101_bag_clip_bowl")
    qa.add_argument("--dataset-dir", default="")
    qa.add_argument(
        "--protocol",
        default="config/eval/bag_clip_in_bowl.yaml",
        help="Protocol YAML for home_qpos (empty string skips home check)",
    )
    qa.add_argument("--write-filtered", action="store_true", help="Write trimmed QA-pass dataset")
    qa.add_argument(
        "--output-dataset",
        default="",
        help="Dest dataset name under data/datasets/ (default <dataset>_trimmed)",
    )
    qa.add_argument("--output-dir", default="", help="Absolute dest root (overrides --output-dataset)")
    qa.add_argument(
        "--keep-failing",
        action="store_true",
        help="Write trimmed copies of failing episodes too (still excludes --exclude-sources)",
    )
    qa.add_argument(
        "--exclude-sources",
        default="distill,pseudo_dagger",
        help="Comma-separated episode sources to drop (default: distill,pseudo_dagger)",
    )
    qa.add_argument("--gripper-closed", type=float, default=20.0)
    qa.add_argument("--gripper-open", type=float, default=50.0)
    qa.add_argument("--idle-speed", type=float, default=5.0, help="Idle joint-speed threshold deg/s")
    qa.add_argument("--min-idle-len", type=int, default=8)
    qa.add_argument("--home-tol", type=float, default=25.0)
    qa.add_argument("--duration-min", type=float, default=15.0)
    qa.add_argument("--duration-max", type=float, default=40.0)
    qa.add_argument("--allow-start-closed", action="store_true")
    qa.add_argument("--allow-no-grasp", action="store_true")
    qa.add_argument("--allow-no-release", action="store_true")
    qa.add_argument("--no-mid-idle-trim", action="store_true")
    qa.set_defaults(func=cmd_qa)

    dsc = sub.add_parser(
        "demo-score",
        help="Demo-SCORE-style keep top demos by proximity to eval-success starts",
    )
    dsc.add_argument("--dataset", default="so101_bag_clip_bowl_trimmed")
    dsc.add_argument("--dataset-dir", default="")
    dsc.add_argument(
        "--eval-dataset",
        default="so101_bag_clip_bowl_eval",
        help="Saved eval-success dataset (or empty to score by cycle only)",
    )
    dsc.add_argument("--output-dataset", default="", help="Default <dataset>_demo_score")
    dsc.add_argument("--output-dir", default="")
    dsc.add_argument("--keep-frac", type=float, default=0.75)
    dsc.set_defaults(func=cmd_demo_score)


    ls = sub.add_parser(
        "label-skills",
        help="Heuristic MOVE_*/GRASP/LIFT/PLACE labels for a local demo dataset",
    )
    ls.add_argument("--dataset", default="so101_bag_clip_bowl_trimmed")
    ls.add_argument("--out", default="", help="Dest folder name under data/datasets/ (default: <dataset>_skills)")
    ls.add_argument("--max-episodes", type=int, default=None)
    ls.set_defaults(func=cmd_label_skills)

    es = sub.add_parser(
        "export-skill-datasets",
        help="Slice skill segments into separate trainable datasets (one per skill)",
    )
    es.add_argument("--dataset", default="so101_bag_clip_bowl_trimmed")
    es.add_argument(
        "--labels",
        default="",
        help="Path to skill_labels.json (default: data/datasets/<dataset>_skills/skill_labels.json)",
    )
    es.add_argument(
        "--out-prefix",
        default="",
        help="Dataset name prefix under data/datasets/ (default: <dataset>_skill)",
    )
    es.add_argument(
        "--min-frames",
        type=int,
        default=8,
        help="Skip segments shorter than this (default 8 ≈ 0.5s at 15fps)",
    )
    es.add_argument(
        "--skills",
        default="",
        help="Comma-separated skills to export (default: all except HOLD)",
    )
    es.add_argument("--include-hold", action="store_true")
    es.set_defaults(func=cmd_export_skill_datasets)

    ikp = sub.add_parser(
        "train-ik",
        help="Train a learned IK model from URDF poses, optionally mixed with a demo dataset",
    )
    ikp.add_argument("--samples", type=int, default=2500)
    ikp.add_argument("--epochs", type=int, default=30)
    ikp.add_argument("--seed", type=int, default=0)
    ikp.add_argument("--dataset", default="", help="Optional dataset name under data/datasets to mix in")
    ikp.add_argument("--dataset-dir", default="", help="Optional dataset folder")
    ikp.add_argument("--output", default="", help="Checkpoint path (default outputs/ik_learner.npz)")
    ikp.set_defaults(func=cmd_train_ik)

    alg = sub.add_parser("algorithms", help="List setup algorithms and ML algorithms")
    alg.add_argument(
        "--family",
        choices=("setup", "ml"),
        default=None,
        help="Show one side of the split",
    )
    alg.set_defaults(func=cmd_algorithms)

    remote = sub.add_parser(
        "remote-cam",
        help="Stream and control wrist/overhead cameras from outside the home network",
    )
    remote_sub = remote.add_subparsers(dest="remote_cmd", required=True)
    serve = remote_sub.add_parser("serve", help="Relay viewers connect to (public host, or this Mac)")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8090)
    serve.add_argument("--token", default="", help="Shared secret. Defaults to CAMERA_RELAY_TOKEN")
    serve.add_argument("--zmq-host", default="", help="Omen LAN IP. With this set, serve subscribes itself")
    serve.add_argument("--zmq-port", type=int, default=0, help="0 = ZMQ_PORT from camera.env, else 5555")
    serve.add_argument(
        "--local",
        action="store_true",
        help="Subscribe using ZMQ_HOST from config/camera.env (Mac on the same LAN as the Omen)",
    )
    serve.add_argument("--tls-cert", default="")
    serve.add_argument("--tls-key", default="")
    serve.set_defaults(func=cmd_remote_cam)

    publish = remote_sub.add_parser(
        "publish",
        help="On the Mac: subscribe to the Omen and push frames to a relay",
    )
    publish.add_argument("--relay", required=True, help="Relay base URL, e.g. https://cam.example.com")
    publish.add_argument("--token", default="", help="Shared secret. Defaults to CAMERA_RELAY_TOKEN")
    publish.add_argument("--zmq-host", default="", help="Omen LAN IP. Default: ZMQ_HOST in config/camera.env")
    publish.add_argument("--zmq-port", type=int, default=0)
    publish.set_defaults(func=cmd_remote_cam)

    link = sub.add_parser(
        "link-check",
        help="Verify Omen→Mac ZMQ: wrist RGB, overhead RGB, wrist depth transmitting",
    )
    link.add_argument("--seconds", type=float, default=3.0, help="How long to sample the stream")
    link.add_argument("--host", default="", help="Override ZMQ_HOST (default: config/camera.env)")
    link.add_argument("--port", type=int, default=5555, help="ZMQ port when using --host")
    link.add_argument(
        "--expect",
        default="wrist,overhead",
        help="Comma-separated RGB keys required when using --host",
    )
    link.add_argument("--depth-name", default="wrist", help="Depth key required unless --no-depth")
    link.add_argument("--no-depth", action="store_true", help="Do not require depth frames")
    link.add_argument("--min-frames", type=int, default=3, help="Minimum frames for PASS")
    link.add_argument("--no-dump", action="store_true", help="Do not write sample frames")
    link.add_argument(
        "--dump-dir",
        default="",
        help="With --host: directory for sample JPEGs/PNGs (default: no dump unless set)",
    )
    link.set_defaults(func=cmd_link_check)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
