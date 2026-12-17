"""python -m so101 {record,dagger,pseudo-dagger,residual-rl,distill,train,eval,replay,replay-capture,inspect,qa,demo-score,convert,algorithms,capture-home}"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _dataset_dir(name: str) -> Path:
    from so101.config import project_root

    return project_root() / "data" / "datasets" / name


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
    from so101.record import record_from_env

    record_from_env(
        dataset_name=args.dataset,
        num_episodes=args.num_episodes,
        task=args.task,
        condition=getattr(args, "condition", "") or "",
        confirm=not args.yes,
    )
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    from so101.replay import replay_from_env

    replay_from_env(dataset_name=args.dataset, episode=args.episode, confirm=not args.yes)
    return 0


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
        freespace_scale=args.freespace_scale,
        hl_policy=args.hl_policy,
        clear_prompt=args.clear_prompt,
        gemini_model=args.gemini_model,
        gemini_poll_s=args.gemini_poll_s,
        target_name=args.target_name,
        residual_checkpoint=args.residual_checkpoint,
        save_successes=bool(args.save_successes),
        success_dataset=args.success_dataset,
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
    )
    print(json.dumps(meta, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="so101",
        description=(
            "SO-101 visuomotor manipulation — record, DAgger, ACT/SmolVLA train, "
            "hybrid eval, replay"
        ),
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    rec = sub.add_parser("record", help="Collect teleop episodes")
    rec.add_argument("--dataset", default="so101_bag_clip_bowl")
    rec.add_argument("--num-episodes", type=int, default=50)
    rec.add_argument("--task", default="Place bag clip in bowl")
    rec.add_argument(
        "--condition",
        default="",
        help="Pose/layout tag stamped on episodes (e.g. clip=left). Stored as condition=<value>.",
    )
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
        help="For --policy hybrid: which ML algorithm to wrap",
    )
    ev.add_argument(
        "--grasp-config",
        default="",
        help="YAML/JSON for depth grasp (hybrid / phase-mix; recommend config/hybrid_grasp.yaml)",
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
    ev.add_argument("--freespace-scale", type=float, default=None, help="Scale free-space joint deltas (e.g. 2.0)")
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
    ev.add_argument("-y", "--yes", action="store_true")
    ev.set_defaults(func=cmd_eval)

    conv = sub.add_parser("convert", help="Convert local SO101 dataset → LeRobot (for SmolVLA)")
    conv.add_argument("--dataset", default="so101_bag_clip_bowl")
    conv.add_argument("--dataset-dir", default="")
    conv.add_argument("--output-dir", default="", help="Default: data/lerobot/<dataset>")
    conv.add_argument("--repo-id", default="", help="LeRobot repo_id (default local/<dataset>)")
    conv.add_argument("--max-episodes", type=int, default=None)
    conv.set_defaults(func=cmd_convert)

    rp = sub.add_parser("replay", help="Replay one episode on the follower")
    rp.add_argument("--dataset", default="so101_bag_clip_bowl")
    rp.add_argument("--episode", type=int, default=0)
    rp.add_argument("-y", "--yes", action="store_true")
    rp.set_defaults(func=cmd_replay)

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

    alg = sub.add_parser("algorithms", help="List setup algorithms and ML algorithms")
    alg.add_argument(
        "--family",
        choices=("setup", "ml"),
        default=None,
        help="Show one side of the split",
    )
    alg.set_defaults(func=cmd_algorithms)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
