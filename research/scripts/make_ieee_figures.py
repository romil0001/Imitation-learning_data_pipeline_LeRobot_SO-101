#!/usr/bin/env python3
"""Regenerate IEEE manuscript figures and numeric tables from repository logs.

Every reported count is recomputed here. Training loss is written only as a
diagnostic series. Fixture summaries under assets/eval are not read.
"""

from __future__ import annotations

import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research" / "paper" / "ieee" / "figures"
TABLES = ROOT / "research" / "paper" / "ieee" / "tables"
PHOTO_SRC = ROOT / "research" / "paper" / "figures"
IK_DIR = ROOT / "outputs" / "ik_pick"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
        "figure.dpi": 150,
    }
)


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n <= 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


def short_name(ckpt: str) -> str:
    name = ckpt
    for prefix in (
        "_Users_romil_PycharmProjects_SO101_Visuomotor_Manipulation_outputs_train_",
        "_Users_romil_Developer_lerobot_outputs_train_",
        "_Users_romil_Developer_Lerobot setup_outputs_train_",
        "outputs_train_",
    ):
        if name.startswith(prefix):
            name = name[len(prefix) :]
    name = name.replace("_checkpoints_", "@").replace("_pretrained_model", "")
    return name


def task_of(cond: str | None) -> str:
    c = cond or ""
    if c.startswith("cube"):
        return "cube"
    if c.startswith("clip"):
        return "bag-clip"
    if c.startswith("keys"):
        return "keys"
    return "other"


def load_trials() -> list[dict]:
    rows = []
    root = ROOT / "outputs" / "eval"
    for path in sorted(root.rglob("result.json")):
        data = json.loads(path.read_text())
        rel = path.relative_to(root)
        rows.append(
            {
                "ckpt": rel.parts[0],
                "label": short_name(rel.parts[0]),
                "run": rel.parts[1] if len(rel.parts) > 1 else "",
                "success": bool(data.get("success")),
                "cond": data.get("condition_id") or "",
                "task": task_of(data.get("condition_id")),
                "steps": data.get("steps"),
                "milestone": data.get("milestone"),
                "early_stop": data.get("early_stop"),
            }
        )
    return rows


def dataset_inventory() -> list[dict]:
    items = []
    base = ROOT / "data" / "datasets"
    if not base.exists():
        return items
    for ds in sorted(base.iterdir()):
        meta_path = ds / "meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        ep_dir = ds / "episodes"
        episodes = sorted(p for p in ep_dir.iterdir() if p.is_dir()) if ep_dir.exists() else []
        frames = 0
        durations = []
        fps = float(meta.get("fps") or 15)
        for ep in episodes:
            state = ep / "state.npy"
            if state.exists():
                n = int(np.load(state, mmap_mode="r").shape[0])
                frames += n
                durations.append(n / fps)
        items.append(
            {
                "name": ds.name,
                "meta_count": meta.get("episode_count"),
                "episodes_on_disk": len(episodes),
                "frames": frames,
                "fps": meta.get("fps"),
                "task": meta.get("task"),
                "cameras": meta.get("camera_names"),
                "use_depth": meta.get("use_depth"),
                "median_duration_s": float(np.median(durations)) if durations else None,
                "mean_duration_s": float(np.mean(durations)) if durations else None,
            }
        )
    return items


def training_inventory() -> dict:
    out: dict = {}
    train = ROOT / "outputs" / "train"
    metrics = train / "act_so101_bag_clip_bowl_trimmed" / "metrics.jsonl"
    if metrics.exists():
        steps, loss, l1, val_step, val_l1 = [], [], [], [], []
        with metrics.open() as fh:
            for line in fh:
                row = json.loads(line)
                steps.append(row["step"])
                loss.append(row["loss"])
                l1.append(row["l1"])
                if "val_l1" in row:
                    val_step.append(row["step"])
                    val_l1.append(row["val_l1"])
        best_i = int(np.argmin(val_l1)) if val_l1 else None
        out["act_trimmed"] = {
            "rows": len(steps),
            "final_train_l1": l1[-1],
            "final_loss": loss[-1],
            "final_val_l1": val_l1[-1] if val_l1 else None,
            "best_val_l1": val_l1[best_i] if best_i is not None else None,
            "best_val_step": val_step[best_i] if best_i is not None else None,
            "series": {
                "step": steps[::50],
                "l1": l1[::50],
                "val_step": val_step,
                "val_l1": val_l1,
            },
        }
    for name in ("phase_mix_act", "phase_mix_act_rgb", "residual_rl_sim"):
        path = train / name / "metrics.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        rets = [float(r["return"]) for r in rows]
        mids = [int(r.get("mid_steps") or 0) for r in rows]
        out[name] = {
            "rows": len(rows),
            "mid_positive": sum(1 for m in mids if m > 0),
            "return_min": min(rets) if rets else None,
            "return_max": max(rets) if rets else None,
            "return_mean": float(np.mean(rets)) if rets else None,
            "returns": rets,
            "mid_steps": mids,
        }
    gate = train / "skill_gate" / "train_summary.json"
    if gate.exists():
        out["skill_gate"] = json.loads(gate.read_text())
    return out


def calibration_inventory() -> dict:
    info: dict = {}
    calib = ROOT / "outputs" / "ik_pick_calib.npz"
    if calib.exists():
        z = np.load(calib)
        info["ik_pick_calib"] = {
            "n_cube": int(z["n_cube"]),
            "n_bowl": int(z["n_bowl"]),
            "cube_coef": np.asarray(z["cube_coef"]).tolist(),
            "bowl_coef": np.asarray(z["bowl_coef"]).tolist(),
        }
    match = IK_DIR / "view_match.npz"
    if match.exists():
        z = np.load(match)
        info["view_match"] = {
            key: (np.asarray(z[key]).tolist() if np.asarray(z[key]).size <= 8 else None)
            for key in z.files
        }
    fit = IK_DIR / "view_train" / "combined_fit.json"
    if fit.exists():
        info["combined_fit"] = json.loads(fit.read_text())
    corpus = IK_DIR / "view_train" / "combined_corpus.json"
    if corpus.exists():
        info["combined_corpus"] = json.loads(corpus.read_text())
    learner = ROOT / "outputs" / "ik_learner.json"
    if learner.exists():
        info["ik_learner"] = json.loads(learner.read_text())
    weights = ROOT / "outputs" / "ik_learner.npz"
    if weights.exists():
        z = np.load(weights)
        info["ik_learner_shapes"] = {k: list(np.asarray(z[k]).shape) for k in z.files}
    return info


def cube_grasp_cloud() -> dict:
    """Tip positions at the first gripper closure of each cube demonstration."""
    import sys

    sys.path.insert(0, str(ROOT))
    from so101.kinematics import ee_xyz_mm

    ep_root = ROOT / "data" / "datasets" / "so101_rubiks_cube_bowl" / "episodes"
    xs, ys, zs, close_idx = [], [], [], []
    if not ep_root.exists():
        return {"n": 0}
    for ep in sorted(p for p in ep_root.iterdir() if p.is_dir()):
        state_path = ep / "state.npy"
        action_path = ep / "action.npy"
        if not state_path.exists():
            continue
        state = np.load(state_path)
        action = np.load(action_path) if action_path.exists() else state
        grip = action[:, 5] if action.ndim == 2 and action.shape[1] >= 6 else state[:, 5]
        # Cube task closes toward a high command near 75-78; open is near 8.
        closed = np.where(grip >= 60.0)[0]
        if closed.size == 0:
            closed = np.where(grip <= np.percentile(grip, 15))[0]
        if closed.size == 0 or state.shape[1] < 6:
            continue
        i = int(closed[0])
        tip = np.asarray(ee_xyz_mm(state[i]), dtype=np.float64)
        xs.append(float(tip[0]))
        ys.append(float(tip[1]))
        zs.append(float(tip[2]))
        close_idx.append(i)
    return {
        "n": len(xs),
        "x": xs,
        "y": ys,
        "z": zs,
        "z_min": min(zs) if zs else None,
        "z_max": max(zs) if zs else None,
        "z_median": float(np.median(zs)) if zs else None,
    }


def gemini_inventory() -> dict:
    root = ROOT / "outputs" / "eval" / "gemini-skills_gemini-skills"
    if not root.exists():
        return {"runs": 0, "results": 0}
    runs = [p for p in root.iterdir() if p.is_dir()]
    results = list(root.rglob("result.json"))
    successes = 0
    for path in results:
        if json.loads(path.read_text()).get("success"):
            successes += 1
    protocols = list(root.rglob("protocol.json"))
    return {
        "runs": len(runs),
        "protocols": len(protocols),
        "results": len(results),
        "successes": successes,
    }


def openvla_inventory() -> dict:
    log = ROOT / "outputs" / "openvla_train_6500.log"
    info = {"log_exists": log.exists()}
    if log.exists():
        text = log.read_text(errors="replace")
        info["lines"] = text.count("\n") + 1
        last = None
        for line in text.splitlines():
            if "Training:" in line and "/" in line:
                last = line.strip()
        info["last_progress"] = last
    smoke = ROOT / "outputs" / "openvla_train_smoke.log"
    if smoke.exists():
        info["smoke_disk_full"] = "No space left on device" in smoke.read_text(errors="replace")
    convert = ROOT / "outputs" / "openvla_convert.log"
    info["convert_log"] = convert.exists()
    return info


def summarize_trials(rows: list[dict]) -> dict:
    n = len(rows)
    s = sum(int(r["success"]) for r in rows)
    p, lo, hi = wilson(s, n)
    by_task = {}
    for task in ("bag-clip", "keys", "cube", "other"):
        sub = [r for r in rows if r["task"] == task]
        if not sub:
            continue
        ss = sum(int(r["success"]) for r in sub)
        pp, llo, hhi = wilson(ss, len(sub))
        conds = {}
        for cond in sorted({r["cond"] for r in sub}):
            cs = [r for r in sub if r["cond"] == cond]
            k = sum(int(r["success"]) for r in cs)
            cp, clo, chi = wilson(k, len(cs))
            conds[cond] = {"n": len(cs), "success": k, "rate": cp, "lo": clo, "hi": chi}
        by_task[task] = {
            "n": len(sub),
            "success": ss,
            "rate": pp,
            "lo": llo,
            "hi": hhi,
            "conditions": conds,
        }
    by_ckpt = []
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r["label"]].append(r)
    for label, sub in groups.items():
        ss = sum(int(r["success"]) for r in sub)
        pp, llo, hhi = wilson(ss, len(sub))
        ms = [float(r["milestone"]) for r in sub if r["milestone"] is not None]
        by_ckpt.append(
            {
                "label": label,
                "task": Counter(r["task"] for r in sub).most_common(1)[0][0],
                "n": len(sub),
                "success": ss,
                "rate": pp,
                "lo": llo,
                "hi": hhi,
                "mean_milestone": float(np.mean(ms)) if ms else None,
                "n_milestone": len(ms),
                "conditions": dict(Counter(r["cond"] for r in sub)),
            }
        )
    by_ckpt.sort(key=lambda r: (-r["n"], r["label"]))
    succ_steps = [r["steps"] for r in rows if r["success"] and r["steps"] is not None]
    fail_steps = [r["steps"] for r in rows if (not r["success"]) and r["steps"] is not None]
    ms_rows = [r for r in rows if r["milestone"] is not None]
    return {
        "n": n,
        "success": s,
        "rate": p,
        "lo": lo,
        "hi": hi,
        "by_task": by_task,
        "by_ckpt": by_ckpt,
        "mean_steps_success": float(np.mean(succ_steps)) if succ_steps else None,
        "mean_steps_fail": float(np.mean(fail_steps)) if fail_steps else None,
        "milestone_trials": len(ms_rows),
        "mean_milestone": float(np.mean([float(r["milestone"]) for r in ms_rows])) if ms_rows else None,
        "condition_counts": dict(Counter(r["cond"] for r in rows)),
    }


def tex_escape(text: str) -> str:
    return (
        str(text)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def fmt_pct(x: float) -> str:
    return f"{100.0 * x:.1f}"


def write_tables(stats: dict) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    trials = stats["trials"]

    lines = [
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        "Task & Successes & Trials & Rate (\\%) & 95\\% Wilson interval (\\%) \\\\",
        "\\midrule",
    ]
    for task, row in trials["by_task"].items():
        lines.append(
            f"{tex_escape(task)} & {row['success']} & {row['n']} & {fmt_pct(row['rate'])} & "
            f"[{fmt_pct(row['lo'])}, {fmt_pct(row['hi'])}] \\\\"
        )
    lines.append(
        f"All logged trials & {trials['success']} & {trials['n']} & {fmt_pct(trials['rate'])} & "
        f"[{fmt_pct(trials['lo'])}, {fmt_pct(trials['hi'])}] \\\\"
    )
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "task_success.tex").write_text("\n".join(lines) + "\n")

    lines = [
        "\\begin{tabular}{@{}llrrrr@{}}",
        "\\toprule",
        "Logged policy directory & Task & $k$ & $n$ & Rate (\\%) & 95\\% Wilson (\\%) \\\\",
        "\\midrule",
    ]
    for row in trials["by_ckpt"]:
        if row["n"] < 3:
            continue
        lines.append(
            f"\\texttt{{{tex_escape(row['label'])}}} & {tex_escape(row['task'])} & "
            f"{row['success']} & {row['n']} & {fmt_pct(row['rate'])} & "
            f"[{fmt_pct(row['lo'])}, {fmt_pct(row['hi'])}] \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "checkpoint_success.tex").write_text("\n".join(lines) + "\n")

    lines = [
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        "Condition & Successes & Trials & Rate (\\%) & 95\\% Wilson (\\%) \\\\",
        "\\midrule",
    ]
    for task, row in trials["by_task"].items():
        for cond, c in row["conditions"].items():
            lines.append(
                f"{tex_escape(cond)} & {c['success']} & {c['n']} & {fmt_pct(c['rate'])} & "
                f"[{fmt_pct(c['lo'])}, {fmt_pct(c['hi'])}] \\\\"
            )
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "condition_success.tex").write_text("\n".join(lines) + "\n")

    lines = [
        "\\begin{tabular}{@{}lrrrrl@{}}",
        "\\toprule",
        "Dataset & Episodes & Frames & Median duration (s) & Depth & Task \\\\",
        "\\midrule",
    ]
    for ds in stats["datasets"]:
        med = "--" if ds["median_duration_s"] is None else f"{ds['median_duration_s']:.1f}"
        lines.append(
            f"\\texttt{{{tex_escape(ds['name'])}}} & {ds['episodes_on_disk']} & {ds['frames']} & "
            f"{med} & {'yes' if ds['use_depth'] else 'no'} & {tex_escape(ds['task'] or '')} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "datasets.tex").write_text("\n".join(lines) + "\n")

    # Compact JSON without long series, for manuscript cross-check.
    slim = json.loads(json.dumps(stats, default=float))
    act = slim.get("training", {}).get("act_trimmed", {})
    act.pop("series", None)
    for key in ("phase_mix_act", "phase_mix_act_rgb", "residual_rl_sim"):
        block = slim.get("training", {}).get(key)
        if block:
            block.pop("returns", None)
            block.pop("mid_steps", None)
    cloud = slim.get("cube_grasp_cloud", {})
    for key in ("x", "y", "z"):
        cloud.pop(key, None)
    (TABLES / "stats.json").write_text(json.dumps(slim, indent=2) + "\n")


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


def box(ax, x, y, w, h, text, fc):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=0.7,
        edgecolor="#222222",
        facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=8,
            linewidth=0.7,
            color="#222222",
        )
    )


def fig_architecture() -> None:
    fig, ax = plt.subplots(figsize=(7.1, 3.3))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.4)
    ax.axis("off")
    box(ax, 0.2, 3.2, 2.2, 0.9, "Wrist + base D405\noverhead RGB", "#e8eef6")
    box(ax, 0.2, 1.8, 2.2, 0.9, "Omen publisher\nZMQ JPEG + Z16", "#e8eef6")
    box(ax, 3.1, 3.2, 2.3, 0.9, "Leader / follower\nUSB on Mac", "#f4efe4")
    box(ax, 3.1, 1.8, 2.3, 0.9, "Record, train, eval\ndashboard", "#f4efe4")
    box(ax, 6.1, 3.2, 1.8, 0.9, "Episode store\nstate, action, video", "#e7f2ea")
    box(ax, 6.1, 1.8, 1.8, 0.9, "ACT, SmolVLA\nOpenVLA, Gemini", "#e7f2ea")
    box(ax, 8.2, 3.2, 1.6, 0.9, "Hybrid, phase-mix\nskill router", "#f6e8e8")
    box(ax, 8.2, 1.8, 1.6, 0.9, "Protocol eval\nlogged trials", "#f6e8e8")
    box(ax, 3.1, 0.25, 2.3, 0.9, "Cube detect + affine\nURDF IK", "#eee8f4")
    box(ax, 6.1, 0.25, 1.8, 0.9, "MuJoCo grasp\npre-check", "#eee8f4")
    box(ax, 8.2, 0.25, 1.6, 0.9, "Hold check\nand place", "#eee8f4")
    arrow(ax, 1.3, 3.2, 1.3, 2.7)
    arrow(ax, 2.4, 2.25, 3.1, 2.25)
    arrow(ax, 4.25, 3.2, 4.25, 2.7)
    arrow(ax, 5.4, 2.25, 6.1, 3.45)
    arrow(ax, 7.0, 3.2, 7.0, 2.7)
    arrow(ax, 7.9, 2.25, 8.2, 2.25)
    arrow(ax, 9.0, 3.2, 9.0, 2.7)
    arrow(ax, 5.4, 1.95, 3.9, 1.15)
    arrow(ax, 5.4, 0.7, 6.1, 0.7)
    arrow(ax, 7.9, 0.7, 8.2, 0.7)
    ax.set_title("Distributed sensing, learning, evaluation, and the analytic cube pick")
    save(fig, "architecture.pdf")


def fig_flow() -> None:
    fig, ax = plt.subplots(figsize=(7.1, 2.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.2)
    ax.axis("off")
    labels = [
        (0.15, "Teleop\ndemos"),
        (2.1, "Quality trim\nand split"),
        (4.05, "Imitation\ntraining"),
        (6.0, "Closed-loop\nrollout"),
        (7.95, "Human score\nand logs"),
    ]
    for x, text in labels:
        box(ax, x, 0.7, 1.7, 0.9, text, "#e8eef6")
    for x in (1.85, 3.8, 5.75, 7.7):
        arrow(ax, x, 1.15, x + 0.25, 1.15)
    ax.set_title("Outcome flow from demonstrations to protocol scores")
    save(fig, "outcome_flow.pdf")


def fig_hybrid() -> None:
    fig, ax = plt.subplots(figsize=(7.1, 2.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.0)
    ax.axis("off")
    box(ax, 0.2, 1.7, 2.0, 0.9, "Base policy\nACT or SmolVLA", "#dce8f7")
    box(ax, 2.8, 1.7, 2.1, 0.9, "Depth feature\nROI / blob", "#e7f2ea")
    box(ax, 5.5, 1.7, 2.0, 0.9, "Contact law\nlift, elbow, pan", "#f6e8e8")
    box(ax, 8.0, 1.7, 1.8, 0.9, "Joint command\nto follower", "#f4efe4")
    box(ax, 2.8, 0.25, 2.1, 0.85, "Far: policy only\ndepth above entry", "#dce8f7")
    box(ax, 5.5, 0.25, 2.0, 0.85, "Near: fuse or\noverride, then place", "#f6e8e8")
    arrow(ax, 2.2, 2.15, 2.8, 2.15)
    arrow(ax, 4.9, 2.15, 5.5, 2.15)
    arrow(ax, 7.5, 2.15, 8.0, 2.15)
    arrow(ax, 3.85, 1.7, 3.85, 1.1)
    arrow(ax, 4.9, 0.67, 5.5, 0.67)
    ax.set_title("Depth-assisted contact control around a frozen visuomotor policy")
    save(fig, "hybrid_control.pdf")


def fig_phasemix() -> None:
    fig, ax = plt.subplots(figsize=(7.1, 2.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.8)
    ax.axis("off")
    box(ax, 0.3, 1.4, 2.2, 1.0, "Far band\nACT approach", "#dce8f7")
    box(ax, 3.0, 1.4, 2.4, 1.0, "Mid band\nACT + residual SAC", "#f4efe4")
    box(ax, 5.9, 1.4, 2.2, 1.0, "Near band\ndepth-grasp", "#f6e8e8")
    box(ax, 3.0, 0.15, 4.2, 0.8, "Skill router mixes arm joints;\ngripper events stay discrete", "#eee8f4")
    arrow(ax, 2.5, 1.9, 3.0, 1.9)
    arrow(ax, 5.4, 1.9, 5.9, 1.9)
    arrow(ax, 5.1, 1.4, 5.1, 0.95)
    ax.set_title("Phase-mix experts and the learned skill router")
    save(fig, "phase_mix.pdf")


def fig_cube_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(7.1, 2.8))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 3.1)
    ax.axis("off")
    steps = [
        (0.15, 1.7, "Overhead\ndetect"),
        (1.85, 1.7, "Affine\npixel to XY"),
        (3.55, 1.7, "Hover and\nwrist centre"),
        (5.25, 1.7, "URDF IK\ndescent"),
        (6.95, 1.7, "MuJoCo\ngrasp check"),
        (8.55, 1.7, "Close, lift,\nhold check"),
        (3.55, 0.25, "Carry to\nmapped bowl"),
        (5.25, 0.25, "Release\nand retreat"),
        (6.95, 0.25, "Miss: retract\nand retry once"),
    ]
    for x, y, text in steps:
        box(ax, x, y, 1.5, 0.9, text, "#eee8f4")
    for x in (1.65, 3.35, 5.05, 6.75, 8.45):
        arrow(ax, x, 2.15, x + 0.2, 2.15)
    arrow(ax, 9.3, 1.7, 4.3, 1.15)
    arrow(ax, 5.05, 0.7, 5.25, 0.7)
    ax.set_title("Analytic cube pick: perception, IK, simulation check, and recovery")
    save(fig, "cube_pipeline.pdf")


def fig_success(stats: dict) -> None:
    rows = [r for r in stats["trials"]["by_ckpt"] if r["n"] >= 5]
    rows = list(reversed(rows))
    fig, ax = plt.subplots(figsize=(7.1, max(2.8, 0.32 * len(rows) + 0.8)))
    y = np.arange(len(rows))
    rates = [r["rate"] for r in rows]
    lo = [max(0.0, r["rate"] - r["lo"]) for r in rows]
    hi = [max(0.0, r["hi"] - r["rate"]) for r in rows]
    colors = {"bag-clip": "#3d6f9c", "keys": "#8a5a2b", "cube": "#3d7a52", "other": "#666666"}
    ax.barh(
        y,
        rates,
        color=[colors.get(r["task"], "#666666") for r in rows],
        height=0.7,
        xerr=np.vstack([lo, hi]),
        error_kw={"elinewidth": 0.7, "capsize": 2},
    )
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['label'][:36]}  ({r['success']}/{r['n']})" for r in rows])
    ax.set_xlabel("Success rate with 95% Wilson interval")
    ax.set_xlim(0, 1)
    ax.set_title("Exploratory protocol success by logged policy directory")
    save(fig, "success_wilson.pdf")


def fig_conditions(stats: dict) -> None:
    counts = stats["trials"]["condition_counts"]
    labels = list(counts)
    vals = [counts[k] for k in labels]
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.bar(labels, vals, color="#3d6f9c")
    ax.set_ylabel("Logged trials")
    ax.set_title("Condition coverage of scored protocol trials")
    ax.tick_params(axis="x", rotation=20)
    save(fig, "condition_coverage.pdf")


def fig_training(stats: dict) -> None:
    act = stats["training"].get("act_trimmed")
    if not act:
        return
    series = act["series"]
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.plot(series["step"], series["l1"], color="#3d6f9c", linewidth=0.8, label="Train L1")
    ax.plot(series["val_step"], series["val_l1"], color="#8a5a2b", marker="o", markersize=2.5, linewidth=0.9, label="Validation L1")
    ax.set_xlabel("Training step")
    ax.set_ylabel("L1 action error")
    ax.set_title("ACT on trimmed bag-clip demonstrations (diagnostic, not a task score)")
    ax.legend(frameon=False)
    save(fig, "act_training.pdf")


def fig_residual(stats: dict) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    plotted = False
    for key, label, color in (
        ("phase_mix_act", "Phase-mix return", "#3d6f9c"),
        ("phase_mix_act_rgb", "Phase-mix RGB return", "#3d7a52"),
        ("residual_rl_sim", "Simulation residual return", "#8a5a2b"),
    ):
        block = stats["training"].get(key)
        if not block:
            continue
        ax.plot(block["returns"], label=label, linewidth=0.9, color=color)
        plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.set_xlabel("Logged episode row")
    ax.set_ylabel("Episode return")
    ax.set_title("Residual and phase-mix returns (not protocol success)")
    ax.legend(frameon=False)
    save(fig, "residual_returns.pdf")

    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    names, entered, total = [], [], []
    for key, label in (
        ("phase_mix_act", "phase-mix"),
        ("phase_mix_act_rgb", "phase-mix RGB"),
        ("residual_rl_sim", "sim residual"),
    ):
        block = stats["training"].get(key)
        if not block:
            continue
        names.append(label)
        entered.append(block["mid_positive"])
        total.append(block["rows"] - block["mid_positive"])
    if names:
        x = np.arange(len(names))
        ax.bar(x, entered, color="#3d7a52", label="Mid band entered")
        ax.bar(x, total, bottom=entered, color="#d0d0d0", label="Mid band unused")
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_ylabel("Logged rows")
        ax.set_title("Mid-band occupancy in residual logs")
        ax.legend(frameon=False)
        save(fig, "midband_occupancy.pdf")
    else:
        plt.close(fig)


def fig_cube_cloud(stats: dict) -> None:
    cloud = stats["cube_grasp_cloud"]
    if not cloud.get("n"):
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9))
    axes[0].scatter(cloud["x"], cloud["y"], s=12, c="#3d6f9c", alpha=0.85)
    axes[0].set_xlabel("Tip X at first closure (mm)")
    axes[0].set_ylabel("Tip Y at first closure (mm)")
    axes[0].set_title(f"Cube demonstration grasps (n={cloud['n']})")
    axes[0].set_aspect("equal", adjustable="datalim")
    axes[1].hist(cloud["z"], bins=16, color="#3d7a52", edgecolor="white")
    axes[1].axvline(52.0, color="#8a5a2b", linestyle="--", linewidth=0.9, label="Live grasp height 52 mm")
    axes[1].set_xlabel("Tip Z at first closure (mm)")
    axes[1].set_ylabel("Episodes")
    axes[1].legend(frameon=False)
    axes[1].set_title("Demonstration grasp height")
    save(fig, "cube_workspace.pdf")


def fig_calibration(stats: dict) -> None:
    fit = stats["calibration"].get("combined_fit", {})
    view = stats["calibration"].get("view_match", {})
    labels = ["Combined overhead\nfit error (px)", "Saved overhead\nerror (px)"]
    values = [
        float(fit.get("overhead_error_px") or 0.0),
        float((view.get("overhead_error") or [0.0])[0]),
    ]
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    ax.bar(labels, values, color=["#8a5a2b", "#3d6f9c"])
    ax.set_ylabel("Pixels")
    ax.set_title("Overhead camera correspondence error")
    save(fig, "camera_fit.pdf")


def copy_assets() -> None:
    for name in (
        "bagclip_base.jpg",
        "bagclip_dashboard.jpg",
        "bagclip_hw_close.jpg",
        "bagclip_hw_front.jpg",
        "bagclip_hw_side.jpg",
        "bagclip_overhead.jpg",
        "bagclip_wrist.jpg",
        "bagclip_wrist_depth.jpg",
        "overhead_real.jpg",
        "wrist_real.jpg",
        "cube_grasp_xy.pdf",
        "cube_pick_z.pdf",
        "controller_response.pdf",
        "chunk_override.pdf",
    ):
        src = PHOTO_SRC / name
        if src.exists():
            shutil.copy2(src, OUT / name)
    pairs = {
        "live_detect.jpg": "cube_live_detect.jpg",
        "live_after.jpg": "cube_live_after.jpg",
        "sim_grasp.jpg": "cube_sim_grasp.jpg",
        "sim_place.jpg": "cube_sim_place.jpg",
        "hover_wrist.jpg": "cube_hover_wrist.jpg",
        "lift_wrist_det.jpg": "cube_lift_wrist.jpg",
        "place.jpg": "cube_place.jpg",
        "sim_wrist_grasp.jpg": "cube_sim_wrist_grasp.jpg",
        "sim_wrist_place.jpg": "cube_sim_wrist_place.jpg",
    }
    for src_name, dst_name in pairs.items():
        src = IK_DIR / src_name
        if src.exists():
            shutil.copy2(src, OUT / dst_name)
    live = IK_DIR / "view_train" / "robot_live"
    for src_name, dst_name in (
        ("rest_pair_overhead.jpg", "rest_pair_overhead.jpg"),
        ("rest_pair_wrist.jpg", "rest_pair_wrist.jpg"),
        ("hover_cube_pair_overhead.jpg", "hover_pair_overhead.jpg"),
        ("hover_cube_pair_wrist.jpg", "hover_pair_wrist.jpg"),
        ("pick1/live_after.jpg", "pick1_live_after.jpg"),
        ("pick1/live_detect.jpg", "pick1_live_detect.jpg"),
        ("pick1/sim_grasp.jpg", "pick1_sim_grasp.jpg"),
    ):
        src = live / src_name
        if src.exists():
            shutil.copy2(src, OUT / dst_name)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_trials()
    stats = {
        "datasets": dataset_inventory(),
        "trials": summarize_trials(rows),
        "training": training_inventory(),
        "calibration": calibration_inventory(),
        "cube_grasp_cloud": cube_grasp_cloud(),
        "gemini_skills": gemini_inventory(),
        "openvla": openvla_inventory(),
    }
    write_tables(stats)
    fig_architecture()
    fig_flow()
    fig_hybrid()
    fig_phasemix()
    fig_cube_pipeline()
    fig_success(stats)
    fig_conditions(stats)
    fig_training(stats)
    fig_residual(stats)
    fig_cube_cloud(stats)
    fig_calibration(stats)
    copy_assets()
    print(json.dumps({k: stats[k] for k in ("gemini_skills", "openvla")}, indent=2))
    print("trials", stats["trials"]["success"], "/", stats["trials"]["n"])
    print("datasets", [(d["name"], d["episodes_on_disk"], d["frames"]) for d in stats["datasets"]])
    print("cube grasps", stats["cube_grasp_cloud"].get("n"), stats["cube_grasp_cloud"].get("z_min"), stats["cube_grasp_cloud"].get("z_max"), stats["cube_grasp_cloud"].get("z_median"))
    act = stats["training"].get("act_trimmed", {})
    print("act", {k: act.get(k) for k in ("rows", "final_train_l1", "best_val_l1", "best_val_step", "final_val_l1")})


if __name__ == "__main__":
    main()
