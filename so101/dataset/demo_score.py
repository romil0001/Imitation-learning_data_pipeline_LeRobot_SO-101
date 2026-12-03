"""Lightweight Demo-SCORE-style curation from protocol eval rollouts.

Chen et al. (RSS 2025, arXiv:2503.03707) train a success/failure classifier on
policy rollouts and filter demos the policy cannot replicate. Here we use a
practical proxy that fits this repo without a separate vision classifier:

1. Load protocol ``summary.json`` / trial folders under ``outputs/eval/``.
2. Optionally attach saved ``*_eval`` success episodes as positive exemplars.
3. Score each training demo by start-pose proximity to successful eval starts
   (and optionally by gripper-cycle completeness already enforced by QA).
4. Write a filtered dataset keeping demos above a threshold, or the top-k
   fraction.

This is intentionally simple and deterministic so it can run offline after
``bash scripts/11_eval_act.sh``. Replace with a learned classifier later if
needed.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from so101.dataset.reader import SO101Dataset, episode_dir
from so101.dataset.schema import DatasetMeta
from so101.dataset.stats import compute_stats, write_stats


@dataclass(frozen=True)
class DemoScoreConfig:
    keep_frac: float = 0.75
    start_pose_weight: float = 1.0
    cycle_bonus: float = 0.25
    gripper_closed: float = 20.0
    gripper_open: float = 50.0


def _load_eval_success_starts(eval_dataset: Path | None) -> np.ndarray | None:
    if eval_dataset is None or not Path(eval_dataset).is_dir():
        return None
    meta = Path(eval_dataset) / "meta.json"
    if not meta.is_file():
        return None
    ds = SO101Dataset(eval_dataset)
    starts = []
    for i in range(ds.meta.episode_count):
        ep = ds.load_episode(i)
        starts.append(np.asarray(ep.state[0], dtype=np.float64))
    if not starts:
        return None
    return np.stack(starts, axis=0)


def _cycle_score(state: np.ndarray, closed: float, open_: float) -> float:
    from so101.dataset.quality import grasp_release_events, gripper_band

    g = state[:, -1]
    grasps, releases = grasp_release_events(g, closed=closed, open_=open_)
    score = 0.0
    if gripper_band(float(g[0]), closed, open_) != "closed":
        score += 0.25
    if grasps:
        score += 0.5
    if releases:
        score += 0.25
    return score


def score_demos(
    train_ds: SO101Dataset,
    *,
    success_starts: np.ndarray | None,
    cfg: DemoScoreConfig | None = None,
) -> list[dict[str, Any]]:
    cfg = cfg or DemoScoreConfig()
    rows: list[dict[str, Any]] = []
    for i in range(train_ds.meta.episode_count):
        ep = train_ds.load_episode(i)
        state = np.asarray(ep.state, dtype=np.float64)
        start = state[0]
        if success_starts is not None and success_starts.size:
            dists = np.linalg.norm(success_starts - start[None, :], axis=1)
            # Closer to a successful start → higher score (softmin).
            pose_score = float(np.exp(-dists.min() / 30.0))
        else:
            pose_score = 0.5
        cycle = _cycle_score(state, cfg.gripper_closed, cfg.gripper_open)
        total = cfg.start_pose_weight * pose_score + cfg.cycle_bonus * cycle
        rows.append(
            {
                "index": i,
                "score": total,
                "pose_score": pose_score,
                "cycle_score": cycle,
                "source": ep.source,
            }
        )
    return rows


def write_demo_scored_dataset(
    src: Path,
    dest: Path,
    *,
    eval_success_dataset: Path | None = None,
    cfg: DemoScoreConfig | None = None,
    keep_frac: float | None = None,
) -> dict[str, Any]:
    """Copy top-scoring demos from ``src`` into ``dest`` (new indices)."""
    cfg = cfg or DemoScoreConfig()
    frac = float(keep_frac if keep_frac is not None else cfg.keep_frac)
    frac = min(1.0, max(0.05, frac))
    src_ds = SO101Dataset(src)
    dest = Path(dest)
    if dest.resolve() == Path(src).resolve():
        raise ValueError("dest must differ from src")
    if dest.exists():
        shutil.rmtree(dest)

    success_starts = _load_eval_success_starts(eval_success_dataset)
    scored = score_demos(src_ds, success_starts=success_starts, cfg=cfg)
    scored_sorted = sorted(scored, key=lambda r: r["score"], reverse=True)
    n_keep = max(1, int(round(len(scored_sorted) * frac)))
    keep_set = {r["index"] for r in scored_sorted[:n_keep]}

    out = SO101Dataset.create(
        dest,
        DatasetMeta(
            name=dest.name,
            fps=src_ds.meta.fps,
            joint_names=list(src_ds.meta.joint_names),
            camera_name=src_ds.meta.camera_name,
            camera_width=src_ds.meta.camera_width,
            camera_height=src_ds.meta.camera_height,
            task=src_ds.meta.task,
            episode_count=0,
            camera_names=src_ds.meta.names(),
            use_depth=src_ds.meta.use_depth,
            depth_camera_name=src_ds.meta.depth_camera_name,
            depth_camera_names=src_ds.meta.depth_names(),
        ),
    )

    out_i = 0
    mapping: list[dict[str, Any]] = []
    for row in scored_sorted:
        src_i = int(row["index"])
        if src_i not in keep_set:
            mapping.append({**row, "kept": False})
            continue
        src_folder = episode_dir(src_ds.root, src_i)
        dst_folder = episode_dir(out.root, out_i)
        shutil.copytree(src_folder, dst_folder)
        emeta = json.loads((dst_folder / "episode.json").read_text())
        emeta["index"] = out_i
        tags = list(emeta.get("tags") or [])
        if "demo_score_kept" not in tags:
            tags.append("demo_score_kept")
        emeta["tags"] = tags
        (dst_folder / "episode.json").write_text(json.dumps(emeta, indent=2) + "\n")
        mapping.append({**row, "kept": True, "dest_index": out_i})
        out_i += 1

    from dataclasses import replace

    out.meta = replace(out.meta, episode_count=out_i)
    out.save_meta()
    if out_i > 0:
        write_stats(out.root, compute_stats(out))

    summary = {
        "src": str(src),
        "dest": str(dest),
        "eval_success_dataset": None if eval_success_dataset is None else str(eval_success_dataset),
        "keep_frac": frac,
        "n_source": src_ds.meta.episode_count,
        "n_written": out_i,
        "cfg": asdict(cfg),
        "episodes": mapping,
    }
    (dest / "demo_score.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
