"""Heuristic skill labels for bag-clip demos: MOVE_*/GRASP/LIFT/PLACE.

Uses tip XYZ from URDF FK + gripper open/close. No vision / no Gemini.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from so101.dataset.reader import SO101Dataset, episode_dir
from so101.dataset.schema import DatasetMeta
from so101.dataset.stats import compute_stats, write_stats
from so101.dataset.video import read_mp4, write_mp4
from so101.gemini_client import SKILLS
from so101.kinematics import ee_xyz_mm

# Tip frame: +x forward, +y left, +z up (URDF / kinematics).
_MOVE_AXES = (
    ("MOVE_FORWARD", 0, +1.0),
    ("MOVE_BACK", 0, -1.0),
    ("MOVE_LEFT", 1, +1.0),
    ("MOVE_RIGHT", 1, -1.0),
)


@dataclass(frozen=True)
class SkillSegment:
    skill: str
    start: int
    end: int  # exclusive

    @property
    def n_frames(self) -> int:
        return max(0, int(self.end) - int(self.start))


def _smooth(x: np.ndarray, win: int = 5) -> np.ndarray:
    if x.ndim != 2 or x.shape[0] < 3:
        return x
    w = max(1, int(win))
    if w % 2 == 0:
        w += 1
    pad = w // 2
    kernel = np.ones(w, dtype=np.float64) / float(w)
    out = np.zeros_like(x, dtype=np.float64)
    for c in range(x.shape[1]):
        padded = np.pad(x[:, c], (pad, pad), mode="edge")
        out[:, c] = np.convolve(padded, kernel, mode="valid")
    return out


def _find_grasp_frame(gripper: np.ndarray, *, open_th: float, closed_th: float) -> int:
    """First sustained close: open → closed transition (high % = open)."""
    g = np.asarray(gripper, dtype=np.float64).reshape(-1)
    n = int(g.size)
    if n < 4:
        return max(0, n // 2)
    # Prefer steepest drop while still relatively open beforehand.
    dg = np.diff(g)
    candidates = np.where(dg < -2.0)[0]
    for i in candidates:
        pre = float(np.median(g[max(0, i - 8) : i + 1]))
        post = float(np.median(g[i + 1 : min(n, i + 12)]))
        if pre >= open_th and post <= closed_th:
            return int(i + 1)
    # Fallback: first time below closed after being open.
    was_open = False
    for i, v in enumerate(g):
        if v >= open_th:
            was_open = True
        elif was_open and v <= closed_th:
            return int(i)
    return int(np.argmin(g))


def _dominant_move(dxyz: np.ndarray, *, min_speed: float) -> str:
    speed = float(np.linalg.norm(dxyz))
    if speed < float(min_speed):
        return "HOLD"
    best = "HOLD"
    best_score = 0.0
    for name, axis, sign in _MOVE_AXES:
        score = float(sign * dxyz[axis])
        if score > best_score:
            best_score = score
            best = name
    # Vertical approach before grasp is still a "move" toward the object — treat as FORWARD-ish.
    if float(dxyz[2]) > best_score and float(dxyz[2]) > min_speed:
        return "MOVE_FORWARD" if abs(float(dxyz[0])) >= abs(float(dxyz[1])) else (
            "MOVE_LEFT" if float(dxyz[1]) > 0 else "MOVE_RIGHT"
        )
    return best


def label_episode_skills(
    state: np.ndarray,
    *,
    open_th: float = 40.0,
    closed_th: float = 22.0,
    min_speed_mm: float = 0.8,
    grasp_pad: int = 8,
    smooth_win: int = 7,
) -> tuple[list[str], list[SkillSegment], dict[str, Any]]:
    """Return per-frame skills, merged segments, and debug meta."""
    q = np.asarray(state, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] < 6:
        raise ValueError(f"state must be (T,6+), got {q.shape}")
    t = int(q.shape[0])
    tips = np.array([ee_xyz_mm(q[i]) for i in range(t)], dtype=np.float64)
    tips_s = _smooth(tips, win=smooth_win)
    vel = np.zeros_like(tips_s)
    vel[1:] = tips_s[1:] - tips_s[:-1]
    vel[0] = vel[1] if t > 1 else vel[0]
    gripper = q[:, 5]
    grasp_i = _find_grasp_frame(gripper, open_th=open_th, closed_th=closed_th)
    grasp_i = int(np.clip(grasp_i, 0, t - 1))

    labels = ["HOLD"] * t
    # Approach
    for i in range(0, grasp_i):
        labels[i] = _dominant_move(vel[i], min_speed=min_speed_mm)

    g0 = max(0, grasp_i - grasp_pad)
    g1 = min(t, grasp_i + grasp_pad + 1)
    for i in range(g0, g1):
        labels[i] = "GRASP"

    # After grasp: LIFT while tip rises, then PLACE
    z0 = float(tips_s[grasp_i, 2])
    lift_end = g1
    peak_z = z0
    for i in range(g1, t):
        z = float(tips_s[i, 2])
        if z > peak_z + 0.5:
            peak_z = z
            lift_end = i + 1
            labels[i] = "LIFT"
        elif z >= z0 + 5.0 and float(vel[i, 2]) > -0.3:
            # still elevated / not diving hard
            if float(vel[i, 2]) > 0.3 or abs(float(vel[i, 0])) + abs(float(vel[i, 1])) < 1.2:
                labels[i] = "LIFT"
                lift_end = i + 1
            else:
                break
        else:
            # tip stopped rising
            if peak_z >= z0 + 8.0:
                break
            labels[i] = "LIFT"
            lift_end = i + 1

    for i in range(lift_end, t):
        labels[i] = "PLACE"

    # Merge short HOLD holes inside approach moves
    labels = _fill_short_holds(labels, max_hole=3)
    segments = merge_segments(labels)
    meta = {
        "grasp_frame": grasp_i,
        "lift_end": lift_end,
        "tip0_mm": tips[0].tolist(),
        "tip_grasp_mm": tips[grasp_i].tolist(),
        "gripper_min": float(np.min(gripper)),
        "gripper_max": float(np.max(gripper)),
    }
    return labels, segments, meta


def _fill_short_holds(labels: list[str], *, max_hole: int) -> list[str]:
    out = list(labels)
    n = len(out)
    i = 0
    while i < n:
        if out[i] != "HOLD":
            i += 1
            continue
        j = i
        while j < n and out[j] == "HOLD":
            j += 1
        left = out[i - 1] if i > 0 else None
        right = out[j] if j < n else None
        if left and right and left == right and left.startswith("MOVE_") and (j - i) <= max_hole:
            for k in range(i, j):
                out[k] = left
        i = j
    return out


def merge_segments(labels: list[str]) -> list[SkillSegment]:
    if not labels:
        return []
    segs: list[SkillSegment] = []
    start = 0
    cur = labels[0]
    for i in range(1, len(labels)):
        if labels[i] != cur:
            segs.append(SkillSegment(skill=cur, start=start, end=i))
            start = i
            cur = labels[i]
    segs.append(SkillSegment(skill=cur, start=start, end=len(labels)))
    return segs


def label_dataset_skills(
    dataset_name: str,
    *,
    root: Path | None = None,
    out_name: str = "",
    max_episodes: int | None = None,
) -> Path:
    """Write skill labels JSON (+ summary) under ``data/datasets/<out>/``."""
    from so101.config import project_root

    proj = Path(root) if root is not None else project_root()
    ds = SO101Dataset(proj / "data" / "datasets" / dataset_name)
    dest_name = (out_name or "").strip() or f"{dataset_name}_skills"
    dest = proj / "data" / "datasets" / dest_name
    dest.mkdir(parents=True, exist_ok=True)

    n = int(ds.meta.episode_count)
    if max_episodes is not None:
        n = min(n, int(max_episodes))

    episodes: list[dict[str, Any]] = []
    frame_counts: Counter[str] = Counter()
    seg_counts: Counter[str] = Counter()

    for idx in range(n):
        ep = ds.load_episode(idx)
        labels, segments, meta = label_episode_skills(ep.state)
        for lab in labels:
            frame_counts[lab] += 1
        for seg in segments:
            seg_counts[seg.skill] += 1
        episodes.append(
            {
                "episode": idx,
                "num_frames": int(ep.num_frames),
                "task": ep.task,
                "labels": labels,
                "segments": [asdict(s) for s in segments],
                "meta": meta,
            }
        )
        print(
            f"ep{idx:03d}: grasp@{meta['grasp_frame']}  "
            + ", ".join(f"{s.skill}[{s.start}:{s.end}]" for s in segments if s.skill != "HOLD"),
            flush=True,
        )

    payload = {
        "source_dataset": dataset_name,
        "n_episodes": n,
        "skills": sorted(SKILLS),
        "frame_counts": dict(frame_counts),
        "segment_counts": dict(seg_counts),
        "episodes": episodes,
    }
    out_json = dest / "skill_labels.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    by_skill = _segments_by_skill(episodes, include_hold=False)
    (dest / "by_skill.json").write_text(json.dumps(by_skill, indent=2) + "\n")

    # Human-readable summary
    lines = [
        f"source: {dataset_name}",
        f"episodes: {n}",
        "frames by skill:",
    ]
    for k, v in sorted(frame_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"  {k:14s} {v}")
    lines.append("segments by skill:")
    for k, v in sorted(seg_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"  {k:14s} {v}")
    (dest / "SUMMARY.txt").write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_json}", flush=True)
    print("\n".join(lines), flush=True)
    return out_json


def _segments_by_skill(
    episodes: list[dict[str, Any]],
    *,
    include_hold: bool = False,
) -> dict[str, list[dict[str, int]]]:
    by: dict[str, list[dict[str, int]]] = defaultdict(list)
    for ep in episodes:
        src_i = int(ep["episode"])
        for seg in ep["segments"]:
            skill = str(seg["skill"])
            if skill == "HOLD" and not include_hold:
                continue
            start = int(seg["start"])
            end = int(seg["end"])
            by[skill].append(
                {
                    "episode": src_i,
                    "start": start,
                    "end": end,
                    "n_frames": max(0, end - start),
                }
            )
    return {k: by[k] for k in sorted(by)}


def _create_skill_dataset(dest: Path, src_meta: DatasetMeta, *, skill: str) -> SO101Dataset:
    if dest.exists():
        shutil.rmtree(dest)
    return SO101Dataset.create(
        dest,
        DatasetMeta(
            name=dest.name,
            fps=src_meta.fps,
            joint_names=list(src_meta.joint_names),
            camera_name=src_meta.camera_name,
            camera_width=src_meta.camera_width,
            camera_height=src_meta.camera_height,
            task=f"skill:{skill}",
            episode_count=0,
            camera_names=src_meta.names(),
            use_depth=src_meta.use_depth,
            depth_camera_name=src_meta.depth_camera_name,
            depth_camera_names=src_meta.depth_names(),
        ),
    )


def _write_skill_segment(
    *,
    out: SO101Dataset,
    out_i: int,
    src_ep: Any,
    start: int,
    end: int,
    skill: str,
    source_episode: int,
    video_cache: dict[str, np.ndarray],
    depth_cache: dict[str, np.ndarray],
) -> None:
    keep = np.arange(start, end, dtype=np.int64)
    if keep.size == 0:
        raise ValueError("empty skill segment")
    folder = episode_dir(out.root, out_i)
    folder.mkdir(parents=True, exist_ok=True)

    state = np.asarray(src_ep.state, dtype=np.float32)[keep]
    action = np.asarray(src_ep.action, dtype=np.float32)[keep]
    ts = np.asarray(src_ep.timestamps, dtype=np.float64)[keep]
    ts = ts - float(ts[0])
    np.save(folder / "state.npy", state)
    np.save(folder / "action.npy", action)
    np.save(folder / "timestamps.npy", ts)

    for name, frames in video_cache.items():
        idx = keep[keep < frames.shape[0]]
        if idx.size == 0:
            raise RuntimeError(f"No video frames for {name} segment [{start}:{end})")
        write_mp4(folder / f"{name}.mp4", [frames[i] for i in idx], out.meta.fps)

    if out.meta.use_depth:
        for name, depth in depth_cache.items():
            idx = keep[keep < depth.shape[0]]
            if idx.size == 0:
                continue
            np.save(folder / f"{name}_depth.npy", depth[idx])

    tags = list(src_ep.tags) if src_ep.tags else []
    for t in (f"skill:{skill}", "skill_segment"):
        if t not in tags:
            tags.append(t)
    emeta = {
        "index": out_i,
        "num_frames": int(keep.size),
        "task": f"skill:{skill}",
        "source": src_ep.source,
        "intervention": bool(src_ep.intervention),
        "tags": tags,
        "skill": skill,
        "source_episode": int(source_episode),
        "source_start": int(start),
        "source_end": int(end),
    }
    (folder / "episode.json").write_text(json.dumps(emeta, indent=2) + "\n")


def export_skill_datasets(
    dataset_name: str,
    *,
    root: Path | None = None,
    labels_path: Path | None = None,
    out_prefix: str = "",
    min_frames: int = 8,
    skills: set[str] | frozenset[str] | None = None,
    include_hold: bool = False,
) -> dict[str, Path]:
    """Slice labeled skill segments into separate trainable datasets (one per skill).

    Writes ``data/datasets/<prefix>_<SKILL>/`` with contiguous episode indices.
    Short segments (< ``min_frames``) are skipped.
    """
    from so101.config import project_root

    proj = Path(root) if root is not None else project_root()
    src = SO101Dataset(proj / "data" / "datasets" / dataset_name)
    prefix = (out_prefix or "").strip() or f"{dataset_name}_skill"

    if labels_path is None:
        guess = proj / "data" / "datasets" / f"{dataset_name}_skills" / "skill_labels.json"
        labels_path = guess if guess.is_file() else None
    if labels_path is None:
        label_dataset_skills(dataset_name, root=proj)
        labels_path = proj / "data" / "datasets" / f"{dataset_name}_skills" / "skill_labels.json"

    payload = json.loads(Path(labels_path).read_text())
    episodes = list(payload["episodes"])
    want = set(skills) if skills is not None else set(SKILLS)
    if not include_hold:
        want.discard("HOLD")

    # skill -> list of (src_ep, start, end)
    planned: dict[str, list[tuple[int, int, int]]] = {s: [] for s in sorted(want)}
    skipped_short = 0
    for ep in episodes:
        src_i = int(ep["episode"])
        for seg in ep["segments"]:
            skill = str(seg["skill"])
            if skill not in want:
                continue
            start = int(seg["start"])
            end = int(seg["end"])
            n = end - start
            if n < int(min_frames):
                skipped_short += 1
                continue
            planned[skill].append((src_i, start, end))

    # Process source episodes once (cache RGB/depth) and fan out segments.
    by_src: dict[int, list[tuple[str, int, int]]] = defaultdict(list)
    for skill, items in planned.items():
        for src_i, start, end in items:
            by_src[src_i].append((skill, start, end))

    out_ds: dict[str, SO101Dataset] = {}
    out_counts: dict[str, int] = {s: 0 for s in planned}
    mapping: dict[str, list[dict[str, Any]]] = {s: [] for s in planned}

    for src_i in sorted(by_src):
        src_ep = src.load_episode(src_i)
        video_cache: dict[str, np.ndarray] = {}
        video_paths = src_ep.video_paths or {src_ep.camera_name: src_ep.video_path}
        for name, vpath in video_paths.items():
            if vpath is not None and Path(vpath).is_file():
                video_cache[name] = read_mp4(Path(vpath))

        depth_cache: dict[str, np.ndarray] = {}
        if src.meta.use_depth:
            depth_paths = dict(src_ep.depth_paths or {})
            if src_ep.depth_path is not None and Path(src_ep.depth_path).is_file():
                depth_paths[src.meta.depth_camera_name] = src_ep.depth_path
            for name, dpath in depth_paths.items():
                if dpath is not None and Path(dpath).is_file():
                    depth_cache[name] = np.load(dpath)

        for skill, start, end in by_src[src_i]:
            if skill not in out_ds:
                dest = proj / "data" / "datasets" / f"{prefix}_{skill}"
                out_ds[skill] = _create_skill_dataset(dest, src.meta, skill=skill)
            out_i = out_counts[skill]
            _write_skill_segment(
                out=out_ds[skill],
                out_i=out_i,
                src_ep=src_ep,
                start=start,
                end=end,
                skill=skill,
                source_episode=src_i,
                video_cache=video_cache,
                depth_cache=depth_cache,
            )
            mapping[skill].append(
                {
                    "dest_index": out_i,
                    "source_episode": src_i,
                    "start": start,
                    "end": end,
                    "n_frames": end - start,
                }
            )
            out_counts[skill] = out_i + 1
            print(
                f"{skill}: wrote ep{out_i:03d} from source ep{src_i:03d}[{start}:{end}]",
                flush=True,
            )

    result: dict[str, Path] = {}
    summary_lines = [
        f"source: {dataset_name}",
        f"labels: {labels_path}",
        f"min_frames: {min_frames}",
        f"skipped_short: {skipped_short}",
        "datasets:",
    ]
    for skill in sorted(out_counts):
        n_written = out_counts[skill]
        if skill not in out_ds:
            summary_lines.append(f"  {skill}: 0 episodes (none kept)")
            continue
        ds = out_ds[skill]
        ds.meta = replace(ds.meta, episode_count=n_written)
        ds.save_meta()
        if n_written > 0:
            write_stats(ds.root, compute_stats(ds))
        (ds.root / "skill_export.json").write_text(
            json.dumps(
                {
                    "source_dataset": dataset_name,
                    "skill": skill,
                    "min_frames": int(min_frames),
                    "n_episodes": n_written,
                    "episodes": mapping[skill],
                },
                indent=2,
            )
            + "\n"
        )
        result[skill] = ds.root
        summary_lines.append(f"  {skill}: {n_written} episodes → {ds.root.name}")
        print(f"Dataset {ds.root.name}: {n_written} episodes", flush=True)

    # Manifest next to labels if present
    labels_dir = Path(labels_path).parent
    if labels_dir.is_dir():
        (labels_dir / "EXPORT_SUMMARY.txt").write_text("\n".join(summary_lines) + "\n")
        (labels_dir / "skill_datasets.json").write_text(
            json.dumps({k: str(v) for k, v in result.items()}, indent=2) + "\n"
        )
    print("\n".join(summary_lines), flush=True)
    return result
