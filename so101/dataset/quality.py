"""Idle trim + grasp/release/home QA for teleop corpora (literature-backed).

Idle lead-in removal follows the SO-101 scaling study / openpi DROID practice:
stationary prefixes teach policies to stay still. Gripper cycle checks use the
same open/closed bands as ``config/hybrid_grasp.yaml``.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from so101.dataset.reader import SO101Dataset, episode_dir
from so101.dataset.schema import DatasetMeta, Episode
from so101.dataset.stats import compute_stats, write_stats
from so101.dataset.video import read_mp4, write_mp4

# Match hybrid_grasp.yaml defaults (degrees).
DEFAULT_GRIPPER_CLOSED = 20.0
DEFAULT_GRIPPER_OPEN = 50.0
DEFAULT_IDLE_SPEED_DEG_S = 5.0
DEFAULT_MIN_IDLE_LEN = 8  # ~0.5s at 15 fps
DEFAULT_HOME_TOL_DEG = 25.0
DEFAULT_DUR_MIN_S = 15.0
DEFAULT_DUR_MAX_S = 40.0


@dataclass(frozen=True)
class QaConfig:
    gripper_closed: float = DEFAULT_GRIPPER_CLOSED
    gripper_open: float = DEFAULT_GRIPPER_OPEN
    idle_speed_deg_s: float = DEFAULT_IDLE_SPEED_DEG_S
    min_idle_len: int = DEFAULT_MIN_IDLE_LEN
    home_tol_deg: float = DEFAULT_HOME_TOL_DEG
    duration_min_s: float = DEFAULT_DUR_MIN_S
    duration_max_s: float = DEFAULT_DUR_MAX_S
    require_start_open: bool = True
    require_grasp: bool = True
    require_release: bool = True
    trim_mid_idle: bool = True


@dataclass
class EpisodeQaReport:
    index: int
    passed: bool
    reasons: list[str] = field(default_factory=list)
    frames_raw: int = 0
    frames_kept: int = 0
    duration_raw_s: float = 0.0
    duration_kept_s: float = 0.0
    idle_frac_raw: float = 0.0
    idle_frac_kept: float = 0.0
    n_grasp: int = 0
    n_release: int = 0
    start_band: str = ""
    end_band: str = ""
    home_max_abs_err_deg: float | None = None
    keep_slice: tuple[int, int] | None = None  # [start, end) after trim
    keep_indices: list[int] | None = None


def joint_speed(state: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    """Per-frame joint speed (deg/s), length T (first frame duplicated from second)."""
    state = np.asarray(state, dtype=np.float64)
    ts = np.asarray(timestamps, dtype=np.float64)
    if state.shape[0] < 2:
        return np.zeros(state.shape[0], dtype=np.float64)
    dt = np.clip(np.diff(ts), 1e-3, None)
    vel = np.diff(state, axis=0) / dt[:, None]
    speed = np.linalg.norm(vel, axis=1)
    return np.concatenate([[speed[0]], speed])


def idle_mask(state: np.ndarray, timestamps: np.ndarray, speed_thresh: float) -> np.ndarray:
    return joint_speed(state, timestamps) < float(speed_thresh)


def gripper_band(g: float, closed: float, open_: float) -> str:
    if g <= closed:
        return "closed"
    if g >= open_:
        return "open"
    return "mid"


def grasp_release_events(
    gripper: np.ndarray,
    *,
    closed: float,
    open_: float,
) -> tuple[list[int], list[int]]:
    """Hysteresis state machine: open→closed = grasp, closed→open = release."""
    state: str | None = None
    grasps: list[int] = []
    releases: list[int] = []
    for i, v in enumerate(np.asarray(gripper, dtype=np.float64)):
        if state is None:
            if v >= open_:
                state = "open"
            elif v <= closed:
                state = "closed"
            continue
        if state == "open" and v <= closed:
            grasps.append(i)
            state = "closed"
        elif state == "closed" and v >= open_:
            releases.append(i)
            state = "open"
    return grasps, releases


def _leading_idle_len(idle: np.ndarray) -> int:
    n = 0
    for v in idle:
        if v:
            n += 1
        else:
            break
    return n


def _trailing_idle_len(idle: np.ndarray) -> int:
    n = 0
    for v in idle[::-1]:
        if v:
            n += 1
        else:
            break
    return n


def keep_indices_after_trim(
    idle: np.ndarray,
    *,
    min_idle_len: int,
    trim_mid_idle: bool,
) -> np.ndarray:
    """Return frame indices to keep after lead/trail (and optional mid) idle trim."""
    t = int(idle.shape[0])
    if t == 0:
        return np.zeros(0, dtype=np.int64)
    lead = _leading_idle_len(idle)
    trail = _trailing_idle_len(idle)
    if lead + trail >= t:
        # Entire episode idle — keep a single middle frame so QA can fail cleanly.
        return np.array([t // 2], dtype=np.int64)
    start = lead
    end = t - trail
    idx = np.arange(start, end, dtype=np.int64)
    if not trim_mid_idle or idx.size == 0:
        return idx

    # Drop mid-episode idle runs of length >= min_idle_len (openpi-style).
    sub_idle = idle[start:end]
    keep = np.ones(sub_idle.shape[0], dtype=bool)
    i = 0
    n = sub_idle.shape[0]
    while i < n:
        if not sub_idle[i]:
            i += 1
            continue
        j = i
        while j < n and sub_idle[j]:
            j += 1
        if (j - i) >= min_idle_len:
            keep[i:j] = False
        i = j
    kept = idx[keep]
    return kept if kept.size else idx[:1]


def load_home_qpos(protocol_path: Path | None) -> np.ndarray | None:
    if protocol_path is None or not Path(protocol_path).is_file():
        return None
    import yaml

    data = yaml.safe_load(Path(protocol_path).read_text()) or {}
    raw = data.get("home_qpos")
    if raw is None:
        return None
    arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    return arr if arr.size == 6 else None


def analyze_episode(
    ep: Episode,
    *,
    cfg: QaConfig | None = None,
    home_qpos: np.ndarray | None = None,
) -> EpisodeQaReport:
    cfg = cfg or QaConfig()
    state = np.asarray(ep.state, dtype=np.float64)
    ts = np.asarray(ep.timestamps, dtype=np.float64)
    t = int(state.shape[0])
    report = EpisodeQaReport(index=int(ep.index), passed=False, frames_raw=t)
    if t < 2:
        report.reasons.append("too_few_frames")
        return report

    dur = float(ts[-1] - ts[0])
    report.duration_raw_s = dur
    idle = idle_mask(state, ts, cfg.idle_speed_deg_s)
    report.idle_frac_raw = float(np.mean(idle))

    keep = keep_indices_after_trim(
        idle, min_idle_len=cfg.min_idle_len, trim_mid_idle=cfg.trim_mid_idle
    )
    report.keep_indices = keep.tolist()
    report.keep_slice = (int(keep[0]), int(keep[-1]) + 1)
    report.frames_kept = int(keep.size)

    state_k = state[keep]
    ts_k = ts[keep]
    report.duration_kept_s = float(ts_k[-1] - ts_k[0]) if keep.size > 1 else 0.0
    idle_k = idle_mask(state_k, ts_k, cfg.idle_speed_deg_s) if keep.size > 1 else np.ones(1, bool)
    report.idle_frac_kept = float(np.mean(idle_k))

    g = state_k[:, -1]
    report.start_band = gripper_band(float(g[0]), cfg.gripper_closed, cfg.gripper_open)
    report.end_band = gripper_band(float(g[-1]), cfg.gripper_closed, cfg.gripper_open)
    grasps, releases = grasp_release_events(
        g, closed=cfg.gripper_closed, open_=cfg.gripper_open
    )
    report.n_grasp = len(grasps)
    report.n_release = len(releases)

    reasons: list[str] = []
    if report.duration_kept_s < cfg.duration_min_s:
        reasons.append(f"duration_short:{report.duration_kept_s:.1f}s")
    if report.duration_kept_s > cfg.duration_max_s:
        reasons.append(f"duration_long:{report.duration_kept_s:.1f}s")
    if cfg.require_start_open and report.start_band == "closed":
        reasons.append("start_gripper_closed")
    if cfg.require_grasp and report.n_grasp < 1:
        reasons.append("no_grasp")
    if cfg.require_release and report.n_release < 1:
        reasons.append("no_release")
    if home_qpos is not None:
        err = np.abs(state_k[0] - np.asarray(home_qpos, dtype=np.float64))
        report.home_max_abs_err_deg = float(err.max())
        if report.home_max_abs_err_deg > cfg.home_tol_deg:
            reasons.append(f"home_outlier:{report.home_max_abs_err_deg:.1f}deg")

    report.reasons = reasons
    report.passed = len(reasons) == 0
    return report


def analyze_dataset(
    ds: SO101Dataset,
    *,
    cfg: QaConfig | None = None,
    home_qpos: np.ndarray | None = None,
) -> list[EpisodeQaReport]:
    cfg = cfg or QaConfig()
    return [
        analyze_episode(ds.load_episode(i), cfg=cfg, home_qpos=home_qpos)
        for i in range(ds.meta.episode_count)
    ]


def _slice_video(path: Path, indices: np.ndarray, fps: int, dest: Path) -> None:
    frames = read_mp4(path)
    if frames.shape[0] <= int(indices.max()):
        # Video shorter than proprio — clamp
        indices = indices[indices < frames.shape[0]]
    if indices.size == 0:
        raise RuntimeError(f"No video frames to write for {path}")
    write_mp4(dest, [frames[i] for i in indices], fps)


def write_filtered_dataset(
    src: Path,
    dest: Path,
    *,
    cfg: QaConfig | None = None,
    home_qpos: np.ndarray | None = None,
    only_passing: bool = True,
    exclude_sources: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Copy src → dest with idle trim; optionally keep only QA-passing episodes.

    Does not mutate ``src``. Rewrites contiguous episode indices 0..N-1.
    """
    cfg = cfg or QaConfig()
    exclude_sources = exclude_sources or frozenset()
    src_ds = SO101Dataset(src)
    dest = Path(dest)
    if dest.resolve() == Path(src).resolve():
        raise ValueError("dest must differ from src (refusing to mutate the source dataset)")
    if dest.exists():
        shutil.rmtree(dest)

    reports = analyze_dataset(src_ds, cfg=cfg, home_qpos=home_qpos)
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

    mapping: list[dict[str, Any]] = []
    out_i = 0
    for report in reports:
        ep = src_ds.load_episode(report.index)
        if ep.source in exclude_sources:
            mapping.append(
                {
                    "source_index": report.index,
                    "kept": False,
                    "reason": f"excluded_source:{ep.source}",
                }
            )
            continue
        if only_passing and not report.passed:
            mapping.append(
                {
                    "source_index": report.index,
                    "kept": False,
                    "reasons": list(report.reasons),
                    **{k: getattr(report, k) for k in ("frames_raw", "frames_kept", "duration_kept_s")},
                }
            )
            continue

        keep = np.asarray(report.keep_indices or list(range(ep.num_frames)), dtype=np.int64)
        folder = episode_dir(out.root, out_i)
        folder.mkdir(parents=True, exist_ok=True)

        state = np.asarray(ep.state, dtype=np.float32)[keep]
        action = np.asarray(ep.action, dtype=np.float32)[keep]
        ts = np.asarray(ep.timestamps, dtype=np.float64)[keep]
        ts = ts - float(ts[0])
        np.save(folder / "state.npy", state)
        np.save(folder / "action.npy", action)
        np.save(folder / "timestamps.npy", ts)

        video_paths = ep.video_paths or {ep.camera_name: ep.video_path}
        for name, vpath in video_paths.items():
            if vpath.is_file():
                _slice_video(vpath, keep, src_ds.meta.fps, folder / f"{name}.mp4")

        if src_ds.meta.use_depth:
            depth_paths = ep.depth_paths or {}
            if ep.depth_path is not None and ep.depth_path.is_file():
                primary = src_ds.meta.depth_camera_name
                depth_paths = {**depth_paths, primary: ep.depth_path}
            for name in src_ds.meta.depth_names():
                dpath = depth_paths.get(name)
                if dpath is None or not dpath.is_file():
                    continue
                depth = np.load(dpath)
                np.save(folder / f"{name}_depth.npy", depth[keep])

        tags = list(ep.tags) if ep.tags else []
        if "qa_trimmed" not in tags:
            tags.append("qa_trimmed")
        emeta = {
            "index": out_i,
            "num_frames": int(keep.size),
            "task": ep.task,
            "source": ep.source,
            "intervention": bool(ep.intervention),
            "tags": tags,
        }
        (folder / "episode.json").write_text(json.dumps(emeta, indent=2) + "\n")
        mapping.append(
            {
                "source_index": report.index,
                "dest_index": out_i,
                "kept": True,
                "passed": report.passed,
                "reasons": list(report.reasons),
                "frames_raw": report.frames_raw,
                "frames_kept": report.frames_kept,
                "duration_kept_s": report.duration_kept_s,
            }
        )
        out_i += 1

    from dataclasses import replace

    out.meta = replace(out.meta, episode_count=out_i)
    out.save_meta()
    if out_i > 0:
        write_stats(out.root, compute_stats(out))

    summary = {
        "src": str(src),
        "dest": str(dest),
        "n_source": src_ds.meta.episode_count,
        "n_written": out_i,
        "n_passed_qa": sum(1 for r in reports if r.passed),
        "only_passing": only_passing,
        "cfg": asdict(cfg),
        "home_qpos": None if home_qpos is None else [float(x) for x in home_qpos],
        "episodes": mapping,
        "reports": [asdict(r) for r in reports],
    }
    (dest / "qa_filter.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def report_table(reports: list[EpisodeQaReport]) -> str:
    lines = [
        f"{'ep':>6}  {'pass':>4}  {'raw':>4}  {'keep':>4}  "
        f"{'dur_k':>6}  {'idle_k':>6}  {'g/r':>5}  reasons"
    ]
    for r in reports:
        mark = "yes" if r.passed else "no"
        lines.append(
            f"{r.index:06d}  {mark:>4}  {r.frames_raw:4d}  {r.frames_kept:4d}  "
            f"{r.duration_kept_s:6.1f}  {r.idle_frac_kept:6.2f}  "
            f"{r.n_grasp}/{r.n_release:<3}  {','.join(r.reasons) or '-'}"
        )
    n_pass = sum(1 for r in reports if r.passed)
    lines.append(f"passed {n_pass}/{len(reports)}")
    return "\n".join(lines)
