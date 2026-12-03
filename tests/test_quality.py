"""Idle trim + QA + Demo-SCORE (no hardware)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from so101.dataset import (
    JOINT_NAMES,
    DatasetMeta,
    DemoScoreConfig,
    EpisodeWriter,
    QaConfig,
    SO101Dataset,
    analyze_episode,
    write_demo_scored_dataset,
    write_filtered_dataset,
)
from so101.dataset.quality import grasp_release_events, keep_indices_after_trim, idle_mask


def _rgb(h: int, w: int, v: int) -> np.ndarray:
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:] = (v % 255, 40, 80)
    return frame


def _write_episode(
    ds: SO101Dataset,
    index: int,
    *,
    states: np.ndarray,
    fps: int = 15,
    source: str = "teleop",
) -> None:
    w = EpisodeWriter(ds, index, source=source, tags=["success_collection"])
    for t in range(states.shape[0]):
        w.add_frame(
            state=states[t],
            action=states[t],
            timestamp=t / float(fps),
            image_rgb=_rgb(48, 64, t * 3),
        )
    w.save()


def test_idle_trim_drops_lead_and_trail() -> None:
    t = 30
    state = np.zeros((t, 6), dtype=np.float64)
    # Move only in the middle
    state[10:20, 0] = np.linspace(0, 30, 10)
    ts = np.arange(t, dtype=np.float64) / 15.0
    idle = idle_mask(state, ts, 5.0)
    keep = keep_indices_after_trim(idle, min_idle_len=5, trim_mid_idle=False)
    assert int(keep[0]) >= 8
    assert int(keep[-1]) <= 22


def test_grasp_release_events() -> None:
    g = np.array([60, 60, 10, 10, 55, 55], dtype=np.float64)
    grasps, releases = grasp_release_events(g, closed=20.0, open_=50.0)
    assert grasps == [2]
    assert releases == [4]


def test_write_filtered_keeps_passing_only(tmp_path: Path) -> None:
    meta = DatasetMeta(
        name="qa_src",
        fps=15,
        joint_names=list(JOINT_NAMES),
        camera_name="front",
        camera_width=64,
        camera_height=48,
        task="Place bag clip into bowl",
        episode_count=0,
    )
    src = tmp_path / "src"
    ds = SO101Dataset.create(src, meta)

    # Good episode: open → close → open, brisk motion, ~20s @ 15fps
    n = 300
    good = np.zeros((n, 6), dtype=np.float32)
    # Sweep pan ±40° so joint speed stays well above the 5°/s idle threshold.
    good[:, 0] = 40.0 * np.sin(np.linspace(0, 4 * np.pi, n))
    good[:, -1] = 60.0
    good[100:200, -1] = 5.0
    good[200:, -1] = 60.0
    _write_episode(ds, 0, states=good)

    # Bad: starts closed, never opens, mostly idle
    bad = np.zeros((n, 6), dtype=np.float32)
    bad[:, -1] = 5.0
    _write_episode(ds, 1, states=bad)

    # Distill source excluded even if motion looks fine
    distill = good.copy()
    _write_episode(ds, 2, states=distill, source="distill")

    dest = tmp_path / "dest"
    home = np.array([0.0, 0, 0, 0, 0, 60.0], dtype=np.float64)
    summary = write_filtered_dataset(
        src,
        dest,
        cfg=QaConfig(duration_min_s=10.0, duration_max_s=40.0, home_tol_deg=45.0),
        home_qpos=home,
        only_passing=True,
        exclude_sources=frozenset({"distill", "pseudo_dagger"}),
    )
    assert summary["n_written"] == 1
    out = SO101Dataset(dest)
    assert out.meta.episode_count == 1
    ep = out.load_episode(0)
    assert ep.num_frames < n  # idle trimmed
    assert "qa_trimmed" in ep.tags
    assert (dest / "qa_filter.json").is_file()
    assert (dest / "stats.json").is_file()

    report0 = analyze_episode(SO101Dataset(src).load_episode(0), home_qpos=home)
    assert report0.passed


def test_demo_score_keeps_top_frac(tmp_path: Path) -> None:
    meta = DatasetMeta(
        name="score_src",
        fps=15,
        joint_names=list(JOINT_NAMES),
        camera_name="front",
        camera_width=64,
        camera_height=48,
        task="Place bag clip into bowl",
        episode_count=0,
    )
    src = tmp_path / "src"
    ds = SO101Dataset.create(src, meta)
    for i in range(4):
        n = 60
        st = np.zeros((n, 6), dtype=np.float32)
        st[:, 0] = float(i) * 10.0
        st[:, -1] = 60.0
        st[20:40, -1] = 5.0
        st[40:, -1] = 60.0
        _write_episode(ds, i, states=st)

    eval_root = tmp_path / "eval"
    eds = SO101Dataset.create(eval_root, meta)
    # Success starts near episode 0
    st = np.zeros((30, 6), dtype=np.float32)
    st[:, -1] = 55.0
    _write_episode(eds, 0, states=st)

    dest = tmp_path / "scored"
    summary = write_demo_scored_dataset(
        src,
        dest,
        eval_success_dataset=eval_root,
        cfg=DemoScoreConfig(keep_frac=0.5),
    )
    assert summary["n_written"] == 2
    log = json.loads((dest / "demo_score.json").read_text())
    assert log["n_written"] == 2
