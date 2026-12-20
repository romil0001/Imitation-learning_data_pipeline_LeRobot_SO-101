"""Unit tests for so101.benchmark_eval (no hardware or network access required)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import pytest

from so101.agy_vlm_ik import _is_small_benchmark_object
from so101.benchmark_eval import (
    FAILURE_MODES,
    append_jsonl,
    build_trial_record,
    evaluate_height_record,
    format_latex_tables,
    format_markdown_report,
    load_jsonl,
    main,
    parse_height_items,
    summarize_height_bench,
    summarize_trials,
    wilson_ci95,
)


@dataclass
class _DummyHeightEst:
    label: str
    detected: bool
    height_mm: float
    base_rgb_mm: float | None
    base_depth_mm: float | None
    wrist_depth_mm: float | None
    base_clipped_top: bool
    sources_used: tuple[str, ...]
    duration_s: float = 0.42
    reason: str = "ok"


def test_wilson_ci95_edge_and_nominal_cases() -> None:
    assert wilson_ci95(0, 0) == (0.0, 0.0)

    lo0, hi0 = wilson_ci95(0, 20)
    assert lo0 == pytest.approx(0.0, abs=1e-12)
    assert 0.14 < hi0 < 0.20

    lo1, hi1 = wilson_ci95(20, 20)
    assert 0.80 < lo1 < 0.86
    assert hi1 == pytest.approx(1.0, abs=1e-12)

    lo_mid, hi_mid = wilson_ci95(24, 30)
    assert 0.60 < lo_mid < 0.80 < hi_mid < 0.93

    with pytest.raises(ValueError):
        wilson_ci95(-1, 10)
    with pytest.raises(ValueError):
        wilson_ci95(11, 10)
    with pytest.raises(ValueError):
        wilson_ci95(0, -2)


def test_height_bench_evaluation_and_summary() -> None:
    est_cube = _DummyHeightEst(
        label="Rubik's cube",
        detected=True,
        height_mm=27.0,
        base_rgb_mm=30.0,
        base_depth_mm=29.0,
        wrist_depth_mm=None,
        base_clipped_top=False,
        sources_used=("base_rgb", "base_depth"),
    )
    est_mug = _DummyHeightEst(
        label="tall mug",
        detected=True,
        height_mm=112.0,
        base_rgb_mm=80.0,
        base_depth_mm=78.0,
        wrist_depth_mm=114.0,
        base_clipped_top=True,
        sources_used=("wrist_depth",),
    )

    rec1 = evaluate_height_record(est_cube, gt_height_mm=25.0)
    rec2 = evaluate_height_record(est_mug, gt_height_mm=110.0)

    assert rec1["abs_errors_mm"]["fused_3cam"] == pytest.approx(2.0)
    assert rec1["abs_errors_mm"]["wrist_depth"] is None
    assert rec2["base_clipped_top"] is True
    assert rec2["abs_errors_mm"]["base_rgb"] == pytest.approx(30.0)
    assert rec2["abs_errors_mm"]["fused_3cam"] == pytest.approx(2.0)

    summary = summarize_height_bench([rec1, rec2])
    assert summary["total_records"] == 2
    assert summary["overall_modes"]["fused_3cam"]["mae_mm"] == pytest.approx(2.0)
    assert summary["overall_modes"]["fused_3cam"]["rmse_mm"] == pytest.approx(2.0)
    assert summary["overall_modes"]["base_rgb"]["mae_mm"] == pytest.approx((5.0 + 30.0) / 2.0)
    expected_rmse = math.sqrt((5.0 ** 2 + 30.0 ** 2) / 2.0)
    assert summary["overall_modes"]["base_rgb"]["rmse_mm"] == pytest.approx(expected_rmse)
    assert summary["per_object"]["tall mug"]["clipped_top_rate"] == pytest.approx(1.0)
    assert summary["macro_mae_mm"]["fused_3cam"] == pytest.approx(2.0)


def test_trial_summary_and_verifier_fpr(tmp_path: Path) -> None:
    log_path = tmp_path / "trials.jsonl"
    rows = [
        # 2 true positives, 1 false positive, 1 true negative, 1 false negative
        build_trial_record(
            method="closed_loop_ours",
            condition="novel_heights",
            task="Place cube in mug",
            human_success=True,
            verify_success=True,
            cycle_time_s=12.0,
            retries=0,
            recorded_episode="ep_001",
        ),
        build_trial_record(
            method="closed_loop_ours",
            condition="novel_heights",
            task="Place cube in mug",
            human_success=True,
            verify_success=False,
            cycle_time_s=15.0,
            retries=1,
            failure_mode="F6",
        ),
        build_trial_record(
            method="closed_loop_ours",
            condition="novel_heights",
            task="Place cube in mug",
            human_success=False,
            verify_success=True,
            cycle_time_s=18.0,
            retries=2,
            collision=True,
            failure_mode="F6",
            recorded_episode="ep_002",
        ),
        build_trial_record(
            method="closed_loop_ours",
            condition="novel_heights",
            task="Place cube in mug",
            human_success=False,
            verify_success=False,
            cycle_time_s=11.0,
            retries=1,
            failure_mode="F2",
        ),
    ]
    for r in rows:
        append_jsonl(log_path, r)

    loaded = load_jsonl(log_path)
    assert len(loaded) == 4
    summary = summarize_trials(loaded)
    cell = summary["cells"]["closed_loop_ours :: novel_heights"]
    assert cell["n"] == 4
    assert cell["successes"] == 2
    assert cell["success_rate"] == pytest.approx(0.5)
    assert cell["collision_rate"] == pytest.approx(0.25)
    assert cell["recorded_episodes"] == 2
    assert cell["avg_cycle_time_s"] == pytest.approx(14.0)
    assert cell["mean_retries"] == pytest.approx(1.0)
    assert cell["failure_counts"]["F6"] == 2
    assert cell["failure_counts"]["F2"] == 1
    assert cell["verifier"]["fp"] == 1
    assert cell["verifier"]["tn"] == 1
    assert cell["verifier"]["fpr"] == pytest.approx(0.5)
    assert cell["verifier"]["fnr"] == pytest.approx(0.5)
    assert cell["verifier"]["accuracy"] == pytest.approx(0.5)


def test_build_trial_record_validation() -> None:
    with pytest.raises(ValueError):
        build_trial_record(
            method="ours",
            condition="static",
            task="t",
            human_success=False,
            failure_mode="F99",
        )
    with pytest.raises(ValueError):
        build_trial_record(
            method="ours",
            condition="static",
            task="t",
            human_success=True,
            retries=-1,
        )
    for code in FAILURE_MODES:
        rec = build_trial_record(
            method="ours",
            condition="static",
            task="t",
            human_success=False,
            failure_mode=code,
        )
        assert rec["failure_mode"] == code


def test_markdown_and_latex_formatting_and_cli_e2e(tmp_path: Path) -> None:
    h_log = tmp_path / "heights.jsonl"
    t_log = tmp_path / "trials.jsonl"
    out_md = tmp_path / "report.md"

    rc1 = main(
        [
            "height-bench",
            "--object",
            "ceramic bowl",
            "--gt-height-mm",
            "60.0",
            "--pred-fused-mm",
            "61.5",
            "--pred-base-rgb-mm",
            "64.0",
            "--pred-base-depth-mm",
            "63.0",
            "--out-log",
            str(h_log),
        ]
    )
    assert rc1 == 0

    rc2 = main(
        [
            "trial",
            "--method",
            "closed_loop_ours",
            "--condition",
            "static_seen",
            "--task",
            "Place cube in bowl",
            "--human-success",
            "true",
            "--verify-success",
            "true",
            "--cycle-time-s",
            "10.5",
            "--out-log",
            str(t_log),
        ]
    )
    assert rc2 == 0

    rc3 = main(
        [
            "summary",
            "--height-log",
            str(h_log),
            "--trial-log",
            str(t_log),
            "--format",
            "both",
            "--out",
            str(out_md),
        ]
    )
    assert rc3 == 0
    text = out_md.read_text(encoding="utf-8")
    assert "ceramic bowl" in text
    assert "closed_loop_ours" in text
    assert "\\toprule" in text
    assert "\\bottomrule" in text
    assert "\\begin{table*}" in text

    empty_md = format_markdown_report(summarize_height_bench([]), summarize_trials([]))
    empty_tex = format_latex_tables(summarize_height_bench([]), summarize_trials([]))
    assert "No height benchmark records logged yet." in empty_md
    assert "No trials yet" in empty_tex


def test_parse_height_items_and_small_object_helper() -> None:
    items = parse_height_items("Rubik's cube=56, bowl=60.5, tall glass=160")
    assert items == [
        ("Rubik's cube", 56.0),
        ("bowl", 60.5),
        ("tall glass", 160.0),
    ]
    for bad in ["", "cube", "=50", "cube=-5", "cube=abc"]:
        with pytest.raises(ValueError):
            parse_height_items(bad)

    assert _is_small_benchmark_object("Rubik's cube") is True
    assert _is_small_benchmark_object("small wooden block") is True
    assert _is_small_benchmark_object("ceramic bowl") is False
    assert _is_small_benchmark_object("coffee mug") is False
    assert _is_small_benchmark_object("wine glass") is False
    assert _is_small_benchmark_object("tall glass") is False


def test_height_bench_multi_item_run_live_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, object]] = []

    def _fake_measure_scene_object_heights(**kwargs):
        calls.append(kwargs)
        return {
            "estimates": [
                _DummyHeightEst(
                    label="Rubik's cube",
                    detected=True,
                    height_mm=57.0,
                    base_rgb_mm=59.0,
                    base_depth_mm=58.0,
                    wrist_depth_mm=None,
                    base_clipped_top=False,
                    sources_used=("base_rgb", "base_depth"),
                ),
                _DummyHeightEst(
                    label="tall glass",
                    detected=True,
                    height_mm=162.0,
                    base_rgb_mm=95.0,
                    base_depth_mm=92.0,
                    wrist_depth_mm=162.0,
                    base_clipped_top=True,
                    sources_used=("wrist_pinhole",),
                ),
            ],
            "image_path": str(kwargs.get("out_path", "")),
        }

    import so101.agy_vlm_ik as agy_mod

    monkeypatch.setattr(agy_mod, "measure_scene_object_heights", _fake_measure_scene_object_heights)

    h_log = tmp_path / "heights_multi.jsonl"
    img_out = tmp_path / "latest_heights.jpg"
    rc = main(
        [
            "height-bench",
            "--items",
            "Rubik's cube=56, tall glass=160",
            "--position-tag",
            "center",
            "--run-live",
            "--image-out",
            str(img_out),
            "--out-log",
            str(h_log),
        ]
    )
    assert rc == 0
    assert len(calls) == 1
    assert calls[0]["objects"] == ["Rubik's cube", "tall glass"]

    rows = load_jsonl(h_log)
    assert len(rows) == 2
    assert rows[0]["object_name"] == "Rubik's cube"
    assert rows[0]["position_tag"] == "center"
    assert rows[0]["abs_errors_mm"]["fused_3cam"] == pytest.approx(1.0)
    assert rows[1]["object_name"] == "tall glass"
    assert rows[1]["base_clipped_top"] is True
    assert rows[1]["abs_errors_mm"]["fused_3cam"] == pytest.approx(2.0)

    summary = summarize_height_bench(rows)
    assert summary["overall_modes"]["fused_3cam"]["mae_mm"] == pytest.approx(1.5)
    assert summary["overall_modes"]["fused_3cam"]["rmse_mm"] == pytest.approx(math.sqrt((1.0**2 + 2.0**2) / 2.0))


def test_trial_two_step_run_live_and_from_last_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_run_once(**kwargs):
        return {
            "overlay": "outputs/agy_vlm/latest_detect.jpg",
            "verify": {
                "success": True,
                "reason": "cube inside bowl",
                "image_path": "outputs/agy_vlm/latest_verify.jpg",
            },
            "recorded_episode": "outputs/datasets/ep_000",
            "exec_res": {
                "grasp_attempts": 2,
                "control_hz": 12.4,
                "recorded_frames": 95,
                "trace_path": "outputs/agy_vlm/latest_closed_loop_trace.jpg",
            },
        }

    import so101.agy_vlm_ik as agy_mod

    monkeypatch.setattr(agy_mod, "run_once", _fake_run_once)

    pending_json = tmp_path / "last_live_trial.json"
    t_log = tmp_path / "trials.jsonl"

    rc1 = main(
        [
            "trial",
            "--method",
            "closed_loop_ours",
            "--condition",
            "static_seen",
            "--run-live",
            "--closed-loop",
            "--verify",
            "--save-run",
            str(pending_json),
            "--out-log",
            str(t_log),
        ]
    )
    assert rc1 == 0
    assert pending_json.exists()
    assert not t_log.exists()

    rc2 = main(
        [
            "trial",
            "--from-run",
            str(pending_json),
            "--human-success",
            "true",
            "--out-log",
            str(t_log),
        ]
    )
    assert rc2 == 0
    rows = load_jsonl(t_log)
    assert len(rows) == 1
    assert rows[0]["method"] == "closed_loop_ours"
    assert rows[0]["condition"] == "static_seen"
    assert rows[0]["retries"] == 1
    assert rows[0]["control_hz"] == pytest.approx(12.4)
    assert rows[0]["verify_success"] is True
    assert rows[0]["human_success"] is True
    assert rows[0]["recorded_episode"] == "outputs/datasets/ep_000"
