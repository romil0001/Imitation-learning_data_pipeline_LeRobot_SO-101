"""Structured benchmark logging and IEEE table reporting for SO-101 Option A.

Supports three subcommands without requiring physical robot motion by default:
1. ``height-bench``: Log and evaluate Table I metric object height estimation
   errors across ``base_rgb``, ``base_depth``, ``wrist_depth``, and ``fused_3cam``.
2. ``trial``: Log Table II/III pick-and-place rollout outcomes, failure taxonomy
   codes (F1--F6), and verifier audit labels (optional ``--run-live`` hook into
   ``so101.agy_vlm_ik.run_once``).
3. ``summary``: Aggregate JSONL benchmark logs and emit Markdown or IEEE
   ``booktabs`` LaTeX tables with 95% Wilson score confidence intervals.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_HEIGHT_LOG = Path("outputs/benchmark/height_bench.jsonl")
DEFAULT_TRIAL_LOG = Path("outputs/benchmark/trials.jsonl")
DEFAULT_LAST_RUN_FILE = Path("outputs/benchmark/last_live_trial.json")

HEIGHT_MODES: tuple[str, ...] = ("base_rgb", "base_depth", "wrist_depth", "fused_3cam")
HEIGHT_MODE_LABELS: dict[str, str] = {
    "base_rgb": "Base RGB",
    "base_depth": "Base Depth",
    "wrist_depth": "Wrist Depth",
    "fused_3cam": "Fused 3-Cam (Ours)",
}

FAILURE_MODES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5", "F6")
FAILURE_MODE_LABELS: dict[str, str] = {
    "F1": "Semantic Misdetection",
    "F2": "Metric Height Error",
    "F3": "Pre-Grasp / Approach Drift",
    "F4": "Grasp Slip / Wrist-Check Miss",
    "F5": "Placement Rim Collision",
    "F6": "Verifier Error (FP/FN)",
}


def wilson_ci95(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute the 95% Wilson score binomial confidence interval in [0.0, 1.0]."""
    if total < 0:
        raise ValueError(f"total must be >= 0, got {total}")
    if successes < 0 or successes > total:
        raise ValueError(f"successes ({successes}) must satisfy 0 <= successes <= total ({total})")
    if total == 0:
        return (0.0, 0.0)

    n = float(total)
    p = float(successes) / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    lo = max(0.0, center - half_width)
    hi = min(1.0, center + half_width)
    return (lo, hi)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_attr_or_key(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _safe_optional_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def append_jsonl(path: str | Path, record: Mapping[str, Any]) -> Path:
    """Append a single JSON object as one line to a JSONL file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(record), sort_keys=False) + "\n")
    return target


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load non-empty JSON lines from ``path``; returns [] if missing."""
    target = Path(path)
    if not target.exists():
        return []
    rows: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {target} line {line_no}: {exc}") from exc
            if isinstance(parsed, dict):
                rows.append(parsed)
    return rows


def parse_height_items(raw: str) -> list[tuple[str, float]]:
    """Parse comma-separated ``label=height_mm`` pairs for ``height-bench --items``."""
    text = str(raw or "").strip()
    if not text:
        raise ValueError("items string must not be empty")
    parsed: list[tuple[str, float]] = []
    for part in text.split(","):
        chunk = part.strip()
        if not chunk:
            continue
        if "=" not in chunk:
            raise ValueError(f"Expected 'label=height_mm' in item '{chunk}'")
        lbl_raw, h_raw = chunk.split("=", 1)
        label = lbl_raw.strip()
        if not label:
            raise ValueError(f"Missing object label before '=' in item '{chunk}'")
        try:
            height_mm = float(h_raw.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid height_mm '{h_raw}' for object '{label}'") from exc
        if not math.isfinite(height_mm) or height_mm <= 0.0:
            raise ValueError(f"gt_height_mm must be finite and > 0 for '{label}', got {height_mm}")
        parsed.append((label, height_mm))
    if not parsed:
        raise ValueError("No valid 'label=height_mm' items parsed")
    return parsed


def evaluate_height_record(
    estimate: Any,
    *,
    gt_height_mm: float,
    object_name: str = "",
    position_tag: str = "",
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Convert an ObjectHeightEstimate (or dict) + caliper GT height into a log record."""
    if gt_height_mm <= 0.0 or not math.isfinite(gt_height_mm):
        raise ValueError(f"gt_height_mm must be finite and > 0, got {gt_height_mm}")

    label = str(object_name or _extract_attr_or_key(estimate, "label", "") or "unknown").strip()
    detected = bool(_extract_attr_or_key(estimate, "detected", True))
    raw_fused = _safe_optional_float(_extract_attr_or_key(estimate, "height_mm", None))
    fused_mm = raw_fused if (detected and raw_fused is not None and raw_fused > 0.0) else None

    preds: dict[str, float | None] = {
        "base_rgb": _safe_optional_float(_extract_attr_or_key(estimate, "base_rgb_mm", None)),
        "base_depth": _safe_optional_float(_extract_attr_or_key(estimate, "base_depth_mm", None)),
        "wrist_depth": _safe_optional_float(_extract_attr_or_key(estimate, "wrist_depth_mm", None)),
        "fused_3cam": fused_mm,
    }
    errors: dict[str, float | None] = {
        mode: (abs(pred - gt_height_mm) if pred is not None else None)
        for mode, pred in preds.items()
    }
    sources = list(_extract_attr_or_key(estimate, "sources_used", ()) or ())
    return {
        "timestamp_utc": timestamp_utc or _utc_now_iso(),
        "object_name": label,
        "position_tag": str(position_tag or "").strip(),
        "gt_height_mm": float(gt_height_mm),
        "detected": detected,
        "base_clipped_top": bool(_extract_attr_or_key(estimate, "base_clipped_top", False)),
        "sources_used": sources,
        "duration_s": _safe_optional_float(_extract_attr_or_key(estimate, "duration_s", None)),
        "predictions_mm": preds,
        "abs_errors_mm": errors,
        "reason": str(_extract_attr_or_key(estimate, "reason", "") or ""),
    }


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    idx = q * (len(sorted_vals) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = idx - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _compute_mode_stats(records: Sequence[Mapping[str, Any]], mode: str) -> dict[str, Any]:
    total = len(records)
    abs_errs: list[float] = []
    for rec in records:
        err_map = rec.get("abs_errors_mm") or {}
        err = err_map.get(mode)
        if err is not None and math.isfinite(float(err)):
            abs_errs.append(float(err))
    valid_n = len(abs_errs)
    if valid_n == 0:
        return {
            "total": total,
            "valid": 0,
            "coverage": 0.0,
            "mae_mm": None,
            "rmse_mm": None,
            "p95_abs_err_mm": None,
            "max_abs_err_mm": None,
        }
    mae = sum(abs_errs) / valid_n
    rmse = math.sqrt(sum(e * e for e in abs_errs) / valid_n)
    sorted_errs = sorted(abs_errs)
    return {
        "total": total,
        "valid": valid_n,
        "coverage": valid_n / total if total > 0 else 0.0,
        "mae_mm": mae,
        "rmse_mm": rmse,
        "p95_abs_err_mm": _percentile(sorted_errs, 0.95),
        "max_abs_err_mm": sorted_errs[-1],
    }


def summarize_height_bench(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize Table I height estimation metrics by object and macro average."""
    by_obj: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in records:
        by_obj[str(rec.get("object_name") or "unknown")].append(rec)

    per_object: dict[str, dict[str, Any]] = {}
    for obj_name in sorted(by_obj):
        grp = by_obj[obj_name]
        gt_vals = [float(r["gt_height_mm"]) for r in grp if r.get("gt_height_mm") is not None]
        clipped_n = sum(1 for r in grp if bool(r.get("base_clipped_top", False)))
        per_object[obj_name] = {
            "count": len(grp),
            "gt_height_mean_mm": (sum(gt_vals) / len(gt_vals)) if gt_vals else None,
            "clipped_top_rate": clipped_n / len(grp) if grp else 0.0,
            "modes": {mode: _compute_mode_stats(grp, mode) for mode in HEIGHT_MODES},
        }

    overall_modes = {mode: _compute_mode_stats(records, mode) for mode in HEIGHT_MODES}
    macro_mae: dict[str, float | None] = {}
    for mode in HEIGHT_MODES:
        obj_maes = [
            info["modes"][mode]["mae_mm"]
            for info in per_object.values()
            if info["modes"][mode]["mae_mm"] is not None
        ]
        macro_mae[mode] = (sum(obj_maes) / len(obj_maes)) if obj_maes else None

    return {
        "total_records": len(records),
        "per_object": per_object,
        "overall_modes": overall_modes,
        "macro_mae_mm": macro_mae,
    }


def build_trial_record(
    *,
    method: str,
    condition: str,
    task: str,
    human_success: bool,
    verify_success: bool | None = None,
    cycle_time_s: float | None = None,
    retries: int = 0,
    collision: bool = False,
    failure_mode: str = "",
    recorded_episode: str | None = None,
    control_hz: float | None = None,
    notes: str = "",
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Validate and construct one Table II/III evaluation trial record."""
    if not str(method).strip():
        raise ValueError("method must be non-empty")
    if not str(condition).strip():
        raise ValueError("condition must be non-empty")
    fm = str(failure_mode or "").strip().upper()
    if fm and fm not in FAILURE_MODES:
        raise ValueError(f"Unknown failure_mode '{failure_mode}'. Expected one of {FAILURE_MODES}.")
    if retries < 0:
        raise ValueError(f"retries must be >= 0, got {retries}")
    if cycle_time_s is not None and (cycle_time_s < 0.0 or not math.isfinite(cycle_time_s)):
        raise ValueError(f"cycle_time_s must be finite and >= 0, got {cycle_time_s}")

    return {
        "timestamp_utc": timestamp_utc or _utc_now_iso(),
        "method": str(method).strip(),
        "condition": str(condition).strip(),
        "task": str(task).strip(),
        "human_success": bool(human_success),
        "verify_success": None if verify_success is None else bool(verify_success),
        "cycle_time_s": _safe_optional_float(cycle_time_s),
        "retries": int(retries),
        "collision": bool(collision),
        "failure_mode": fm,
        "recorded_episode": str(recorded_episode) if recorded_episode else None,
        "control_hz": _safe_optional_float(control_hz),
        "notes": str(notes or ""),
    }


def _aggregate_trial_group(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    succ = sum(1 for r in rows if bool(r.get("human_success", False)))
    lo, hi = wilson_ci95(succ, n)
    cycles = [float(r["cycle_time_s"]) for r in rows if r.get("cycle_time_s") is not None]
    retries = [int(r.get("retries", 0)) for r in rows]
    collisions = sum(1 for r in rows if bool(r.get("collision", False)))
    episodes = sum(1 for r in rows if r.get("recorded_episode"))

    fail_counts: Counter[str] = Counter()
    for r in rows:
        fm = str(r.get("failure_mode") or "").strip().upper()
        if fm:
            fail_counts[fm] += 1

    tp = fp = tn = fn = 0
    for r in rows:
        vs = r.get("verify_success")
        if vs is None:
            continue
        hs = bool(r.get("human_success", False))
        v = bool(vs)
        if hs and v:
            tp += 1
        elif (not hs) and v:
            fp += 1
        elif (not hs) and (not v):
            tn += 1
        else:
            fn += 1

    v_total = tp + fp + tn + fn
    neg_total = fp + tn
    pos_total = tp + fn
    return {
        "n": n,
        "successes": succ,
        "success_rate": (succ / n) if n > 0 else 0.0,
        "wilson_ci95": [lo, hi],
        "avg_cycle_time_s": (sum(cycles) / len(cycles)) if cycles else None,
        "mean_retries": (sum(retries) / len(retries)) if retries else 0.0,
        "collision_rate": (collisions / n) if n > 0 else 0.0,
        "recorded_episodes": episodes,
        "failure_counts": {k: fail_counts.get(k, 0) for k in FAILURE_MODES},
        "verifier": {
            "evaluated": v_total,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "fpr": (fp / neg_total) if neg_total > 0 else None,
            "fnr": (fn / pos_total) if pos_total > 0 else None,
            "accuracy": ((tp + tn) / v_total) if v_total > 0 else None,
        },
    }


def summarize_trials(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize Table II/III metrics grouped by method, (method, condition), and global totals."""
    by_mc: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    by_method: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in records:
        method = str(rec.get("method") or "unknown")
        condition = str(rec.get("condition") or "default")
        by_mc[(method, condition)].append(rec)
        by_method[method].append(rec)

    cells = {
        f"{m} :: {c}": {"method": m, "condition": c, **_aggregate_trial_group(grp)}
        for (m, c), grp in sorted(by_mc.items())
    }
    methods = {m: _aggregate_trial_group(grp) for m, grp in sorted(by_method.items())}
    overall = _aggregate_trial_group(records)
    return {
        "total_trials": len(records),
        "cells": cells,
        "by_method": methods,
        "overall": overall,
    }


def _fmt_num(val: float | None, digits: int = 1, tbd: str = "--") -> str:
    if val is None or not math.isfinite(val):
        return tbd
    return f"{val:.{digits}f}"


def _fmt_pct_ci(stats: Mapping[str, Any]) -> str:
    n = int(stats.get("n", 0))
    if n == 0:
        return "[TBD]"
    sr = 100.0 * float(stats["success_rate"])
    lo, hi = stats["wilson_ci95"]
    return f"{sr:.1f}% ({stats['successes']}/{n}) [{100.0 * lo:.1f}, {100.0 * hi:.1f}]"


def format_markdown_report(
    height_summary: Mapping[str, Any],
    trial_summary: Mapping[str, Any],
) -> str:
    """Render Markdown summary tables matching IEEE Tables I--III."""
    lines: list[str] = ["# SO-101 Option A Benchmark Summary", ""]

    lines.append("## Table I: Multi-Camera Metric Object Height Estimation")
    if height_summary.get("total_records", 0) == 0:
        lines.append("_No height benchmark records logged yet._")
    else:
        lines.append(
            "| Object Class | N | GT (mm) | Base RGB MAE | Base Depth MAE | Wrist Depth MAE | Fused 3-Cam MAE | Fused RMSE | Clip-Top |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for obj_name, info in height_summary["per_object"].items():
            m = info["modes"]
            lines.append(
                "| "
                + " | ".join(
                    [
                        obj_name,
                        str(info["count"]),
                        _fmt_num(info["gt_height_mean_mm"], 1),
                        _fmt_num(m["base_rgb"]["mae_mm"], 1),
                        _fmt_num(m["base_depth"]["mae_mm"], 1),
                        _fmt_num(m["wrist_depth"]["mae_mm"], 1),
                        _fmt_num(m["fused_3cam"]["mae_mm"], 1),
                        _fmt_num(m["fused_3cam"]["rmse_mm"], 1),
                        f"{100.0 * info['clipped_top_rate']:.0f}%",
                    ]
                )
                + " |"
            )
        macro = height_summary["macro_mae_mm"]
        lines.append(
            "| **Macro Avg** | "
            + f"{height_summary['total_records']} | -- | "
            + f"{_fmt_num(macro['base_rgb'], 1)} | "
            + f"{_fmt_num(macro['base_depth'], 1)} | "
            + f"{_fmt_num(macro['wrist_depth'], 1)} | "
            + f"**{_fmt_num(macro['fused_3cam'], 1)}** | -- | -- |"
        )
    lines.append("")

    lines.append("## Table II: Pick-and-Place Task Success (95% Wilson CI)")
    if trial_summary.get("total_trials", 0) == 0:
        lines.append("_No rollout trials logged yet._")
    else:
        lines.append(
            "| Method | Condition | SR (k/N) [95% CI] | Cycle Time (s) | Mean Retries | Collision | Verified Eps | Verifier FPR |"
        )
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for cell in trial_summary["cells"].values():
            ver = cell["verifier"]
            fpr_str = (
                f"{100.0 * ver['fpr']:.1f}% ({ver['fp']}/{ver['fp'] + ver['tn']})"
                if ver["fpr"] is not None
                else "--"
            )
            lines.append(
                "| "
                + " | ".join(
                    [
                        cell["method"],
                        cell["condition"],
                        _fmt_pct_ci(cell),
                        _fmt_num(cell["avg_cycle_time_s"], 1),
                        _fmt_num(cell["mean_retries"], 2),
                        f"{100.0 * cell['collision_rate']:.1f}%",
                        str(cell["recorded_episodes"]),
                        fpr_str,
                    ]
                )
                + " |"
            )

        lines.extend(["", "## Failure Mode Taxonomy Breakdown", "| Code | Description | Count |", "| :--- | :--- | :---: |"])
        overall_fc = trial_summary["overall"]["failure_counts"]
        for code in FAILURE_MODES:
            lines.append(f"| `{code}` | {FAILURE_MODE_LABELS[code]} | {overall_fc.get(code, 0)} |")

    lines.append("")
    return "\n".join(lines)


def _tex_escape(text: str) -> str:
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
    )


def format_latex_tables(
    height_summary: Mapping[str, Any],
    trial_summary: Mapping[str, Any],
) -> str:
    """Render IEEE RA-L two-column ``booktabs`` LaTeX tables for Tables I and II/III."""
    t1_rows: list[str] = []
    if height_summary.get("per_object"):
        for obj_name, info in height_summary["per_object"].items():
            m = info["modes"]
            t1_rows.append(
                f"{_tex_escape(obj_name)} & {_fmt_num(info['gt_height_mean_mm'], 1)} & "
                f"{_fmt_num(m['base_rgb']['mae_mm'], 1)} & {_fmt_num(m['base_depth']['mae_mm'], 1)} & "
                f"{_fmt_num(m['wrist_depth']['mae_mm'], 1)} & "
                f"\\textbf{{{_fmt_num(m['fused_3cam']['mae_mm'], 1)}}} & "
                f"{_fmt_num(m['fused_3cam']['rmse_mm'], 1)} & "
                f"{100.0 * info['clipped_top_rate']:.0f}\\% \\\\"
            )
        macro = height_summary["macro_mae_mm"]
        t1_rows.append("\\midrule")
        t1_rows.append(
            f"Macro Avg & -- & {_fmt_num(macro['base_rgb'], 1)} & {_fmt_num(macro['base_depth'], 1)} & "
            f"{_fmt_num(macro['wrist_depth'], 1)} & \\textbf{{{_fmt_num(macro['fused_3cam'], 1)}}} & -- & -- \\\\"
        )
    else:
        t1_rows.append("No records yet & -- & -- & -- & -- & -- & -- & -- \\\\")

    t2_rows: list[str] = []
    if trial_summary.get("cells"):
        for cell in trial_summary["cells"].values():
            sr = 100.0 * cell["success_rate"]
            lo, hi = cell["wilson_ci95"]
            ver = cell["verifier"]
            fpr_tex = f"{100.0 * ver['fpr']:.1f}\\%" if ver["fpr"] is not None else "--"
            t2_rows.append(
                f"{_tex_escape(cell['method'])} & {_tex_escape(cell['condition'])} & "
                f"{sr:.1f}\\% [{100.0 * lo:.1f}, {100.0 * hi:.1f}] & "
                f"{_fmt_num(cell['avg_cycle_time_s'], 1)} & "
                f"{100.0 * cell['collision_rate']:.1f}\\% & {fpr_tex} \\\\"
            )
    else:
        t2_rows.append("No trials yet & -- & -- & -- & -- & -- \\\\")

    return "\n".join(
        [
            "% Auto-generated by so101.benchmark_eval (requires \\usepackage{booktabs})",
            "\\begin{table*}[t]",
            "  \\centering",
            "  \\caption{Multi-Camera Metric Object Height Estimation Error (mm) on Unseen Objects.}",
            "  \\label{tab:height_fusion}",
            "  \\begin{tabular}{lccccccc}",
            "    \\toprule",
            "    Object Class & GT (mm) & Base RGB & Base Depth & Wrist Depth & Fused (Ours) & RMSE & Clip-Top \\\\",
            "    \\midrule",
            *[f"    {row}" for row in t1_rows],
            "    \\bottomrule",
            "  \\end{tabular}",
            "\\end{table*}",
            "",
            "\\begin{table*}[t]",
            "  \\centering",
            "  \\caption{Real-World Pick-and-Place Success Rate (Wilson 95\\% CI), Latency, Safety, and Verifier FPR.}",
            "  \\label{tab:pnp_eval}",
            "  \\begin{tabular}{llcccc}",
            "    \\toprule",
            "    Method & Condition & Success [95\\% CI] & Cycle Time (s) & Collision & Verifier FPR \\\\",
            "    \\midrule",
            *[f"    {row}" for row in t2_rows],
            "    \\bottomrule",
            "  \\end{tabular}",
            "\\end{table*}",
            "",
        ]
    )


def _parse_bool_flag(raw: str) -> bool:
    norm = str(raw).strip().lower()
    if norm in {"1", "true", "t", "yes", "y"}:
        return True
    if norm in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean flag (true/false/1/0), got '{raw}'")


def run_height_bench_cli(args: argparse.Namespace) -> int:
    has_items = bool(str(args.items or "").strip())
    has_single = bool(str(args.object or "").strip()) or (args.gt_height_mm is not None)
    if has_items and has_single:
        raise ValueError("Pass either --items OR (--object and --gt-height-mm), not both.")
    if not has_items:
        if not str(args.object or "").strip() or args.gt_height_mm is None:
            raise ValueError("Provide either --items 'obj=mm,...' or both --object and --gt-height-mm.")
        items: list[tuple[str, float]] = [(str(args.object).strip(), float(args.gt_height_mm))]
    else:
        items = parse_height_items(args.items)

    records: list[dict[str, Any]] = []
    image_out = args.image_out
    if args.run_live:
        from so101.agy_vlm_ik import measure_scene_object_heights

        res = measure_scene_object_heights(
            task=args.task,
            objects=[lbl for lbl, _ in items],
            out_path=args.image_out,
        )
        image_out = str(res.get("image_path") or args.image_out)
        estimates = list(res.get("estimates") or [])
        if not estimates:
            raise RuntimeError(f"No ObjectHeightEstimate returned for objects {[lbl for lbl, _ in items]}")
        by_label: dict[str, Any] = {}
        for est in estimates:
            lbl_key = str(_extract_attr_or_key(est, "label", "") or "").strip().lower()
            if lbl_key and lbl_key not in by_label:
                by_label[lbl_key] = est

        for idx, (lbl, gt_mm) in enumerate(items):
            est = by_label.get(lbl.lower())
            if est is None and idx < len(estimates):
                est = estimates[idx]
            if est is None:
                raise RuntimeError(f"No ObjectHeightEstimate returned for object '{lbl}'")
            records.append(
                evaluate_height_record(
                    est,
                    gt_height_mm=gt_mm,
                    object_name=lbl,
                    position_tag=args.position_tag,
                )
            )
    else:
        if len(items) > 1:
            raise ValueError("Offline mode (--pred-*) supports a single item; use --run-live with --items.")
        lbl, gt_mm = items[0]
        est = {
            "label": lbl,
            "detected": args.pred_fused_mm is not None,
            "height_mm": args.pred_fused_mm if args.pred_fused_mm is not None else 0.0,
            "base_rgb_mm": args.pred_base_rgb_mm,
            "base_depth_mm": args.pred_base_depth_mm,
            "wrist_depth_mm": args.pred_wrist_depth_mm,
            "base_clipped_top": bool(args.clipped_top),
            "sources_used": ["offline_cli"],
            "duration_s": 0.0,
            "reason": "offline_cli_entry",
        }
        records.append(
            evaluate_height_record(
                est,
                gt_height_mm=gt_mm,
                object_name=lbl,
                position_tag=args.position_tag,
            )
        )

    saved_path = Path(args.out_log)
    for rec in records:
        saved_path = append_jsonl(args.out_log, rec)

    payload: dict[str, Any] = {
        "saved_to": str(saved_path),
        "image_out": str(image_out) if args.run_live else None,
        "count": len(records),
        "records": records,
    }
    if len(records) == 1:
        payload["record"] = records[0]
    print(json.dumps(payload, indent=2))
    return 0


def run_trial_cli(args: argparse.Namespace) -> int:
    use_pending = bool(args.from_last_run) or bool(str(args.from_run or "").strip())
    if args.run_live and use_pending:
        raise ValueError("Pass either --run-live OR --from-last-run/--from-run, not both.")

    if use_pending:
        pending_path = Path(args.from_run) if str(args.from_run or "").strip() else Path(args.save_run)
        if not pending_path.exists():
            raise FileNotFoundError(f"Pending trial file not found: {pending_path}")
        pending = json.loads(pending_path.read_text(encoding="utf-8"))
        if args.human_success is None:
            raise ValueError("Pass --human-success true/false when finalizing a pending live trial.")
        method = str(args.method or pending.get("method") or "").strip()
        condition = str(args.condition or pending.get("condition") or "").strip()
        task = str(args.task or pending.get("task") or "Place the Rubik's cube in the bowl").strip()
        verify_success = args.verify_success if args.verify_success is not None else pending.get("verify_success")
        cycle_time_s = args.cycle_time_s if args.cycle_time_s is not None else pending.get("cycle_time_s")
        retries = int(args.retries) if args.retries is not None else int(pending.get("retries", 0))
        recorded_episode = str(args.recorded_episode or pending.get("recorded_episode") or "").strip() or None
        control_hz = _safe_optional_float(pending.get("control_hz"))
        collision = bool(args.collision) or bool(pending.get("collision", False))
        record = build_trial_record(
            method=method,
            condition=condition,
            task=task,
            human_success=args.human_success,
            verify_success=verify_success,
            cycle_time_s=cycle_time_s,
            retries=retries,
            collision=collision,
            failure_mode=args.failure_mode,
            recorded_episode=recorded_episode,
            control_hz=control_hz,
            notes=args.notes,
        )
        saved_path = append_jsonl(args.out_log, record)
        print(json.dumps({"saved_to": str(saved_path), "record": record}, indent=2))
        return 0

    method = str(args.method or "").strip()
    condition = str(args.condition or "").strip()
    if not method or not condition:
        raise ValueError("Both --method and --condition are required.")
    task = str(args.task or "Place the Rubik's cube in the bowl").strip()
    verify_success: bool | None = args.verify_success
    cycle_time_s: float | None = args.cycle_time_s
    retries: int = int(args.retries) if args.retries is not None else 0
    recorded_episode: str | None = str(args.recorded_episode or "").strip() or None
    control_hz: float | None = None

    if args.run_live:
        from so101.agy_vlm_ik import run_once

        t0 = time.monotonic()
        res = run_once(
            task=task,
            vlm=args.vlm,
            model=args.model,
            planner=args.planner,
            execute=True,
            verify=bool(args.verify),
            closed_loop=bool(args.closed_loop),
            max_grasp_retries=int(args.max_grasp_retries),
            record_dataset=args.record_dataset,
            record_all=bool(args.record_all),
        )
        if cycle_time_s is None:
            cycle_time_s = round(time.monotonic() - t0, 2)
        ver_dict = res.get("verify")
        verify_reason = ""
        verify_image = ""
        if isinstance(ver_dict, Mapping):
            if verify_success is None and "success" in ver_dict:
                verify_success = bool(ver_dict["success"])
            verify_reason = str(ver_dict.get("reason") or "")
            verify_image = str(ver_dict.get("image_path") or "")
        if not recorded_episode:
            recorded_episode = res.get("recorded_episode")

        exec_res = res.get("exec_res") or {}
        if args.retries is None and isinstance(exec_res, Mapping) and "grasp_attempts" in exec_res:
            retries = max(0, int(exec_res["grasp_attempts"]) - 1)
        if isinstance(exec_res, Mapping):
            control_hz = _safe_optional_float(exec_res.get("control_hz"))

        pending_payload = {
            "timestamp_utc": _utc_now_iso(),
            "method": method,
            "condition": condition,
            "task": task,
            "verify_success": verify_success,
            "verify_reason": verify_reason,
            "verify_image": verify_image,
            "cycle_time_s": _safe_optional_float(cycle_time_s),
            "retries": int(retries),
            "collision": bool(args.collision),
            "recorded_episode": recorded_episode,
            "control_hz": control_hz,
            "recorded_frames": exec_res.get("recorded_frames") if isinstance(exec_res, Mapping) else None,
            "trace_path": exec_res.get("trace_path") if isinstance(exec_res, Mapping) else None,
            "overlay": res.get("overlay"),
        }
        save_path = Path(args.save_run)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(pending_payload, indent=2), encoding="utf-8")

        if args.human_success is None:
            print(
                json.dumps(
                    {
                        "status": "pending_human_label",
                        "saved_pending": str(save_path),
                        "run": pending_payload,
                    },
                    indent=2,
                )
            )
            return 0
    elif args.human_success is None:
        raise ValueError("--human-success true/false is required in offline mode.")

    record = build_trial_record(
        method=method,
        condition=condition,
        task=task,
        human_success=args.human_success,
        verify_success=verify_success,
        cycle_time_s=cycle_time_s,
        retries=retries,
        collision=bool(args.collision),
        failure_mode=args.failure_mode,
        recorded_episode=recorded_episode,
        control_hz=control_hz,
        notes=args.notes,
    )
    saved_path = append_jsonl(args.out_log, record)
    print(json.dumps({"saved_to": str(saved_path), "record": record}, indent=2))
    return 0


def run_summary_cli(args: argparse.Namespace) -> int:
    height_rows = load_jsonl(args.height_log)
    trial_rows = load_jsonl(args.trial_log)
    h_sum = summarize_height_bench(height_rows)
    t_sum = summarize_trials(trial_rows)

    chunks: list[str] = []
    if args.format in {"markdown", "both"}:
        chunks.append(format_markdown_report(h_sum, t_sum))
    if args.format in {"latex", "both"}:
        chunks.append(format_latex_tables(h_sum, t_sum))
    report = "\n".join(chunks)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
    print(report)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m so101.benchmark_eval",
        description="Option A IEEE RA-L evaluation logger & table generator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_h = sub.add_parser("height-bench", help="Log Table I metric height benchmark measurement(s).")
    p_h.add_argument("--object", default="", help="Single object label (e.g. 'coffee mug', 'wine glass').")
    p_h.add_argument("--gt-height-mm", type=float, default=None, help="Caliper ground-truth height (mm) for --object.")
    p_h.add_argument(
        "--items",
        default="",
        help="Comma-separated 'label=height_mm' pairs for single-capture multi-object measurement.",
    )
    p_h.add_argument("--position-tag", default="", help="Workspace placement tag (e.g. 'center', 'left', 'far').")
    p_h.add_argument("--task", default="Place the object in the container", help="Prompt passed when --run-live is set.")
    p_h.add_argument("--out-log", default=str(DEFAULT_HEIGHT_LOG), help="Destination JSONL file.")
    p_h.add_argument("--run-live", action="store_true", help="Capture 3-camera depth height estimate live.")
    p_h.add_argument("--image-out", default="outputs/benchmark/latest_heights_3cam.jpg", help="Debug visualization path.")
    p_h.add_argument("--pred-fused-mm", type=float, default=None, help="Offline fused height prediction (mm).")
    p_h.add_argument("--pred-base-rgb-mm", type=float, default=None, help="Offline base_rgb height prediction (mm).")
    p_h.add_argument("--pred-base-depth-mm", type=float, default=None, help="Offline base_depth height prediction (mm).")
    p_h.add_argument("--pred-wrist-depth-mm", type=float, default=None, help="Offline wrist_depth height prediction (mm).")
    p_h.add_argument("--clipped-top", action="store_true", help="Mark base camera top edge clipped (offline).")
    p_h.set_defaults(func=run_height_bench_cli)

    p_t = sub.add_parser("trial", help="Log a Table II/III pick-and-place trial (with optional --run-live).")
    p_t.add_argument("--method", default="", help="Method tag (e.g. closed_loop_ours, open_loop_vlm, smolvla_distilled).")
    p_t.add_argument("--condition", default="", help="Condition tag (e.g. static_seen, novel_heights, moving_target, clutter).")
    p_t.add_argument("--task", default="", help="Natural language task prompt.")
    p_t.add_argument("--human-success", type=_parse_bool_flag, default=None, help="Ground-truth human judgment (true/false).")
    p_t.add_argument("--verify-success", type=_parse_bool_flag, default=None, help="Verifier judgment (true/false).")
    p_t.add_argument("--cycle-time-s", type=float, default=None, help="Wall-clock episode duration in seconds.")
    p_t.add_argument("--retries", type=int, default=None, help="Number of grasp retries observed.")
    p_t.add_argument("--collision", action="store_true", help="Flag workspace/container collision event.")
    p_t.add_argument("--failure-mode", default="", choices=("",) + FAILURE_MODES, help="Failure taxonomy code F1--F6.")
    p_t.add_argument("--recorded-episode", default="", help="Recorded LeRobot episode identifier if saved.")
    p_t.add_argument("--notes", default="", help="Optional free-text notes.")
    p_t.add_argument("--out-log", default=str(DEFAULT_TRIAL_LOG), help="Destination JSONL file.")
    p_t.add_argument("--run-live", action="store_true", help="Execute live arm rollout via so101.agy_vlm_ik.run_once.")
    p_t.add_argument("--from-last-run", action="store_true", help="Finalize and log the saved --save-run telemetry file.")
    p_t.add_argument("--from-run", default="", help="Explicit pending trial JSON file to finalize.")
    p_t.add_argument("--save-run", default=str(DEFAULT_LAST_RUN_FILE), help="Pending live trial JSON path.")
    p_t.add_argument("--vlm", default="florence", help="VLM backend when --run-live is set.")
    p_t.add_argument("--model", default="gemini-4-neon-low", help="Teacher VLM model ID when --run-live is set.")
    p_t.add_argument("--planner", default="urdf", help="IK planner backend when --run-live is set.")
    p_t.add_argument("--closed-loop", action="store_true", help="Enable dual-rate closed-loop execution.")
    p_t.add_argument("--verify", action="store_true", help="Run post-execution VLM verification.")
    p_t.add_argument("--record-dataset", default="", help="LeRobot v3.0 dataset path when recording.")
    p_t.add_argument("--record-all", action="store_true", help="Record even failed episodes (ablation baseline).")
    p_t.add_argument("--max-grasp-retries", type=int, default=2, help="Grasp retry budget in closed-loop mode.")
    p_t.set_defaults(func=run_trial_cli)

    p_s = sub.add_parser("summary", help="Summarize JSONL logs into Markdown and IEEE LaTeX tables.")
    p_s.add_argument("--height-log", default=str(DEFAULT_HEIGHT_LOG), help="Height benchmark JSONL file.")
    p_s.add_argument("--trial-log", default=str(DEFAULT_TRIAL_LOG), help="Trials benchmark JSONL file.")
    p_s.add_argument("--format", default="both", choices=("markdown", "latex", "both"), help="Output table format.")
    p_s.add_argument("--out", default="", help="Optional output file path to save the rendered report.")
    p_s.set_defaults(func=run_summary_cli)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
