"""Compare two protocol summary.json files (baseline vs a later policy)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_summary(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if path.is_dir():
        path = path / "summary.json"
    if not path.is_file():
        raise FileNotFoundError(f"No summary.json at {path}")
    data = json.loads(path.read_text())
    if "pc_success" not in data:
        raise ValueError(f"{path} has no pc_success")
    return data


def _conditions(summary: dict[str, Any]) -> dict[str, Any]:
    raw = summary.get("per_condition")
    if raw is None:
        raw = summary.get("by_condition") or {}
    return dict(raw)


def _mean_m(summary: dict[str, Any]) -> float | None:
    if "mean_milestone" not in summary:
        return None
    return float(summary["mean_milestone"])


def _cond_mean_m(row: dict[str, Any]) -> float | None:
    val = row.get("mean_milestone")
    if val is None:
        return None
    return float(val)


def compare_summaries(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    b_pc = float(baseline["pc_success"])
    c_pc = float(candidate["pc_success"])
    b_cond = _conditions(baseline)
    c_cond = _conditions(candidate)
    ids = list(dict.fromkeys([*b_cond.keys(), *c_cond.keys()]))
    b_m, c_m = _mean_m(baseline), _mean_m(candidate)
    delta_m = None if b_m is None or c_m is None else round(c_m - b_m, 3)
    per: dict[str, dict[str, float | int | None]] = {}
    for cid in ids:
        br = b_cond.get(cid) or {}
        cr = c_cond.get(cid) or {}
        bp = float(br.get("pc_success", 0.0))
        cp = float(cr.get("pc_success", 0.0))
        b_cm, c_cm = _cond_mean_m(br), _cond_mean_m(cr)
        delta_cm = None if b_cm is None or c_cm is None else round(c_cm - b_cm, 3)
        per[cid] = {
            "baseline_pc_success": bp,
            "candidate_pc_success": cp,
            "delta_pc_success": cp - bp,
            "baseline_n": int(br.get("n", br.get("trials", 0)) or 0),
            "candidate_n": int(cr.get("n", cr.get("trials", 0)) or 0),
            "baseline_mean_milestone": b_cm,
            "candidate_mean_milestone": c_cm,
            "delta_mean_milestone": delta_cm,
        }
    return {
        "baseline_pc_success": b_pc,
        "candidate_pc_success": c_pc,
        "delta_pc_success": c_pc - b_pc,
        "baseline_n_trials": int(baseline.get("n_trials", 0) or 0),
        "candidate_n_trials": int(candidate.get("n_trials", 0) or 0),
        "baseline_mean_milestone": b_m,
        "candidate_mean_milestone": c_m,
        "delta_mean_milestone": delta_m,
        "per_condition": per,
    }


def format_comparison(report: dict[str, Any]) -> str:
    lines = [
        f"pc_success  baseline={report['baseline_pc_success']:.1f}  "
        f"candidate={report['candidate_pc_success']:.1f}  "
        f"delta={report['delta_pc_success']:+.1f}",
        f"trials      baseline={report['baseline_n_trials']}  candidate={report['candidate_n_trials']}",
    ]
    b_m = report.get("baseline_mean_milestone")
    c_m = report.get("candidate_mean_milestone")
    if b_m is not None and c_m is not None:
        d_m = report["delta_mean_milestone"]
        lines.append(
            f"mean_milestone  baseline={b_m:.3f}  candidate={c_m:.3f}  delta={d_m:+.3f}",
        )
    for cid, row in report["per_condition"].items():
        line = (
            f"  {cid}: {row['baseline_pc_success']:.1f} -> {row['candidate_pc_success']:.1f}  "
            f"delta={row['delta_pc_success']:+.1f}  "
            f"n={row['baseline_n']}/{row['candidate_n']}"
        )
        b_cm = row.get("baseline_mean_milestone")
        c_cm = row.get("candidate_mean_milestone")
        d_cm = row.get("delta_mean_milestone")
        if b_cm is not None and c_cm is not None and d_cm is not None:
            line += f"  mean_milestone={b_cm:.3f}->{c_cm:.3f}  delta={d_cm:+.3f}"
        lines.append(line)
    return "\n".join(lines) + "\n"
