"""Compare two protocol summary.json files (baseline vs a later policy)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def wilson_ci_95(n_success: int, n_trials: int) -> tuple[float, float]:
    """95% Wilson score interval in percent [0, 100]."""
    if n_trials <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = n_success / n_trials
    z2 = z * z
    denom = 1.0 + z2 / n_trials
    center = (p + z2 / (2.0 * n_trials)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n_trials)) / n_trials)) / denom
    return (max(0.0, 100.0 * (center - half)), min(100.0, 100.0 * (center + half)))


def fisher_exact_two_sided(k1: int, n1: int, k2: int, n2: int) -> float | None:
    """Two-sided Fisher exact p-value for two binomial proportions."""
    if n1 <= 0 or n2 <= 0:
        return None
    n = n1 + n2
    k_tot = k1 + k2
    denom = math.comb(n, k_tot)
    if denom == 0:
        return None

    def _prob(x: int) -> float:
        return math.comb(n1, x) * math.comb(n2, k_tot - x) / denom

    p_obs = _prob(k1)
    lo = max(0, k_tot - n2)
    hi = min(n1, k_tot)
    p_val = sum(_prob(x) for x in range(lo, hi + 1) if _prob(x) <= p_obs + 1e-12)
    return min(1.0, p_val)


def beta_posterior_prob(k_base: int, n_base: int, k_cand: int, n_cand: int, grid: int = 200) -> float | None:
    """Approximate P(p_cand > p_base | data) under uniform Beta(1, 1) priors."""
    if n_base <= 0 or n_cand <= 0:
        return None
    a1, b1 = k_base + 1, (n_base - k_base) + 1
    a2, b2 = k_cand + 1, (n_cand - k_cand) + 1
    xs = [(i + 0.5) / grid for i in range(grid)]
    log_p1 = [(a1 - 1) * math.log(x) + (b1 - 1) * math.log(1.0 - x) for x in xs]
    log_p2 = [(a2 - 1) * math.log(x) + (b2 - 1) * math.log(1.0 - x) for x in xs]
    m1, m2 = max(log_p1), max(log_p2)
    w1 = [math.exp(v - m1) for v in log_p1]
    w2 = [math.exp(v - m2) for v in log_p2]
    s1, s2 = sum(w1), sum(w2)
    w1 = [v / s1 for v in w1]
    w2 = [v / s2 for v in w2]
    cdf1 = 0.0
    prob = 0.0
    for i in range(grid):
        prob += w2[i] * (cdf1 + 0.5 * w1[i])
        cdf1 += w1[i]
    return float(min(1.0, max(0.0, prob)))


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


def _success_count(summary: dict[str, Any], n_trials: int, pc: float) -> int:
    if "n_success" in summary:
        return int(summary["n_success"])
    return int(round(pc * n_trials / 100.0)) if n_trials > 0 else 0



def _mean_m(summary: dict[str, Any]) -> float | None:
    val = summary.get("mean_milestone")
    if val is None:
        return None
    return float(val)


def _cond_mean_m(row: dict[str, Any]) -> float | None:
    val = row.get("mean_milestone")
    if val is None:
        return None
    return float(val)


def compare_summaries(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    b_pc = float(baseline["pc_success"])
    c_pc = float(candidate["pc_success"])
    b_n = int(baseline.get("n_trials", 0) or 0)
    c_n = int(candidate.get("n_trials", 0) or 0)
    b_k = _success_count(baseline, b_n, b_pc)
    c_k = _success_count(candidate, c_n, c_pc)

    b_cond = _conditions(baseline)
    c_cond = _conditions(candidate)
    ids = list(dict.fromkeys([*b_cond.keys(), *c_cond.keys()]))
    b_m, c_m = _mean_m(baseline), _mean_m(candidate)
    delta_m = None if b_m is None or c_m is None else round(c_m - b_m, 3)
    per: dict[str, dict[str, Any]] = {}
    for cid in ids:
        br = b_cond.get(cid) or {}
        cr = c_cond.get(cid) or {}
        bp = float(br.get("pc_success", 0.0))
        cp = float(cr.get("pc_success", 0.0))
        bn = int(br.get("n", br.get("trials", 0)) or 0)
        cn = int(cr.get("n", cr.get("trials", 0)) or 0)
        bk = int(br.get("n_success", br.get("successes", round(bp * bn / 100.0))) or 0)
        ck = int(cr.get("n_success", cr.get("successes", round(cp * cn / 100.0))) or 0)
        b_cm, c_cm = _cond_mean_m(br), _cond_mean_m(cr)
        delta_cm = None if b_cm is None or c_cm is None else round(c_cm - b_cm, 3)
        per[cid] = {
            "baseline_pc_success": bp,
            "candidate_pc_success": cp,
            "delta_pc_success": cp - bp,
            "baseline_n": bn,
            "candidate_n": cn,
            "baseline_ci_95": list(wilson_ci_95(bk, bn)),
            "candidate_ci_95": list(wilson_ci_95(ck, cn)),
            "baseline_mean_milestone": b_cm,
            "candidate_mean_milestone": c_cm,
            "delta_mean_milestone": delta_cm,
        }
    return {
        "baseline_pc_success": b_pc,
        "candidate_pc_success": c_pc,
        "delta_pc_success": c_pc - b_pc,
        "baseline_n_trials": b_n,
        "candidate_n_trials": c_n,
        "baseline_ci_95": list(wilson_ci_95(b_k, b_n)),
        "candidate_ci_95": list(wilson_ci_95(c_k, c_n)),
        "fisher_p_value": fisher_exact_two_sided(b_k, b_n, c_k, c_n),
        "posterior_p_candidate_gt_baseline": beta_posterior_prob(b_k, b_n, c_k, c_n),
        "baseline_mean_milestone": b_m,
        "candidate_mean_milestone": c_m,
        "delta_mean_milestone": delta_m,
        "per_condition": per,
    }


def format_comparison(report: dict[str, Any]) -> str:
    b_ci = report.get("baseline_ci_95") or [0.0, 0.0]
    c_ci = report.get("candidate_ci_95") or [0.0, 0.0]
    lines = [
        f"pc_success  baseline={report['baseline_pc_success']:.1f} [{b_ci[0]:.1f}, {b_ci[1]:.1f}]  "
        f"candidate={report['candidate_pc_success']:.1f} [{c_ci[0]:.1f}, {c_ci[1]:.1f}]  "
        f"delta={report['delta_pc_success']:+.1f}",
        f"trials      baseline={report['baseline_n_trials']}  candidate={report['candidate_n_trials']}",
    ]
    p_val = report.get("fisher_p_value")
    post = report.get("posterior_p_candidate_gt_baseline")
    if p_val is not None and post is not None:
        lines.append(f"stats       fisher_p={p_val:.4f}  P(cand>base)={post:.3f}")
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
