"""Scored real-robot evaluation under a fixed protocol.

Each trial uses a defined scene condition, the workspace is reset between
trials, and success is judged with a binary yes/no against a written criterion.
Repeating independent trials per condition yields overall and per-condition
success rates (pc_success) and milestone aggregates (mean_milestone,
milestone_hist) that reflect task completion rather than training loss, support
fair policy comparisons, and produce logs suitable for reporting.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from so101.eval import run_eval_loop
from so101.home import interpolate_to_qpos
from so101.keys import KeySource
from so101.milestones import (
    format_milestone_prompt,
    mean_milestone,
    milestone_from_key,
    milestone_hist,
)

# Primary: C=success, B=failure, A=invalid. Legacy: y/s, n/f.
SCORE_SUCCESS = frozenset({"c", "y", "s"})
SCORE_FAIL = frozenset({"b", "n", "f"})
SCORE_INVALID = frozenset({"a"})

FAILURE_CLASSES = (
    "grasp_instability",
    "repetition_loop",
    "state_mismatch",
    "precision_misalignment",
    "false_trigger",
    "stale_chunk",
    "initiation_failure",
)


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



@dataclass(frozen=True)
class Condition:
    id: str
    pen: str
    lighting: str = "overhead"
    distractors: str = "none"
    split: str = "id"


@dataclass(frozen=True)
class Protocol:
    task: str
    timeout_s: float
    n_trials_per_condition: int
    success_criterion: str
    conditions: list[Condition]
    home_qpos: tuple[float, ...] | None = None
    home_steps: int = 80
    home_dt: float = 0.04

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "timeout_s": self.timeout_s,
            "n_trials_per_condition": self.n_trials_per_condition,
            "success_criterion": self.success_criterion,
            "home_qpos": list(self.home_qpos) if self.home_qpos is not None else None,
            "home_steps": self.home_steps,
            "home_dt": self.home_dt,
            "conditions": [asdict(c) for c in self.conditions],
        }


@dataclass(frozen=True)
class TrialResult:
    trial_index: int
    condition_id: str
    success: bool
    steps: int
    early_stop: bool
    timeout_s: float
    milestone: float = 0.0
    saved_episode: int | None = None
    split: str = "id"
    failure_class: str | None = None
    recovery_attempts: int = 0
    recovery_successes: int = 0
    time_to_closure_s: float | None = None
    depth_error_at_closure_mm: float | None = None
    handback_flushes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_protocol(path: str | Path) -> Protocol:
    path = Path(path)
    text = path.read_text()
    if path.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Protocol {path} must be a mapping")
    conditions = [Condition(**_condition_fields(raw)) for raw in data.get("conditions") or []]
    if not conditions:
        raise ValueError(f"Protocol {path} needs at least one condition")
    criterion = str(data.get("success_criterion") or "").strip()
    raw_home = data.get("home_qpos")
    home_qpos = tuple(float(x) for x in raw_home) if raw_home else None
    return Protocol(
        task=str(data["task"]),
        timeout_s=float(data["timeout_s"]),
        n_trials_per_condition=int(data["n_trials_per_condition"]),
        success_criterion=criterion,
        conditions=conditions,
        home_qpos=home_qpos,
        home_steps=int(data.get("home_steps", 80)),
        home_dt=float(data.get("home_dt", 0.04)),
    )


def _condition_fields(raw: dict[str, Any]) -> dict[str, Any]:
    cid = str(raw.get("id") or f"pen={raw.get('pen', 'unknown')}")
    return {
        "id": cid,
        "pen": str(raw.get("pen", "")),
        "lighting": str(raw.get("lighting", "overhead")),
        "distractors": str(raw.get("distractors", "none")),
        "split": str(raw.get("split", "id")),
    }


def score_from_key(ch: str | None) -> bool | None:
    """Legacy bool API: success→True, fail→False, invalid/other→None."""
    outcome = score_outcome_from_key(ch)
    if outcome == "success":
        return True
    if outcome == "fail":
        return False
    return None


def score_outcome_from_key(ch: str | None) -> str | None:
    """Return 'success' | 'fail' | 'invalid' | None."""
    if ch is None:
        return None
    c = ch.strip().lower()
    if c in SCORE_SUCCESS:
        return "success"
    if c in SCORE_FAIL:
        return "fail"
    if c in SCORE_INVALID:
        return "invalid"
    return None


def _pc_success(n_success: int, n: int) -> float:
    if n <= 0:
        return 0.0
    return 100.0 * n_success / n


def _default_reset_confirm(
    condition: Condition,
    trial_i: int,
    n_trials: int,
    keys: KeySource | None = None,
) -> None:
    import os
    import time as _time

    print(
        f"Reset scene for {condition.id}  trial {trial_i + 1}/{n_trials}  "
        f"(pen={condition.pen}, lighting={condition.lighting}, distractors={condition.distractors})",
        flush=True,
    )
    print("Arm is at the demo start pose. Place the object on the mark.", flush=True)
    # Dashboard launches have no TTY — Enter would hang forever. Wait for Space instead.
    if os.environ.get("DASHBOARD_LAUNCH") == "1" or os.environ.get("INTERACTIVE") == "0":
        print(
            "Dashboard: press Space when the scene is ready (A = start without waiting).",
            flush=True,
        )
        from so101.keys import FileKeys

        key_src = keys if keys is not None else FileKeys(allowed={" ", "a"})
        while True:
            ch = key_src.poll()
            if ch == " ":
                print("Space — starting trial", flush=True)
                return
            if ch == "a":
                print("A — starting trial", flush=True)
                return
            _time.sleep(0.05)
    input("Press Enter when the scene is reset (Ctrl-C to abort) ")


def _wait_for_score(keys: KeySource, sleep: Callable[[float], None]) -> str:
    print("Score: C=success  B=failure  A=invalid (retry)  (y/n legacy)", flush=True)
    while True:
        outcome = score_outcome_from_key(keys.poll())
        if outcome is not None:
            return outcome
        sleep(0.05)


def _wait_for_milestone(
    keys: KeySource,
    sleep: Callable[[float], None],
    *,
    default: float | None,
    now: Callable[[], float] | None = None,
    override_timeout_s: float = 3.0,
) -> float:
    """If default is set (success path), accept Space/Enter to keep it or digit to override.

    If default is None (fail path), wait until a valid milestone digit.
    """
    t0 = now() if default is not None and now is not None else None
    while True:
        ch = keys.poll()
        m = milestone_from_key(ch)
        if m is not None:
            return m
        if default is not None:
            if ch in {" ", "\n", "\r"}:
                return default
            if t0 is not None and now is not None and (now() - t0) >= override_timeout_s:
                return default
        sleep(0.05)


def _extract_policy_telemetry(policy: Any) -> dict[str, Any]:
    """Walk policy wrappers to extract grasp controller and handback telemetry."""
    out: dict[str, Any] = {
        "recovery_attempts": 0,
        "recovery_successes": 0,
        "depth_error_at_closure_mm": None,
        "handback_flushes": 0,
    }
    cur = policy
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        flushes = getattr(cur, "handback_flushes", None)
        if flushes is not None:
            out["handback_flushes"] = int(flushes)
        grasp = getattr(cur, "grasp", None)
        if grasp is not None:
            out["recovery_attempts"] = int(getattr(grasp, "recovery_attempts", 0) or 0)
            out["recovery_successes"] = int(getattr(grasp, "recovery_successes", 0) or 0)
            err = getattr(grasp, "depth_error_at_closure_mm", None)
            out["depth_error_at_closure_mm"] = float(err) if err is not None else None
        cur = getattr(cur, "base", None)
    return out


def _prompt_failure_class() -> str | None:
    opts = ", ".join(f"{i + 1}={name}" for i, name in enumerate(FAILURE_CLASSES))
    raw = input(f"Failure class ({opts}, Enter to skip): ").strip()
    if not raw:
        return None
    if raw.isdigit():
        idx = int(raw) - 1
        if 0 <= idx < len(FAILURE_CLASSES):
            return FAILURE_CLASSES[idx]
    return raw if raw in FAILURE_CLASSES else raw


def summarize(results: list[TrialResult], condition_ids: list[str]) -> dict[str, Any]:
    n_trials = len(results)
    n_success = sum(1 for r in results if r.success)
    vals = [r.milestone for r in results]
    per_condition: dict[str, dict[str, float | int]] = {}
    per_condition_ci_95: dict[str, list[float]] = {}
    for cid in condition_ids:
        rows = [r for r in results if r.condition_id == cid]
        n = len(rows)
        ns = sum(1 for r in rows if r.success)
        per_condition[cid] = {
            "n": n,
            "n_success": ns,
            "pc_success": _pc_success(ns, n),
            "mean_milestone": mean_milestone([r.milestone for r in rows]),
        }
        per_condition_ci_95[cid] = list(wilson_ci_95(ns, n))

    by_split: dict[str, dict[str, Any]] = {}
    for sp in dict.fromkeys(r.split for r in results):
        rows = [r for r in results if r.split == sp]
        n = len(rows)
        ns = sum(1 for r in rows if r.success)
        by_split[sp] = {
            "n": n,
            "n_success": ns,
            "pc_success": _pc_success(ns, n),
            "wilson_ci_95": list(wilson_ci_95(ns, n)),
            "mean_milestone": mean_milestone([r.milestone for r in rows]),
        }

    failure_counts: dict[str, int] = {}
    for r in results:
        if not r.success and r.failure_class:
            failure_counts[r.failure_class] = failure_counts.get(r.failure_class, 0) + 1

    rec_att = sum(r.recovery_attempts for r in results)
    rec_suc = sum(r.recovery_successes for r in results)
    depth_errs = [r.depth_error_at_closure_mm for r in results if r.depth_error_at_closure_mm is not None]

    return {
        "pc_success": _pc_success(n_success, n_trials),
        "wilson_ci_95": list(wilson_ci_95(n_success, n_trials)),
        "n_trials": n_trials,
        "n_success": n_success,
        "mean_milestone": mean_milestone(vals),
        "milestone_hist": milestone_hist(vals),
        "per_condition": per_condition,
        "per_condition_ci_95": per_condition_ci_95,
        "by_split": by_split,
        "failure_counts": failure_counts,
        "recovery": {
            "attempts": rec_att,
            "successes": rec_suc,
            "rate": (rec_suc / rec_att) if rec_att > 0 else 0.0,
        },
        "mean_depth_error_at_closure_mm": (sum(depth_errs) / len(depth_errs)) if depth_errs else None,
    }


def run_protocol(
    *,
    protocol: Protocol,
    follower: Any,
    policy: Any,
    fps: int,
    run_dir: Path,
    keys: KeySource,
    camera_name: str | None = None,
    camera_names: list[str] | None = None,
    n_trials: int | None = None,
    reset_confirm: Callable[[Condition, int, int], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.perf_counter,
    max_steps: int | None = None,
    depth_source: Any | None = None,
    depth_camera_name: str = "wrist",
    annotate_failure: bool = False,
    annotate_trial: Callable[[Condition, int, bool], dict[str, Any]] | None = None,
    success_dataset: Any | None = None,
    policy_tag: str = "act",
) -> dict[str, Any]:
    n = protocol.n_trials_per_condition if n_trials is None else int(n_trials)
    if n < 1:
        raise ValueError("n_trials must be >= 1")
    effective = replace(protocol, n_trials_per_condition=n)
    if reset_confirm is not None:
        confirm = reset_confirm
    else:

        def confirm(condition: Condition, trial_i: int, n_trials: int) -> None:
            _default_reset_confirm(condition, trial_i, n_trials, keys=keys)

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "protocol.json").write_text(json.dumps(effective.to_dict(), indent=2) + "\n")
    print(f"Task: {effective.task}", flush=True)
    print(f"Success: {effective.success_criterion}", flush=True)
    print(f"Timeout {effective.timeout_s}s  {n} trials × {len(effective.conditions)} conditions", flush=True)
    if success_dataset is not None:
        print(
            f"Saving successful trials into {success_dataset.root} "
            f"(resume count={success_dataset.meta.episode_count})",
            flush=True,
        )

    results: list[TrialResult] = []
    trial_index = 0
    n_saved = 0
    for condition in effective.conditions:
        trial_i = 0
        while trial_i < n:
            trial_index += 1
            if effective.home_qpos is not None:
                print("Returning slowly to demo start pose (keep the workspace clear)…", flush=True)
                interpolate_to_qpos(
                    follower,
                    effective.home_qpos,
                    n_steps=effective.home_steps,
                    dt=effective.home_dt,
                    sleep=sleep,
                )
            confirm(condition, trial_i, n)
            scored: list[str] = []

            def should_stop() -> bool:
                outcome = score_outcome_from_key(keys.poll())
                if outcome is None:
                    return False
                scored.append(outcome)
                return True

            writer = None
            if success_dataset is not None:
                from so101.dataset import EpisodeWriter

                writer = EpisodeWriter(
                    success_dataset,
                    success_dataset.next_episode_index(),
                    source="eval_success",
                    intervention=False,
                    tags=(
                        "eval_success",
                        f"condition={condition.id}",
                        f"policy={policy_tag}",
                    ),
                )

            t0 = now()
            try:
                steps = run_eval_loop(
                    follower=follower,
                    policy=policy,
                    camera_name=camera_name,
                    camera_names=camera_names,
                    fps=fps,
                    duration_s=effective.timeout_s,
                    max_steps=max_steps,
                    sleep=sleep,
                    now=now,
                    should_stop=should_stop,
                    depth_source=depth_source,
                    depth_camera_name=depth_camera_name,
                    writer=writer,
                )
            except Exception:
                if writer is not None and not writer.is_saved:
                    writer.abort()
                raise
            elapsed_s = max(0.0, float(now() - t0))

            early_stop = bool(scored)
            outcome = scored[0] if scored else _wait_for_score(keys, sleep)
            if outcome == "invalid":
                if writer is not None and not writer.is_saved:
                    writer.abort()
                print(
                    f"Trial {trial_index:04d} {condition.id} INVALID — retrying same slot "
                    f"(steps={steps})",
                    flush=True,
                )
                continue

            success = outcome == "success"
            if success:
                print(
                    "Milestone default 1.0 (placed). Digit to override, Space to accept.",
                    flush=True,
                )
                milestone = _wait_for_milestone(keys, sleep, default=1.0, now=now)
            else:
                print(format_milestone_prompt(), flush=True)
                milestone = _wait_for_milestone(keys, sleep, default=None, now=now)
            saved_episode: int | None = None
            if writer is not None:
                if success and writer.num_frames > 0:
                    folder = writer.save()
                    saved_episode = writer.index
                    n_saved += 1
                    print(
                        f"Saved success episode {writer.index:06d} → {folder}",
                        flush=True,
                    )
                elif not writer.is_saved:
                    writer.abort()
            tel = _extract_policy_telemetry(policy)
            extra = annotate_trial(condition, trial_index, success) if annotate_trial is not None else {}
            failure_class = extra.get("failure_class")
            if failure_class is None and not success and annotate_failure:
                failure_class = _prompt_failure_class()

            result = TrialResult(
                trial_index=trial_index,
                condition_id=condition.id,
                success=success,
                steps=steps,
                early_stop=early_stop,
                timeout_s=effective.timeout_s,
                milestone=milestone,
                saved_episode=saved_episode,
                split=condition.split,
                failure_class=failure_class,
                recovery_attempts=int(extra.get("recovery_attempts", tel["recovery_attempts"])),
                recovery_successes=int(extra.get("recovery_successes", tel["recovery_successes"])),
                time_to_closure_s=extra.get(
                    "time_to_closure_s",
                    elapsed_s if tel["depth_error_at_closure_mm"] is not None else None,
                ),
                depth_error_at_closure_mm=extra.get(
                    "depth_error_at_closure_mm",
                    tel["depth_error_at_closure_mm"],
                ),
                handback_flushes=int(extra.get("handback_flushes", tel["handback_flushes"])),
            )
            results.append(result)
            trial_dir = run_dir / "trials" / f"{trial_index:04d}"
            trial_dir.mkdir(parents=True, exist_ok=True)
            (trial_dir / "condition.json").write_text(json.dumps(asdict(condition), indent=2) + "\n")
            (trial_dir / "result.json").write_text(json.dumps(result.to_dict(), indent=2) + "\n")
            mark = "SUCCESS" if success else "FAIL"
            print(
                f"Trial {trial_index:04d} {condition.id} {mark}  steps={steps} "
                f"milestone={milestone:.1f}  early_stop={early_stop}"
                + (f"  saved={saved_episode:06d}" if saved_episode is not None else ""),
                flush=True,
            )
            trial_i += 1

    summary = summarize(results, [c.id for c in effective.conditions])
    summary["n_saved_success"] = n_saved
    if success_dataset is not None:
        summary["success_dataset"] = str(success_dataset.root)
        if n_saved > 0:
            from so101.dataset import compute_stats, write_stats

            write_stats(success_dataset.root, compute_stats(success_dataset))
            print(
                f"Updated {success_dataset.root}/stats.json  "
                f"episodes={success_dataset.meta.episode_count}",
                flush=True,
            )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"pc_success={summary['pc_success']}  {summary['n_success']}/{summary['n_trials']}  "
        f"mean_milestone={summary['mean_milestone']}  "
        f"saved={n_saved}  logs={run_dir}",
        flush=True,
    )
    return summary
