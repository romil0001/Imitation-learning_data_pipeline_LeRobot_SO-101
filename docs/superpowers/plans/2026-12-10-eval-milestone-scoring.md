# Eval Milestone Scoring Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Record operator milestone scores (0–1) on every valid protocol eval trial and add matching one-shot sparse stage bonuses in the bag-clip sim reward.

**Architecture:** Shared `so101/milestones.py` constants/helpers feed eval prompts + JSON summaries. `eval_protocol.py` keeps C/B/A then resolves a milestone (C→1.0 with optional override; B→required digit). Sim `shaped_reward` keeps distance shaping and adds one-shot stage bumps; `clip_in_bowl` remains a single `r=1.0`. Real-robot `DenseDepthReward` is unchanged.

**Tech Stack:** Python 3, existing `KeySource` / `FileKeys` / `StdinKeys`, MuJoCo bag-clip env, pytest.

## Global Constraints

- Milestone values exactly `{0.0, 0.1, 0.3, 0.5, 0.7, 1.0}` with digit keys `0/1/3/5/7/9`.
- Keep binary `pc_success` and C/B/A semantics; invalid trials still retry and never get a milestone.
- C defaults to `1.0` with optional digit override; B requires a digit.
- Sim: additive sparse bonuses for approach/grasp_lift/moved/at_location; placed success is `r=1.0` only (no +1.0 double-count).
- Do not wire auto stage bonuses into `so101/rl/dense_reward.py`.

**Spec:** `docs/superpowers/specs/2026-12-10-eval-milestone-scoring-design.md`

## File map

| File | Responsibility |
|------|----------------|
| `so101/milestones.py` | Values, labels, key↔float helpers, hist/mean helpers |
| `so101/eval_protocol.py` | Post-score milestone UX; `TrialResult.milestone`; summary fields |
| `so101/keys.py` | Allow digit keys in `DASHBOARD_KEYS` / live queue |
| `so101/compare_eval.py` | `mean_milestone` deltas when present |
| `so101/sim/bag_clip_env.py` | Stage flags + sparse bonuses inside / beside `shaped_reward` |
| `docs/outcomes.md`, `docs/eval_logs.md` | Document milestone metrics |
| `tests/test_milestones.py` | Mapping + summarize helpers |
| `tests/test_eval_protocol.py` | Protocol flow with milestones |
| `tests/test_dagger_data.py` (or `tests/test_compare_eval.py`) | compare-eval milestone deltas |
| `tests/test_sim_milestone_reward.py` | Stage bonus unit tests (no full render if possible) |

---

### Task 1: Milestone constants module

**Files:**
- Create: `so101/milestones.py`
- Test: `tests/test_milestones.py`

**Interfaces:**
- Consumes: nothing
- Produces:
  - `MILESTONE_VALUES: tuple[float, ...] = (0.0, 0.1, 0.3, 0.5, 0.7, 1.0)`
  - `MILESTONE_LABELS: dict[float, str]`
  - `MILESTONE_KEYS: dict[str, float]`  # `"0"→0.0`, `"1"→0.1`, … `"9"→1.0`
  - `milestone_from_key(ch: str | None) -> float | None`
  - `format_milestone_prompt() -> str`
  - `mean_milestone(values: list[float]) -> float`
  - `milestone_hist(values: list[float]) -> dict[str, int]`  # keys `"0.0"`, `"0.1"`, …

- [ ] **Step 1: Write the failing test**

```python
# tests/test_milestones.py
from so101.milestones import (
    MILESTONE_VALUES,
    format_milestone_prompt,
    mean_milestone,
    milestone_from_key,
    milestone_hist,
)

def test_milestone_from_key_digits() -> None:
    assert milestone_from_key("0") == 0.0
    assert milestone_from_key("1") == 0.1
    assert milestone_from_key("3") == 0.3
    assert milestone_from_key("5") == 0.5
    assert milestone_from_key("7") == 0.7
    assert milestone_from_key("9") == 1.0
    assert milestone_from_key("c") is None
    assert milestone_from_key(None) is None

def test_mean_and_hist() -> None:
    vals = [0.0, 0.3, 1.0, 1.0]
    assert mean_milestone(vals) == 0.575
    assert milestone_hist(vals) == {
        "0.0": 1, "0.1": 0, "0.3": 1, "0.5": 0, "0.7": 0, "1.0": 2,
    }
    assert "approach" in format_milestone_prompt().lower()
    assert MILESTONE_VALUES == (0.0, 0.1, 0.3, 0.5, 0.7, 1.0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_milestones.py -v`  
Expected: FAIL with `ModuleNotFoundError: so101.milestones`

- [ ] **Step 3: Write minimal implementation**

```python
# so101/milestones.py
from __future__ import annotations

MILESTONE_VALUES: tuple[float, ...] = (0.0, 0.1, 0.3, 0.5, 0.7, 1.0)

MILESTONE_LABELS: dict[float, str] = {
    0.0: "none",
    0.1: "approach",
    0.3: "grasp+lift",
    0.5: "moved",
    0.7: "at location",
    1.0: "placed",
}

MILESTONE_KEYS: dict[str, float] = {
    "0": 0.0,
    "1": 0.1,
    "3": 0.3,
    "5": 0.5,
    "7": 0.7,
    "9": 1.0,
}

def milestone_from_key(ch: str | None) -> float | None:
    if ch is None:
        return None
    return MILESTONE_KEYS.get(ch.strip().lower() if ch != " " else " ")

def format_milestone_prompt() -> str:
    return (
        "Highest milestone?  0=none  1=approach  3=grasp+lift  "
        "5=moved  7=at location  9=placed"
    )

def mean_milestone(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))

def milestone_hist(values: list[float]) -> dict[str, int]:
    hist = {f"{v:.1f}": 0 for v in MILESTONE_VALUES}
    for x in values:
        key = f"{float(x):.1f}"
        if key in hist:
            hist[key] += 1
    return hist
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_milestones.py -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add so101/milestones.py tests/test_milestones.py
git commit -m "$(cat <<'EOF'
feat: add shared eval milestone value helpers

EOF
)"
```

---

### Task 2: Allow dashboard digit keys

**Files:**
- Modify: `so101/keys.py` (`DASHBOARD_KEYS`, `push_live_key` validation)
- Test: extend `tests/test_milestones.py` or add assert in an existing keys test if present; otherwise add `tests/test_keys_milestones.py`

**Interfaces:**
- Consumes: none
- Produces: `DASHBOARD_KEYS` includes `"0","1","3","5","7","9"` so `push_live_key("3")` succeeds

- [ ] **Step 1: Write the failing test**

```python
from so101.keys import DASHBOARD_KEYS, push_live_key, clear_live_keys
from pathlib import Path

def test_dashboard_accepts_milestone_digits(tmp_path: Path) -> None:
    for ch in "013579":
        assert ch in DASHBOARD_KEYS
    path = tmp_path / "live_keys.json"
    clear_live_keys(path=path)
    assert push_live_key("3", path=path) == "3"
    clear_live_keys(path=path)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_milestones.py::test_dashboard_accepts_milestone_digits -v`  
Expected: FAIL (`0` not in `DASHBOARD_KEYS` or `push_live_key` ValueError)

- [ ] **Step 3: Minimal implementation**

In `so101/keys.py`, extend:

```python
DASHBOARD_KEYS = frozenset({
    "a", "b", "c", "n", "r", "q", "y", "p", "s", "f", "e", " ",
    "0", "1", "3", "5", "7", "9",
})
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_milestones.py::test_dashboard_accepts_milestone_digits -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add so101/keys.py tests/test_milestones.py
git commit -m "$(cat <<'EOF'
feat: allow milestone digit keys in dashboard live queue

EOF
)"
```

---

### Task 3: Eval protocol milestone prompting + summary

**Files:**
- Modify: `so101/eval_protocol.py`
- Modify: `tests/test_eval_protocol.py`

**Interfaces:**
- Consumes: `milestone_from_key`, `format_milestone_prompt`, `mean_milestone`, `milestone_hist` from `so101.milestones`
- Produces:
  - `TrialResult.milestone: float`
  - `_wait_for_milestone(keys, sleep, *, default: float | None) -> float`
  - `summarize(...)` includes `mean_milestone`, `milestone_hist`, and per-condition `mean_milestone`
  - After C/success: print default 1.0; accept Space/` ` or Enter-equivalent to keep 1.0, or digit to override (poll loop; tests supply `" "` or digit immediately — no wall-clock timeout required in unit tests; optional `override_timeout_s` default 3.0 using `now`/`sleep` for real runs)
  - After B/fail: require digit via `_wait_for_milestone(..., default=None)`

**UX helpers (exact behavior):**

```python
def _wait_for_milestone(
    keys: KeySource,
    sleep: Callable[[float], None],
    *,
    default: float | None,
    now: Callable[[], float] | None = None,
    override_timeout_s: float = 3.0,
) -> float:
    """If default is set (success path), accept Space to keep it or digit to override.
    If default is None (fail path), wait until a valid milestone digit.
    """
    ...
```

Success path print:

```text
Milestone default 1.0 (placed). Digit to override, Space to accept.
```

Fail path print: `format_milestone_prompt()`.

- [ ] **Step 1: Update existing protocol tests to supply milestone keys**

After every success score (`y`/`s`/`c`), append `" "` (accept 1.0).  
After every fail score (`n`/`f`/`b`), append a digit (e.g. `"3"`).  
Assert `result["milestone"]` and summary `mean_milestone` / hist.

Example for `test_run_protocol_writes_summary_and_trial_logs` key queue:

```python
keys = QueueKeys([
    None, None, "y", " ",   # success → 1.0
    None, None, "n", "3",   # fail → 0.3
    None, None, "s", " ",   # success → 1.0
    None, None, "f", "1",   # fail → 0.1
])
# mean = (1.0+0.3+1.0+0.1)/4 = 0.6
assert summary["mean_milestone"] == 0.6
assert json.loads(.../0001/result.json)["milestone"] == 1.0
assert json.loads(.../0002/result.json)["milestone"] == 0.3
```

Add focused tests:

```python
def test_success_milestone_override(tmp_path: Path) -> None:
    # single trial: "c" then "5" → milestone 0.5 even though success True
    ...

def test_fail_requires_milestone_digit(tmp_path: Path) -> None:
    # "b", None, "c"(ignored as score already done — actually after b we only read milestones)
    # Queue: None, None, "b", "x" ignored if poll returns garbage — QueueKeys only returns listed
    # "b", None, "7" → milestone 0.7, success False
    ...
```

Also update `summarize` assertions for `per_condition[*].mean_milestone`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_eval_protocol.py -v`  
Expected: FAIL (missing milestone keys hang or missing fields / KeyError)

- [ ] **Step 3: Implement in `eval_protocol.py`**

1. Import milestone helpers.
2. Add `milestone: float` to `TrialResult`.
3. Add `_wait_for_milestone`.
4. In `run_protocol`, after resolving `outcome` and before building `TrialResult`:

```python
if outcome == "success":
    print("Milestone default 1.0 (placed). Digit to override, Space to accept.", flush=True)
    milestone = _wait_for_milestone(keys, sleep, default=1.0, now=now)
else:
    print(format_milestone_prompt(), flush=True)
    milestone = _wait_for_milestone(keys, sleep, default=None, now=now)
```

5. Pass `milestone=milestone` into `TrialResult`; print it in the trial log line.
6. Update `summarize`:

```python
vals = [r.milestone for r in results]
...
per_condition[cid] = {
    "n": n,
    "n_success": ns,
    "pc_success": _pc_success(ns, n),
    "mean_milestone": mean_milestone([r.milestone for r in rows]),
}
return {
    "pc_success": ...,
    "n_trials": n_trials,
    "n_success": n_success,
    "mean_milestone": mean_milestone(vals),
    "milestone_hist": milestone_hist(vals),
    "per_condition": per_condition,
}
```

7. Final print includes `mean_milestone=...`.

For `_wait_for_milestone` with `default` set: loop until digit, or `ch in {" "}`, or `(now() - t0) >= override_timeout_s` → return default. When `default is None`, ignore non-digit forever (same as score wait).

Ensure `StdinKeys` / protocol `keys` allowlist includes digits and space when constructing key sources in `eval.py` / dashboard path — grep for `allowed=` and extend.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_eval_protocol.py tests/test_milestones.py -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add so101/eval_protocol.py so101/eval.py tests/test_eval_protocol.py
git commit -m "$(cat <<'EOF'
feat: record 0-1 milestone after each protocol eval trial

EOF
)"
```

---

### Task 4: compare-eval milestone deltas

**Files:**
- Modify: `so101/compare_eval.py`
- Modify: `tests/test_dagger_data.py` (existing compare tests) — add milestone cases there or create `tests/test_compare_eval.py`

**Interfaces:**
- Consumes: summary dicts that may include `mean_milestone`
- Produces: report fields `baseline_mean_milestone`, `candidate_mean_milestone`, `delta_mean_milestone` (floats or `None` if either side missing); per-condition same pattern when present; `format_comparison` prints a milestone line when not both `None`

- [ ] **Step 1: Write the failing test**

```python
def test_compare_summaries_includes_mean_milestone() -> None:
    baseline = {
        "pc_success": 40.0,
        "n_trials": 10,
        "mean_milestone": 0.4,
        "per_condition": {
            "clip=left": {"pc_success": 40.0, "n": 5, "mean_milestone": 0.3},
        },
    }
    candidate = {
        "pc_success": 60.0,
        "n_trials": 10,
        "mean_milestone": 0.7,
        "per_condition": {
            "clip=left": {"pc_success": 60.0, "n": 5, "mean_milestone": 0.6},
        },
    }
    report = compare_summaries(baseline, candidate)
    assert report["delta_mean_milestone"] == 0.3
    assert report["per_condition"]["clip=left"]["delta_mean_milestone"] == 0.3
    text = format_comparison(report)
    assert "mean_milestone" in text
```

Also: older summary without `mean_milestone` → `delta_mean_milestone is None` and format omits or says `n/a`.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_dagger_data.py::test_compare_summaries_includes_mean_milestone -v`  
Expected: FAIL KeyError / assert

- [ ] **Step 3: Implement compare_eval updates**

```python
def _mean_m(summary: dict[str, Any]) -> float | None:
    if "mean_milestone" not in summary:
        return None
    return float(summary["mean_milestone"])

# in compare_summaries:
b_m, c_m = _mean_m(baseline), _mean_m(candidate)
delta_m = None if b_m is None or c_m is None else c_m - b_m
# per condition similarly with .get("mean_milestone")
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_dagger_data.py -v`  
Expected: PASS (including prior compare tests)

- [ ] **Step 5: Commit**

```bash
git add so101/compare_eval.py tests/test_dagger_data.py
git commit -m "$(cat <<'EOF'
feat: compare-eval reports mean_milestone deltas

EOF
)"
```

---

### Task 5: Sim sparse stage bonuses

**Files:**
- Modify: `so101/sim/bag_clip_env.py` (World / env class that owns `shaped_reward` + `reset`)
- Test: `tests/test_sim_milestone_reward.py`

**Interfaces:**
- Consumes: `MILESTONE_VALUES` labels conceptually; bonus amounts 0.1 / 0.3 / 0.5 / 0.7
- Produces:
  - Episode flags: `_stage_approach`, `_stage_grasp_lift`, `_stage_moved`, `_stage_at_location`, `_stage_placed` (or a `set[str]`)
  - On `reset`: clear flags; store `_grasp_xy` when grasp_lift first triggers
  - `shaped_reward()` implements spec reward step
  - Optional helpers: `_stage_ Bonuses_this_step() -> float` for tests

**Detection thresholds (named constants next to bowl constants):**

```python
APPROACH_XY_M = 0.06          # jaw/clip XY distance
GRASP_HOLD_XY_M = 0.04        # clip near jaw
GRASP_CLOSED_PCT = 55.0       # LeRobot gripper % high=closed
LIFT_Z_DELTA_M = 0.02         # clip Z above table/slot reference
MOVED_XY_PROGRESS_M = 0.05    # clip XY moved toward bowl vs grasp XY
AT_LOCATION_XY_M = 0.08       # clip XY near bowl center (before in-bowl)
```

Logic sketch inside World:

```python
def _gripper_closed(self) -> bool:
    return float(self.joint_state()[5]) >= GRASP_CLOSED_PCT

def _clip_jaw_xy_dist(self) -> float:
    c, j = self.clip_pos(), self.jaw_midpoint()
    return float(np.linalg.norm(c[:2] - j[:2]))

def shaped_reward(self) -> float:
    if self.clip_in_bowl():
        self._stage_placed = True
        return 1.0
    r = float(np.clip(1.0 - np.linalg.norm(self.clip_pos() - self.bowl_pos()) / 0.35, -0.5, 0.95))
    # approach
    if not self._stage_approach and self._clip_jaw_xy_dist() < APPROACH_XY_M:
        self._stage_approach = True
        r += 0.1
    # grasp_lift
    if (
        not self._stage_grasp_lift
        and self._clip_jaw_xy_dist() < GRASP_HOLD_XY_M
        and self._gripper_closed()
        and float(self.clip_pos()[2]) >= float(self._clip_z0) + LIFT_Z_DELTA_M
    ):
        self._stage_grasp_lift = True
        self._grasp_xy = self.clip_pos()[:2].copy()
        r += 0.3
    # moved / at_location similarly...
    return float(r)
```

Store `_clip_z0` at reset from initial clip Z.

- [ ] **Step 1: Write failing unit tests that mock geometry without full MuJoCo if possible**

Prefer testing a pure function if you extract:

```python
# so101/sim/bag_clip_env.py or so101/sim/milestone_reward.py
@dataclass
class StageTracker:
    ...
    def reward_delta(self, *, clip_pos, jaw_pos, bowl_pos, gripper_pct, in_bowl: bool) -> float:
        ...
```

Then `shaped_reward` calls the tracker. This keeps tests free of MuJoCo.

```python
# tests/test_sim_milestone_reward.py
def test_approach_bonus_once():
    t = StageTracker()
    d1 = t.reward_delta(clip_xy_near=True, ...)
    d2 = t.reward_delta(clip_xy_near=True, ...)
    assert d1 >= 0.1
    assert d2 == 0.0  # already awarded; distance term tested separately

def test_in_bowl_returns_one_no_double_count():
    t = StageTracker()
    assert t.terminal_or_shaped(in_bowl=True) == 1.0
```

If extracting `StageTracker` into `so101/sim/milestone_reward.py`, that file is Create; `bag_clip_env.shaped_reward` delegates to it.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_sim_milestone_reward.py -v`  
Expected: FAIL import / missing symbol

- [ ] **Step 3: Implement StageTracker + wire into `shaped_reward` / `reset`**

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_sim_milestone_reward.py -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add so101/sim/bag_clip_env.py so101/sim/milestone_reward.py tests/test_sim_milestone_reward.py
git commit -m "$(cat <<'EOF'
feat: add sim sparse milestone stage bonuses for bag-clip

EOF
)"
```

---

### Task 6: Docs

**Files:**
- Modify: `docs/outcomes.md` — add **Mean milestone** row to primary outcomes table; mention histogram
- Modify: `docs/eval_logs.md` — note `milestone` on `result.json` and `mean_milestone` / `milestone_hist` on `summary.json`
- Optional one-line in protocol module docstring at top of `eval_protocol.py`

- [ ] **Step 1: Edit docs** (no failing test required)

- [ ] **Step 2: Quick sanity**

Run: `pytest tests/test_milestones.py tests/test_eval_protocol.py tests/test_sim_milestone_reward.py tests/test_dagger_data.py -q`  
Expected: all PASS

- [ ] **Step 3: Commit**

```bash
git add docs/outcomes.md docs/eval_logs.md
git commit -m "$(cat <<'EOF'
docs: document eval milestone scoring fields

EOF
)"
```

---

## Self-review (plan vs spec)

| Spec requirement | Task |
|------------------|------|
| Shared milestone table / keys | Task 1 |
| Dashboard digit keys | Task 2 |
| C→1.0+override, B→prompt, A unchanged | Task 3 |
| `TrialResult.milestone`, summary mean/hist/per-condition | Task 3 |
| compare-eval milestone deltas | Task 4 |
| Sim sparse bonuses, no double-count place | Task 5 |
| Docs | Task 6 |
| No real-robot `DenseDepthReward` change | Honored (no task) |
