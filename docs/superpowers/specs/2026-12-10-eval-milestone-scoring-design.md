# Eval milestone scoring + sim sparse stage rewards (design)

Approved approach **1**: extend protocol eval + sim reward in place (small shared constants).

## Goals

- After every valid eval trial, record a **milestone** in `{0, 0.1, 0.3, 0.5, 0.7, 1.0}` for partial-credit analysis.
- Keep binary **C/B/A** and `pc_success` unchanged for existing comparisons.
- Align **sim** training reward with the same stage values via **one-shot sparse bonuses**.
- Do **not** auto-detect stages on real-robot residual RL yet (`DenseDepthReward` unchanged).

## Milestone definitions (shared)

| Value | Meaning |
|------:|---------|
| 0.0 | No meaningful progress toward the correct object |
| 0.1 | Approached the correct object |
| 0.3 | Grasped and lifted the correct object |
| 0.5 | Moved (carrying) toward the correct location |
| 0.7 | Object reached the correct location (not securely placed) |
| 1.0 | Object placed at the correct location (full task success) |

Labels and values live in `so101/milestones.py` so eval prompts, JSON logs, and sim bonuses stay in sync.

## Operator UX (real-robot protocol eval)

1. Trial ends (timeout or early score key).
2. Existing score prompt: **C** = success, **B** = failure, **A** = invalid (retry).
3. Branch:
   - **A**: no milestone; retry same slot (unchanged).
   - **C**: set `milestone = 1.0`, print confirmation, allow **optional override** via digit keys before continuing (timeout ~3s or Enter/Space to accept).
   - **B**: prompt for highest milestone reached; require a digit key (no silent default).
4. Digit mapping (TTY + dashboard):

| Key | Milestone |
|-----|-----------|
| `0` | 0.0 |
| `1` | 0.1 |
| `3` | 0.3 |
| `5` | 0.5 |
| `7` | 0.7 |
| `9` | 1.0 |

5. Extend `DASHBOARD_KEYS` / live-key allowlists to include these digits for the milestone prompt only.

Prompt copy (failure example):

```text
Highest milestone?  0=none  1=approach  3=grasp+lift  5=moved  7=at location  9=placed
```

## Data model

### `TrialResult`

Add:

- `milestone: float` — always one of `{0.0, 0.1, 0.3, 0.5, 0.7, 1.0}` on every appended (valid) trial.

### `result.json` / `summary.json`

- Per trial: existing fields + `milestone`.
- Summary adds:
  - `mean_milestone`: mean over all recorded trials (invalids never appended).
  - `milestone_hist`: counts per value `{ "0.0": n, "0.1": n, ... }`.
  - Per-condition: `mean_milestone` alongside `pc_success`.
- Keep `pc_success` / `n_success` / `n_trials` as today (`success` remains `outcome == "success"`).

### `compare-eval`

Report `mean_milestone` delta in addition to `pc_success` delta (overall + per-condition when present). Older summaries without milestones: treat missing as `null` / skip milestone delta with a clear message.

## Sim sparse stage rewards

File: `so101/sim/bag_clip_env.py` (and any thin Gym wrapper that calls `shaped_reward`).

Keep existing continuous `shaped_reward` distance term. Add episode-local flags so each stage bonus is awarded **at most once** per episode:

| Stage | Detect (sim geometry / control) | Bonus |
|-------|---------------------------------|------:|
| approach | Jaw/gripper XY within approach radius of clip, clip still free | 0.1 |
| grasp_lift | Clip near jaw midpoint + gripper closed + clip Z rose above lift delta | 0.3 |
| moved | Clip held and XY moved toward bowl vs grasp XY (progress threshold) | 0.5 |
| at_location | Clip XY within bowl outer region / near bowl, not yet `clip_in_bowl` | 0.7 |
| placed | `clip_in_bowl()` true | (see below) |

Reward step (no double-count on success):

```text
if clip_in_bowl():
    mark placed stage if first time
    r = 1.0                    # same terminal success as today; do NOT also add +1.0
else:
    r = distance_shaping       # existing clip→bowl progress, capped below 1.0
    for each newly_true stage in {approach, grasp_lift, moved, at_location}:
        r += stage_bonus[stage]
```

Sparse bonuses for approach/grasp_lift/moved/at_location are **additive** on top of distance shaping. Full place success stays a single `r = 1.0` (not `1.0 + 1.0`).

Exact thresholds (meters) live as named constants next to existing `BOWL_INNER_HALF` / `IN_BOWL_MAX_HEIGHT`, tunable without changing the milestone value table.

On episode `reset`, clear stage flags.

**Out of scope for this change:** wiring these bonuses into real-robot `so101/rl/dense_reward.py`.

## Error handling

- Invalid key during milestone prompt: ignore and keep waiting.
- Early C/B during rollout: same post-trial flow (C → 1.0+override, B → mandatory prompt).
- Dashboard without digits: milestone wait must not hang forever without instructions; print which keys to press (same as TTY).

## Testing

- Unit: milestone key → float mapping; summarize mean/hist; C path defaults 1.0; B path rejects until valid digit.
- Unit/sim: stage flags fire once; reset clears; `clip_in_bowl` grants placed; reward increases when stages unlock.
- Manual: one protocol trial C and one B via TTY (and dashboard if used).

## Files to touch

| File | Change |
|------|--------|
| `so101/milestones.py` | New: values, labels, key map helpers |
| `so101/eval_protocol.py` | Prompt flow, `TrialResult.milestone`, `summarize` |
| `so101/keys.py` | Allow digit keys in dashboard/live keys |
| `so101/compare_eval.py` | mean_milestone deltas |
| `so101/sim/bag_clip_env.py` | Stage detectors + sparse bonuses |
| `docs/outcomes.md` / `docs/eval_logs.md` | Document milestone field (brief) |
| Tests under `tests/` | Mapping, summarize, sim stage bonuses |

## Non-goals

- Replacing `pc_success` with milestone-only reporting.
- Automatic milestone labeling on real-robot eval or residual RL.
- Changing protocol YAML `success_criterion` text beyond optional mention of milestones in docs.
