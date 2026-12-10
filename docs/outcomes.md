# Research outcomes and evaluation graphs

This document maps **measurable outcomes** produced by the platform and how they
flow from data collection to reported metrics. See [`methods.md`](methods.md) for
methodological detail and [`reproduction.md`](reproduction.md) for hardware setup.

## Primary research outcomes

| Outcome | Definition | Where stored |
|---------|------------|--------------|
| **Demonstration corpus** | Teleoperated episodes with synchronized proprioception and video (+ optional depth) | `data/datasets/<name>/` |
| **Imitation policy** | ACT or fine-tuned SmolVLA checkpoint | `outputs/train/` |
| **Autonomous rollout** | Closed-loop follower execution under a loaded policy | `outputs/eval/<checkpoint>/<run_id>/trials/` |
| **Success rate** | Fraction of trials scored successful under a fixed protocol | `summary.json` → `pc_success` |
| **Mean milestone** | Average per-trial progress score in [0, 1] from operator digit keys (0/1/3/5/7/9); histogram over fixed bins | `summary.json` → `mean_milestone`, `milestone_hist`; per trial in `result.json` → `milestone` |
| **Per-condition breakdown** | Success rate and mean milestone stratified by manipulation condition (e.g. clip placement) | `summary.json` → `per_condition` (`pc_success`, `mean_milestone`) |

Train loss (`metrics.jsonl`) is a **training diagnostic**, not a reported outcome.
Reported manipulation performance uses **protocol eval** only.

Outcome graphs (mermaid): below. **Committed bar charts** under [`assets/graphs/`](../assets/graphs/) are **legacy pen-to-keys fixtures** — not bag-clip scores. See [Bag-clip early results](#bag-clip-early-results-incomplete).

![Legacy pen-to-keys fixture — overall](../assets/graphs/success_overall.png)

![Legacy pen-to-keys fixture — by condition](../assets/graphs/success_by_condition.png)

## End-to-end outcome flow

```mermaid
flowchart LR
  subgraph acquisition["I. Data acquisition"]
    T[Leader teleoperation]
    F[Follower execution]
    C[Wrist + base RGB · wrist depth<br/>Overhead RGB]
    T --> F
    C --> D[(Episode store)]
    F --> D
  end

  subgraph learning["II. Policy learning"]
    D --> ACT[ACT training]
    D --> CONV[LeRobot convert]
    CONV --> SV[SmolVLA fine-tune]
    D --> PD[Depth pseudo-DAgger]
    ACT --> RRL[Residual SAC / phase-mix]
    ACT --> CKPT[(Checkpoints)]
    SV --> CKPT
    PD --> CKPT
    RRL --> CKPT
  end

  subgraph deployment["III. Closed-loop eval"]
    CKPT --> POL{Policy}
    POL --> ACTe[ACT rollout]
    POL --> SVe[SmolVLA rollout]
    POL --> HY[Hybrid + depth grasp]
    POL --> PM[Phase-mix / residual-rl]
    ACTe --> TRIAL[Trial log]
    SVe --> TRIAL
    HY --> TRIAL
    PM --> TRIAL
  end

  subgraph metrics["IV. Reported outcomes"]
    TRIAL --> SCORE[Human success score y/n]
    SCORE --> PC["pc_success"]
    SCORE --> COND["by_condition"]
    SCORE --> ART[(summary.json)]
  end
```

## Policy comparison graph

Three policy families share the same eval harness and protocol; they differ in
observation modality and contact-phase control.

```mermaid
flowchart TB
  OBS["Observations at eval<br/>wrist · overhead · base RGB · wrist depth Z16 · qpos"]

  OBS --> ACTp["ACT<br/>RGB (+ depth in model)<br/>action chunks · temporal ensemble"]
  OBS --> SVp["SmolVLA<br/>RGB + language task<br/>no depth in backbone"]
  OBS --> HYp["Hybrid<br/>SmolVLA or ACT base<br/>+ DepthGraspController near contact"]
  OBS --> PMp["Phase-mix<br/>far ACT · mid residual SAC · near depth-grasp"]

  ACTp --> OUT["Same eval protocol<br/>bag_clip_in_bowl.yaml"]
  SVp --> OUT
  HYp --> OUT
  PMp --> OUT

  OUT --> M1["Trial success bool"]
  OUT --> M2["Steps / early stop"]
  OUT --> M3["pc_success aggregate"]
```

**Hypothesis the hybrid stack tests:** language-driven visuomotor policies handle
approach and transport; metric wrist depth improves contact-phase height and
grasp reliability without feeding depth into the VLA backbone.

## Evaluation protocol graph

Default task: *Place bag clip in bowl*. Protocol:
`config/eval/bag_clip_in_bowl.yaml` (legacy: `config/eval/pen_to_keys.yaml`).

```mermaid
flowchart TD
  P[Load protocol YAML] --> GRID["Condition grid<br/>clip=left · center · right"]
  GRID --> N["n_trials_per_condition = 5"]
  N --> LOOP{For each trial}
  LOOP --> HOME[Interpolate to home qpos]
  HOME --> RESET[Human scene reset]
  RESET --> ROLL[Policy rollout ≤ timeout_s]
  ROLL --> SCORE["Operator scores y/n"]
  SCORE --> LOG["trials/NNNN/<br/>success · steps · condition_id"]
  LOG --> LOOP
  LOOP --> SUM["summary.json<br/>pc_success · by_condition"]
```

### Success criterion (fixed at eval time)

Bag clip inside the bowl, gripper clear of the clip, nothing knocked over.
Each trial is scored independently after a fresh reset, so success rates reflect
real task completion and can be compared fairly across policies and conditions.

### Example outcome structure

After `python -m so101 eval --protocol config/eval/bag_clip_in_bowl.yaml`:

```text
outputs/eval/<checkpoint>/<run_id>/
  protocol.json      # frozen protocol + checkpoint metadata
  summary.json       # pc_success, mean_milestone, milestone_hist, per_condition, trial counts
  trials/0001/
    result.json      # success, milestone, steps, early_stop
    condition.json   # condition_id
  trials/0002/
    ...
```

`summary.json` fields used in papers/reports:

- `pc_success` — overall success rate in [0, 1]
- `mean_milestone` — mean of per-trial `milestone` values in [0, 1]
- `milestone_hist` — counts per canonical milestone (`"0.0"` … `"1.0"`) across all trials
- `per_condition` — map from condition id → `{n, n_success, pc_success, mean_milestone}` (success percent 0–100)
- `n_trials` — total scored trials

Each trial’s `result.json` includes `milestone` (float). After success (`y`), scoring defaults to `1.0`; otherwise the operator enters a dashboard digit (0, 1, 3, 5, 7, 9). See `so101.milestones` for key→value mapping.

## Depth-assisted grasp outcome

Hybrid eval adds a **contact-phase sub-outcome**: whether depth-based vertical
correction reduced grasp height error before lift.

```mermaid
stateDiagram-v2
  [*] --> Approach: base policy
  Approach --> GraspAssist: depth < enter_mm
  GraspAssist --> GraspAssist: adjust shoulder_lift / elbow_flex
  GraspAssist --> Transport: depth > exit_mm OR gripper closed
  Transport --> Place: base policy
  Place --> [*]
```

Tune thresholds in `config/hybrid_grasp.yaml`. Logged trial metrics still use
the same binary task success; depth grasp is an **intervention**, not a separate
score, unless you add ablation conditions to the protocol YAML.

The learned router, the arm-only mixture, and the distillation plan are in
[learned_gate.md](learned_gate.md).

## Suggested reporting table (thesis / paper)

| Method | Observations | Contact phase | Metric |
|--------|--------------|---------------|--------|
| ACT | RGB (+ depth optional) | learned end-to-end | `pc_success`, `mean_milestone`, `by_condition` |
| ACT + HG-DAgger | RGB (+ depth); correction episodes | learned end-to-end | same; report Δ vs ACT via `compare-eval` |
| ACT + pseudo-DAgger | RGB + depth corrections | learned end-to-end | same |
| SmolVLA | RGB + language | learned end-to-end | same |
| Hybrid (SmolVLA/ACT + depth) | RGB; depth at grasp only | analytic depth controller | same |
| Residual-RL | RGB + wrist-depth features | ACT + SAC residual | same (plus `metrics.jsonl` returns) |
| Phase-mix | RGB + wrist depth | far ACT / mid residual / near grasp | same |
| Phase-mix + skill router | same 9-D depth features | arm mixture by `p_far, p_mid, p_near`; gripper stays discrete | same; see [learned gate](learned_gate.md) |
| Distilled ACT | RGB (teacher used depth) | single ACT BC on phase-mix rollouts | same; `scripts/26_distill_phase_mix.sh` |

Hold camera config, task string, and protocol YAML constant across rows.

## Bag-clip early results (incomplete; as of 28 Nov 2026)

Primary scored task: *Place bag clip in bowl* (`config/eval/bag_clip_in_bowl.yaml`),
dataset `so101_bag_clip_bowl` (**48** teleop episodes), ACT `act_so101_bag_clip_bowl_v2`.

| Report | Value |
|--------|--------|
| Teleop demos | 48 (`so101_bag_clip_bowl`) |
| Eval success demos saved | 7 (`so101_bag_clip_bowl_eval`) |
| Pseudo-DAgger episodes | 3 |
| Scored protocol trials (exploratory) | ~27 partial grids |
| Successes | ~4 (~15%) |
| Residual SAC episode logs | ~110 rows (`residual_rl_act`); returns still negative |
| Phase-mix early logs | mid-band often unused (`mid_steps=0`) — threshold/blob tuning |
| Protocol maturity | Early — many sessions lack durable `summary.json` |

Treat these numbers as **work-in-progress**, not publishable benchmarks. Paper
version **1.2** (`research/paper/main.tex`) records the same interim status.
After a full protocol run, use `summary.json` → `pc_success` and `per_condition`.

### Historical pen-to-keys (legacy)

Earlier cell task: keys into cup (`config/eval/pen_to_keys.yaml`, dataset
`so101_d405_demo`). Fixture summaries in [`assets/eval/`](../assets/eval/) drove
the committed README graphs; they are kept for illustration only.
