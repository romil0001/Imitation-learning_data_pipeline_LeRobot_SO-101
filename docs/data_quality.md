# Data quality — bag-clip / SO-101

Literature-backed collection and filtering for ACT. Goal: clean, short demos
that scale toward ~100 QA-passed episodes (see [arXiv:2610.37170](https://arxiv.org/abs/2610.37170)
on SO-101: ACT ~45% @50 demos → ~93% @100).

## Do not train on

| Dataset | Why |
|---------|-----|
| `so101_bag_clip_bowl_phase_mix_distill` | Fixed 60s timeouts, high idle, fps drops — distill only after success-gating |
| `so101_bag_clip_bowl_pseudo_dagger` | Broken index (meta≠disk); prefer HG-DAgger |
| Legacy `so101_d405_demo*` / `so101_keys_in_cup` | Different task |

`python -m so101 qa` excludes `distill` and `pseudo_dagger` sources by default.

## Recording script (every episode)

1. `bash scripts/07_capture_home.sh` once per nest change; eval uses the same home.
2. Move to home; **open the jaw** (≥50°) before you press record.
3. Continuous motion: approach → grasp → place in bowl → **release**.
4. Press save **immediately** after release (target **20–35s**; avoid >40s idle).
5. Randomize clip/bowl pose; stamp a condition tag:

```bash
CONDITION=clip=left   NUM_EPISODES=100 bash scripts/08_record.sh
CONDITION=clip=center NUM_EPISODES=100 bash scripts/08_record.sh
CONDITION=clip=right  NUM_EPISODES=100 bash scripts/08_record.sh
```

Or: `python -m so101 record --condition clip=left --num-episodes 100 -y`

Rotate left / center / right (and near/far) so protocol `per_condition` is meaningful.
Aim for **≥90 hard-QA passes** before claiming a scaled ACT result.

## Idle trim + hard QA

```bash
# Report only (strict: open start, ≥1 grasp, ≥1 release, home, 15–40s)
python -m so101 qa --dataset so101_bag_clip_bowl

# Idle-trimmed corpus for training (keeps episodes that fail hard cycle QA;
# still drops distill/pseudo_dagger sources). Use while recollecting.
bash scripts/27_qa_trim.sh

# Strict QA-pass subset only (may be tiny until you re-record)
python -m so101 qa --dataset so101_bag_clip_bowl --write-filtered \
  --output-dataset so101_bag_clip_bowl_qa
```

Trim removes leading/trailing stillness and long mid-episode idle runs (openpi /
SO-101 scaling practice). Originals under `so101_bag_clip_bowl` are never mutated.

## Train → eval → HG-DAgger → Demo-SCORE

```bash
# ACT on trimmed demos
DATASET_NAME=so101_bag_clip_bowl_trimmed bash scripts/10_train_act.sh
# or
bash scripts/28_train_act_trimmed.sh

# Protocol eval (all clip=left/center/right conditions)
DATASET_NAME=so101_bag_clip_bowl_trimmed \
  POLICY_PATH=outputs/train/act_so101_bag_clip_bowl_trimmed \
  bash scripts/11_eval_act.sh

# HG-DAgger: only intervention frames are saved; reset home every trial
DATASET_NAME=so101_bag_clip_bowl_trimmed bash scripts/18_dagger.sh
DATASET_NAME=so101_bag_clip_bowl_trimmed bash scripts/19_train_dagger.sh
bash scripts/20_rescore_compare.sh

# Optional Demo-SCORE keep top demos near eval-success starts
bash scripts/29_demo_score.sh
DATASET_NAME=so101_bag_clip_bowl_trimmed_demo_score bash scripts/10_train_act.sh
```

## Papers (short)

| Idea | Reference |
|------|-----------|
| Idle lead-in → “never start” | [arXiv:2610.37170](https://arxiv.org/abs/2610.37170), openpi DROID filter |
| ~50 short clean demos / ACT | Zhao et al. ALOHA [arXiv:2304.13705](https://arxiv.org/abs/2304.13705) |
| Scale to ~100 on SO-101 | [arXiv:2610.37170](https://arxiv.org/abs/2610.37170) |
| Curate unreliable demos | Demo-SCORE [arXiv:2503.03707](https://arxiv.org/abs/2503.03707) |
| Intervention-only corrections | HG-DAgger [arXiv:1810.02890](https://arxiv.org/abs/1810.02890) |
| Random crop + color jitter | Diffusion Policy [arXiv:2303.04137](https://arxiv.org/abs/2303.04137) (already on in ACT train) |
