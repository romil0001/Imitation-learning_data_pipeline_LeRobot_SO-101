# OpenVLA train + eval via LeRobot OpenVLA-OFT (design)

Approved approach **1**: mirror the existing SmolVLA path (convert → `lerobot-train` script → eval wrap).

## Goals

- End-to-end **train + eval** for OpenVLA on SO-101 demos.
- Use the **LeRobot OpenVLA-OFT plugin** (`lerobot-train` + LoRA), reusing the existing LeRobot convert path.
- **Train is CUDA-only** (fail fast on Mac/MPS/CPU). Mac may run convert and eval wiring.
- Keep the same policy contract as ACT/SmolVLA so hybrid grasp and the eval loop stay unchanged.

## Non-goals

- Official OpenVLA-OFT RLDS / `vla-scripts/finetune.py` pipeline.
- Classic discrete-token OpenVLA fine-tune (pre-OFT).
- Remote SSH / cluster launcher from the Mac.
- Training OpenVLA inside the in-process ACT trainer.
- Changing ACT training, dataset schema, or depth-grasp math.

## Decisions

| Topic | Choice |
|-------|--------|
| Scope | Train + eval end-to-end |
| Stack | LeRobot OpenVLA-OFT plugin (not official RLDS OFT) |
| Hardware | CUDA required for train; Mac OK for convert + eval harness |
| Integration style | Mirror SmolVLA (bash train script; `train=None` prints command) |
| Depth | Dropped at LeRobot convert; optional hybrid override at eval |

## Architecture

```text
SO101 demos (data/datasets/<name>/)
        │
        ▼  reuse existing convert (Mac OK)
data/lerobot/<name>/
        │
        ▼  CUDA only — scripts/14_train_openvla.sh
lerobot-train + openvla_oft plugin (LoRA from openvla/openvla-7b)
        │
        ▼
outputs/train/openvla_<name>/checkpoints/*/pretrained_model
        │
        ▼  Mac or CUDA — eval wrap
python -m so101 eval --policy openvla [--task "..."]
        │
        optional
python -m so101 eval --policy hybrid --policy-base openvla
```

- Train stays outside the in-process ACT trainer (same idea as SmolVLA).
- `python -m so101 train --algo openvla` prints the CUDA train command and exits (does not run training on Mac).
- Depth stays out of the LeRobot export; hybrid grasp can still override at contact.

## Components

| Piece | Role |
|--------|------|
| `scripts/14_train_openvla.sh` | Fine-tune via `lerobot-train` + OpenVLA-OFT plugin; **exit non-zero if device ≠ cuda**; env knobs mirror SmolVLA (`DATASET_NAME`, `STEPS`, `BATCH_SIZE`, `BASE_POLICY`, `OUTPUT_DIR`, camera `RENAME_MAP`) |
| `so101/models/openvla_wrap.py` | `OpenVLAPolicyWrap` with same `reset` / `select_action(images, state, …)` contract as SmolVLA/ACT |
| `so101/algorithms/loaders.py` | `load_openvla` + checkpoint resolve under `outputs/train/openvla_*` (reject ACT/SmolVLA dirs) |
| `so101/algorithms/catalog.py` | Register ML algo `openvla` (`train=None`, document convert + train script) |
| `so101/cli.py` / eval / dashboard | Allow `--policy openvla` and `--policy-base openvla` for hybrid |
| Docs (`docs/algorithms.md`, short env note) | Install plugin in lerobot env; CUDA required for train; Mac OK for convert/eval |

Eval UX: extend existing eval prompt scripts (`scripts/_eval_prompt.sh`, hybrid/eval menus, dashboard `POLICIES`) so `openvla` appears alongside `smolvla`. Do **not** add a new numbered `15_eval_openvla.sh` (slot `15` is already hybrid).

## Data flow

1. Record/QA demos as today → `data/datasets/<name>/`.
2. `bash scripts/13_convert_lerobot.sh` → RGB + language LeRobot dataset (depth dropped).
3. On a CUDA machine: install the OpenVLA-OFT LeRobot plugin once in the `lerobot` conda env → `bash scripts/14_train_openvla.sh`.
4. Checkpoints land in `outputs/train/openvla_<name>/checkpoints/*/pretrained_model`.
5. Eval loads via `OpenVLAPolicyWrap`; cameras mapped like SmolVLA (`wrist`/`overhead` → policy image keys); `--task` sets the language instruction.

### Train script behavior (CUDA gate)

- Detect device the same way as `14_train_smolvla.sh`.
- If device is not `cuda`, print a short message that OpenVLA fine-tuning requires NVIDIA CUDA and exit `1`.
- Require converted dataset at `data/lerobot/$DATASET_NAME` (same missing-dataset hint as SmolVLA).
- Refuse to start if `OUTPUT_DIR` is non-empty (point user at a new folder or resume path).
- Default base policy path: `BASE_POLICY` env, defaulting to a local converted OpenVLA-7B LeRobot checkpoint (plugin requires a one-time `convert_checkpoint --base` from `openvla/openvla-7b` into e.g. `outputs/checkpoints/openvla-7b`). Document that conversion in `docs/algorithms.md` / reproduction notes; the train script errors if `BASE_POLICY` is missing.
- Default LoRA/PEFT: `--peft.method_type=LORA --peft.r=32` (override via env if needed).
- `push_to_hub=false`, wandb off by default (match SmolVLA lab defaults).
- Plugin package: document install of the LeRobot OpenVLA-OFT policy plugin into the existing `lerobot` conda env (pin the repo/extra used at implementation time).

### Eval / load behavior

- Resolve checkpoint dirs analogous to SmolVLA (`pretrained_model`, `checkpoints/last`, highest numeric step).
- Identify OpenVLA checkpoints by config `type == "openvla_oft"` (adjust only if the installed plugin uses a different type string) — never accept ACT or SmolVLA run dirs.
- `select_action` returns float32 `[6]` in SO101 joint order.
- Mac eval is supported when the lerobot env has the plugin and weights; missing deps fail with an install hint.

## Errors

| Condition | Behavior |
|-----------|----------|
| Train on non-CUDA | Exit 1 with CUDA-required message |
| Missing LeRobot dataset | Exit 1; hint `13_convert_lerobot.sh` |
| Missing `lerobot-train` or OpenVLA-OFT plugin | Exit 1 with install hint |
| Non-empty output dir | Exit 1; suggest new `OUTPUT_DIR` or resume |
| Checkpoint not OpenVLA-OFT | `FileNotFoundError` / clear message; hint convert+train |
| Eval without plugin/torch stack | Fail with install hint (no silent fake policy) |

## Tests

- Unit: checkpoint resolve/normalize (tmp dirs with fake `config.json` `type`).
- Unit: wrap `select_action` with a mock policy (no 7B download in CI).
- CLI/catalog: `openvla` listed under ML; `train --algo openvla` surfaces the documented train command path.
- No full GPU fine-tune in CI.

## Operator commands (target UX)

```bash
# Mac or CUDA
bash scripts/13_convert_lerobot.sh

# CUDA machine only
bash scripts/14_train_openvla.sh

# Mac or CUDA (weights + plugin installed)
python -m so101 eval --policy openvla --checkpoint outputs/train/openvla_<name> \
  --task "Place bag clip in bowl"

python -m so101 eval --policy hybrid --policy-base openvla \
  --grasp-config config/hybrid_grasp.yaml \
  --protocol config/eval/bag_clip_in_bowl.yaml
```

```bash
python -m so101 algorithms --family ml   # lists openvla
python -m so101 train --algo openvla     # prints CUDA train instructions; does not train on Mac
```

## Docs touchpoints

- `docs/algorithms.md` — add `openvla` row (train script + eval).
- Short note in reproduction/setup docs: plugin install + CUDA requirement.
- Do not claim Mac can fine-tune OpenVLA-7B.

## Implementation order (for the plan)

1. Catalog + CLI registration stubs (`openvla` visible; train prints command).
2. `scripts/14_train_openvla.sh` with CUDA gate (smoke-testable without GPU via device check).
3. Checkpoint resolve + `OpenVLAPolicyWrap` + `load_openvla`.
4. Eval / dashboard / hybrid `--policy-base openvla`.
5. Docs + unit tests.
