# OpenVLA LeRobot Train + Eval Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add OpenVLA train+eval to SO-101 by mirroring SmolVLA: reuse LeRobot convert, CUDA-only `lerobot-train` + OpenVLA-OFT plugin, and an eval wrap with the same `select_action` contract.

**Architecture:** Register ML algo `openvla` with `train=None` (prints convert+train scripts). New bash train script fails fast without CUDA. Checkpoint resolve looks for `type: openvla_oft`. `OpenVLAPolicyWrap` adapts LeRobot OpenVLA-OFT inference to numpy images/state → float32 `[6]`. Eval/dashboard/hybrid accept `--policy openvla` / `--policy-base openvla`.

**Tech Stack:** Python 3, existing LeRobot conda env, `lerobot-train`, OpenVLA-OFT LeRobot policy plugin (`openvla_oft`), PEFT LoRA, pytest.

**Spec:** `docs/superpowers/specs/2026-12-10-openvla-train-design.md`

## Global Constraints

- Train is **CUDA-only**; Mac/MPS/CPU must exit `1` from the train script with a clear message.
- Reuse existing `so101 convert` / `scripts/13_convert_lerobot.sh` (no RLDS path).
- `python -m so101 train --algo openvla` must **not** launch training; it raises/prints via `train=None` like SmolVLA.
- Policy contract: `reset()` + `select_action(images, state, depth_u16=...) -> float32[6]` in SO101 joint order.
- Checkpoint identity: config.json `"type": "openvla_oft"` (never accept ACT or SmolVLA dirs).
- Depth stays out of LeRobot export; hybrid grasp remains optional at eval.
- No 7B download or GPU fine-tune in CI; tests use mocks/fake config.json.
- Do not add `scripts/15_eval_openvla.sh` (slot 15 is hybrid); extend `_eval_prompt.sh` / dashboard lists instead.

## File map

| File | Responsibility |
|------|----------------|
| `scripts/14_train_openvla.sh` | CUDA-gated OpenVLA-OFT LoRA fine-tune via `lerobot-train` |
| `so101/models/openvla_wrap.py` | Numpy ↔ OpenVLA-OFT LeRobot policy wrap |
| `so101/algorithms/loaders.py` | `_is_openvla_*`, resolve, `load_openvla` |
| `so101/algorithms/catalog.py` | Register `openvla` ML algo |
| `so101/cli.py` | Eval help text; no special train hook beyond registry |
| `dashboard/eval_launch.py` | `POLICIES` / `POLICY_BASES` include `openvla` |
| `scripts/_eval_prompt.sh` | Detect openvla checkpoints; menus; default paths |
| `docs/algorithms.md`, `docs/reproduction.md` | Operator docs + plugin/CUDA notes |
| `tests/test_openvla_checkpoint_resolve.py` | Resolve/normalize unit tests |
| `tests/test_openvla_wrap.py` | Stubbed `select_action` |
| `tests/test_algorithms.py` | Assert `openvla` in ML catalog; `train is None` |

---

### Task 1: Catalog registration for `openvla`

**Files:**
- Modify: `so101/algorithms/catalog.py`
- Modify: `so101/algorithms/loaders.py` (stub `load_openvla` that raises until Task 3, or forward-declare)
- Modify: `tests/test_algorithms.py`
- Test: `tests/test_algorithms.py`

**Interfaces:**
- Consumes: `Algorithm`, `load_smolvla` pattern
- Produces: catalog entry `name="openvla"`, `family="ml"`, `load=load_openvla`, `train=None`

- [ ] **Step 1: Write the failing catalog assertion**

In `tests/test_algorithms.py`, inside `test_catalog_splits_setup_and_ml`, add `"openvla"` to the ML name loop and:

```python
assert get("openvla").train is None
assert get("openvla").load is not None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_algorithms.py::test_catalog_splits_setup_and_ml -v`  
Expected: FAIL (`openvla` not in ml / Unknown algorithm)

- [ ] **Step 3: Register `openvla` in catalog**

In `so101/algorithms/loaders.py`, add a temporary stub if needed:

```python
def load_openvla(ctx: LoadContext) -> Any:
    raise NotImplementedError(
        "OpenVLA loader not implemented yet. "
        "Convert + train: bash scripts/13_convert_lerobot.sh && bash scripts/14_train_openvla.sh"
    )
```

In `so101/algorithms/catalog.py`, import `load_openvla` and insert after the `smolvla` entry:

```python
Algorithm(
    name="openvla",
    family="ml",
    summary=(
        "OpenVLA-OFT (LeRobot plugin) language-conditioned VLA. "
        "Fine-tune is CUDA-only; wrist depth is not a model input."
    ),
    run=(
        "train: bash scripts/13_convert_lerobot.sh && bash scripts/14_train_openvla.sh  # CUDA required\n"
        'eval:  python -m so101 eval --policy openvla --task "Place bag clip in bowl"'
    ),
    module="so101.models.openvla_wrap",
    load=load_openvla,
    train=None,
),
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_algorithms.py::test_catalog_splits_setup_and_ml -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add so101/algorithms/catalog.py so101/algorithms/loaders.py tests/test_algorithms.py
git commit -m "feat: register openvla ML algorithm in catalog"
```

---

### Task 2: CUDA-gated train script

**Files:**
- Create: `scripts/14_train_openvla.sh`
- Modify: `docs/algorithms.md` (train row can wait until Task 5 if preferred; include CUDA note here or Task 5)
- Test: shell smoke via bash device gate (no GPU required)

**Interfaces:**
- Consumes: `scripts/_common.sh` (`require_conda_lerobot`, `detect_torch_device`, `run_logged`, `confirm_continue`)
- Produces: operator entrypoint that only proceeds when `DEVICE=cuda`

- [ ] **Step 1: Create `scripts/14_train_openvla.sh`**

Mirror `scripts/14_train_smolvla.sh` with these differences:

```bash
#!/usr/bin/env bash
# Fine-tune OpenVLA-OFT on the converted LeRobot dataset via lerobot-train + PEFT LoRA.
# Requires NVIDIA CUDA. Mac MPS/CPU are unsupported for this 7B fine-tune.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/_common.sh
source "$ROOT/scripts/_common.sh"
require_conda_lerobot

DATASET_NAME="${DATASET_NAME:-so101_bag_clip_bowl}"
LEROBOT_ROOT="${LEROBOT_ROOT:-$ROOT/data/lerobot/$DATASET_NAME}"
REPO_ID="${REPO_ID:-local/$DATASET_NAME}"
JOB_NAME="${JOB_NAME:-openvla_${DATASET_NAME}}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/train/$JOB_NAME}"
STEPS="${STEPS:-20000}"
BATCH_SIZE="${BATCH_SIZE:-}"
# Local converted OpenVLA-7B LeRobot checkpoint (plugin convert_checkpoint --base).
BASE_POLICY="${BASE_POLICY:-$ROOT/outputs/checkpoints/openvla-7b}"
DEVICE="${DEVICE:-$(detect_torch_device)}"
PEFT_R="${PEFT_R:-32}"

if [[ "$DEVICE" != "cuda" ]]; then
  echo "OpenVLA fine-tuning requires NVIDIA CUDA (got device=$DEVICE)." >&2
  echo "Convert on Mac if needed: bash scripts/13_convert_lerobot.sh" >&2
  echo "Then run this script on a CUDA machine." >&2
  exit 1
fi

if [[ ! -d "$LEROBOT_ROOT/meta" ]]; then
  echo "Missing converted dataset at $LEROBOT_ROOT" >&2
  echo "Run first: bash scripts/13_convert_lerobot.sh" >&2
  exit 1
fi

if [[ ! -d "$BASE_POLICY" && ! -f "$BASE_POLICY/config.json" ]]; then
  echo "Missing OpenVLA base policy at BASE_POLICY=$BASE_POLICY" >&2
  echo "Install the LeRobot OpenVLA-OFT plugin, then convert once, e.g.:" >&2
  echo "  python -m lerobot_policy_openvla_oft.convert_checkpoint --base \\" >&2
  echo "    --repo-id openvla/openvla-7b --output-dir $ROOT/outputs/checkpoints/openvla-7b" >&2
  exit 1
fi

BATCH_SIZE="${BATCH_SIZE:-8}"

# … same non-empty OUTPUT_DIR guard as SmolVLA …
# … same camera RENAME_MAP / EMPTY_CAMERAS block as SmolVLA …
# Resolve lerobot-train like 14_train_smolvla.sh

run_logged train_openvla "$LERO_TRAIN" \
  --policy.path="$BASE_POLICY" \
  --dataset.repo_id="$REPO_ID" \
  --dataset.root="$LEROBOT_ROOT" \
  --batch_size="$BATCH_SIZE" \
  --steps="$STEPS" \
  --output_dir="$OUTPUT_DIR" \
  --job_name="$JOB_NAME" \
  --policy.device="$DEVICE" \
  --policy.push_to_hub=false \
  --peft.method_type=LORA \
  --peft.r="$PEFT_R" \
  --policy.empty_cameras="$EMPTY_CAMERAS" \
  --rename_map="$RENAME_MAP" \
  --wandb.enable=false \
  --num_workers=0 \
  --save_freq="${SAVE_FREQ:-5000}"
```

Make executable: `chmod +x scripts/14_train_openvla.sh`

- [ ] **Step 2: Smoke-test CUDA gate on Mac**

Run: `DEVICE=mps bash scripts/14_train_openvla.sh`  
Expected: exit 1, message contains `requires NVIDIA CUDA`

Run: `DEVICE=cpu YES=1 bash scripts/14_train_openvla.sh` (if script uses confirm)  
Expected: exit 1 before confirm, or after missing dataset — still must hit CUDA check first.

- [ ] **Step 3: Commit**

```bash
git add scripts/14_train_openvla.sh
git commit -m "feat: add CUDA-only OpenVLA LoRA train script"
```

---

### Task 3: Checkpoint resolve + `load_openvla`

**Files:**
- Modify: `so101/algorithms/loaders.py`
- Create: `tests/test_openvla_checkpoint_resolve.py`

**Interfaces:**
- Consumes: `LoadContext`, `Path`
- Produces:
  - `_is_openvla_pretrained_dir(path: Path) -> bool`  # config type == openvla_oft
  - `_normalize_openvla_checkpoint(path: Path) -> Path | None`
  - `_resolve_openvla_checkpoint(root: Path, checkpoint: str, dataset_name: str) -> Path`
  - `load_openvla(ctx: LoadContext) -> Any`  # returns `OpenVLAPolicyWrap` (Task 4)

- [ ] **Step 1: Write failing resolve tests**

```python
# tests/test_openvla_checkpoint_resolve.py
"""OpenVLA-OFT checkpoint path resolution (reject ACT / SmolVLA)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from so101.algorithms.loaders import (
    _normalize_openvla_checkpoint,
    _resolve_openvla_checkpoint,
)


def test_normalize_rejects_act_and_smolvla(tmp_path: Path) -> None:
    act = tmp_path / "act_run"
    act.mkdir()
    (act / "config.json").write_text(json.dumps({"n_joints": 6}))
    assert _normalize_openvla_checkpoint(act) is None

    smol = tmp_path / "smol"
    smol.mkdir()
    (smol / "config.json").write_text(json.dumps({"type": "smolvla"}))
    assert _normalize_openvla_checkpoint(smol) is None


def test_normalize_accepts_openvla_oft(tmp_path: Path) -> None:
    d = tmp_path / "pretrained_model"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"type": "openvla_oft"}))
    assert _normalize_openvla_checkpoint(d) == d


def test_normalize_train_run_last(tmp_path: Path) -> None:
    nested = tmp_path / "openvla_job" / "checkpoints" / "last" / "pretrained_model"
    nested.mkdir(parents=True)
    (nested / "config.json").write_text(json.dumps({"type": "openvla_oft"}))
    assert _normalize_openvla_checkpoint(tmp_path / "openvla_job") == nested.resolve()


def test_resolve_errors_on_smolvla_path(tmp_path: Path) -> None:
    smol = tmp_path / "smolvla_x"
    smol.mkdir()
    (smol / "config.json").write_text(json.dumps({"type": "smolvla"}))
    with pytest.raises(FileNotFoundError, match="not an OpenVLA"):
        _resolve_openvla_checkpoint(tmp_path, str(smol), "so101_bag_clip_bowl")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_openvla_checkpoint_resolve.py -v`  
Expected: FAIL (import / attributes missing)

- [ ] **Step 3: Implement resolve helpers + `load_openvla`**

Copy the SmolVLA helpers in `loaders.py`, renaming to openvla and checking `type == "openvla_oft"`. Default candidates:

- `outputs/train/openvla_{dataset_name}_v2`
- `outputs/train/openvla_{dataset_name}`
- nested `checkpoints/last/pretrained_model`

Error text must mention:

`bash scripts/13_convert_lerobot.sh && bash scripts/14_train_openvla.sh`

`load_openvla`:

```python
def load_openvla(ctx: LoadContext) -> Any:
    from so101.models.openvla_wrap import OpenVLAPolicyWrap

    ckpt = _resolve_openvla_checkpoint(ctx.root, ctx.checkpoint, ctx.dataset_name)
    return OpenVLAPolicyWrap.load(
        ckpt,
        device=ctx.device,
        task=ctx.task,
        camera_names=ctx.camera_names,
        image_height=ctx.image_height,
        image_width=ctx.image_width,
    )
```

(If `openvla_wrap` is not yet created, Task 4 immediately follows in the same session; do not leave `load_openvla` calling a missing module across commits — implement Task 4 before committing this task, or commit Tasks 3+4 together.)

- [ ] **Step 4: Run resolve tests**

Run: `pytest tests/test_openvla_checkpoint_resolve.py -v`  
Expected: PASS

- [ ] **Step 5: Commit** (after Task 4 wrap exists, or combined commit with Task 4)

```bash
git add so101/algorithms/loaders.py tests/test_openvla_checkpoint_resolve.py
git commit -m "feat: resolve OpenVLA-OFT checkpoints for eval load"
```

---

### Task 4: `OpenVLAPolicyWrap`

**Files:**
- Create: `so101/models/openvla_wrap.py`
- Create: `tests/test_openvla_wrap.py`

**Interfaces:**
- Consumes: LeRobot OpenVLA-OFT policy class from plugin (import with clear error if missing)
- Produces:
  - `OpenVLAWrapConfig` dataclass (same fields as `SmolVLAWrapConfig`)
  - `OpenVLAPolicyWrap.load(...) -> OpenVLAPolicyWrap`
  - `reset() -> None`
  - `select_action(image_rgb, state, depth_u16=None) -> np.ndarray` shape `(6,)` float32

- [ ] **Step 1: Write failing wrap test with stub policy**

```python
# tests/test_openvla_wrap.py
"""OpenVLA wrap unit test with a stubbed policy (no Hub download)."""

from __future__ import annotations

import numpy as np
import torch

from so101.dataset.schema import JOINT_NAMES
from so101.models.openvla_wrap import OpenVLAPolicyWrap, OpenVLAWrapConfig


class _StubPolicy:
    def __init__(self) -> None:
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def select_action(self, batch):
        return torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])


def test_openvla_wrap_select_action_numpy() -> None:
    from lerobot.utils.feature_utils import hw_to_dataset_features

    joint = {f"{n}.pos": float for n in JOINT_NAMES}
    obs = dict(joint)
    obs["wrist"] = (24, 32, 3)
    obs["overhead"] = (24, 32, 3)
    ds_features = {
        **hw_to_dataset_features(joint, "action"),
        **hw_to_dataset_features(obs, "observation"),
    }

    def identity(x):
        return x

    wrap = OpenVLAPolicyWrap(
        _StubPolicy(),
        identity,
        identity,
        ds_features,
        device="cpu",
        cfg=OpenVLAWrapConfig(
            camera_names=("wrist", "overhead"),
            policy_camera_names=("wrist", "overhead"),
            image_height=24,
            image_width=32,
        ),
    )
    wrap.reset()
    imgs = [np.zeros((24, 32, 3), dtype=np.uint8), np.zeros((24, 32, 3), dtype=np.uint8)]
    out = wrap.select_action(imgs, np.zeros(6, dtype=np.float32))
    assert out.shape == (6,)
    np.testing.assert_allclose(out, [1, 2, 3, 4, 5, 6])
    assert wrap.cfg.use_depth is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_openvla_wrap.py -v`  
Expected: FAIL (module missing)

- [ ] **Step 3: Implement `so101/models/openvla_wrap.py`**

Copy `so101/models/smolvla_wrap.py` structure. Differences in `load()`:

```python
@classmethod
def load(cls, checkpoint, *, device=None, task="Place bag clip in bowl",
         camera_names=("wrist", "overhead"), policy_camera_names=None,
         image_height=480, image_width=640) -> OpenVLAPolicyWrap:
    from lerobot.policies import make_pre_post_processors
    from lerobot.utils.feature_utils import hw_to_dataset_features
    from so101.train import detect_device

    try:
        # Plugin entry — adjust import if installed package differs.
        from lerobot_policy_openvla_oft.policy import OpenVLAOFTPolicy
    except ImportError as exc:
        raise ImportError(
            "OpenVLA-OFT LeRobot plugin is not installed in this environment. "
            "Install lerobot-policy-openvla-oft (or the lab-pinned plugin) into the "
            "lerobot conda env, then retry eval."
        ) from exc

    device = device or detect_device()
    path = str(checkpoint)
    model = OpenVLAOFTPolicy.from_pretrained(path)
    # … same camera key discovery, rename_map, preprocess, ds_features as SmolVLA …
```

`select_action` should match SmolVLA: `build_inference_frame` → preprocess → `policy.select_action` → postprocess → `make_robot_action` → joint vector. Ignore `depth_u16`.

If the plugin’s public class name differs at implementation time, use the working import and document the exact import path in `docs/algorithms.md`.

- [ ] **Step 4: Run wrap + resolve + catalog tests**

Run: `pytest tests/test_openvla_wrap.py tests/test_openvla_checkpoint_resolve.py tests/test_algorithms.py::test_catalog_splits_setup_and_ml -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add so101/models/openvla_wrap.py so101/algorithms/loaders.py \
  tests/test_openvla_wrap.py tests/test_openvla_checkpoint_resolve.py
git commit -m "feat: add OpenVLA-OFT eval wrap and checkpoint loader"
```

---

### Task 5: Eval UX, hybrid base, docs

**Files:**
- Modify: `dashboard/eval_launch.py` (`POLICIES`, `POLICY_BASES`)
- Modify: `scripts/_eval_prompt.sh` (detect `openvla_oft`, menus, default `openvla_${DATASET_NAME}` paths)
- Modify: `so101/cli.py` only if policy choices are hard-coded for dagger/eval help (eval uses registry `runnable_names()` — verify; dagger choices may stay act/smolvla/hybrid)
- Modify: `docs/algorithms.md`
- Modify: `docs/reproduction.md` (short CUDA + plugin note)
- Modify: `so101/algorithms/loaders.py` `load_hybrid` path already uses `get(policy_base).load` — confirm `openvla` works as `--policy-base` with no extra code

**Interfaces:**
- Consumes: registered `openvla` load
- Produces: operators can select OpenVLA in dashboard/scripts; docs list train/eval commands

- [ ] **Step 1: Extend dashboard lists**

```python
POLICIES = (..., "openvla", ...)  # keep existing order; insert after smolvla
POLICY_BASES = ("smolvla", "openvla", "act", "act-jax")
```

- [ ] **Step 2: Extend `_eval_prompt.sh`**

Add `_eval_is_openvla_pretrained` grepping `"type"[[:space:]]*:[[:space:]]*"openvla_oft"`.  
Extend `_eval_run_kind` / `_eval_run_matches_policy` like SmolVLA.  
Add `openvla` to policies array; add to bases array.  
Default path: `outputs/train/openvla_${DATASET_NAME}_v2` then `openvla_${DATASET_NAME}`.

- [ ] **Step 3: Update docs**

In `docs/algorithms.md` ML table add:

| `openvla` | `bash scripts/13_convert_lerobot.sh` then `bash scripts/14_train_openvla.sh` (CUDA) | `python -m so101 eval --policy openvla` |

Note: plugin install + one-time base convert; Mac convert/eval only.

In `docs/reproduction.md` add a short OpenVLA bullet under SmolVLA convert/train.

- [ ] **Step 4: Smoke CLI**

Run: `python -m so101 algorithms --family ml`  
Expected: lists `openvla`

Run: `python -m so101 train --algo openvla --dataset so101_bag_clip_bowl`  
Expected: RuntimeError / message containing `14_train_openvla.sh` (train=None path)

- [ ] **Step 5: Commit**

```bash
git add dashboard/eval_launch.py scripts/_eval_prompt.sh docs/algorithms.md docs/reproduction.md
git commit -m "feat: wire OpenVLA into eval menus and docs"
```

---

## Spec coverage checklist

| Spec requirement | Task |
|------------------|------|
| Reuse LeRobot convert | Task 2 (script assumes convert); docs Task 5 |
| `14_train_openvla.sh` CUDA gate | Task 2 |
| LoRA PEFT flags + BASE_POLICY | Task 2 |
| Catalog `openvla`, `train=None` | Task 1 |
| `openvla_wrap` + select_action | Task 4 |
| Checkpoint resolve `openvla_oft` | Task 3 |
| Eval/dashboard/hybrid base | Task 5 |
| Docs CUDA/plugin | Task 5 |
| Unit tests, no GPU FT in CI | Tasks 1, 3, 4 |
| No new `15_eval_openvla.sh` | Task 5 uses `_eval_prompt.sh` |

## Plan self-review

- No TBD/placeholder steps; plugin import path may need a one-line adjust at Task 4 if package name differs — documented in Task 4 Step 3.
- Types: `load_openvla(ctx) -> OpenVLAPolicyWrap`; resolve returns `Path`.
- Tasks 3+4 should land together if `load_openvla` imports the wrap.
