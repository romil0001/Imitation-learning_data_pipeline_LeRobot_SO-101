# Setup algorithms and ML algorithms

Two lists. The first is the robot cell. The second is the learned policy that
turns cameras and joint positions into a 6-joint command. Swap only the second
list when you try a new model.

```bash
python -m so101 algorithms
python -m so101 algorithms --family ml
python -m so101 algorithms --family setup
```

## Setup (cell)

These bring the arms up, collect demonstrations, move home, and score trials.
They do not learn a mapping from images to actions.

| Name | What it does | Run |
|------|----------------|-----|
| `find-port` | USB ports → `config/ports.env` | `bash scripts/01_find_port.sh` |
| `setup-motors-follower` | Follower IDs 1–6 | `bash scripts/02_setup_motors_follower.sh` |
| `setup-motors-leader` | Leader IDs 7–12 | `bash scripts/03_setup_motors_leader.sh` |
| `calibrate-follower` | Follower joint ranges | `bash scripts/04_calibrate_follower.sh` |
| `calibrate-leader` | Leader joint ranges | `bash scripts/05_calibrate_leader.sh` |
| `find-cameras` | Camera list for `config/camera.env` | `bash scripts/07_find_cameras.sh` |
| `omen-publish` | Wrist RGB + depth and overhead JPEG over ZMQ | `python omen/publish_d405.py` |
| `teleoperate` | Leader drives follower, no logging | `bash scripts/06_teleoperate.sh` |
| `record` | Demos → `data/datasets/<name>/` | `python -m so101 record` |
| `dagger` | Policy rollout + human corrections only | `bash scripts/18_dagger.sh` |
| `pseudo-dagger` | Policy + wrist-depth auto-corrections (no leader) | `bash scripts/22_pseudo_dagger.sh` |
| `replay` | Open-loop `action.npy` | `python -m so101 replay` |
| `home` | Joint-space move to the mean demo start | used by eval |
| `depth-grasp` | Wrist-depth override near contact | `config/hybrid_grasp.yaml` |
| `hybrid` | Any ML policy, plus depth-grasp at contact | `--policy hybrid --policy-base <ml>` |
| `protocol` | Conditions × trials, binary y/n | `--protocol config/eval/bag_clip_in_bowl.yaml` |
| `convert` | LeRobot export (RGB only) for SmolVLA | `python -m so101 convert` |

**Eval launcher (`bash scripts/11_eval_act.sh`, `15_eval_hybrid.sh`, …):** numbered
menu over datasets with `data/datasets/<name>/meta.json` (not free-text), train runs
under `outputs/train/`, protocol vs timed eval, and **control mode**:

| Mode | Open-loop steps | Notes |
|------|-----------------|--------|
| `reactive` | 1 | Clears temporal ensemble; replan every step (twitchy) |
| `act5` | 5 | Keeps ensemble when checkpoint has `ensemble_temp` |
| `act25` (default) | 25 | Keeps ensemble + low-pass α=0.3 (`act25.yaml`) |
| `act200` | up to 200 | Same smooth ensemble path + low-pass |

`hybrid` is setup: the grasp law is analytic. The base you name with
`--policy-base` is the ML algorithm.

## ML (learned policies)

Each policy implements the same call the eval loop already makes:

```text
policy.reset()
action = policy.select_action(images, state, depth_u16=depth)  # float32 [6]
```

| | `images` | `state` / `action` | `depth_u16` |
|--|----------|--------------------|-------------|
| Shape | uint8 H×W×3, or a list in `camera.env` order (typically wrist, overhead, base) | float32 `[6]` | uint16 millimeters, or `None` |
| Order | — | `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper` | Set `cfg.use_depth = True` to receive frames |

Units match `state.npy` and `action.npy`.

| Name | Train | Eval on the follower |
|------|--------|----------------------|
| `act` | `python -m so101 train --algo act` | `python -m so101 eval --policy act` |
| `act-jax` | `python -m so101 train --algo act-jax` | `python -m so101 eval --policy act` (checkpoint `config.json` selects Flax) |
| `smolvla` | `bash scripts/13_convert_lerobot.sh` then `bash scripts/14_train_smolvla.sh` | `python -m so101 eval --policy smolvla` |
| `openvla` | `bash scripts/13_convert_lerobot.sh` then `bash scripts/14_train_openvla.sh` (**CUDA only**) | `python -m so101 eval --policy openvla` |
| `gemini` | use SmolVLA | `export GEMINI_API_KEY=...` then `python -m so101 eval --policy gemini --policy-base smolvla` (or `bash scripts/17_eval_gemini.sh`) |
| `gemini-skills` | n/a | `export GEMINI_API_KEY=...` then `python -m so101 eval --policy gemini-skills` (or `bash scripts/17_eval_gemini_skills.sh`) |

`--backend jax` on `--algo act` is the same trainer as `--algo act-jax`.
SmolVLA training stays in `lerobot-train`; `python -m so101 train --algo smolvla`
prints that command and stops.

OpenVLA uses the same LeRobot convert as SmolVLA, then fine-tunes
**OpenVLA-OFT** via `lerobot-train` + LoRA (`scripts/14_train_openvla.sh`).
**CUDA is strongly preferred** (7B LoRA); Mac MPS is allowed at `batch_size=1`
but often OOMs or is extremely slow. Install the plugin in the `lerobot` env:

```bash
git clone --depth 1 https://github.com/tc-huang/lerobot-policy-openvla-oft.git third_party/lerobot-policy-openvla-oft
conda run -n lerobot pip install -e third_party/lerobot-policy-openvla-oft
```

Convert the base once (~15 GB download + ~15 GB converted weights; need ~30 GB free):

```bash
conda run -n lerobot python -m lerobot_policy_openvla_oft.convert_checkpoint --base \
  --repo-id openvla/openvla-7b --output-dir outputs/checkpoints/openvla-7b
```

Then `bash scripts/14_train_openvla.sh`. `python -m so101 train --algo openvla`
prints that train command and does not launch training itself.

`gemini` is a free-tier Google AI Studio high-level planner: it periodically sets
SmolVLA’s language `task` from camera frames (`config/gemini_hl.yaml`). Joints
still come from the local SmolVLA checkpoint. Install `google-genai` and `pillow`
in the LeRobot conda env. Never commit `GEMINI_API_KEY` (use env or a gitignored `.env`).

`gemini-skills` does **not** route motion through SmolVLA. Gemini returns a discrete
skill (`MOVE_LEFT`, `GRASP`, `LIFT`, `PLACE`, …); a joint-space executor applies
deltas / depth-grasp / place pose (`config/gemini_skills.yaml`, `config/place_qpos.yaml`).

Wrap a learned policy with the contact override:

```bash
python -m so101 eval --policy hybrid --policy-base act \
  --grasp-config config/hybrid_grasp.yaml \
  --protocol config/eval/bag_clip_in_bowl.yaml
```

`--policy-base` accepts any registered ML name, including one you added.

## Add a policy

1. Copy `so101/algorithms/plugins/_template.py` to `so101/algorithms/plugins/<name>.py`.
   The leading underscore is what keeps the template off the robot.
2. Implement `select_action`. The template holds the current pose so you can
   check the wiring before the model is ready.
3. Load weights from `ctx.checkpoint` inside `_load`.
4. Uncomment `register(...)`. Import it from `so101.algorithms.registry`.
5. `python -m so101 algorithms` should list the new name under **ML**.
6. `python -m so101 eval --policy <name> --checkpoint <dir>`.

Optional: set `train=` to a function of `TrainContext` and run
`python -m so101 train --algo <name>`. Leave `train` unset to print a custom
train command instead.

Files you do not edit: `so101/eval.py`, `so101/hardware.py`, `so101/record.py`,
`so101/depth_grasp.py`. The eval loop, dataset, and depth-grasp override stay
on the setup side of the split.
