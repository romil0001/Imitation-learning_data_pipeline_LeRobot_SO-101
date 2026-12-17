# Reproduction guide

Hardware and software setup for the SO-101 Visuomotor Manipulation Platform.
For research framing see [`methods.md`](methods.md) and [`outcomes.md`](outcomes.md).

Official arm reference: https://huggingface.co/docs/lerobot/en/so101

## Clone

```bash
git clone git@github.com:romil0001/SO101_Visuomotor_Manipulation.git
cd SO101_Visuomotor_Manipulation
```

On the Windows sensing node, only `omen/` is required after clone.

## Machines

| Machine | Role |
|---------|------|
| **Mac** | Leader + follower USB, teleop, record/train/eval, dashboard |
| **HP Omen (Windows)** | D405 + overhead webcam → ZMQ publisher (no PyTorch) |

```text
D405 wrist + base (USB 3) ─┐
USB webcam (overhead)      ─┴→  Omen (publish_d405.py :5555)
                                    │  ZMQ_HOSTS: Ethernet first, Wi-Fi fallback
                                    ▼
                               Mac (so101, dashboard, arms)
```

Librealsense on macOS usually cannot claim the D405 — keep the D405 on the Omen.

## Safety and power

- **12V** STS3215 servos only — never 5V
- Motor ID and calibration: **one arm powered at a time**
- Teleop and record: **both** arms powered
- Train ACT on the Mac (MPS), not the 4 GB Omen

Full power table: [`checklist.md`](checklist.md).

## Motor IDs

- **Follower:** 1–6 (shoulder_pan … gripper)
- **Leader:** 7–12 (gripper=12 … shoulder_pan=7) — `patches/so_leader_ids_7_12.patch`

## Mac setup

1. `bash env/setup_env.sh`
2. Label boards/PSUs FOLLOWER vs LEADER
3. `bash scripts/01_find_port.sh` → `config/ports.env`
4. Follower only → `bash scripts/02_setup_motors_follower.sh`
5. Leader only → `bash scripts/03_setup_motors_leader.sh`
6. Calibrate → `bash scripts/04_calibrate_follower.sh` then `05_calibrate_leader.sh`
7. `config/camera.env.example` → `config/camera.env`; set `ZMQ_HOSTS` (e.g. `192.168.2.2,192.168.0.59`) and `CAMERA_NAMES=wrist,overhead,base`, `CAMERA_USE_DEPTH=true`

## Omen setup (Windows)

Full walkthrough: [`omen/README.md`](../omen/README.md).

1. Install [Miniconda](https://docs.conda.io/en/latest/miniconda.html)
2. Install [Intel RealSense SDK](https://github.com/IntelRealSense/librealsense/releases) USB drivers
3. D405 on USB 3 (wrist + base per `publish_d405.py` flags); USB webcam (overhead)
4. `omen\setup_omen.bat` — env + import verify + `--self-check`
5. Admin once: `omen\open_firewall.bat` (inbound TCP **5555**)
6. `python omen\publish_d405.py --list-webcams` — pick USB cam index (not laptop cam)
7. `omen\run_publish.bat` (XWF-1080P often `--webcam-index 2`)
8. `omen\show_lan_ip.bat` → set that IPv4 as Mac `ZMQ_HOST`

## Experiment workflow

```bash
conda activate lerobot
bash scripts/16_test_link.sh          # PASS = Omen RGB+depth reaching the Mac
bash scripts/09_dashboard.sh          # optional monitoring
bash scripts/08_record.sh             # ~50 demos
bash scripts/10_train_act.sh          # ACT → outputs/train/act_so101_bag_clip_bowl/ (chunk 100, ResNet18, depth if recorded; default 40k steps — runs may stop earlier once val plateaus)
bash scripts/11_eval_act.sh           # interactive menu: dataset, checkpoint, protocol vs timed, control mode (default act25)
bash scripts/18_dagger.sh             # HG-DAgger corrections (both arms ON)
bash scripts/19_train_dagger.sh       # fine-tune ACT on demos + corrections
bash scripts/20_rescore_compare.sh    # print re-eval + compare-eval commands (or run compare if env summaries set)
POLICY_PATH=outputs/train/act_so101_bag_clip_bowl_dagger bash scripts/11_eval_act.sh
python -m so101 compare-eval --baseline <baseline>/summary.json --candidate <dagger>/summary.json
bash scripts/13_convert_lerobot.sh    # for SmolVLA / OpenVLA (LeRobot RGB export)
bash scripts/14_train_smolvla.sh
# OpenVLA-OFT LoRA (NVIDIA CUDA only; install lerobot-policy-openvla-oft first;
# one-time: convert openvla/openvla-7b → outputs/checkpoints/openvla-7b):
# bash scripts/14_train_openvla.sh
# python -m so101 eval --policy openvla --checkpoint outputs/train/openvla_<dataset>
bash scripts/15_eval_hybrid.sh        # hybrid + config/hybrid_grasp.yaml
# residual SAC offline in MuJoCo tabletop (no USB/Omen; pip install mujoco):
YES=1 INTERACTIVE=0 bash scripts/30_residual_rl_sim.sh   # Linux headless: MUJOCO_GL=egl
```

Direct CLI equivalents:

```bash
python -m so101 algorithms          # setup routines vs learned policies
python -m so101 record --dataset so101_bag_clip_bowl --num-episodes 50
python -m so101 train --algo act --dataset so101_bag_clip_bowl --val-frac 0.2 --seed 0
python -m so101 dagger --dataset so101_bag_clip_bowl --checkpoint outputs/train/act_so101_bag_clip_bowl
python -m so101 train --algo act --dataset so101_bag_clip_bowl --corrections so101_bag_clip_bowl_dagger --init-checkpoint outputs/train/act_so101_bag_clip_bowl --steps 8000
python -m so101 eval --policy act --protocol config/eval/bag_clip_in_bowl.yaml --n-trials 5
python -m so101 eval --policy hybrid --policy-base act --grasp-config config/hybrid_grasp.yaml --protocol config/eval/bag_clip_in_bowl.yaml -y
python -m so101 residual-rl --sim --base scripted --config config/residual_rl_sim.yaml --num-episodes 5 --duration 20 -y
python -m so101 compare-eval --baseline <a>/summary.json --candidate <b>/summary.json
```

Eval artifacts: `outputs/eval/<checkpoint>/<run_id>/summary.json` when a protocol
run completes; partial runs may lack `summary.json`. Operator log append:
`outputs/session.log`. See [`eval_logs.md`](eval_logs.md).

## Cameras off the home network

Optional. Do not change the Omen publisher. Leave `omen\run_publish.bat` running and, on the Mac:

```bash
export CAMERA_RELAY_TOKEN="<long random token>"
bash scripts/16_remote_cam.sh serve --host 0.0.0.0 --port 8090 --local
```

Open the printed URL from a phone (Tailscale, or a relay on a public host). Login, then switch views and pan/zoom. Full steps: [`remote_camera.md`](remote_camera.md).
