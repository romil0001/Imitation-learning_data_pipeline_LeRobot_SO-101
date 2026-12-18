# SO-101 Commands Reference

Complete command reference for all shell/Python scripts in [`scripts/`](../scripts/) and all CLI modules in [`so101`](../so101/cli.py).

---

## 1. Hardware Setup & Calibration (`scripts/`)

| Purpose | Command |
|---|---|
| Find USB serial ports | `bash scripts/01_find_port.sh` |
| Setup follower motors | `bash scripts/02_setup_motors_follower.sh` |
| Setup leader motors | `bash scripts/03_setup_motors_leader.sh` |
| Calibrate follower arm | `bash scripts/04_calibrate_follower.sh` |
| Calibrate leader arm | `bash scripts/05_calibrate_leader.sh` |
| Find connected cameras | `bash scripts/07_find_cameras.sh` |
| Capture home pose | `bash scripts/capture_home.sh` |
| Capture rest pose only | `bash scripts/capture_home.sh --rest` |

---

## 2. Teleoperation, Recording & Dashboard

| Purpose | Command |
|---|---|
| Live teleoperation | `bash scripts/06_teleoperate.sh` |
| Record real-robot demos | `bash scripts/08_record.sh` |
| Launch live dashboard (`:8080`) | `bash scripts/09_dashboard.sh` |
| Replay episode on follower | `EPISODE=0 bash scripts/12_replay.sh` |
| Replay & re-capture RGB-D | `bash scripts/20_replay_capture.sh` |

---

## 3. Sensing, Omen Link & Remote Camera

| Purpose | Command |
|---|---|
| Test Omen ZMQ RGB-D link | `bash scripts/16_test_link.sh` |
| Switch to USB-Ethernet link | `bash scripts/21_use_ethernet_link.sh` |
| Remote camera viewer/relay | `bash scripts/16_remote_cam.sh` |
| SSH into Omen sensing node | `bash scripts/ssh_omen.sh` |
| Pull RGB/depth dump from Omen | `bash scripts/pull_omen_dump.sh` |
| Run Omen broker | `python3 scripts/omen_broker.py` |
| Run Omen remote runner | `python3 scripts/omen_run.py` |

---

## 4. Dataset QA, Conversion & Utilities

| Purpose | Command |
|---|---|
| Idle-trim & QA teleop demos | `bash scripts/27_qa_trim.sh` |
| Demo-SCORE quality filter | `bash scripts/29_demo_score.sh` |
| Convert to LeRobot format | `bash scripts/13_convert_lerobot.sh` |
| Fix dataset depth scale | `python3 scripts/fix_dataset_depth_scale.py` |
| Regenerate README/eval charts | `python3 scripts/generate_public_assets.py` |
| Test `_common.sh` helpers | `bash scripts/test_common.sh` |

---

## 5. Training (ACT, SmolVLA, OpenVLA, RL, Skill Gate)

| Purpose | Command |
|---|---|
| Train ACT (raw demos) | `bash scripts/10_train_act.sh` |
| Train ACT (QA-trimmed demos) | `bash scripts/28_train_act_trimmed.sh` |
| Fine-tune SmolVLA | `bash scripts/14_train_smolvla.sh` |
| Fine-tune OpenVLA-OFT | `bash scripts/14_train_openvla.sh` |
| OpenVLA Kaggle kernel | `python3 scripts/kaggle/openvla_train.py` |
| Fine-tune ACT + DAgger data | `bash scripts/19_train_dagger.sh` |
| Train residual SAC (real) | `bash scripts/24_residual_rl.sh` |
| Train phase-mix skill gate | `bash scripts/25_train_skill_gate.sh` |
| Distill phase-mix → ACT | `bash scripts/26_distill_phase_mix.sh` |

---

## 6. Evaluation & DAgger

| Purpose | Command |
|---|---|
| Interactive eval launcher | `bash scripts/17_eval.sh` |
| Eval ACT (`INTERACTIVE=0` supported) | `bash scripts/11_eval_act.sh` |
| Eval Hybrid (base + depth grasp) | `bash scripts/15_eval_hybrid.sh` |
| Eval Gemfuse recipe | `bash scripts/16_eval_gemfuse.sh` |
| Eval Gemini HL + SmolVLA | `bash scripts/17_eval_gemini.sh` |
| Eval Gemini discrete skills | `bash scripts/17_eval_gemini_skills.sh` |
| Human-gated DAgger | `bash scripts/18_dagger.sh` |
| Depth pseudo-DAgger | `bash scripts/22_pseudo_dagger.sh` |
| Re-score & compare evals | `bash scripts/20_rescore_compare.sh` |

---

## 7. MuJoCo Simulation

| Purpose | Command |
|---|---|
| Residual SAC in MuJoCo | `bash scripts/30_residual_rl_sim.sh` |
| Open-loop sim replay | `bash scripts/31_sim_replay.sh` |
| Build MuJoCo twin of real dataset | `bash scripts/32_sim_copy_dataset.sh` |
| Leader → MuJoCo sim teleop record | `bash scripts/33_record_sim.sh` |

---

## 8. Direct `python -m so101` CLI Modules

Every core Python module can also be invoked directly via `python -m so101 <subcommand>` (append `--help` to any subcommand for all flags):

```bash
python -m so101 record                # Collect teleop episodes (real or --sim)
python -m so101 train                 # Train a registered ML algorithm (default: act)
python -m so101 eval                  # Run closed-loop protocol or timed eval
python -m so101 compare-eval          # Diff two protocol summary.json files
python -m so101 dagger                # Human-gated DAgger collection
python -m so101 pseudo-dagger         # Depth-guided pseudo-DAgger collection
python -m so101 residual-rl           # Residual SAC training (real or --sim)
python -m so101 distill               # Collect/distill phase-mix rollouts
python -m so101 convert               # Convert local dataset → LeRobot format
python -m so101 merge-datasets        # Merge multiple local datasets
python -m so101 replay                # Replay an episode on follower or sim
python -m so101 sim-copy              # Replay real dataset into a sim twin dataset
python -m so101 replay-capture        # Replay while capturing live RGB-D cameras
python -m so101 capture-home          # Capture home/rest joint pose
python -m so101 inspect               # Print local dataset metadata
python -m so101 qa                    # Run dataset quality / idle-trim checks
python -m so101 demo-score            # Score & filter demos by start proximity
python -m so101 label-skills          # Label skill segments in episodes
python -m so101 export-skill-datasets # Export per-skill datasets from labels
python -m so101 train-ik              # Train learned IK helper
python -m so101 algorithms            # List setup & ML algorithms
python -m so101 remote-cam serve      # Start remote camera relay server
python -m so101 remote-cam publish    # Publish local/Omen cameras to relay
python -m so101 link-check            # Verify Omen ZMQ RGB-D stream
```

### Standalone Module Entrypoints

```bash
python -m dashboard.app               # Web dashboard server (port 8080)
python -m so101.ik_pick               # IK pick-and-place from current object location
python -m so101.remote_cam            # Remote camera CLI
```
