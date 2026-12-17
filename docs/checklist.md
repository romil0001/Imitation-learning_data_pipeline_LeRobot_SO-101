# SO-101 Visuomotor Manipulation — Physical Checklist

Lab safety and power rules. Research methods: [`methods.md`](methods.md).

## Stickers
- [ ] Label bus board A **FOLLOWER**
- [ ] Label bus board B **LEADER**
- [ ] Label 12V PSU A **FOLLOWER**
- [ ] Label 12V PSU B **LEADER**

## Power rules (12V STS3215 only — never 5V)
| Step | Follower USB+12V | Leader USB+12V |
|------|------------------|----------------|
| Find follower port | ON | OFF |
| Find leader port | OFF | ON |
| Setup motors follower | ON | OFF |
| Setup motors leader | OFF | ON |
| Calibrate follower | ON | OFF |
| Calibrate leader | OFF | ON |
| Teleoperate / record | ON | ON |
| HG-DAgger corrections | ON | ON |
| Train ACT / DAgger fine-tune | OFF (no robot) | OFF |
| Eval ACT | ON | OFF |

## Two machines
- [ ] **Mac:** leader + follower USB (motor boards can share USB 2)
- [ ] **HP Omen:** D405 (wrist) on USB 3; USB webcam (overhead)
- [ ] Camera link: `ZMQ_HOSTS=192.168.2.2,192.168.0.59` (Ethernet then Wi-Fi; auto-picked at startup). USB-Ethernet setup: `omen\setup_ethernet_link.bat` + `bash scripts/21_use_ethernet_link.sh`
- [ ] Mac `config/camera.env` has `CAMERA_NAMES=wrist,overhead,base` and `CAMERA_USE_DEPTH=true`
- [ ] Windows Firewall allows inbound TCP **5555** (Ethernet script adds the rule)
- [ ] Do **not** train on the 4 GB Omen (train ACT on the Mac with MPS)

## Mac software order
1. `bash env/setup_env.sh`
2. `bash scripts/01_find_port.sh`
3. `bash scripts/02_setup_motors_follower.sh`
4. `bash scripts/03_setup_motors_leader.sh`
5. `bash scripts/04_calibrate_follower.sh`
6. `bash scripts/05_calibrate_leader.sh`
7. Copy `config/camera.env.example` → `config/camera.env`, set `ZMQ_HOST`

## Omen software order
1. Miniconda + [Intel RealSense SDK](https://github.com/IntelRealSense/librealsense/releases) drivers installed
2. `omen\setup_omen.bat` (creates `omen-d405`, verifies imports, runs `--self-check`)
3. Admin once: `omen\open_firewall.bat` (inbound TCP 5555)
4. D405 plugged into USB 3 (wrist); USB webcam plugged in (overhead)
5. `python omen\publish_d405.py --list-webcams` then `omen\run_publish.bat` (leave it running)
6. Copy an IPv4 from `omen\show_lan_ip.bat` into Mac `config/camera.env` as `ZMQ_HOST`  
7. Mac: `bash scripts/16_test_link.sh` must print **PASS**  
   Details: [`omen/README.md`](../omen/README.md)

## Session
0. Mac: `bash scripts/16_test_link.sh` → must print **PASS** (wrist + overhead + depth over ZMQ)
1. Mac: `bash scripts/09_dashboard.sh` → http://127.0.0.1:8080 (operator site; **D** = status check)
   - Optional, off the home Wi-Fi: [`remote_camera.md`](remote_camera.md) (`bash scripts/16_remote_cam.sh`). The Omen publisher stays as it is.
2. Mac: `bash scripts/06_teleoperate.sh`
3. Mac: capture-home if nest changed; then `CONDITION=clip=left bash scripts/08_record.sh` (script: home → jaw open → place → release → stop in 20–35s; rotate `clip=center` / `clip=right`; target **~100 QA-passed** demos — see [`data_quality.md`](data_quality.md))
4. Mac: `bash scripts/27_qa_trim.sh` → inspect / idle-trim into `so101_bag_clip_bowl_trimmed` (never train on distill / broken pseudo-dagger)
5. Mac: `bash scripts/28_train_act_trimmed.sh` (MPS, hours — not the Omen; holds out episodes, writes `best_val`)
6. Mac: follower + Omen publisher → `DATASET_NAME=so101_bag_clip_bowl_trimmed bash scripts/11_eval_act.sh` (protocol `bag_clip_in_bowl.yaml`; **act25**; **y**/**n** each trial; successes → `*_eval`)
7. Optional HG-DAgger: both arms + Omen → `DATASET_NAME=so101_bag_clip_bowl_trimmed bash scripts/18_dagger.sh` (**p** pause/sync, **c** record correction only, **n** save; reset home each trial) → `bash scripts/19_train_dagger.sh` → `bash scripts/20_rescore_compare.sh`
8. Optional Demo-SCORE: `bash scripts/29_demo_score.sh` then retrain on `*_demo_score`
