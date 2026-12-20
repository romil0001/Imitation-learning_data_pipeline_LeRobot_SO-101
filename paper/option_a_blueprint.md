# Option A Research Paper Blueprint (IEEE RA-L / ICRA / IROS)

**Working Title:**  
*Multi-Camera 3D Height Fusion and Closed-Loop VLM Teachers for Autonomous Self-Verified VLA Distillation on Low-Cost Manipulators*

**Target Venue:** IEEE Robotics and Automation Letters (RA-L, 8-page two-column format, optional ICRA/IROS presentation).  
**System Basis:** Implemented in this repository across [`so101/local_pointer.py`](file:///Users/romil/PycharmProjects/SO101_Visuomotor_Manipulation/so101/local_pointer.py), [`so101/closed_loop_vlm.py`](file:///Users/romil/PycharmProjects/SO101_Visuomotor_Manipulation/so101/closed_loop_vlm.py), [`so101/agy_vlm_ik.py`](file:///Users/romil/PycharmProjects/SO101_Visuomotor_Manipulation/so101/agy_vlm_ik.py), and benchmarked via [`so101/benchmark_eval.py`](file:///Users/romil/PycharmProjects/SO101_Visuomotor_Manipulation/so101/benchmark_eval.py).

> [!IMPORTANT]
> **Strict Grounding Notice:** All experimental metric cells below carry `[TBD: run protocol]` placeholders because physical hardware benchmark sweeps have not yet been recorded. No experimental results are fabricated; run `so101/benchmark_eval.py` against the real SO-101 arm to populate Tables I–III.

---

## 1. Publication-Ready Abstract Draft (200 words)

Deploying open-vocabulary Vision-Language-Action (VLA) policies such as SmolVLA on low-cost desktop arms (SO-101) remains bottlenecked by two coupled limitations: (i) zero-shot VLM/IK teachers assume fixed object heights or rely on a single camera view, causing brittle grasps, base-view top-edge clipping, depth dropout on transparent vessels, and rim collisions as container heights vary (blocks vs. bowls, mugs, and tall glasses); and (ii) collecting real-robot demonstrations to fine-tune fast closed-loop VLAs requires heavy human teleoperation. We present a closed-loop, self-verifying teacher-student architecture running on an SO-101 arm with a calibrated 3-camera ZMQ rig (overhead RGB webcam plus base and wrist Intel RealSense D405 RGB-D cameras) and an Apple Silicon workstation. First, we introduce **multi-camera metric height fusion** (`measure_scene_object_heights`), fitting 3D table planes (`fit_table_plane_from_depth`) on both D405 streams and fusing overhead homography, calibrated base stereo RGB geometry, base D405 depth height maps, and wrist D405 depth via a **clipped-top wrist handoff** and wrist pinhole fallback when tall or reflective containers fail in the side view. Second, we pair asynchronous VLM semantic re-grounding (`AsyncVlmTracker`) with a 10--15 Hz local-ROI template tracker (`FastPatchTracker`) and wrist-camera hold verification (`check_wrist_held_local`). Third, an autonomous **self-verifying data flywheel** (`--record-dataset`) writes only verified rollouts in LeRobot v3.0 format to distill a lightweight SmolVLA student.

---

## 2. Related Work & Novelty Gap Matrix

Every citation below is verified against arXiv and OpenAlex API outputs ([`paper/references.bib`](file:///Users/romil/PycharmProjects/SO101_Visuomotor_Manipulation/paper/references.bib)). Comparisons reflect claims reported in the verified titles, abstracts, and venue records.

| Work & Citation Key | Venue / Year | Sensing Modality | Metric 3D Height Calibration | Control Loop Rate | Autonomous Self-Verification & Collection | Hardware Class | Open Gap Addressed by Option A |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **VoxPoser** `huang2023voxposer` | CoRL 2023 (`2307.05973`) | RGB-D | Native depth sensor | LLM/MPC (~seconds/step) | Zero-shot, no autonomous VLA collection | Research 7-DoF + RGB-D | Requires calibrated RGB-D sensor; open-loop to VLM latency without RGB patch tracker |
| **ReKep** `huang2024rekep` | CoRL 2024 (`2409.01652`) | RGB-D | 3D keypoint constraints from depth | Real-time keypoint solver after VLM init | Zero-shot VLM+solver | Tabletop arm + RGB-D | Relies on hardware depth cameras; no self-verified VLA distillation flywheel |
| **MOKA** `liu2024moka` | arXiv 2024 (`2403.03174`) | RGB-D | Mark-based visual prompting + depth projection | Per-stage VLM query | Zero-shot open-world | Robot arm + RGB-D | Depends on depth sensing and discrete VLM calls; no hybrid fast servo + VLA student |
| **COME** `zhi2025come` | ICRA 2025 (`2404.10220`) | RGB-D mobile | Depth back-projection | Closed-loop GPT-4V monitoring | Failure recovery loop | Mobile manipulator + RGB-D | High cloud VLM query cost; not tailored to RGB-only height fusion or VLA distillation |
| **PASG** `zhu2025pasg` | ICCV 2025 (`2508.05976`) | RGB-D | Automated geometric primitive extraction | Closed-loop primitive anchoring | No autonomous VLA flywheel | Manipulation + 3D primitives | Requires 3D geometric input rather than calibrated monocular multi-view RGB fusion |
| **Manipulate-Anything** `duan2024manipulateanything` | CoRL 2024 (`2406.18915`) | Multi-view RGB-D / sim & real | Action-generation + VLM verification | Step-wise VLM generation | Automated trajectory generation | Research arm + RGB-D | Uses RGB-D hardware; lacks dual-rate async VLM + 10–15 Hz patch servoing for RGB-only arms |
| **AutoRT** `ahn2024autort` | ICRA-W 2024 (`2401.12963`) | Fleet RGB + task prompts | Embodied fleet orchestration | Policy / scripted rollout | VLM task generation + scoring | Mobile manipulator fleet | Fleet orchestration at scale; does not solve tabletop RGB-only metric height estimation |
| **Rollout then Recycle** `selvaraj2026rolloutrecycle` | CoRL-W 2026 (`2611.03168`) | Multi-policy real rollouts | Standard policy eval setup | Policy-dependent | Recycled labeled rollouts (success/fail) | Real robot benchmark | Focuses on offline benchmark recycling rather than building a metric closed-loop teacher |
| **ACT** `zhao2023act` | RSS 2023 (`W4385430674`) | Multi-view RGB (ALOHA) | Implicit from multi-view demos | 50 Hz action chunking | Human ALOHA teleoperation required | Low-cost bimanual hardware | High human demo burden (~50–100 demos/task); zero zero-shot object generalization |
| **RT-2 / OpenVLA** `brohan2023rt2`, `kim2024openvla` | arXiv 2023 / 2024 (`2307.15818`, `2406.09246`) | Monocular / workspace RGB | Implicit 2D-to-action | ~3–5 Hz GPU inference | Human/OXE datasets | Multi-embodiment / WidowX / Franka | 7B-scale compute; lacks explicit metric 3-view height safety for unseen tall objects |
| **Octo** `octoteam2024octo` | arXiv 2024 (`2405.12213`) | Workspace + wrist RGB | Implicit | ~10–15 Hz | OXE pretraining + fine-tune | Generalist platforms | Needs task demonstrations to adapt cleanly to novel camera geometry or tall objects |
| **$\pi_0$ / Gemini Robotics** `black2024pi0`, `geminirobotics2025` | RSS 2025 / arXiv 2025 (`2410.24164`, `2503.20020`) | Multi-camera RGB | End-to-end flow / embodied VLM | High-rate flow / cloud+local | Large-scale teleop + reasoning | High-DoF / industrial / research | Closed weights (`Gemini Robotics`) or heavy compute (`pi0`); requires extensive data |
| **3D CAVLA / RoboFlamingo-Plus** `bhat2025cavla`, `wang2025roboflamingoplus` | CVPR-W 2025 / arXiv 2025 (`2505.05800`, `2503.19510`) | RGB + Depth / monocular depth | Depth tokens fused into VLA | VLA forward pass | Supervised fine-tuning | Simulation + real manipulators | No autonomous teacher collection loop or clipped-top wrist fallback |
| **SmolVLA + LeRobot** `shukor2025smolvla`, `cadene2026lerobot` | arXiv 2025 / 2026 (`2506.01844`, `2602.22818`) | Low-cost SO-100/101 RGB | Implicit (no metric depth) | Asynchronous chunking on consumer hardware | Community teleop datasets | SO-100 / SO-101 (~$100–250/arm) | Needs teleoperation for new objects/heights; vulnerable to height shift when transferring |
| **Option A (Ours)** | *Target IEEE RA-L* | **Overhead RGB + Base & Wrist Intel RealSense D405 (RGB-D)** | **3-cam fusion: D405 3D table-plane fits + base stereo + clipped-top wrist handoff & pinhole fallback** | **Async VLM + 10–15 Hz patch servo + distilled SmolVLA** | **Autonomous self-verified LeRobot v3.0 dataset flywheel** | **Single SO-101 arm + 2x D405 + Apple Silicon MPS** | **Solves compact-rig FOV clipping, depth dropout, real-time servoing, and zero-teleop VLA distillation** |

---

## 3. Novelty Positioning vs. Closest Competitors

To defend acceptance cleanly before IEEE RA-L reviewers, our claims must avoid broad "first VLM robot" overclaiming and sharpen four specific technical differentiators:

1. **vs. `VoxPoser` / `ReKep` / `MOKA` (Multi-Camera D405 Plane Fusion & Clip/Transparent Recovery):** Prior zero-shot VLM+IK pipelines assume unobstructed overhead/fixed RGB-D coverage of the entire workspace. On compact low-cost tabletop rigs, short-range Intel RealSense D405 cameras suffer from base-view top-edge clipping (`y1 <= 8 px`) on tall bottles/glasses, IR/stereo depth dropout on specular or transparent vessels, and close-range gripper-finger occlusion (`<185 mm`) in the wrist view. Without needing monocular relative disparity estimators such as Depth Anything V2 (`yang2024depthanythingv2`), our pipeline fits an explicit 3D table plane (`fit_table_plane_from_depth` -> `TablePlaneFit`: `nx*X + ny*Y + nz*Z = h_cam`) per D405 sensor (`CAMERA_DEPTH_SCALE=1.0`, mm Z16) and fuses overhead homography, calibrated base stereo RGB (`base_stereo_z_fn`), base depth (`p95` top 35% band), and wrist depth (`p96` top 35% band) with automatic **clipped-top wrist handoff** and wrist pinhole fallback.
2. **vs. `Manipulate-Anything` / `COME` (Dual-Rate Control Under Consumer Inference Latency):** Calling a cloud/local VLM takes 0.4–1.5 s per forward pass (`agy` or `florence-2` on MPS), causing stale targets or slow step-and-wait motion if run synchronously. Our architecture decouples high-level semantic grounding (`AsyncVlmTracker`) from a 10–15 Hz local-ROI template tracker (`FastPatchTracker`) plus wrist-camera grasp verification (`check_wrist_held_local`).
3. **vs. `SmolVLA` / `ACT` (Zero-Teleoperation Data Scaling on SO-101):** `ACT` and `SmolVLA` achieve fast high-DoF control once trained on tens of clean LeRobot demonstrations, but human teleoperation fatigues quickly across randomized workspace grids and varied object heights. Our closed-loop teacher autonomously attempts randomized tasks, gates writes strictly through independent visual verification (`--verify`), and compiles clean LeRobot v3.0 episodes for downstream SmolVLA distillation.
4. **vs. `AutoRT` / `Rollout then Recycle` (Closed-Loop Quality Filtering at Single-Workstation Cost):** Rather than orchestrating dozens of fleet robots or mining post-hoc failure logs, we close the loop on one low-cost tabletop workstation using deterministic IK safety clamping (workstation exclusion zones & container clearance `z_clear`) and strict negative-biased verification.

---

## 4. Eight-Page IEEE RA-L Paper Outline & Figure Plan

* **Page 1 — Title, Abstract, & Fig. 1 (Hero System Architecture):** Dual-loop diagram showing (left) 3-camera RGB sensing -> metric height fusion -> async VLM + 10–15 Hz patch servo teacher; (right) verify-gated LeRobot v3.0 buffer -> SmolVLA distilled student on SO-101.
* **Pages 1–2 — Section I: Introduction & Related Work:** Problem motivation (RGB-only cost constraint, height variation crash modes, VLM latency vs. VLA data hunger); concise positioning against Tables/Matrix in §2.
* **Pages 2–3 — Section II: Calibrated Multi-Camera Metric Height Fusion:**
  * Problem setup: calibrated SO-101 kinematics, overhead homography ($60\text{ cm}$ table, $50\text{ cm}$ active corridor at $79.5\text{ cm}$ mount height), base stereo pixel-ray geometry, and 3D table-plane fitting (`fit_table_plane_from_depth` -> `nx*X + ny*Y + nz*Z = h_cam`) over the base and wrist RealSense D405 Z16 depth streams.
  * **Fig. 2:** Visual walkthrough of `latest_heights_3cam.jpg` showing normal base-camera estimation (cube) vs. `clip_top` detection triggering wrist-camera depth handoff (tall mug/wine glass).
* **Pages 3–4 — Section III: Dual-Rate Hybrid Closed-Loop VLM Teacher:**
  * **Algorithm 1:** Dual-thread control (`AsyncVlmTracker` producing Florence-2 / VLM anchors + `FastPatchTracker` locking 10–15 Hz pixel-to-meter corrections into damped URDF IK) + `check_wrist_held_local` post-lift verification and retry logic.
  * **Fig. 3:** Annotated closed-loop trajectory trace (`latest_closed_loop_trace.jpg`) illustrating moving-target tracking and slip recovery.
* **Pages 4–5 — Section IV: Autonomous Self-Verified VLA Distillation Flywheel:**
  * Independent post-execution VLM verifier gating dataset recording (`record_all=False`), kinematic workspace safety bounds, and SmolVLA fine-tuning on verified rollouts (`--record-dataset`).
* **Pages 5–7 — Section V: Experimental Evaluation & Ablations (Tables I–III + Fig. 4):**
  * **Table I:** Metric height estimation accuracy (MAE, RMSE, 95th-percentile error, clipped-top fallback recovery) across diverse unseen objects ($20\text{ mm}$ to $165\text{ mm}$).
  * **Table II:** Pick-and-place task success rate with **95% Wilson score intervals**, cycle time, and retry rate across Static Seen, Novel Container Heights, Dynamic/Moved Target, and Cluttered Scenes.
  * **Table III:** Autonomous distillation benchmark comparing SmolVLA zero-shot vs. teleoperated baseline vs. autonomously teacher-distilled SmolVLA vs. teacher itself, plus Table IV verifier precision/recall/FPR.
* **Page 8 — Section VI: Failure Taxonomy, Limitations, & Conclusion:** Quantified breakdown across `F1–F6` (`so101/benchmark_eval.py`) and transparent discussion of monocular reflective-surface ambiguity and grasp-axis 4-DoF assumptions.

---

## 5. Experimental Evaluation Protocol (IEEE Tables I–III)

Run all experiments using [`so101/benchmark_eval.py`](file:///Users/romil/PycharmProjects/SO101_Visuomotor_Manipulation/so101/benchmark_eval.py) with physical caliper measurements and fixed random grid seeds (`N >= 30` trials per method per cell for tight 95% Wilson CIs; use paired McNemar's test across matched workspace coordinates).

### Table I: Multi-Camera Metric Object Height Estimation (`python -m so101.benchmark_eval height-bench`)
**Object Suite (diverse geometries spanning short, medium, and clipped-top tall containers):**
1. Small Rubik's cube / calibration block ($H_{gt} \approx 25\text{ mm}$ or $40\text{ mm}$ caliper-verified)
2. Low ceramic bowl ($H_{gt} \approx 55\text{--}65\text{ mm}$)
3. Insulated coffee mug / cup ($H_{gt} \approx 95\text{--}115\text{ mm}$)
4. Tall narrow bottle / tumbler / wine glass ($H_{gt} \approx 140\text{--}175\text{ mm}$, triggers base `clip_top` -> wrist handoff)

**Ablation Modes:**
* `base_rgb`: Single-view calibrated base camera stereo RGB bounding box (`base_rgb_mm`)
* `base_depth`: Single-view base Intel RealSense D405 3D table-plane height map (`base_depth_mm`, top 35% band `p95`)
* `wrist_depth`: Wrist Intel RealSense D405 3D table-plane height map (`wrist_depth_mm`, top 35% band `p96`, `<185 mm` finger guard)
* `fused_3cam` **(Ours)**: Weighted multi-view fusion + clipped-top wrist handoff & pinhole fallback (`height_mm`)

| Object Class | GT Height (mm) | `base_rgb` MAE (mm) | `base_depth` MAE (mm) | `wrist_depth` MAE (mm) | `fused_3cam` (Ours) MAE (mm) | `fused_3cam` RMSE (mm) | Clipped-Top Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Short block / cube | [TBD: caliper] | [TBD] | [TBD] | [TBD] | **[TBD]** | [TBD] | [TBD] |
| Ceramic bowl | [TBD: caliper] | [TBD] | [TBD] | [TBD] | **[TBD]** | [TBD] | [TBD] |
| Mug / Cup | [TBD: caliper] | [TBD] | [TBD] | [TBD] | **[TBD]** | [TBD] | [TBD] |
| Tall bottle / Wine glass | [TBD: caliper] | [TBD] | [TBD] | [TBD] | **[TBD]** | [TBD] | [TBD] |
| **All Objects (Macro Avg)** | — | [TBD] | [TBD] | [TBD] | **[TBD]** | [TBD] | — |

### Table II: Pick-and-Place Teacher Ablation (`python -m so101.benchmark_eval trial ...`)
**Conditions (`N = 30` trials each):**
* **A. Static Seen (Cube -> Bowl):** Fixed object types randomized across the 50 cm active zone.
* **B. Novel Heights (Cup / Mug / Tall Bowl):** Randomizing target container heights so open-loop fixed-$z$ planners crash into rims.
* **C. Moving Target:** Perturbing pick or place target $5\text{--}8\text{ cm}$ laterally after lift to test online closed-loop adaptation.
* **D. Distractor Clutter:** Adding 2–3 non-target tabletop props around the active objects.

| Policy / Method | Static Seen SR (%) [95% CI] | Novel Heights SR (%) [95% CI] | Moving Target SR (%) [95% CI] | Clutter SR (%) [95% CI] | Avg Cycle Time (s) | Collision Rate (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Open-Loop Fixed-Z IK | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] |
| Open-Loop VLM + Adaptive 3D Height | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] |
| **Hybrid Closed-Loop VLM + 3-Cam Fusion (Ours)** | **[TBD]** | **[TBD]** | **[TBD]** | **[TBD]** | [TBD] | **[TBD]** |

### Table III: Autonomous Self-Verified Distillation into SmolVLA + Verifier Audit
Compare training regimes evaluated over `N = 30` real trials on identical grid positions, plus audit human-annotated ground-truth outcome vs. `--verify` labels to measure **Verifier False Positive Rate (FPR)** (crucial so poison episodes do not corrupt distilled SmolVLA weights).

| Policy / Student Variant | Real Human Teleop Mins | Autonomous Verified Eps | Eval SR (%) [95% CI] | Inference Rate (Hz) | Latency (ms/step) | Verifier FPR (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| SmolVLA Zero-Shot / Sim-Only | 0 | 0 | [TBD] | [TBD] | [TBD] | N/A |
| SmolVLA (Human Teleop, $K=30$) | [TBD] | 0 | [TBD] | [TBD] | [TBD] | N/A |
| SmolVLA (Unfiltered Teacher Rollouts, `--record-all`) | 0 | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] |
| **SmolVLA (Verify-Gated Autonomous Teacher, Ours)** | **0** | **[TBD]** | **[TBD]** | **[TBD]** | **[TBD]** | **[TBD]** |
| Closed-Loop Teacher Upper Bound (Ours) | 0 | — | [TBD] | [TBD] | [TBD] | [TBD] |

---

## 6. Standardized Failure Taxonomy & Hardware/Software BOM

### Failure Mode Taxonomy (`--failure-mode` in `benchmark_eval.py`)
Every failed trial must be tagged into one mutually exclusive primary root cause:
* **`F1` — Semantic Misdetection:** Florence-2 / VLM localizes a distractor or swaps pick/place labels.
* **`F2` — Metric Height / Calibration Error ($\Delta z > 15\text{ mm}$):** Height fusion underestimates container rim or overestimates cube top, causing air-pinch or rim bump.
* **`F3` — Pre-Grasp / Approach Drift:** Open-loop IK inaccuracy or camera extrinsic residual causes gripper fingers to miss object width.
* **`F4` — Grasp Slip / Wrist-Check Miss:** Object drops during lift or wrist check triggers false hold / repeated grasp failure.
* **`F5` — Placement Rim Collision / Outside Target:** Descent misses inner container opening or clips container wall.
* **`F6` — Verifier Error (FP / FN):** Autonomous `--verify` marks a failed trial as `success` (contaminates distillation buffer) or rejects a clean success.

### Low-Cost Hardware & Local Compute Bill of Materials
* **Manipulator:** SO-101 6-DoF follower arm (Feetech STS3215 serial bus servos) operated over USB serial via LeRobot motor bus.
* **Cameras (3x ZMQ @ 640x480, 15 fps; `config/camera.env`):** (1) Overhead RGB camera calibrated at $79.5\text{ cm}$ table-to-lens height covering $60\text{ cm}$ tabletop / $50\text{ cm}$ active box; (2) Base side-view **Intel RealSense D405** RGB-D (`CAMERA_DEPTH_SCALE=1.0`, mm Z16) viewing vertical profiles; (3) Wrist-mounted **Intel RealSense D405** RGB-D (`~14–15 cm` from gripper tips) aligned with gripper jaw axis.
* **Workstation Compute:** Apple Silicon Mac (`MPS` backend) running Florence-2 local detection (`microsoft/Florence-2-base`/`large`), 3D D405 table-plane height fusion (`fit_table_plane_from_depth`), local-ROI template patch tracking (`FastPatchTracker`), URDF damped least-squares IK, and LeRobot v3.0 SmolVLA inference.

---

## 7. Data Sources & Verification URLs (Science Skills Audit)

Retrieved exclusively via **`literature-search-arxiv`** (`search_arxiv.py`) and **`literature-search-openalex`** (`openalex_cli.py`) on 2026-12-20 under arXiv API Terms (<https://info.arxiv.org/help/api/index.html>) and OpenAlex CC0 Terms (<https://help.openalex.org/>):

1. VoxPoser — <https://arxiv.org/abs/2307.05973>
2. ReKep — <https://arxiv.org/abs/2409.01652>
3. MOKA — <https://arxiv.org/abs/2403.03174>
4. Manipulate-Anything — <https://arxiv.org/abs/2406.18915>
5. Closed-Loop Open-Vocabulary Mobile Manipulation with GPT-4V (COME) — <https://arxiv.org/abs/2404.10220>
6. PASG — <https://arxiv.org/abs/2508.05976>
7. 3D CAVLA — <https://arxiv.org/abs/2505.05800>
8. RoboFlamingo-Plus — <https://arxiv.org/abs/2503.19510>
9. SmolVLA — <https://arxiv.org/abs/2506.01844>
10. ACT: Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware — <https://openalex.org/W4385430674> (DOI: <https://doi.org/10.15607/rss.2023.xix.016>)
11. $\pi_0$: A Vision-Language-Action Flow Model for General Robot Control — <https://arxiv.org/abs/2410.24164>
12. OpenVLA — <https://arxiv.org/abs/2406.09246>
13. Octo — <https://arxiv.org/abs/2405.12213>
14. RT-2 — <https://arxiv.org/abs/2307.15818>
15. Gemini Robotics — <https://arxiv.org/abs/2503.20020>
16. AutoRT — <https://arxiv.org/abs/2401.12963>
17. Rollout then Recycle — <https://arxiv.org/abs/2611.03168>
18. LeRobot — <https://arxiv.org/abs/2602.22818>
19. Florence-2 — <https://arxiv.org/abs/2311.06242>
20. Depth Anything V2 — <https://arxiv.org/abs/2406.09414>
