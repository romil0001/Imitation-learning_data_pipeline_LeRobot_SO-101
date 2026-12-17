# Real-to-Sim-to-Real Grasp & Force-Proxy Pipeline

**Platform:** SO-101 Visuomotor Manipulation  
**Status:** Design & implementation roadmap  
**Related:** [`literature_review.md`](literature_review.md) · [`methods.md`](methods.md) · [`../so101/gemini_hl_policy.py`](../so101/gemini_hl_policy.py) · [`../so101/depth_grasp.py`](../so101/depth_grasp.py)

---

## 1. Overview

The SO-101 uses position-controlled STS3215 servos with **no force/torque sensing**. While [`DepthGraspController`](../so101/depth_grasp.py) uses wrist depth as a vertical contact proxy at test time, it cannot predict required clamping force, object mass/stiffness, or full 6-DoF grasp poses for novel geometries.

This document specifies a **Real-to-Sim-to-Real** extension that uses:
1. **A VLM** (e.g., Gemini, already integrated in [`so101/gemini_hl_policy.py`](../so101/gemini_hl_policy.py)) to locate/mark the target object in RGB (since SmolVLA only outputs 6-DoF joint targets, not masks or forces).
2. **D405 metric depth** inside that mask to reconstruct the object's 3D pose, size, and bounding shape.
3. **Physics simulation (MuJoCo)** to optimize grasp pose and clamping jaw angle (a position-space proxy for grasp force) and/or generate synthetic training demonstrations.
4. **Closed-loop real-robot execution** via [`HybridGraspPolicy`](../so101/hybrid_policy.py) + [`DepthGraspController`](../so101/depth_grasp.py) so real-world servo backlash (~10–13 mm) does not break the sim-planned grasp.

```mermaid
flowchart LR
  RGBD["D405 Wrist + Overhead RGB-D"] --> VLM["VLM Object Marking\n(Gemini / Grounded-SAM)"]
  VLM --> PC["Masked 3D Point Cloud\n(pose, size, shape)"]
  PC --> SIM["MuJoCo SO-101 Twin\n(spawn object + physics)"]
  SIM --> OPT["Sim Grasp & Force Search\n(grasp pose + gripper_closed)"]
  SIM --> DATA["Optional Synthetic Demos\n(train / augment ACT or SmolVLA)"]
  OPT --> REAL["HybridGraspPolicy\n(Base Policy + DepthGraspController)"]
```

---

## 2. Why Two Key Adjustments Are Needed

1. **SmolVLA cannot mark objects or output force:**
   SmolVLA maps `(images, state, language)` directly to 6-DoF joint positions. Object marking/segmentation must come from a VLM or open-vocabulary detector; force estimation comes from physics simulation over the reconstructed 3D shape.
2. **SO-101 servos cannot command Newtons:**
   STS3215 servos run a position loop. Instead of commanding force directly, the simulator solves for the **target jaw closure angle (`gripper_closed`)** and optional **servo torque/current limit** that hold the object without slipping or crushing it.

---

## 3. Benefits vs. Drawbacks

### Benefits
- **Synthetic data generation:** Produces diverse, collision-checked training trajectories in sim to augment small real-robot demonstration sets.
- **Force/fragility awareness:** Simulates contact friction, mass, and jaw compliance to choose safer `gripper_closed` targets than a fixed constant.
- **Full 3D grasp planning:** Handles asymmetric or novel object shapes better than a single centered depth-ROI median.

### Drawbacks
- **Partial-view occlusion:** Single-view RGB-D only observes the front surface of the object; size/shape estimation must assume symmetry or use 3D completion.
- **Unobserved physical properties:** Depth does not measure friction, mass, or stiffness; material priors must be inferred from VLM semantics or conservative defaults.
- **Sim-to-real backlash gap:** Real SO-101 joints exhibit ~10–13 mm of gear play and link flex, so open-loop sim replay fails unless paired with closed-loop depth servoing at execution time.
- **Upfront latency:** Reconstructing the scene and running sim rollouts adds seconds before motion, making it suited for pre-grasp planning rather than 30 Hz reactive control.

---

## 4. Step-by-Step Implementation Plan

### Step 1: VLM Object Marking & Masked Depth Extraction
- Extend [`so101/gemini_hl_policy.py`](../so101/gemini_hl_policy.py) (or add `so101/real2sim/segment.py`) to query Gemini with a structured JSON prompt returning normalized 2D bounding boxes `[ymin, xmin, ymax, xmax]` (or segmentation points) for the target object.
- Project the aligned `wrist_depth.npy` / live Z16 `depth_u16` pixels inside the box using the D405 camera intrinsics into a 3D point cloud.
- Filter outliers (`min_mm`–`max_mm`), estimate the oriented 3D bounding box `(center_xyz, extent_whd, yaw)`, and infer rough material class (e.g., rigid plastic, metal, soft) from the VLM response.

### Step 2: Build the MuJoCo SO-101 Twin (`so101/real2sim/sim_env.py`)
- Add the SO-101 URDF/MJCF model (including STS3215 actuator `kp`/torque limits and optional backlash model) under `assets/sim/` or `third_party/`.
- Write a scene-builder helper `spawn_object_from_bbox(extent_whd, pose, friction, mass)` that inserts a primitive box/cylinder proxy into MuJoCo at the camera-calibrated table frame.
- Verify camera-to-base extrinsic calibration by comparing simulated `forward_kinematics(state)` against real D405 observations.

### Step 3: Sim Grasp & Closure Optimization (`so101/real2sim/grasp_opt.py`)
- Sample candidate pre-grasp approaches and yaw angles around the reconstructed object.
- Sweep `gripper_closed` angles in MuJoCo and measure:
  - **Lift success** under gravity and slight perturbation.
  - **Peak contact force** on the object geoms (to avoid exceeding a fragile-object threshold).
- Output the best `(target_mm, gripper_closed, approach_qpos)` and optionally export successful rollouts in `so101/dataset/` format (`state.npy`, `action.npy`, `wrist.mp4`, `overhead.mp4`, `wrist_depth.npy`) to fine-tune ACT or SmolVLA.

### Step 4: Wire Into `DepthGraspController` & `HybridGraspPolicy`
- Add a per-trial/per-object override hook in [`DepthGraspConfig`](../so101/depth_grasp.py) so `target_mm` and `gripper_closed` can be updated dynamically from Step 3 before approach begins.
- Keep [`DepthGraspController`](../so101/depth_grasp.py) active during the final descent (`idle → grasping → closing → done`) to absorb real-world servo backlash and trigger stall-based miss retries.

### Step 5: Evaluate Under the Frozen Protocol
- Add a Real-to-Sim row to [`config/eval/pen_to_keys_ood.yaml`](../config/eval/pen_to_keys_ood.yaml) (and/or a Rubik's cube / multi-object YAML) with both `id` and `ood` splits (`height+2cm`, `ring-large`, `distractors`).
- Run interleaved, blinded trials (`python -m so101 eval --protocol ...`) and compare against `ACT`, `SmolVLA`, and `Hybrid` using:

```bash
python -m so101 compare-eval \
  --baseline outputs/eval/<hybrid>/<run>/summary.json \
  --candidate outputs/eval/<real2sim_hybrid>/<run>/summary.json
```
