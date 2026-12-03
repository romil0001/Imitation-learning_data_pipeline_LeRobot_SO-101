# Learned skill router

Phase-mix already runs several experts. The router is a small head on the same 9-D feature the residual uses:

```text
feat = [depth_n, offset_x, offset_y, qpos(6)]
g(feat) = softmax(W feat + b) = (p_far, p_mid, p_near, p_place)
```

`p_far` is the ACT approach weight. `p_place` is the ACT place weight. They are separate heads because place only starts after a grasp is held.

| Expert | Role |
|--------|------|
| ACT (`p_far`) | Approach from overhead + base cameras |
| Residual SAC (`p_mid`) | Mid-band joint corrections on top of ACT |
| Depth-grasp (`p_near`) | Contact servo and close. Geometry, not a learned policy |
| Place (`p_place`) | ACT again, with the jaw locked, after HELD |

## Arm mixture, discrete gripper

Arm joints are a weighted sum:

```text
a_arm = p_far * a_ACT + p_mid * (a_ACT + residual) + p_near * a_depth
```

The gripper is not averaged. Close, reopen, and HELD stay event logic in `DepthGraspController` and `GripperGraspGate`. A 50/50 gripper command is a worse grasp than a clear handoff.

Two masks keep the blend inside what the demos and the contact machine can support:

- Outside the near band, depth-grasp is not mixed in. Calling it only to score a blend would advance the close state machine.
- While the jaw is held, place is hard: ACT moves the arm, depth may still nudge sideways, and the jaw stays closed.

Probabilities are printed as `[skill-gate] … far=..% mid=..% near=..% place=..%` and shown on the dashboard joint panel (`/api/joints` → `skill.probs`).

## How the router learns when to switch

**Imitation (implemented).** Demo frames are labeled far / mid / near / place from wrist depth and gripper angle. The loss is cross-entropy. Train with `bash scripts/25_train_skill_gate.sh`. Weights land in `outputs/train/skill_gate/`.

On the current bag-clip demos almost every frame is already at contact depth, so the fit is near versus place (about 99.5% on 1,590 subsampled frames) and far/mid have no support. That is why approach still uses `far_enter_mm` / `near_enter_mm` in `config/phase_mix.yaml`. The learned weights mix experts inside the band the data actually covers.

**Success reinforcement (not run).** Freeze ACT, the residual, and depth-grasp. Train only the router logits with the protocol success signal (place the clip in the bowl). Slower, and it needs scored trials on the robot.

**Joint training (not the plan yet).** Updating experts and the router together is harder. The usual order is to freeze the specialists, then distill.

## What a large lab would do with this cell

Hand-tuned millimeter thresholds are a scaffold, not the long-term controller.

1. **One policy.** Systems in the style of RT-1, RT-2, and RoboCat map observations straight to actions. Approach, grasp, and place stay inside the network instead of an `if depth < 200` rule.

2. **Options when skills stay separate.** A high-level policy picks a skill for a stretch of time and is trained on task success, not on a YAML threshold. The router here is that high-level policy, with imitation as the cheap first stage.

3. **Mixture-of-experts inside one model.** A learned router in a large model sends features to expert blocks. The same math as `g(feat)`, but one forward pass, not an ACT process plus a depth script glued together at eval. A 2–4 expert head on a shared vision backbone is the scaled version of phase-mix.

4. **Value as the score.** Score each skill by an estimated chance of success in this state (and, if there is language, a task prior) and pick the max. That percentage is a learned value, not raw depth.

5. **Residual control.** A base controller plus a learned correction is already how the mid band works. The missing piece is a learned *when*, which is this router.

6. **Distill.** Specialists plus the router are the teacher. Behavior-clone their mixed arm actions (gripper labels stay discrete) into one ACT so deployment is a single network. Phase-mix then becomes the data source, not the runtime.

   Collect teacher rollouts, then BC-train one ACT:

   ```bash
   bash scripts/26_distill_phase_mix.sh
   TRAIN=1 bash scripts/26_distill_phase_mix.sh
   ```

   Or: `python -m so101 distill --policy phase-mix -y` then
   `DATASET_NAME=so101_bag_clip_bowl_phase_mix_distill bash scripts/10_train_act.sh`.

7. **Contact stays discrete.** Mix arm motion. Do not mix two gripper targets.

## Residual RGB (optional)

Residual SAC can take **depth props (9-D) + a tiny wrist RGB CNN (32-D)** when
`sac.use_rgb: true` in `config/residual_rl.yaml` / `config/phase_mix.yaml`.
ACT still owns multi-cam approach; the residual only sees a small embedding so
it can correct with appearance as well as geometry. Old `residual_sac.pt` files
with `obs_dim=9` need a **new** `OUTPUT_DIR` after enabling RGB.

## Order of work

1. Keep depth-grasp as the contact expert.
2. Router trained from demo phase labels (done). Trial-success training of the same head is the slower upgrade.
3. Log `p_i` every control cycle (done: terminal and dashboard).
4. Distill ACT + router + depth-grasp into one ACT (`scripts/26_distill_phase_mix.sh`).
5. Later, a larger multi-task policy can absorb the router. The gate file is then a research scaffold, not the product.
