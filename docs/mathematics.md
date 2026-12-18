# Mathematics of the SO-101 Visuomotor Manipulation Platform

This catalog records the theorems, theories, formulas, and equations used anywhere in the project, from the core control and learning laws down to the small numerical helpers. Each entry states the mathematics in the form this repository uses, defines the symbols, records the constants that the code or the papers actually apply, and points at the files that implement or specify it.

Named theories are separated from the concrete formula the code evaluates. Classical results are stated in the form used here. Proofs that the repository does not rely on are not invented.

Where a paper and a shipped configuration disagree, both values are recorded and the difference is noted.

---

## 1. Notation and units

| Symbol | Meaning | Unit or type |
|---|---|---|
| \(t\) | Discrete control step | index |
| \(\mathbf{q}_t\) | Follower joint state, length 6 | LeRobot degrees for the arm; gripper in the same recorded units |
| \(\mathbf{a}_t\) | Absolute joint-target action, length 6 | same units as \(\mathbf{q}_t\) |
| \(\mathbf{o}_t\) | Observation at step \(t\) | images, optional depth, proprioception |
| \(\mathbf{I}^{\mathrm{w}}_t, \mathbf{I}^{\mathrm{o}}_t, \mathbf{I}^{\mathrm{b}}_t\) | Wrist, overhead, and base RGB | uint8, \(H \times W \times 3\) |
| \(\mathbf{D}_t\) | Wrist metric depth, aligned to wrist colour | uint16 millimetres |
| \(d_t\) | Scalar range reduced from \(\mathbf{D}_t\) | millimetres |
| \(d^\star\) | Range at which closure is intended | millimetres |
| \(e_t = d_t - d^\star\) | Observable depth error | millimetres |
| \(K\) | ACT action-chunk length | steps; default 100 |
| \(n_a\) | Number of chunk actions executed before a replan when the queue is used | steps |
| \(Y\) | Binary trial success | \(\{0,1\}\) |
| \(\pi_\theta\) | Frozen base policy | map from observation to \(\mathbf{a}_t\) |
| \(c_\psi\) | Analytic depth contact law | parameters \(\psi\) |
| \(g_t\) | Depth gate | \(\{0,1\}\) or a mixture weight |

Joint order is fixed:

```text
shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper
```

Degrees convert to radians by

\[
\theta_{\mathrm{rad}} = \theta_{\mathrm{deg}} \cdot \frac{\pi}{180}.
\]

Implemented as `np.deg2rad` in [`so101/kinematics.py`](../so101/kinematics.py).

URDF translations are metres. Tip positions used by inverse kinematics and the cube pick are millimetres:

\[
\mathbf{p}_{\mathrm{mm}} = 1000\,\mathbf{p}_{\mathrm{m}}.
\]

MuJoCo simulation positions are metres. The cube-check map converts millimetre tips into metre fingertips (Section 10).

The research proposal states a command rate of \(f = 30\,\mathrm{Hz}\). Stored demonstration corpora use a default recording rate of \(15\,\mathrm{Hz}\). Both figures appear in the papers; they describe different parts of the stack.

Servo calibration uses encoder ticks on a 12-bit Feetech STS3215 range. See Section 10.7.

Home pose recorded for protocol evaluation, in the LeRobot degree convention:

\[
\mathbf{q}_{\mathrm{home}} = [-2.725,\ -104.220,\ 13.978,\ 106.681,\ -4.703,\ 6.863].
\]

Cube-pick home replaces the gripper entry with the open command 8.

---

## 2. Problem setting

### 2.1 Observation and action

The research proposal writes the observation of the 6-DoF position-controlled arm as

\[
\mathbf{o}_t = \big(\mathbf{I}^{\mathrm{w}}_t,\ \mathbf{I}^{\mathrm{o}}_t,\ \mathbf{D}_t,\ \mathbf{q}_t\big),
\qquad
\mathbf{I}^{\cdot}_t \in \{0,\ldots,255\}^{H \times W \times 3},
\qquad
\mathbf{D}_t \in \mathbb{R}_{\ge 0}^{H \times W}.
\]

The later depth-contact manuscript includes the base camera:

\[
\mathbf{o}_t = \big(\mathbf{I}^{\mathrm{w}}_t,\ \mathbf{I}^{\mathrm{o}}_t,\ \mathbf{I}^{\mathrm{b}}_t,\ \mathbf{D}_t,\ \mathbf{q}_t\big).
\]

The action \(\mathbf{a}_t \in \mathbb{R}^6\) is a vector of absolute joint targets. There is no force, torque, or current feedback, and no compliance: each servo tracks \(\mathbf{a}_t\) with its internal controller. The environment is treated as a finite-horizon partially observed decision process. A trial ends in a human binary judgement \(Y \in \{0,1\}\) against a written success criterion.

Sources: [`research/paper/main.tex`](../research/paper/main.tex), [`research/paper/depth_contact/main.tex`](../research/paper/depth_contact/main.tex), [`research/paper/ieee/main.tex`](../research/paper/ieee/main.tex).

### 2.2 Demonstration pairs

Leader joint commands are actions. Follower joint readings are states. A demonstration set is

\[
\mathcal{D} = \{(\mathbf{o}_t, \mathbf{a}_t)\}.
\]

Episode arrays are `state.npy` and `action.npy`, each float32 of shape \([T, 6]\). Wrist depth, when recorded, is `wrist_depth.npy`.

### 2.3 Success proportion

For \(k\) successes in \(n\) trials the point estimate is

\[
\hat p = \frac{k}{n}.
\]

Rates are reported as counts. Training loss is a diagnostic and is not a manipulation score. See Section 11.

---

## 3. Action Chunking Transformer

Theory: conditional variational autoencoder over a horizon of joint targets, after Zhao et al. (2023), with the LeRobot-aligned defaults used by this repository.

Implementation: [`so101/models/act.py`](../so101/models/act.py), optional Flax path in [`so101/models/act_jax.py`](../so101/models/act_jax.py), training in [`so101/train.py`](../so101/train.py).

### 3.1 Architecture constants

| Quantity | Default |
|---|---|
| Joints | 6 |
| Chunk size \(K\) | 100 |
| Model width | 512 |
| Attention heads | 8 |
| Feed-forward width | 3200 |
| Encoder layers | 4 |
| Decoder layers | 1 |
| VAE encoder layers | 4 |
| Latent width | 32 |
| Dropout | 0.1 |
| KL weight \(\beta\) | 10 |
| Backbone | ResNet-18 with frozen batch-norm, or a tiny CNN |
| Image size | \(224 \times 224\) |
| Temporal-ensemble coefficient | 0.01 |
| Depth maximum | 2000 mm |
| Pre-norm | false (post-norm) |

Transformer matrices with more than one dimension are initialized by Xavier uniform initialization. Learned positional embeddings are drawn as \(\mathcal{N}(0, 0.02^2)\). If a token sequence is longer than the stored embedding, the embedding is linearly interpolated along the sequence axis:

\[
\mathrm{pos}' = \mathrm{interpolate}(\mathrm{pos},\ \mathrm{length}=n).
\]

### 3.2 Image and depth preprocessing

RGB is resized to \(224 \times 224\) with area interpolation, scaled to \([0,1]\), and, unless the tiny backbone is selected, standardized by the ImageNet statistics

\[
\mu = (0.485,\ 0.456,\ 0.406), \qquad
\sigma = (0.229,\ 0.224,\ 0.225),
\]

\[
\tilde I_c = \frac{I_c / 255 - \mu_c}{\sigma_c}.
\]

Depth is resized with nearest-neighbour interpolation. Non-positive samples are set to zero, then

\[
\tilde D = \frac{\mathrm{clip}(D,\ 0,\ D_{\max})}{\max(D_{\max},\ 1)},
\qquad D_{\max} = 2000\ \mathrm{mm}.
\]

When depth tokens are enabled, a three-layer strided CNN maps the single-channel map to model width. Its spatial grid is pooled by adaptive average pooling onto one camera's RGB token grid and concatenated to the image tokens.

### 3.3 State and action standardization

Per-joint dataset statistics are computed separately for states and actions in [`so101/dataset/stats.py`](../so101/dataset/stats.py):

\[
\mu_j = \frac{1}{N}\sum_{i=1}^{N} x_{ij},
\qquad
s_j = \max\!\left(\sqrt{\frac{1}{N}\sum_{i=1}^{N}(x_{ij}-\mu_j)^2},\ 10^{-6}\right).
\]

The implementation uses the population standard deviation (`ndarray.std`, default divisor \(N\)).

The default training mode is min-max normalization, computed on the training episodes only. For each joint,

\[
c_j = \frac{x^{\max}_j + x^{\min}_j}{2},
\qquad
h_j = \max\!\left(\frac{x^{\max}_j - x^{\min}_j}{2},\ 10^{-4}\right).
\]

The stored `state_mean` and `action_mean` are these centres, and the stored standard deviations are these half-ranges. The normalized value is then clipped:

\[
\tilde x_j = \mathrm{clip}\!\left(\frac{x_j - c_j}{h_j},\ -1,\ 1\right).
\]

This maps the observed training range onto \([-1, 1]\). The comment in the trainer also mentions the 1st and 99th percentiles; the implemented limits are the sample minimum and maximum.

If the mode is not min-max, the Gaussian statistics above are stored and the clip to \([-1, 1]\) is not applied.

At inference, the inverse map is the same for both modes:

\[
\tilde{\mathbf{q}} = \frac{\mathbf{q} - \boldsymbol{\mu}_q}{\mathbf{s}_q},
\qquad
\hat{\mathbf{a}} = \hat{\mathbf{a}}_{\mathrm{norm}} \odot \mathbf{s}_a + \boldsymbol{\mu}_a.
\]

Chunk targets beyond the end of an episode are padded with zeros, and the loss mask is 1 only on the valid prefix.

### 3.3.1 Training augmentation

During training, RGB views share one photometric draw and one crop. The crop scale is uniform on \([0.92, 1]\). Brightness and contrast are uniform on \([0.85, 1.15]\), and the additive shift is uniform on \([-12, 12]\):

\[
I' = \mathrm{clip}(I \cdot c_{\mathrm{contrast}} \cdot c_{\mathrm{brightness}} + b,\ 0,\ 255).
\]

Depth uses the same crop coordinates and nearest-neighbour resize, and is not photometrically jittered. Validation and inference skip this augmentation. Implementation: [`so101/train.py`](../so101/train.py).

### 3.3.2 JAX trainer

The Flax ACT path uses the same L1 and KL formulas. Optimization is AdamW with weight decay \(10^{-4}\). Both the backbone learning rate and the remaining learning rate default to \(10^{-5}\) on this path. Gradients are clipped by global norm to 1.0 before the update. The JAX backbone is the tiny CNN. Implementation: [`so101/jax_train.py`](../so101/jax_train.py), [`so101/models/act_jax.py`](../so101/models/act_jax.py).

### 3.4 Latent encoder and reparameterization

During training the CVAE encoder reads the current state and the action chunk and produces a diagonal Gaussian

\[
q_\phi(z \mid \mathbf{q}_t, \mathbf{a}_{t:t+K}) = \mathcal{N}(\boldsymbol{\mu}, \mathrm{diag}(\boldsymbol{\sigma}^2)).
\]

The log-variance is clamped to \([-10, 10]\). Sampling uses the reparameterization

\[
\boldsymbol{\sigma} = \exp\!\big(\tfrac12 \log \boldsymbol{\sigma}^2\big),
\qquad
z = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\varepsilon},
\qquad
\boldsymbol{\varepsilon} \sim \mathcal{N}(0, I).
\]

At inference the latent is the prior mean, \(z = 0\).

### 3.5 Closed-form KL to the unit Gaussian

For a diagonal Gaussian against \(\mathcal{N}(0, I)\),

\[
\mathrm{KL}\big(q_\phi \,\|\, \mathcal{N}(0,I)\big)
=
-\frac12 \sum_{j=1}^{d_z}
\big(1 + \log \sigma_j^2 - \mu_j^2 - \sigma_j^2\big).
\]

The code evaluates the equivalent form

\[
\mathrm{kl}
=
-\frac12 \big(1 + \log\boldsymbol{\sigma}^2 - \boldsymbol{\mu}^2 - \exp(\log\boldsymbol{\sigma}^2)\big),
\]

sums over the latent dimension, and averages over the batch. This is the KL term of the ACT objective.

### 3.6 Reconstruction loss

The decoder predicts a chunk \(\hat{\mathbf{a}}_{t:t+K}\). With a validity mask \(m\) over padded chunk positions,

\[
\mathcal{L}_1
=
\frac{\sum \lvert \hat{\mathbf{a}} - \mathbf{a} \rvert \odot m}
{\max\!\big(\sum m,\ 1\big)}.
\]

The sum runs over batch, time, and joints. The mask is broadcast across joints.

### 3.7 ACT objective

The training loss is

\[
\mathcal{L}_{\mathrm{ACT}}(\theta)
=
\mathbb{E}_{(\mathbf{o}_t,\mathbf{a}_{t:t+K})\sim\mathcal{D}}
\big[\lVert \hat{\mathbf{a}}_{t:t+K} - \mathbf{a}_{t:t+K} \rVert_1\big]
+
\beta\,
\mathrm{KL}\big(q_\phi(z \mid \mathbf{q}_t, \mathbf{a}_{t:t+K}) \,\|\, \mathcal{N}(0,I)\big),
\]

with \(K = 100\) and \(\beta = 10\). The implemented scalar is `l1 + kl_weight * kl`.

### 3.8 Optimization

AdamW minimizes \(\mathcal{L}_{\mathrm{ACT}}\). The backbone and the remaining parameters use separate learning rates:

| Parameter group | Learning rate | Weight decay |
|---|---|---|
| Vision backbone | \(10^{-5}\) | \(10^{-4}\) |
| Rest of the network | \(10^{-4}\) | \(10^{-4}\) |

The methods note records a single AdamW learning rate of \(10^{-5}\). The trainer uses the two-group schedule above. Fine-tuning from a checkpoint multiplies both learning rates by \(0.1\).

The learning-rate multiplier is linear warmup followed by cosine decay. Warmup length is

\[
w = \max\!\big(1,\ \min(500,\ \lfloor T_{\mathrm{steps}}/5 \rfloor)\big).
\]

For step \(s\),

\[
\lambda(s)
=
\begin{cases}
(s+1)/w & s < w, \\[4pt]
r_{\min} + (1-r_{\min})\,\dfrac12\big(1 + \cos(\pi \min(1, p))\big) & s \ge w,
\end{cases}
\]

where \(r_{\min} = 0.01\) and

\[
p = \frac{s - w}{\max(1,\ T_{\mathrm{steps}} - w)}.
\]

Episodes are split at episode level. The validation count is

\[
n_{\mathrm{val}} = \mathrm{round}(n_{\mathrm{pool}} \cdot 0.2),
\]

with a seeded generator. The checkpoint with the lowest validation L1 is retained as `best_val`. Correction episodes supplied for DAgger fine-tuning are forced into the training split.

### 3.9 Temporal ensembling

When the ensemble coefficient \(m\) is set, overlapping chunks are combined with exponential weights

\[
w_i = \exp(-m\, i), \qquad i = 0,\ldots,K-1,
\]

with default \(m = 0.01\). Older predictions receive the larger weight, matching ACT Algorithm 2 as implemented for LeRobot.

Let \(c\) be the number of predictions already stored for a chunk slot. The running ensemble is updated by the cumulative-weight form of a weighted average:

\[
\hat a
\leftarrow
\frac{
\hat a \sum_{i=0}^{c-1} w_i
+
a_{\mathrm{new}}\, w_c
}{
\sum_{i=0}^{c} w_i
}.
\]

The count is capped at the chunk size. The first stored action of the ensemble is emitted, then the ensemble is shifted by one step.

Reactive evaluation sets the executed prefix to 1 and clears the ensemble, so each step is an unblended prediction. The `act25` and `act200` recipes keep the ensemble.

### 3.10 Action queue

When temporal ensembling is disabled, the policy stores a prefix of the predicted chunk and emits one action per step. It does not replan until that queue is empty. The chunk length is \(K\); the executed prefix length is \(n_a \le K\).

### 3.11 Exponential moving average of actions

The low-pass wrapper keeps the previous command \(\mathbf{a}^{-}\) and forms

\[
\mathbf{a}_t = \alpha\, \mathbf{a}^{\mathrm{raw}}_t + (1-\alpha)\, \mathbf{a}^{-}_{t-1}.
\]

If a maximum step \(\Delta\) is configured, the change from the previous filtered command is clipped:

\[
\mathbf{a}_t
=
\mathbf{a}^{-}_{t-1}
+
\mathrm{clip}\!\big(\mathbf{a}_t - \mathbf{a}^{-}_{t-1},\ -\Delta,\ \Delta\big).
\]

The `act25` and `act200` recipes use \(\alpha = 0.3\). Reactive mode uses \(\alpha = 0\), which disables this filter. Implementation: [`so101/policy_wrappers.py`](../so101/policy_wrappers.py).

### 3.12 Free-space scaling

While the valid-depth median is at or above `enter_mm` (default 180 mm), or when no depth frame is available, the first five joints are scaled about the current state:

\[
a_j \leftarrow q_j + s\,(a_j - q_j), \qquad j < 5.
\]

Below the entry depth the scale is forced to 1. The gripper command is left unchanged. The default free-space scale in the wrapper is 2; the shipped ACT recipes set it to 1, which is the identity.

### 3.13 Asynchronous replan

A chunk queue may start the next prediction when the remaining queue length falls to a replan threshold, overlapping inference with execution. This changes timing, not the action equation. The `act25` and `act200` recipes record threshold 25; reactive mode records threshold 1. With temporal ensembling enabled, the ensemble path still blends every step, and the recorded prefix length is informational.

---

## 4. Other learned policies

### 4.1 Behaviour cloning

The imitation objective shared by the chunked policies is supervised prediction of demonstrated actions. For a deterministic predictor the elementary form is

\[
\mathcal{L}_{\mathrm{BC}}
=
\mathbb{E}_{(\mathbf{o},\mathbf{a})\sim\mathcal{D}}
\big[\ell(\pi_\theta(\mathbf{o}), \mathbf{a})\big].
\]

ACT realizes \(\ell\) as the masked L1 loss of Section 3.6, plus the KL regularizer. Distillation of phase-mix rollouts retrains ACT on the mixed arm actions (Section 5.5).

### 4.2 SmolVLA

SmolVLA is fine-tuned on the local demonstrations after conversion to the LeRobot layout. Depth is omitted from that export. Evaluation uses the camera names and the task string used at recording. The repository treats the fine-tuned model as a frozen map \(\mathbf{a}_t = \pi_\theta(\mathbf{o}_t)\) and does not reimplement its flow-matching objective. The literature description used by this project is that SmolVLA is a compact vision-language-action model; the governing training loss remains inside the external trainer invoked by the conversion and training scripts.

Sources: [`docs/methods.md`](methods.md), [`docs/algorithms.md`](algorithms.md), [`so101/models/smolvla_wrap.py`](../so101/models/smolvla_wrap.py), [`so101/convert_lerobot.py`](../so101/convert_lerobot.py).

### 4.3 OpenVLA-OFT and LoRA

OpenVLA-OFT fine-tuning is configured as a low-rank adaptation of a 7B base. A weight matrix \(W_0 \in \mathbb{R}^{d \times k}\) is adapted by

\[
W = W_0 + \frac{\alpha_{\mathrm{LoRA}}}{r} BA,
\qquad
B \in \mathbb{R}^{d \times r},\quad
A \in \mathbb{R}^{r \times k},
\]

with rank \(r = 32\) and batch size 1 in the recorded configuration. Only \(A\) and \(B\) are trained. The IEEE manuscript records this configuration and states that no OpenVLA checkpoint is treated as a scored policy.

The LoRA update above is the standard low-rank form of that adaptation. The project stores the rank and does not expand the adapter algebra further.

### 4.4 Language and skill planners

A high-level Gemini policy periodically proposes a language task string from camera frames. Joint commands still come from a local SmolVLA checkpoint. The language model is an external conditional generator; the local mathematics is the substitution of the returned task string into the SmolVLA condition.

A skill policy returns a discrete skill. The joint-space executor applies the motion that skill names, including depth grasp and a stored place pose. Discrete labels used by the interface include lateral moves, grasp, lift, and place. The place pose is a stored joint vector, not a learned regression.

Sources: [`so101/gemini_hl_policy.py`](../so101/gemini_hl_policy.py), [`so101/gemini_skills_policy.py`](../so101/gemini_skills_policy.py), [`config/gemini_hl.yaml`](../config/gemini_hl.yaml), [`config/gemini_skills.yaml`](../config/gemini_skills.yaml), [`config/place_qpos.yaml`](../config/place_qpos.yaml).

---

## 5. Imitation correction

### 5.1 Dataset aggregation

DAgger, after Ross et al. (2011), labels states visited by the current policy with expert actions and aggregates them into the training set. The proposal specializes this to gated contact-phase corrections:

\[
\mathcal{D}_{k+1}
=
\mathcal{D}_k
\cup
\big\{(\mathbf{o}_t, \mathbf{a}^{\mathrm{h}}_t) : g_t = 1,\ \text{rollout in iteration } k\big\},
\]

and retrains an RGB-only ACT policy on \(\mathcal{D}_{k+1}\). The geometric correction is then available without the depth sensor at test time.

### 5.2 Human-gated DAgger

HG-DAgger, after Kelly et al. (2019), stores expert corrections only. The policy rolls out on the follower. When the operator pauses, the leader is moved onto the held follower pose, torque is released, and only correction frames are stored. Autonomous frames are not saved as demonstrations.

Leader synchronization interpolates from the leader pose \(\mathbf{q}^{\mathrm{L}}\) to the held follower pose \(\mathbf{q}^{\mathrm{F}}\):

\[
\mathbf{q}(\alpha) = (1-\alpha)\,\mathbf{q}^{\mathrm{L}} + \alpha\,\mathbf{q}^{\mathrm{F}},
\qquad
\alpha = \frac{i}{n},\quad i = 1,\ldots,n.
\]

The default is \(n = 40\) steps of \(0.04\,\mathrm{s}\), about \(1.6\,\mathrm{s}\). Implementation: [`so101/leader_sync.py`](../so101/leader_sync.py), [`so101/dagger.py`](../so101/dagger.py).

### 5.3 Depth pseudo-DAgger

While the base policy acts, a wrist-depth blob servo nudges lateral and vertical joints. The shipped collector uses the constants in [`config/pseudo_dagger.yaml`](../config/pseudo_dagger.yaml). Dataclass defaults differ and are listed beside them.

| Quantity | Shipped YAML | Dataclass default |
|---|---|---|
| Approach band | 80 mm to 1100 mm | 80 mm to 520 mm |
| Target depth | 150 mm | 120 mm |
| Lateral gain | 4.0 deg per normalized offset | 10.0 |
| Vertical gain | 0.03 deg/mm | 0.06 deg/mm |
| Maximum nudge | 1.5 deg | 5.0 deg |
| Log threshold | 0.35 deg | 0.35 deg |
| Blend | 0.6 | 1.0 |
| Action scale | 0.25 | 1.0 |

The lateral nudge on a tracked joint is

\[
\delta_i = \mathrm{clip}\big(\sigma_i\, \kappa_{\mathrm{lat}}\, o_x,\ -\Delta_{\max},\ \Delta_{\max}\big),
\]

and the vertical nudge is

\[
\delta_i = \mathrm{clip}\big(\sigma_i\, \kappa_{\mathrm{vert}}\, (d - d^\star),\ -\Delta_{\max},\ \Delta_{\max}\big).
\]

The corrected command blends the nudge onto the base action:

\[
a_i \leftarrow a^{\mathrm{base}}_i + b\, \delta_i,
\qquad
b = \mathrm{clip}(\texttt{blend},\ 0,\ 1).
\]

A frame is stored when the largest absolute nudge satisfies

\[
\lVert \boldsymbol{\delta} \rVert_{\infty} \ge 0.35^\circ.
\]

Before the servo runs, arm motion can be slowed toward the current state:

\[
a_j \leftarrow q_j + s\,(a_j - q_j),
\qquad
s = \mathrm{clip}(\texttt{action\_scale},\ 0.05,\ 1).
\]

Implementation: [`so101/pseudo_dagger.py`](../so101/pseudo_dagger.py).

### 5.4 Correction merge

DAgger fine-tuning merges demonstrations with correction episodes, keeps correction episodes in the training split, and writes a new checkpoint initialized from the baseline `best_val` weights.

### 5.5 Distillation

The skill-router notes specify behaviour cloning of mixed arm actions into one ACT policy. Teacher rollouts supply the targets. Gripper labels stay discrete. The distilled network is trained with the ACT objective of Section 3.7.

---

## 6. Depth contact control

Theory: proportional image-based visual servoing on one scalar range feature, after the visual-servo formulation cited by the research proposal (Chaumette and Hutchinson, 2006), embedded in a learned policy.

Implementation: [`so101/depth_grasp.py`](../so101/depth_grasp.py), [`so101/hybrid_policy.py`](../so101/hybrid_policy.py), [`config/hybrid_grasp.yaml`](../config/hybrid_grasp.yaml).

### 6.1 Centred region of interest

For ROI fraction \(\rho\), clipped to \([0.05, 1]\),

\[
r_h = \max(1,\ \lfloor H\rho \rfloor),
\qquad
r_w = \max(1,\ \lfloor W\rho \rfloor),
\]

and the window is centred in the image. The shipped hybrid fraction is \(\rho = 0.30\).

### 6.2 ROI median

\[
d_t
=
\operatorname{median}
\big\{
\mathbf{D}_t[u,v]
:
(u,v)\in\mathcal{R},\
d_{\min} \le \mathbf{D}_t[u,v] \le d_{\max}
\big\}.
\]

If no valid pixel remains, the measurement is undefined and the controller abstains.

The shipped hybrid valid range is \(d_{\min} = 105\) mm and \(d_{\max} = 2000\) mm. The proposal appendix that describes an earlier threshold controller lists 40 mm to 2000 mm.

### 6.3 Nearest depth blob

When tracking is enabled, the controller uses the nearest valid cluster. Inside the tracking ROI, let \(z_{\min}\) be the minimum valid depth, or the percentile at `near_pct` when that value is positive and clipped to \([0, 50]\). The blob is

\[
\mathcal{B}
=
\big\{
(u,v) : d_{\min} \le D[u,v] \le d_{\max},\
D[u,v] \le z_{\min} + \max(b, 1)
\big\},
\]

where \(b\) is the tracking band in millimetres. The contact feature is the median of the blob. The centroid is converted to a normalized image offset:

\[
o_x = \frac{c_x - (W-1)/2}{\max(W/2,\ 1)},
\qquad
o_y = \frac{c_y - (H-1)/2}{\max(H/2,\ 1)}.
\]

An offset of \(\pm 1\) is approximately the image edge. Positive \(o_x\) is to the right of centre; positive \(o_y\) is downward.

Shipped tracking values: ROI fraction 0.55, band 25 mm.

### 6.4 Finger-pad depth

When gripper depth is ignored, the lower left and lower right image bands are inspected. Samples are kept when they lie in \([\max(d_{\min}, 90),\ 165]\) mm. If each side has at least 40 samples, the finger-pad depth is the median of the concatenated samples.

### 6.5 Front-surface blob

Given a finger-pad depth \(d_f\), a central patch is reduced to its valid median \(d_c\). If \(d_c > d_f + 20\) mm, pixels farther than \(d_f + 15\) mm are retained, a near cut is the 5th percentile of those pixels, and the blob keeps pixels at most \(\max(b, 1)\) mm beyond that cut. Otherwise the valid patch is the blob. The median and the normalized centroid become the contact feature.

### 6.6 Grasp-height error model

Let \(z_t\) be the height of the fingertip plane above the support surface, and let \(z^\star\) be the height at which closure succeeds. The policy does not observe \(z_t\) directly.

**Assumption (contact-phase geometry).** During the final descent, (i) the target or the support surface occupies the majority of the measurement region, (ii) the optical axis is approximately normal to the support, or approximately aligned with the approach in the later manuscript, and (iii) a usable fraction of the region returns valid depth.

Under that assumption the proposal writes

\[
d_t = z_t + \delta_{\mathrm{cam}} + \eta_t,
\]

where \(\delta_{\mathrm{cam}}\) is the fixed camera-to-fingertip offset along the optical axis and \(\eta_t\) is sensor noise of a few millimetres at the working range. With \(d^\star = z^\star + \delta_{\mathrm{cam}}\), the observable error

\[
e_t = d_t - d^\star
\]

is an unbiased estimate of the unobservable height error \(z_t - z^\star\), up to the noise term. Depth is a contact proxy in this geometric sense: it measures the height error whose correction a force signal would otherwise drive. When the assumption fails, the controller can abstain.

The effective target may be shifted by a pre-close push:

\[
d^\star_{\mathrm{eff}} = d^\star - d_{\mathrm{push}},
\qquad
e_t = d_t - d^\star_{\mathrm{eff}}.
\]

The shipped push is 0 mm.

### 6.7 Hybrid policy as a switched law

**Definition (depth-gated hybrid policy).** Let \(\pi_\theta\) be a frozen base policy and \(c_\psi\) a contact law. The hybrid action is

\[
\mathbf{a}_t
=
(1-g_t)\,\pi_\theta(\mathbf{o}_t)
+
g_t\, c_\psi\big(\pi_\theta(\mathbf{o}_t),\ \mathbf{q}_t,\ d_t\big),
\qquad
g_t \in \{0,1\},
\]

where \(g_t\) depends on depth history, state history, and a discrete phase. The proposal names the phases idle, grasp, close, and done. The implementation also uses grasping, closing, reopening, fuse, and place states.

### 6.8 Proportional vertical law

The contact law acts on a vertical subset, shipped as `shoulder_lift` and `elbow_flex`:

\[
c_\psi(\mathbf{a}, \mathbf{q}, d)_j
=
\begin{cases}
q_j + \mathrm{clip}\big(\sigma_j\, \kappa\, (d - d^\star),\ -\Delta_{\max},\ \Delta_{\max}\big)
& j \in \mathcal{V}, \\
a^{\mathrm{closed}}
& j = \texttt{gripper},\ \text{phase close}, \\
a_j
& \text{otherwise}.
\end{cases}
\]

The correction is applied around the current state rather than around the base action, so a stale chunk target is not chased.

Equivalently, the depth-contact and IEEE manuscripts write the vertical increment as

\[
\Delta q_j
=
\mathrm{clip}\big(\sigma_j\, \kappa\, e_t,\ -\Delta_{\max},\ \Delta_{\max}\big),
\qquad
j \in \{\text{lift},\ \text{elbow}\}.
\]

Shipped hybrid constants: \(\kappa = 0.40\) deg/mm, \(\sigma = +1\) on both vertical joints, \(\Delta_{\max} = 5.0\) deg, target \(d^\star = 155\) mm, entry 200 mm, exit 350 mm, tolerance 8 mm, hold length 40 frames.

The proposal appendix for the earlier overwrite controller lists \(\kappa = 0.10\) deg/mm, target 95 mm, exit 300 mm, tolerance 28 mm, hold length 20 frames, gripper closed value 2.0, and approach damping 0.35. Those values describe that earlier specification. The shipped fusion controller uses the hybrid YAML values above.

### 6.9 Lateral and vertical-image servoing

The lateral increment steers the blob toward the image centre:

\[
\Delta q_i
=
\mathrm{clip}\big(\sigma_i\, \kappa_{\mathrm{lat}}\, (o_x - o_x^{\mathrm{bias}}),\ -\Delta_{\mathrm{lat}},\ \Delta_{\mathrm{lat}}\big).
\]

Shipped values: \(\kappa_{\mathrm{lat}} = 14\) deg per normalized offset, \(\sigma = -1\) on `shoulder_pan`, lateral cap 2.5 deg, close bias 0.

If vertical image tracking is enabled, the same form is applied to \(o_y\).

When a pan limit is positive, the lateral command is clipped to an anchor captured at grasp entry:

\[
q_i \leftarrow \mathrm{clip}(q_i + \Delta q_i,\ q_i^{\mathrm{anchor}} - L,\ q_i^{\mathrm{anchor}} + L).
\]

The shipped pan limit is 0, so this clamp is inactive in the hybrid configuration.

### 6.10 Fusion

The shipped bag-clip controller blends the depth correction with the base action instead of fully overwriting it. Let

\[
\Delta a_i = a_i - q_i
\]

be the base increment and \(\Delta d_i\) the depth increment. With fusion weight \(w = \mathrm{clip}(w_0,\ 0,\ 1)\), shipped \(w_0 = 0.85\),

\[
\Delta^{\mathrm{fuse}}_i
=
w_i\, \Delta a_i + (1-w_i)\, \Delta d_i.
\]

Lateral joints use

\[
w_{\mathrm{lat}}
=
\begin{cases}
\mathrm{clip}(w - 0.30,\ 0.05,\ 1) & \lvert o_x - o_x^{\mathrm{bias}} \rvert > 0.05, \\
w & \text{otherwise}.
\end{cases}
\]

Vertical fusion is applied only when the measurement is at or below the exit depth and the absolute depth error is at least `fuse_vert_min_err_mm` (shipped 25 mm). Otherwise the vertical increment stays the base increment.

The fused command is rate-limited about the current state:

\[
a_i \leftarrow q_i + \mathrm{clip}(\Delta^{\mathrm{fuse}}_i,\ -\Delta^{\mathrm{step}}_i,\ \Delta^{\mathrm{step}}_i),
\]

with arm step 6.0 deg and gripper step 10.0 deg. It is then smoothed:

\[
\mathbf{a} \leftarrow \alpha\, \mathbf{a} + (1-\alpha)\, \mathbf{a}_{\mathrm{prev}},
\qquad
\alpha = \mathrm{clip}(0.60,\ 0.05,\ 1).
\]

The gripper increment starts as the base increment. If force-open is configured and the gripper has not yet been seen open, the gripper target is the open value. If the gripper has been seen open, the absolute depth error is at most `fuse_close_err_mm` (shipped 14 mm), and the blob is centred within the configured offset limits, the gripper target becomes the closed value.

After a confirmed grasp, place mode returns the base policy without depth fusion and clears the smoothing history.

### 6.11 Approach damping

While approaching, arm commands are shrunk toward the current state:

\[
a_j \leftarrow q_j + s\,(a_j - q_j),
\qquad
s = \mathrm{clip}(\texttt{approach\_dampen},\ 0.05,\ 1).
\]

The shipped hybrid damping is 1.0, so the hybrid approach is not shrunk. The proposal appendix lists 0.35 for the earlier controller. Phase-mix uses 0.35 below its damping depth (Section 7.8).

### 6.12 Threshold automaton

The threshold gate takes control when the range falls to the entry depth, releases when the range rises to the exit depth, and starts closure when the absolute depth error is inside the tolerance band. The proposal draws this as

```text
idle  -- d_t <= d_enter -->  grasp
grasp -- d_t >= d_exit  -->  idle
grasp -- |d_t - d*| <= tau --> close
close -- after n_hold steps --> done
```

The implemented machine is richer: warmup hold, fusion while the scene is inside the working band, settle frames after closure, stall detection, reopen and retreat after a miss, and place after a held grasp. The inequalities above remain the geometric entry conditions of that machine.

### 6.13 Grasp stall and hold

A stall is declared when the measured gripper differs from the commanded closed value by at least the stall gap:

\[
\lvert g_{\mathrm{meas}} - g_{\mathrm{closed}} \rvert \ge g_{\mathrm{stall}}.
\]

The shipped hybrid stall gap is 4.0. An empty pinch is associated with a measured gripper at or below `empty_grip_max` (shipped 25). Gripper stability uses a tolerance of 1.5. The controller records that the gripper was open once the measurement exceeds `open_seen_min` (shipped 40). Place release uses `place_release_min` (shipped 45).

A held jaw may be recognized when the measurement is near the closed pose or stopped short of it. The dense-reward helper treats the jaw as held when

\[
\lvert g - g_{\mathrm{closed}} \rvert \le g_{\mathrm{stall}}
\]

or

\[
g_{\mathrm{closed}} < g \le g_{\mathrm{closed}} + 15.
\]

Closedness, used by the dense reward, is

\[
c
=
\mathrm{clip}\!\left(
\frac{g_{\mathrm{open}} - g}{\max(g_{\mathrm{open}} - g_{\mathrm{closed}},\ 10^{-3})},
\ 0,\ 1
\right).
\]

### 6.14 Miss, reopen, and retry

After a miss, the arm is held at the measured pose, the vertical joints retreat by

\[
\Delta q_j = \mathrm{clip}(-\sigma_j\, r_{\mathrm{retreat}},\ -\Delta_{\max},\ \Delta_{\max}),
\]

and the gripper is opened. The shipped retreat is 3.0 deg, reopen duration 20 frames, settle duration 12 frames, and retry count 2.

### 6.15 Rate-limited smoothing

Outside fusion, a target command is limited about the current state and then blended with the previous command by the same smoothing coefficient \(\alpha\).

### 6.16 Chunk interaction, flush, and blend

The base policy executes a chunk planned at an earlier step. If the override moves the arm during that chunk, the remaining queued actions were planned for a trajectory the arm is no longer on. Temporal ensembling averages overlapping chunks and does not remove that mismatch.

Three hand-back rules are specified:

1. **Overwrite.** The current command is the contact law while the gate is active, and the base command otherwise.
2. **Flush.** The base action queue is emptied on the transitions that return control, so the next base action is replanned from the corrected state.
3. **Blend.** During a hand-back window,

\[
\mathbf{a}_t = \lambda_t\, \pi_\theta(\mathbf{o}_t) + (1-\lambda_t)\, c_\psi(\cdot),
\]

with \(\lambda_t\) ramping from 0 to 1.

These rules are part of the controller design described by the papers. The shipped fusion law of Section 6.10 is the blend that the hybrid configuration actually evaluates on every fused step, with a constant weight rather than a ramp.

### 6.17 Learned gate specified by the proposal

The proposal replaces the threshold automaton by

\[
g_t = \mathbf{1}\big[\sigma(f_\phi(\mathbf{x}_t)) > 0.5\big],
\]

with features

\[
\mathbf{x}_t = \big(d_t,\ \dot d_t,\ \nu_t,\ \mathbf{q}_t,\ \hat a^{\mathrm{grip}}_{t:t+K}\big),
\]

where \(\nu_t\) is the valid-pixel fraction of the ROI and the last term is the base policy's predicted gripper trajectory. Closure onset \(t_c\) is the first step at which the leader gripper command drops below the closed threshold. The contact phase is labelled on \([t_c - \Delta_{\mathrm{pre}},\ t_c + \Delta_{\mathrm{post}}]\). The classifier is specified as a small MLP or GRU trained with class-weighted cross-entropy, followed by hysteresis.

The implemented learned switch is the skill router of Section 8, which uses depth features and gripper angle rather than this full feature vector.

### 6.18 Simulation plant used to check the law

The controller-response figure drives the implemented law against a one-dimensional plant. That curve checks descent, convergence, and closure. It is not a robot success measurement. Source: [`research/scripts/make_figures.py`](../research/scripts/make_figures.py).

### 6.19 Alternate grasp configurations

The same equations are reused with different constants.

| Configuration | Entry | Target | Exit | Tolerance | Vertical gain | Notes |
|---|---|---|---|---|---|---|
| Class defaults in `DepthGraspConfig` | 180 mm | 95 mm | 280 mm | 15 mm | 0.08 deg/mm | lateral gain 8, pan sign \(+1\), max step 4 deg |
| [`config/center_depth_grasp.yaml`](../config/center_depth_grasp.yaml) | 160 mm | 119 mm | 320 mm | 8 mm | 0.35 deg/mm | lateral gain 28, vertical image gain 12, close only if \(\lvert o_x \rvert \le 0.08\) |
| [`config/sim_bag_clip_grasp.yaml`](../config/sim_bag_clip_grasp.yaml) | 200 mm | 110 mm | 350 mm | 8 mm | class or file value | pre-close push 12 mm, fusion off |
| [`config/sim_tabletop_grasp.yaml`](../config/sim_tabletop_grasp.yaml) | 250 mm | 80 mm | 400 mm | 15 mm | class or file value | ROI fraction 0.35, minimum depth 30 mm, pre-close push 8 mm |

### 6.20 Depth unit scale

Raw depth is multiplied into millimetres before any depth feature is computed:

\[
D_{\mathrm{mm}} = \mathrm{clip}(s\, D_{\mathrm{raw}},\ 0,\ 65535).
\]

The configured multiplier \(s\) is `CAMERA_DEPTH_SCALE`, default 1. The live resolver may replace it. With valid samples in \((0, 20000)\), let \(n_{\mathrm{mm}}\) be the count in \([70, 220]\) and \(n_{10}\) the count in \([1400, 2200]\), using the tip band 140 mm to 150 mm scaled by 10 and extended by 700. If at least 200 samples lie in the millimetre band and that count is at least the tenfold count, the scale is 1. If at least 200 samples lie in the tenfold band and that count exceeds twice the millimetre count, the scale is 0.1. If the configured scale is below 0.99, the valid median is at least 50, and the scaled median would fall below 40, the scale is forced to 1. Otherwise the configured scale is kept.

A stored dataset whose historical scale was about ten times too large is corrected by the same multiplication, with default factor 0.1, and the factor is recorded so the correction is not applied twice.

For camera matching, a depth frame whose valid median is below 90 and whose maximum is below 900 is multiplied by 10.

Dashboard colour uses the 95th percentile of valid depth when no maximum is given:

\[
D_{\max} = \mathrm{clip}(1.15\, P_{95},\ 300,\ 2000),
\]

then

\[
g = \mathrm{clip}(D,\ 0,\ D_{\max}) \cdot \frac{255}{\max(D_{\max},\ 1)}.
\]

The gray value is mapped through a colour map for display only.

Implementation: [`so101/zmq_rgbd.py`](../so101/zmq_rgbd.py), [`scripts/fix_dataset_depth_scale.py`](../scripts/fix_dataset_depth_scale.py), [`so101/sim/view_match.py`](../so101/sim/view_match.py).

### 6.21 Synthetic depth

MuJoCo depth in metres is converted by

\[
D_{\mathrm{mm}} = \mathrm{clip}(1000\, D_{\mathrm{m}},\ 0,\ D_{\max}).
\]

Samples beyond 95 percent of the maximum range are written as 0 so that the median ignores them. If rendering fails, the central third of the image is filled with the end-effector distance to the clip or the nearest cube, clipped to \([1, D_{\max}]\), or with 250 mm if that distance is unavailable. Implementation: [`so101/sim/depth.py`](../so101/sim/depth.py).

---

## 7. Residual reinforcement learning

Theory: Soft Actor-Critic, after Haarnoja et al. (2018), applied to a bounded joint residual on a frozen base policy. The residual is conditioned on proprioception and compact wrist-depth features, and optionally on a small wrist-image embedding. It does not observe force.

Implementation: [`so101/rl/residual_sac.py`](../so101/rl/residual_sac.py), [`so101/rl/residual_policy.py`](../so101/rl/residual_policy.py), [`so101/rl/dense_reward.py`](../so101/rl/dense_reward.py), [`so101/rl/phase_mix_policy.py`](../so101/rl/phase_mix_policy.py), [`config/residual_rl.yaml`](../config/residual_rl.yaml), [`config/phase_mix.yaml`](../config/phase_mix.yaml).

### 7.1 Residual observation

The proprioceptive feature has width 9:

\[
\boldsymbol{\phi}_t
=
\big(d^{\mathrm{n}}_t,\ o_x,\ o_y,\ q_1,\ldots,q_6\big).
\]

The normalized depth error is

\[
d^{\mathrm{n}}_t
=
\mathrm{clip}\!\left(
\frac{d_t - d^\star}{s_d},\ -3,\ 3
\right),
\qquad
s_d = 200\ \mathrm{mm}.
\]

If no blob is found, the feature uses \(d^{\mathrm{n}} = 1\) and zero offsets, then the six joint angles.

When the RGB option is enabled, the wrist image is resized to \(64 \times 64\), scaled by \(1/255\), and encoded to 32 dimensions. The observation is the concatenation, of width \(9 + 32 = 41\). A missing image contributes a zero embedding.

Phase-mix enables this RGB embedding. The plain residual configuration leaves it disabled, so its observation width is 9.

### 7.1.1 Wrist RGB embedding

The residual image path resizes the selected frame to \(64 \times 64\), converts it to channel-first layout, and scales it by \(1/255\). A three-layer strided CNN with ReLU activations and adaptive average pooling produces a 32-dimensional embedding. Implementation: [`so101/rl/rgb_encoder.py`](../so101/rl/rgb_encoder.py).

### 7.2 Dense depth reward

The per-step reward starts from a time penalty:

\[
r_t = -w_{\mathrm{time}}.
\]

If the blob is missing, a further penalty of \(0.5\) is applied and the step returns. Otherwise

\[
r_t
\leftarrow
r_t
- w_{\mathrm{center}} \lvert o_x \rvert
- w_{\mathrm{depth}}\, \frac{\lvert d_t - d^\star \rvert}{s_d}.
\]

The grasp band is

\[
\lvert d_t - d^\star \rvert \le \tau_{\mathrm{grasp}}.
\]

Inside that band, with closedness \(c\) from Section 6.13,

\[
r_t \leftarrow r_t + w_{\mathrm{close}}\, c - \tfrac12 w_{\mathrm{close}}\, (1-c).
\]

If the depth is in band, the jaw is held, and closedness exceeds \(0.5\), the step is marked grasped and \(w_{\mathrm{grasp}}\) is added. If that step is also terminal, the success bonus is added.

| Weight | Dataclass default | Phase-mix YAML | Residual YAML |
|---|---|---|---|
| \(w_{\mathrm{center}}\) | 1.0 | 1.5 | 1.5 |
| \(w_{\mathrm{depth}}\) | 1.0 | 1.5 | 1.5 |
| \(w_{\mathrm{time}}\) | 0.01 | 0.01 | 0.01 |
| \(w_{\mathrm{grasp}}\) | 2.0 | 5.0 | 5.0 |
| \(w_{\mathrm{close}}\) | 1.5 | 3.0 | 3.0 |
| Success bonus | 5.0 | 10.0 | 10.0 |
| Depth scale | 200 mm | 200 mm | 200 mm |
| Grasp tolerance | 30 mm, or hybrid `tol_mm` when copied | 35 mm | copied from the grasp config when present |
| Target depth | 120 mm | 105 mm | copied from the grasp config when present |

### 7.3 Gaussian actor and tanh squashing

The actor outputs a mean \(\boldsymbol{\mu}\) and a log standard deviation clamped to \([-5, 2]\). A sample is

\[
\boldsymbol{\zeta} \sim \mathcal{N}(\boldsymbol{\mu}, \mathrm{diag}(e^{2\log\boldsymbol{\sigma}})),
\qquad
\boldsymbol{\delta} = \Delta_{\max} \tanh(\boldsymbol{\zeta}).
\]

The log probability includes the change-of-variable term for the tanh squash:

\[
\log \pi(\boldsymbol{\delta} \mid \boldsymbol{\phi})
=
\sum_j
\left[
\log \mathcal{N}(\zeta_j;\ \mu_j, \sigma_j)
-
\log\big(1 - \tanh(\zeta_j)^2 + 10^{-6}\big)
\right].
\]

The deterministic action is \(\Delta_{\max} \tanh(\boldsymbol{\mu})\).

Plain residual training bounds the residual by 2.5 deg. Phase-mix bounds it by 4.0 deg. The proposal text describes a residual in \([-\Delta_{\max}, \Delta_{\max}]^6\); the actor realizes that bound by the tanh map.

### 7.4 Soft actor-critic targets

Two critics estimate \(Q_1\) and \(Q_2\). The bootstrap target uses the smaller target-critic value and the entropy term:

\[
y
=
r
+
(1 - \mathrm{done})\,
\gamma
\left(
\min\big(Q_1^{\mathrm{targ}}(\boldsymbol{\phi}', \boldsymbol{\delta}'),\ Q_2^{\mathrm{targ}}(\boldsymbol{\phi}', \boldsymbol{\delta}')\big)
- \alpha \log \pi(\boldsymbol{\delta}' \mid \boldsymbol{\phi}')
\right).
\]

The critic loss is the sum of mean squared errors:

\[
\mathcal{L}_Q
=
\mathrm{MSE}(Q_1, y) + \mathrm{MSE}(Q_2, y).
\]

The actor loss is

\[
\mathcal{L}_{\pi}
=
\mathbb{E}\big[\alpha \log \pi(\boldsymbol{\delta} \mid \boldsymbol{\phi}) - \min(Q_1, Q_2)\big].
\]

Target networks follow the online networks by Polyak averaging:

\[
\theta^{\mathrm{targ}}
\leftarrow
(1-\tau)\, \theta^{\mathrm{targ}} + \tau\, \theta.
\]

| Constant | Residual YAML | Phase-mix YAML |
|---|---|---|
| \(\gamma\) | 0.99 | 0.99 |
| \(\tau\) | 0.005 | 0.005 |
| Entropy coefficient \(\alpha\) | 0.05 | 0.15 |
| Learning rate | \(3 \times 10^{-4}\) | \(5 \times 10^{-4}\) |
| Hidden width | 128 | 128 |
| Batch size | 64 | 64 |
| Replay capacity | 50000 | 50000 |
| Updates per step | 1 | 2 |
| Update interval | 2 | 1 |
| Learning starts after | 256 transitions | 128 transitions |

The entropy coefficient is fixed. It is not adapted by a temperature loss.

### 7.5 Residual action composition

The base action is first scaled about the current state when the base scale is below 1:

\[
a_j \leftarrow q_j + s_{\mathrm{base}}\,(a_j - q_j), \qquad j < 5.
\]

The residual is then added:

\[
\mathbf{a}
\leftarrow
\mathbf{a}^{\mathrm{base}}
+
s_{\mathrm{res}}\, \boldsymbol{\delta}.
\]

Plain residual evaluation may then pass the result through the depth-grasp override. An exponential moving average with coefficient `low_pass_alpha` may follow, using the same form as Section 3.11.

### 7.6 Always-on residual

The always-on residual policy adds the scaled residual at every step, then optionally applies depth grasp near contact. Residual YAML uses base scale 0.55, residual scale 1.0, and low-pass coefficient 0.2.

### 7.7 Phase mixture

The proposal writes the depth-gated composition as

\[
\mathbf{a}_t
=
\begin{cases}
\pi_\theta(\mathbf{o}_t)
& d_t > d_{\mathrm{far}}\ \text{or the blob is missing}, \\[4pt]
\pi_\theta(\mathbf{o}_t) + \alpha\, \boldsymbol{\delta}_t(\boldsymbol{\phi}_t)
& d_{\mathrm{near}} < d_t \le d_{\mathrm{far}}, \\[4pt]
c_\psi(\pi_\theta(\mathbf{o}_t),\ \mathbf{q}_t,\ \mathbf{D}_t)
& d_t \le d_{\mathrm{near}}.
\end{cases}
\]

The implemented mid-band action is the scaled base plus the scaled residual, not necessarily the unscaled sum. The proposal's version 1.2 defaults are \(d_{\mathrm{far}} = 380\) mm and \(d_{\mathrm{near}} = 200\) mm. The shipped phase-mix configuration uses \(d_{\mathrm{far}} = 1000\) mm and \(d_{\mathrm{near}} = 105\) mm, matching the IEEE manuscript. The phase-mix class defaults, used only when a caller omits the configuration, are 280 mm and 180 mm.

If the depth-grasp phase is already grasping, closing, or done, the policy stays in the near band even if the measured depth rises.

Online updates are intended for mid-band transitions, so near-band overrides do not fill the residual buffer.

### 7.8 Mid-band damping and scaling

Phase-mix uses base scale 0.5 and residual scale 0.85. Below 260 mm, the mid-band base increment and the residual scale are both multiplied by 0.35:

\[
a_j \leftarrow q_j + 0.35\,(a_j - q_j),
\qquad
s_{\mathrm{res}} \leftarrow s_{\mathrm{res}} \cdot 0.35.
\]

The phase-mix low-pass coefficient is 0.25. Automatic closure in the mid band is disabled in the shipped phase-mix configuration, so the contact machine retains the jaw. The class default leaves automatic closure enabled.

### 7.9 Gripper gate

The optional automatic close uses the depth band around the reward target, the closed and open jaw values, the stall gap, and a hold length. Mid-band automatic close is the path disabled by the shipped phase-mix file. Implementation: [`so101/rl/gripper_gate.py`](../so101/rl/gripper_gate.py).

### 7.10 Milestone shaping in simulation

Simulation milestone reward uses distances in metres.

Approach is awarded once when the planar jaw-to-clip distance is below 0.06 m. The bonus is 0.1.

Grasp and lift are awarded once when that distance is below 0.04 m, the gripper command is at least 55, and the clip height has risen by at least 0.02 m from its reset height. The bonus is 0.3.

Moved is awarded once after grasp-and-lift, while the grasp is still held, when the planar distance from the clip to the bowl has decreased by at least 0.05 m relative to the distance at grasp. The bonus is 0.5.

At location is awarded once after the moved stage when the planar clip-to-bowl distance is below 0.08 m. The bonus is 0.7.

If the clip is in the bowl, the shaped reward is 1.0. Otherwise the shaped reward is the distance term plus the bonuses awarded on that step:

\[
r_{\mathrm{shape}}
=
\mathrm{clip}\!\left(1 - \frac{\lVert \mathbf{p}_{\mathrm{clip}} - \mathbf{p}_{\mathrm{bowl}} \rVert}{0.35},\ -0.5,\ 0.95\right).
\]

Human milestone scores take values in \(\{0,\ 0.1,\ 0.3,\ 0.5,\ 0.7,\ 1.0\}\) for none, approach, grasp and lift, moved, at location, and placed. The reported mean is the arithmetic mean of the recorded values. Implementation: [`so101/sim/milestone_reward.py`](../so101/sim/milestone_reward.py), [`so101/milestones.py`](../so101/milestones.py).

---

## 8. Skill router

Implementation: [`so101/rl/skill_gate.py`](../so101/rl/skill_gate.py), [`docs/learned_gate.md`](learned_gate.md).

### 8.1 Linear score and softmax

A two-hidden-layer network of width 32 maps the 9-D depth feature to four logits. The evaluated probabilities are

\[
(p_{\mathrm{far}},\ p_{\mathrm{mid}},\ p_{\mathrm{near}},\ p_{\mathrm{place}})
=
\mathrm{softmax}(f_\phi(\mathbf{x})),
\]

where

\[
\mathrm{softmax}(\boldsymbol{\ell})_i
=
\frac{e^{\ell_i}}{\sum_j e^{\ell_j}}.
\]

The IEEE manuscript writes the score as the linear form \(W\mathbf{x} + b\). The implemented head inserts two ReLU hidden layers before the logits; the softmax is the same normalization.

### 8.2 Cross-entropy

Labels are class indices. Training minimizes

\[
\mathcal{L}_{\mathrm{CE}}
=
-\log p_{y}
=
-\ell_y + \log \sum_j e^{\ell_j}.
\]

The reported fit accuracy is the fraction of labels equal to the predicted class.

### 8.3 Teacher labels

The phase label is recovered from wrist depth and gripper angle:

- If a near-depth frame has already been seen, or the current depth is at most the near threshold, and the gripper is at most 8.0, the label is place.
- Else if depth is missing or greater than the far threshold, the label is far.
- Else if depth is at most the near threshold, the label is near.
- Else the label is mid.

The router configuration uses far threshold 1000 mm and near threshold 105 mm, matching phase-mix.

### 8.4 Arm mixture weights

Place probability is added to the far weight, because place is executed by the base policy:

\[
w_{\mathrm{far}} = p_{\mathrm{far}} + p_{\mathrm{place}},
\qquad
w_{\mathrm{mid}} = p_{\mathrm{mid}},
\qquad
w_{\mathrm{near}} = p_{\mathrm{near}}.
\]

If depth is missing or above the far threshold, the near weight is set to zero. If depth is at most the near threshold, the far weight is set to zero. If the geometric phase is not near, the near weight is moved onto the mid weight and the near weight is set to zero, so the contact state machine is not advanced merely to score a blend.

The remaining weights are renormalized:

\[
\tilde w_i = \frac{w_i}{\sum_j w_j}.
\]

If the sum is at most \(10^{-8}\), the mixture is left empty and the caller keeps the geometric action.

### 8.5 Convex combination of arm joints

For the first five joints,

\[
\mathbf{a}_{\mathrm{arm}}
=
\sum_{i \in \{\mathrm{far},\mathrm{mid},\mathrm{near}\}}
\tilde w_i\, \mathbf{a}^{(i)}_{\mathrm{arm}}.
\]

The manuscript writes the same mixture as

\[
\mathbf{a}_{\mathrm{arm}}
=
p_{\mathrm{far}}\, \mathbf{a}_{\mathrm{ACT}}
+
p_{\mathrm{mid}}\, (\mathbf{a}_{\mathrm{ACT}} + \boldsymbol{\delta})
+
p_{\mathrm{near}}\, \mathbf{a}_{\mathrm{depth}}.
\]

The implemented weights are the renormalized values after the masks above. The gripper is not averaged. Close, reopen, and hold remain discrete events.

---

## 9. Kinematics

### 9.1 Homogeneous transform

A rigid transform is the matrix

\[
T
=
\begin{bmatrix}
R & \mathbf{t} \\
\mathbf{0}^{\top} & 1
\end{bmatrix}
\in \mathrm{SE}(3),
\]

with \(R \in \mathrm{SO}(3)\) and \(\mathbf{t} \in \mathbb{R}^3\). Composition is matrix multiplication. A point transforms as

\[
\begin{bmatrix} \mathbf{p}' \\ 1 \end{bmatrix}
=
T
\begin{bmatrix} \mathbf{p} \\ 1 \end{bmatrix}.
\]

### 9.2 Roll-pitch-yaw

URDF origins store roll, pitch, and yaw. The rotation is

\[
R = R_z(y)\, R_y(p)\, R_x(r),
\]

with

\[
R_z(y)
=
\begin{bmatrix}
\cos y & -\sin y & 0 \\
\sin y & \cos y & 0 \\
0 & 0 & 1
\end{bmatrix},
\quad
R_y(p)
=
\begin{bmatrix}
\cos p & 0 & \sin p \\
0 & 1 & 0 \\
-\sin p & 0 & \cos p
\end{bmatrix},
\quad
R_x(r)
=
\begin{bmatrix}
1 & 0 & 0 \\
0 & \cos r & -\sin r \\
0 & \sin r & \cos r
\end{bmatrix}.
\]

### 9.3 Rodrigues axis-angle rotation

For a joint axis \(\mathbf{u}\) of nonzero length, normalized to a unit vector \((x, y, z)\), and angle \(\theta\),

\[
R(\mathbf{u}, \theta)
=
I \cos\theta
+
(\mathbf{u}\mathbf{u}^{\top})(1-\cos\theta)
+
[\mathbf{u}]_{\times} \sin\theta.
\]

The implementation expands this with \(C = 1 - \cos\theta\):

\[
R
=
\begin{bmatrix}
\cos\theta + x^2 C & xy C - z\sin\theta & xz C + y\sin\theta \\
yx C + z\sin\theta & \cos\theta + y^2 C & yz C - x\sin\theta \\
zx C - y\sin\theta & zy C + x\sin\theta & \cos\theta + z^2 C
\end{bmatrix}.
\]

A near-zero axis returns the identity.

### 9.4 Forward kinematics

Forward kinematics walks the URDF chain from the base to `gripper_frame_link`. The joints are `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, and the fixed `gripper_frame_joint`. Starting from the identity,

\[
T \leftarrow T\, T_{\mathrm{origin}}( \mathbf{xyz}, \mathbf{rpy} ),
\]

and, for a revolute joint,

\[
T \leftarrow T\, T_{\mathrm{rot}}(\mathbf{axis}, q).
\]

The tip is the translational part of the final transform, converted from metres to millimetres. Implementation: [`so101/kinematics.py`](../so101/kinematics.py).

### 9.5 Planar fallback

If the URDF file is missing, a planar chain uses link lengths

\[
L_{\mathrm{shoulder}} = 62.4,\quad
L_{\mathrm{upper}} = 112.57,\quad
L_{\mathrm{forearm}} = 134.9,\quad
L_{\mathrm{wrist}} = 61.1
\]

millimetres. With pitch angles

\[
a_1 = q_{\mathrm{lift}},
\qquad
a_2 = q_{\mathrm{lift}} + q_{\mathrm{elbow}},
\qquad
a_3 = q_{\mathrm{lift}} + q_{\mathrm{elbow}} + q_{\mathrm{wrist}},
\]

the reach and height are

\[
r
=
L_{\mathrm{upper}}\cos a_1
+
L_{\mathrm{forearm}}\cos a_2
+
L_{\mathrm{wrist}}\cos a_3,
\]

\[
z
=
L_{\mathrm{shoulder}}
+
L_{\mathrm{upper}}\sin a_1
+
L_{\mathrm{forearm}}\sin a_2
+
L_{\mathrm{wrist}}\sin a_3,
\]

and the tip is

\[
x = r \cos q_{\mathrm{pan}},
\qquad
y = r \sin q_{\mathrm{pan}}.
\]

### 9.6 Position Jacobian

The manipulator Jacobian relates joint rates to tip velocity:

\[
\dot{\mathbf{x}} = J(\mathbf{q})\, \dot{\mathbf{q}}.
\]

The live solver builds a \(3 \times 4\) position Jacobian by finite differences on shoulder pan, shoulder lift, elbow flex, and wrist flex. With perturbation \(\varepsilon = 0.8\) deg,

\[
J_{:,k}
=
\frac{
\mathbf{x}(\mathbf{q} + \varepsilon \mathbf{e}_{i_k}) - \mathbf{x}(\mathbf{q})
}{\varepsilon}.
\]

Wrist roll and the gripper are not columns of this Jacobian.

### 9.7 Damped least squares

The Moore-Penrose step is regularized by Levenberg-Marquardt damping. The live solver uses

\[
\Delta \mathbf{q}
=
J^{\top}
\big(J J^{\top} + \lambda^2 I\big)^{-1}
\big(\mathbf{x}^\star - \mathbf{x}(\mathbf{q})\big).
\]

Defaults: \(\lambda = 1.5\), at most 8 iterations, per-step clip of \(2^\circ\) on each solved joint, and stop when the Euclidean position error is below 1.5 mm. The damping argument is floored at \(10^{-6}\).

This is the damped least-squares inverse used by Nakamura and Hanafusa, and by the singularity-robust inverse associated with Wampler. The IEEE manuscript cites Buss (2004) for the same update.

A Cartesian increment solves the same problem for the target \(\mathbf{x}(\mathbf{q}) + (\Delta x, \Delta y, \Delta z)\).

### 9.8 MuJoCo Jacobian solver

The simulation solver uses the translational Jacobian of the jaw midpoint. If both jaw bodies exist, the grasp-point Jacobian is the average of the two body Jacobians:

\[
J = \tfrac12 (J_{\mathrm{fixed}} + J_{\mathrm{moving}}).
\]

Otherwise it is the gripper-body Jacobian. Only the five arm degrees of freedom are stepped.

The simulation update uses damping without the square:

\[
\Delta \mathbf{q}
=
J^{\top}
\big(J J^{\top} + \lambda I\big)^{-1}
\big(\mathbf{x}^\star - \mathbf{x}\big),
\qquad
\lambda = 10^{-3}.
\]

If \(\lVert \Delta \mathbf{q} \rVert > 0.12\), the step is scaled to that length. Commands are clipped to joint limits. The default iteration count is 40, and the position tolerance is \(1.5 \times 10^{-4}\) m. The gripper command from the seed is preserved. The live cube pick does not use this solver.

Implementation: [`so101/sim/ik.py`](../so101/sim/ik.py).

### 9.9 Learned inverse kinematics

A multilayer perceptron maps target tip position in millimetres and the six seed joints to the five arm joints. The input width is 9. Hidden width is 64. Hidden layers use the rectified linear unit

\[
\mathrm{ReLU}(x) = \max(x, 0).
\]

Inputs and outputs are standardized by their training means and standard deviations, then inverted after the forward pass:

\[
\hat{\mathbf{y}} = \tilde{\mathbf{y}} \odot \mathbf{s}_y + \boldsymbol{\mu}_y.
\]

Weights are initialized by

\[
W \sim \mathcal{N}\!\left(0,\ \frac{2}{n_{\mathrm{in}}}\right),
\]

the He normal scale for ReLU layers. Biases start at zero.

Training minimizes mean squared error

\[
\mathcal{L}_{\mathrm{IK}}
=
\frac{1}{B}\sum_{b=1}^{B} \lVert \hat{\mathbf{y}}_b - \mathbf{y}_b \rVert_2^2.
\]

The Torch path uses Adam and clips the gradient norm to 5. The NumPy path applies stochastic gradient descent and clips each weight and bias gradient to \([-1, 1]\).

Predictions are clipped to typical joint ranges, expanded by 20 degrees. The gripper stays at the seed value. Optional refinement runs the URDF solver for 24 iterations with maximum step 4 degrees and damping 1.0. The live cube pick uses the URDF solver, not this network, to move the follower.

Implementation: [`so101/ik_learner.py`](../so101/ik_learner.py), [`so101/ik.py`](../so101/ik.py).

### 9.10 Cube-pick heights and commands

The live cube pick uses fixed tip heights: hover 135 mm, grasp 52 mm, lift 145 mm, carry 150 mm, and release 96 mm. Gripper open is command 8 and gripper close is command 78. Wrist roll from a detected cube angle is

\[
q_{\mathrm{roll}} = \mathrm{clip}(-4.7 + \theta_{\mathrm{cube}},\ -40,\ 40).
\]

---

## 10. Perception, calibration, and geometry

### 10.1 Affine pixel-to-robot map

A pixel \((u, v)\) is mapped to planar robot coordinates by

\[
\begin{bmatrix} x \\ y \end{bmatrix}
=
A
\begin{bmatrix} u \\ v \\ 1 \end{bmatrix},
\]

where \(A \in \mathbb{R}^{2 \times 3}\). Equivalently, each output coordinate is an affine function of the pixel.

The fit solves the least-squares problem

\[
\min_A \sum_{i=1}^{N} \left\lVert A \begin{bmatrix} u_i \\ v_i \\ 1 \end{bmatrix} - \begin{bmatrix} x_i \\ y_i \end{bmatrix} \right\rVert_2^2
\]

by `numpy.linalg.lstsq`. Residuals larger than a threshold are dropped and the fit is repeated if at least 8 samples remain. The cube threshold is 28 mm. The bowl threshold is 35 mm. The cube map uses the grasp tip. The bowl map uses the release tip, so the place offset is included in that fit.

The IEEE manuscript reports 40 cube correspondences and 77 bowl correspondences for the stored calibration, and compares the affine residuals with a homography fit. A homography is a projective map

\[
\begin{bmatrix} x' \\ y' \\ w' \end{bmatrix}
=
H
\begin{bmatrix} u \\ v \\ 1 \end{bmatrix},
\qquad
x = x'/w',\quad y = y'/w',
\]

with \(H \in \mathbb{R}^{3 \times 3}\) defined up to scale. The live mapping remains the affine model.

Implementation: [`so101/ik_pick.py`](../so101/ik_pick.py).

### 10.2 Detection statistics

Colour detection thresholds pixels in HSV or brightness space and keeps a candidate by the fraction of pixels that satisfy the mask. A centroid is the arithmetic mean of the selected pixel coordinates:

\[
c_x = \frac{1}{|\mathcal{S}|}\sum_{(u,v)\in\mathcal{S}} u,
\qquad
c_y = \frac{1}{|\mathcal{S}|}\sum_{(u,v)\in\mathcal{S}} v.
\]

A median blur of kernel 7 is applied to a grayscale image in the bowl-detection path. When several frames are read, the detection kept is the cluster nearest the componentwise median of the candidate coordinates. Mapping error is the Euclidean distance between the mapped tip and the reference tip. Root-mean-square error over \(N\) correspondences is

\[
\mathrm{RMSE}
=
\sqrt{\frac{1}{N}\sum_{i=1}^{N} \lVert \hat{\mathbf{p}}_i - \mathbf{p}_i \rVert_2^2}.
\]

### 10.3 Cube edge angle

The minimum-area rectangle of a contour returns an angle. The cube edge angle is folded into \([-45^\circ, 45^\circ]\):

\[
\theta
=
\big((\theta_{\mathrm{rect}} + 45) \bmod 90\big) - 45.
\]

The wrist yaw estimator uses the same fold. Yaw alignment is attempted only when the absolute yaw is at least \(10^\circ\) and at most \(42^\circ\). A trial roll is the current roll plus or minus the measured yaw, clipped to \([-40, 40]\). The trial is kept when the absolute yaw after the move is smaller by more than \(3^\circ\).

### 10.4 Wrist centering

Wrist centering shifts the tip along the jaw-lateral direction. A probe of 8 mm estimates the derivative of the lateral error with respect to that motion:

\[
\frac{\partial e}{\partial s}
\approx
\frac{e_{\mathrm{after}} - e_{\mathrm{before}}}{8}.
\]

If the absolute derivative exceeds \(10^{-3}\),

\[
g = \mathrm{clip}\!\left(-\frac{1}{\partial e / \partial s},\ -2.5,\ 2.5\right).
\]

Otherwise the gain is \(-1\). The lateral step is

\[
\Delta s = \mathrm{clip}(g\, e_x,\ -16,\ 16)\ \mathrm{mm}.
\]

Centering stops when \(\lvert e_x \rvert < 3.5\) mm. If a step increases the absolute error by more than 2 mm, the gain is negated and the step is undone.

### 10.5 Pinhole projection

A world point is expressed in the camera frame by

\[
\mathbf{r} = R_{\mathrm{cam}}^{\top} (\mathbf{p} - \mathbf{c}).
\]

MuJoCo cameras look along the negative camera \(z\) axis, so the positive depth is

\[
Z = -r_z.
\]

The vertical focal length in pixels is

\[
f = \frac{H/2}{\tan(\mathrm{fovy}/2)},
\]

with the field of view converted from degrees to radians. The pixel coordinates are

\[
u = \frac{W}{2} + f\, \frac{r_x}{Z},
\qquad
v = \frac{H}{2} - f\, \frac{r_y}{Z}.
\]

A point with \(Z \le 10^{-6}\) is not projected. Pixel error between a projected point and a detected point is the Euclidean distance in pixels. Camera fitting searches field of view, pose, pitch, and related offsets, and keeps the parameters with the smallest correspondence error.

Implementation: [`so101/sim/view_match.py`](../so101/sim/view_match.py).

### 10.6 Camera orientation

A look-at orientation places the camera forward direction from the eye to the target. With MuJoCo looking along \(-Z\),

\[
\mathbf{z} = -\frac{\mathbf{t} - \mathbf{e}}{\lVert \mathbf{t} - \mathbf{e} \rVert},
\qquad
\mathbf{x} = \frac{\mathbf{u} \times \mathbf{z}}{\lVert \mathbf{u} \times \mathbf{z} \rVert},
\qquad
\mathbf{y} = \frac{\mathbf{z} \times \mathbf{x}}{\lVert \mathbf{z} \times \mathbf{x} \rVert}.
\]

If the cross product with the up vector is degenerate, the \(x\) axis is rebuilt from \((1, 0, 0) \times \mathbf{z}\). The rotation matrix with columns \((\mathbf{x}, \mathbf{y}, \mathbf{z})\) is converted to a unit quaternion by the standard trace and largest-diagonal cases.

Quaternion multiplication, with components \((w, x, y, z)\), is

\[
\begin{aligned}
w &= w_1 w_2 - x_1 x_2 - y_1 y_2 - z_1 z_2, \\
x &= w_1 x_2 + x_1 w_2 + y_1 z_2 - z_1 y_2, \\
y &= w_1 y_2 - x_1 z_2 + y_1 w_2 + z_1 x_2, \\
z &= w_1 z_2 + x_1 y_2 - y_1 x_2 + z_1 w_2,
\end{aligned}
\]

followed by normalization to unit length. The rotation matrix recovered from a unit quaternion is

\[
R
=
\begin{bmatrix}
1-2(y^2+z^2) & 2(xy - wz) & 2(xz + wy) \\
2(xy + wz) & 1-2(x^2+z^2) & 2(yz - wx) \\
2(xz - wy) & 2(yz + wx) & 1-2(x^2+y^2)
\end{bmatrix}.
\]

An `xyaxes` camera specification is converted to a rotation by normalizing the \(x\) axis, removing its component from the \(y\) axis, normalizing \(y\), and setting \(\mathbf{z} = \mathbf{x} \times \mathbf{y}\). The matrix is converted to a MuJoCo quaternion. Implementation: [`so101/sim/camera_layout.py`](../so101/sim/camera_layout.py).

Depth comparison between a live frame and a simulated frame resizes both to \(80 \times 60\) by area interpolation and compares valid samples. One reported discrepancy is the median absolute difference, scaled by 220.

### 10.7 Servo ticks to degrees

Arm calibration converts encoder ticks to degrees about the midpoint of the calibrated range:

\[
\theta
=
(\mathrm{tick} - \mathrm{mid}) \cdot \frac{360}{4095},
\qquad
\mathrm{mid} = \frac{\mathrm{range}_{\min} + \mathrm{range}_{\max}}{2}.
\]

The lower and upper limits are the minimum and maximum of the two endpoint angles. The gripper limits are fixed to \([0, 100]\). A command is clamped componentwise to those limits. Implementation: [`so101/sim/calibration.py`](../so101/sim/calibration.py).

### 10.8 Least-squares tip alignment

The MuJoCo grasp check fits an affine map from URDF tip millimetres to fingertip metres. Over a grid of joint poses, the design row is \((x, y, z, 1)\) and the target is the simulated fingertip. The coefficient matrix solves

\[
\min_C \sum_i \lVert [x_i,\ y_i,\ z_i,\ 1]\, C - \mathbf{f}_i \rVert_2^2.
\]

A later tip is mapped by the same homogeneous product. Jaw tips are the means of the fixed-jaw and moving-jaw tip geoms. The jaw centre is their midpoint. If those geoms are missing, the jaw midpoint of the scene is used for both sides.

The inverse map used when a live command is sent to the simulated jaw is

\[
\alpha
=
\mathrm{clip}\!\left(
\frac{g - g_{\mathrm{open}}}{g_{\mathrm{closed}} - g_{\mathrm{open}}},\ 0,\ 1
\right),
\qquad
q
=
(1-\alpha)\, q_{\mathrm{open}} + \alpha\, q_{\mathrm{closed}},
\]

with \(g_{\mathrm{open}} = 8\), \(g_{\mathrm{closed}} = 78\), \(q_{\mathrm{open}} = 1.15\) rad, and \(q_{\mathrm{closed}} = 0.18\) rad. Arm commands are converted by

\[
q_j = \frac{\pi}{180}\big(q^{\mathrm{deg}}_j + o_j\big),
\]

where the wrist-roll offset is \(o = -90^\circ\) and the other offsets are zero. The result is clipped to the actuator limits. Implementation: [`so101/sim/cube_bowl.py`](../so101/sim/cube_bowl.py).

Gripper command is recovered from a joint angle by linear interpolation between the open and closed radians:

\[
\alpha
=
\frac{q_{\mathrm{open}} - q}{q_{\mathrm{open}} - q_{\mathrm{closed}}},
\qquad
g
=
\mathrm{clip}\big(g_{\mathrm{open}} + \alpha (g_{\mathrm{closed}} - g_{\mathrm{open}}),\ g_{\mathrm{open}},\ g_{\mathrm{closed}}\big).
\]

The open command is 8 and the closed command is 78. Implementation: [`so101/sim/cube_pick_check.py`](../so101/sim/cube_pick_check.py).

A grasp is accepted in simulation only if the cube rises with the jaws and stays between them. Placement is accepted only if the cube ends inside the bowl. Rise and bowl distance are Euclidean measurements in the simulated scene. If the first plan misses, nearby lateral offsets and alternate wrist rolls are replayed, and the first candidate that holds and places is kept.

### 10.9 Cube frame from a point cloud

For contact visualization, cube points are centred at their median. A local frame is built from the jaw direction and an up vector. The jaw axis is the difference of the right and left finger medians, with the component along up removed and then normalized. The frame is orthonormalized by cross products. The origin is shifted along the up axis so that the median height of the observed face lies at half the cube side, then recentred in the face plane by the median local coordinates. A point is expressed in that frame by

\[
\mathbf{p}_{\mathrm{local}} = (\mathbf{p} - \mathbf{o}) R.
\]

Contact samples are finger points whose nearest cube point is at most 16 mm away. A Gaussian splat of radius about 1.6 grid cells uses

\[
g = \exp\!\left(-\frac{1}{2} \frac{\Delta x^2 + \Delta y^2}{\max(0.55 r,\ 0.4)^2}\right).
\]

A plane fitted to depth samples uses least squares. Implementation: [`research/scripts/cube_contact_heatmap.py`](../research/scripts/cube_contact_heatmap.py). This path is an analysis visualization, not the live pick controller.

### 10.10 Hold-check distances

After lift, the arm shifts 28 mm sideways. A recovered detection is kept only if it stays within 150 mm of the previous grasp and at least 40 mm from the retracted tip. A miss retracts the tip 90 mm toward the home tip, at 145 mm over the table. These are thresholded Euclidean distances on the mapped or detected geometry.

---

## 11. Evaluation statistics

Sources: [`research/scripts/make_figures.py`](../research/scripts/make_figures.py), [`research/scripts/make_ieee_figures.py`](../research/scripts/make_ieee_figures.py), [`research/analysis_plan.md`](../research/analysis_plan.md), [`research/experiment_preregistration.md`](../research/experiment_preregistration.md).

### 11.1 Wilson score interval

For \(k\) successes in \(n\) trials, with normal quantile \(z\), the Wilson score interval is

\[
\hat p = \frac{k}{n},
\qquad
d = 1 + \frac{z^2}{n},
\]

\[
c = \frac{\hat p + z^2/(2n)}{d},
\qquad
h = \frac{z}{d}\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}},
\]

\[
\big[\max(0,\ c-h),\ \min(1,\ c+h)\big].
\]

The figure scripts use \(z = 1.96\) or the more precise \(1.959963984540054\), both corresponding to a nominal 95 percent interval. If \(n = 0\), the interval is \([0, 1]\).

Wilson (1927) is the source of this interval. It is the default display for success rates.

### 11.2 Fisher exact test

For two policies with \(n\) trials each, let \(a\) and \(b\) be the success counts and \(T = a+b\). Under the null of equal success probability and fixed margins, the hypergeometric probability of a table with first-arm successes \(x\) is

\[
\Pr(x)
=
\frac{\binom{n}{x}\binom{n}{T-x}}{\binom{2n}{T}}.
\]

The two-sided p-value sums \(\Pr(x)\) over every feasible \(x\) whose probability is at most the observed probability, within a tolerance of \(10^{-12}\).

### 11.3 Fisher power

Power against binomial alternatives \(p_1\) and \(p_2\), at level \(\alpha = 0.05\), is the sum of rejection probabilities:

\[
1-\beta
=
\sum_{a=0}^{n}\sum_{b=0}^{n}
\binom{n}{a} p_1^{a} (1-p_1)^{n-a}
\binom{n}{b} p_2^{b} (1-p_2)^{n-b}
\,
\mathbf{1}\big[p_{\mathrm{Fisher}}(a,b,n) < \alpha\big].
\]

The pre-registration uses this calculation to justify a minimum of 30 in-distribution trials per row. It records about 85 percent power for a 40-point gap and about 30 percent power for a 20-point gap under a two-sided Fisher test at \(\alpha = 0.05\). The literature review records about 45 percent power for 40 percent versus 80 percent, and about 10 percent power for 60 percent versus 80 percent, at 15 trials per policy.

### 11.4 Beta posterior

With a uniform prior, the posterior success probability after \(k\) successes in \(n\) trials is

\[
p \mid k, n \sim \mathrm{Beta}(k+1,\ n-k+1).
\]

The Beta density is

\[
f(x; a, b)
=
\frac{\Gamma(a+b)}{\Gamma(a)\Gamma(b)}\, x^{a-1}(1-x)^{b-1},
\qquad x \in (0, 1).
\]

The figure code evaluates the log normalizing constant with the log-gamma function.

The probability that one success rate exceeds another is estimated by Monte Carlo: draw \(200{,}000\) samples from each posterior, with a fixed seed, and report the fraction of draws in which the first sample is larger. The analysis plan writes the reported quantity as \(P(p_{\mathrm{row}} > p_{\mathrm{baseline}} \mid \mathrm{data})\).

### 11.5 Sequential stopping

Pairwise comparisons that have reached the registered budget are specified to use the sequential policy-comparison test of Snyder et al. (2025), capped at 60 in-distribution trials. Stopping is decided by that test, not by a look at the point estimate. The repository specifies this rule in the analysis plan. It does not contain a separate implementation of the sequential boundary.

### 11.6 Standard error of the mean

For \(m\) independent measurements \(x_1, \ldots, x_m\), the behaviour-foundation study reports

\[
\bar x = \frac{1}{m}\sum_{i=1}^{m} x_i,
\qquad
\mathrm{SE}
=
\frac{s}{\sqrt{m}},
\qquad
s = \sqrt{\frac{1}{m-1}\sum_{i=1}^{m}(x_i - \bar x)^2}.
\]

The sample standard deviation uses divisor \(m-1\). A single measurement reports standard error 0.

### 11.7 Decision rules that use these estimators

The analysis plan accepts the hybrid comparison as supported only when the success-rate difference is at least 20 percentage points, the sequential test has terminated in favour of the hybrid, and the gain is concentrated in grasp-instability trials. Depth-as-input is treated as unhelpful in distribution when the interval on the difference covers zero or favours RGB. Distillation is supported when the RGB-only policy recovers at least half of the hybrid's in-distribution gain. These are decision thresholds on the estimators above, not additional probability formulas.

Hypothesis comparisons named by the plan include differences of success rates: A3 minus A1, A2 minus A1, A4 minus A3, S2 minus S1, and S3 minus S2. The out-of-distribution estimand is the out-of-distribution gain minus the in-distribution gain.

### 11.8 Descriptive summaries

Duration summaries use the sample median and the arithmetic mean. Episode counts and frame counts are sums. Per-condition rates repeat the Wilson interval on the trials of that condition. These summaries describe the logs. They are not additional models.

---

## 12. Behaviour-foundation-model planning study

This section records the mathematics of the controlled planning study in [`research/paper/bfm_planning/`](../research/paper/bfm_planning/). The study is an abstraction of a latent behaviour interface. It is not the SO-101 controller.

### 12.1 Successor features and forward-backward factorization

The successor representation stores discounted future occupancy and separates policy dynamics from the reward used to evaluate them. Successor features extend that separation to rewards linear in a feature map: the value of a policy is the inner product of its successor features with the reward weights.

For a successor-feature model, the discounted occupancy of policy \(\pi_z\) is approximated by

\[
M^{\pi_z}(\mathrm{d}s' \mid s, a)
\approx
F(s, a, z)^{\top} B(s')\, \rho(\mathrm{d}s'),
\]

where \(\rho\) is the state distribution used during pretraining. For a reward \(r\),

\[
Q_r^{\pi_z}(s, a)
\approx
F(s, a, z)^{\top} z_r,
\qquad
z_r = \mathbb{E}_{s \sim \rho}\big[B(s)\, r(s)\big].
\]

The sample estimator, given states \(s_1, \ldots, s_n\) and observed rewards, is

\[
\hat z_r = \frac{1}{n} \sum_{i=1}^{n} r(s_i)\, B(s_i).
\]

Goal reaching uses \(z_g = B(s_g)\). Tracking uses a discounted or windowed sum of backward embeddings along the reference. Inference returns one command, and \(\pi_{\hat z}\) is executed.

### 12.2 Three decision problems

**Zero-shot inference.** Compute \(\hat z\) from the objective and execute it. The statistical error is the error of the sample estimator, plus the approximation error of the representation.

**Constant-latent search.** Choose one latent by maximizing a scored rollout:

\[
z^\star = \arg\max_{z \in \mathcal{Z}} \hat J(z;\ r,\ \hat M),
\]

where \(\hat J\) is the predicted return under a model \(\hat M\).

**Latent-sequence planning.** Choose a sequence \(z_{0:K-1}\), each command held for \(H\) control steps:

\[
z^\star_{0:K-1}
=
\arg\max_{z_{0:K-1}} \hat J(z_{0:K-1};\ r,\ \hat M).
\]

The search dimension is \(K \dim(\mathcal{Z})\). The executed horizon is limited by the episode length \(T\), so \(KH\) cannot usefully exceed \(T\).

A candidate latent plan costs on the order of \(KH\) model transitions, plus the cost of scoring. A candidate action plan of the same duration costs on the order of \(T\) transitions and searches a space of dimension \(T \dim(\mathcal{A})\).

### 12.3 Executable skill

The controlled state is a point \(p \in [0, 1]^2\). Each episode starts at \((0.12, 0.12)\) and lasts 80 steps. A latent command \(z \in [0, 1]^2\) moves the state toward \(z\):

\[
\boldsymbol{\delta} = z - p,
\qquad
d = \lVert \boldsymbol{\delta} \rVert,
\]

\[
\Delta p
=
\begin{cases}
0.15\, \boldsymbol{\delta} & d < 0.05, \\
\dfrac{\boldsymbol{\delta}}{\max(d,\ 10^{-8})} \min(d,\ 0.045) & d \ge 0.05.
\end{cases}
\]

The next state is clipped componentwise to \([0, 1]\).

Raw action search clips a displacement to the same speed:

\[
\mathbf{a} \leftarrow \mathbf{a} \cdot \min\!\left(1,\ \frac{0.045}{\max(\lVert \mathbf{a} \rVert,\ 10^{-8})}\right).
\]

Model bias adds a constant displacement to the first coordinate of the imagined state, then clips. The selected plan is executed without that bias.

### 12.4 Task rewards

The stationary goal reward at a state is a Gaussian of width 0.09 centred at goal \(g\):

\[
r(p) = \exp\!\left(-\frac{\lVert p - g \rVert_2^2}{2 \cdot 0.09^2}\right).
\]

The stationary goal is \((0.82, 0.78)\). Return is the sum of this reward over the episode.

The ordered-waypoint return uses \(A = (0.18, 0.86)\) and \(B = (0.86, 0.84)\). A bonus of 8 is earned if the state comes within 0.10 of \(A\). Occupying the region within 0.10 of \(B\) earns 0.35 per step only after \(A\) has already been visited on a strictly earlier step. The shaping term is

\[
\sum_t \big(-0.15\, d_A(t) - 0.05\, d_B(t)\big).
\]

The penalised-region return is the goal Gaussian centred at \((0.86, 0.86)\), minus 4 for every step inside the disk of radius 0.16 centred at \((0.50, 0.48)\):

\[
J = \sum_t r_{\mathrm{goal}}(p_t) - 4 \sum_t \mathbf{1}\big[\lVert p_t - c \rVert < 0.16\big].
\]

### 12.5 Sample inference used by the study

Zero-shot inference draws \(n\) states uniformly on the square. Each state is weighted by the positive part of its instantaneous reward, and the command is the weighted mean:

\[
w_i = \max(r(s_i),\ 0),
\qquad
\hat z
=
\begin{cases}
\dfrac{\sum_i w_i s_i}{\sum_i w_i} & \sum_i w_i \ge 10^{-8}, \\[6pt]
\dfrac{1}{n}\sum_i s_i & \text{otherwise}.
\end{cases}
\]

This is the sample form of the reward embedding when the backward feature is the state itself and the skill moves toward that feature.

The waypoint surrogate reward used only for inference is

\[
r(s)
=
\exp\!\left(-\frac{\lVert s-A \rVert^2}{2 \cdot 0.10^2}\right)
+
\exp\!\left(-\frac{\lVert s-B \rVert^2}{2 \cdot 0.10^2}\right).
\]

Latent error is the Euclidean distance between the inferred command and the command associated with the true goal, as reported by the study.

### 12.6 Cross-entropy method

Latent search uses the cross-entropy method, after Rubinstein (1999). A candidate is a sequence of \(K\) commands. The first population is drawn uniformly on the square. Later populations are Gaussian around the elite mean. Samples are clipped to \([0, 1]\).

The initial mean is 0.5 in each coordinate, and the initial standard deviation is 0.32. The elite count is \(\max(4,\ \lfloor N_{\mathrm{pop}}/4 \rfloor)\), with population 32 unless the remaining budget is smaller. After scoring,

\[
\mu \leftarrow \frac{1}{E}\sum_{e=1}^{E} z^{(e)},
\qquad
\sigma \leftarrow \mathrm{std}(z^{(1)}, \ldots, z^{(E)}) + 0.03.
\]

The standard deviation is the population standard deviation over the elite set. The best scored sample seen so far is retained. The number of imagined transitions is the number of evaluated candidates times \(K\) times the hold length.

Unless noted otherwise, each command after the first is held for 24 steps. A one-command plan is held for the whole episode. In the budget study, a one-command latent candidate is rolled forward for 20 steps and then held.

Action search uses the same method over 80 raw displacements, with population 24, initial mean 0, initial standard deviation 0.03, and elite standard-deviation floor 0.002.

The open-loop bias condition plans once, with two commands, a hold of 24, and 512 candidates. The replanning condition plans over the remaining episode, executes one full hold, and repeats, using 128 candidates per search.

### 12.7 Reported principles

The manuscript states the following claims about the decision problem. They are planning principles tested by the study, not algebraic identities.

1. Inference is limited by the number of reward samples and by the behaviour family. The sample estimator is consistent for the projection of the reward onto the backward features when those features span the objective.
2. A stationary objective does not benefit from a longer latent sequence.
3. A compositional or constrained objective needs a sequence, and the useful length is interior.
4. Search is worthwhile only above a minimum evaluation budget.
5. Latent search is cheaper than action search when each latent command already closes the loop.
6. Model bias is charged against the horizon that the planner trusts.
7. On a humanoid, the planner must run below the control rate.

Published humanoid figures quoted by that manuscript are literature results. They are not recomputed by this repository.

---

## 13. Smaller numerical formulas

### 13.1 Joint speed and idle frames

Timestamps differences are floored at \(10^{-3}\) s. Joint velocity is the finite difference

\[
\mathbf{v}_t = \frac{\mathbf{q}_t - \mathbf{q}_{t-1}}{\max(\Delta t_t,\ 10^{-3})}.
\]

Speed is the Euclidean norm \(\lVert \mathbf{v}_t \rVert\). The first frame repeats the first computed speed. A frame is idle when its speed is below the configured threshold. Idle fraction is the mean of that mask. Implementation: [`so101/dataset/quality.py`](../so101/dataset/quality.py).

### 13.2 Gripper hysteresis

A gripper trajectory is labelled by two thresholds. The state starts open if the value is at least the open threshold, and closed if it is at most the closed threshold. While open, a fall to the closed threshold records a grasp. While closed, a rise to the open threshold records a release. Intermediate values do not change the state. This is a hysteresis detector, not a derivative threshold.

### 13.3 Demonstration score

If successful evaluation starts are available, the distance from a demonstration start to the nearest successful start is

\[
d = \min_j \lVert \mathbf{q}_0 - \mathbf{q}^{(j)}_0 \rVert_2.
\]

The pose score is

\[
s_{\mathrm{pose}} = \exp(-d / 30).
\]

If no successful starts are available, the pose score is 0.5.

The cycle score starts at 0. It adds 0.25 if the first gripper value is not in the closed band, 0.5 if at least one grasp event exists, and 0.25 if at least one release event exists. The total is the weighted sum of the pose score and the cycle score. Implementation: [`so101/dataset/demo_score.py`](../so101/dataset/demo_score.py).

### 13.4 Home pose from demonstrations

If no stored home pose is preferred, the home command is the mean of the first state of each demonstration episode:

\[
\mathbf{q}_{\mathrm{home}}
=
\frac{1}{N}\sum_{i=1}^{N} \mathbf{q}^{(i)}_{0}.
\]

Implementation: [`so101/home.py`](../so101/home.py).

### 13.5 Joint interpolation

A move from the current pose to a target uses

\[
\mathbf{q}(\alpha) = (1-\alpha)\, \mathbf{q}_{\mathrm{now}} + \alpha\, \mathbf{q}_{\mathrm{target}},
\qquad
\alpha = \frac{i}{n}.
\]

The default home interpolation uses 80 steps of 0.04 s. Safe power-down uses the same interpolation, with a default of 100 steps. Leader synchronization uses 40 steps, as in Section 5.2.

### 13.6 Clipping

Many controllers use componentwise clipping

\[
\mathrm{clip}(x,\ lo,\ hi) = \min(\max(x,\ lo),\ hi).
\]

It appears in joint limits, residual bounds, servo rate limits, depth normalization, blend weights, and camera-fit searches. Clipping is an implementation bound, not a separate physical law.

### 13.7 Comparison of protocol summaries

A baseline and a candidate summary are compared by the difference of their success proportions:

\[
\Delta \hat p = \hat p_{\mathrm{candidate}} - \hat p_{\mathrm{baseline}}.
\]

The comparison is descriptive unless the registered trial budget and the tests of Section 11 have been applied. Implementation: [`so101/compare_eval.py`](../so101/compare_eval.py).

The same comparison reports the difference of mean milestone scores when both summaries contain that field, overall and per condition.

### 13.8 Episode-level random split

Validation membership is chosen by shuffling episode indices with a seeded generator and taking the rounded validation fraction. This is sampling without a further statistical model. The split seed is stored with the training run.

### 13.9 Running mean of returns

Logged residual returns are summarized by their arithmetic mean, minimum, and maximum. Those summaries describe training traces. They are not protocol success rates.

### 13.10 Colour-space conversion

Detection converts RGB or BGR images to HSV. The conversion is the standard piecewise definition of hue, saturation, and value from the channel maximum, minimum, and chroma. The project uses library conversion and then thresholds the resulting channels. The thresholds are detection parameters, recorded with the detectors, rather than estimated physical constants.

### 13.11 Principal direction

Where a point set is summarized by covariance, the covariance of centred samples is

\[
\Sigma = \frac{1}{n-1} (X - \bar x)^{\top}(X - \bar x)
\]

in the usual sample form, or the library equivalent used by the analysis script. The leading eigenvector is the principal direction of that cloud. This appears in the contact-heatmap analysis when a local orientation is estimated from points.

### 13.12 Median and percentile

The median of an odd sample is the middle order statistic. The median of an even sample is the value returned by the numerical library, which averages the two central order statistics for floating-point depth. A percentile is the corresponding order statistic of the empirical distribution. Depth features use the median because it is less sensitive to invalid or outlying pixels than the mean. Blob construction uses the minimum or a low percentile as the near cut.

### 13.13 Cosine of an angle

Wherever a direction is compared with a reference, the geometric meaning is the normalized inner product. The camera and kinematic code uses explicit sine and cosine of joint angles and of half the vertical field of view, as written in Sections 9 and 10.

---

## 14. Configuration differences

The same named quantity is not identical in every document. The catalog uses the implementation value when describing the running controller, and records the paper value beside it.

| Quantity | Proposal or earlier specification | Later manuscripts | Shipped configuration |
|---|---|---|---|
| Hybrid target depth | 95 mm | 155 mm | 155 mm |
| Hybrid entry depth | 200 mm in the proposal appendix; 180 mm in the pre-registration primary comparison | 200 mm | 200 mm |
| Hybrid exit depth | 300 mm | 350 mm | 350 mm |
| Hybrid tolerance | 28 mm | 8 mm | 8 mm |
| Vertical gain | 0.10 deg/mm | 0.40 deg/mm | 0.40 deg/mm |
| Hybrid combination | gated overwrite | fusion weight 0.85 | fusion weight 0.85 |
| Phase-mix far threshold | 380 mm | 1000 mm | 1000 mm |
| Phase-mix near threshold | 200 mm | 105 mm | 105 mm |
| ACT learning rate | \(10^{-5}\) in the methods note | same ACT description | Torch: backbone \(10^{-5}\), remaining parameters \(10^{-4}\). JAX: both \(10^{-5}\) |
| ACT normalization | standardized inputs in the usual description | same | default min-max map onto \([-1, 1]\), with Gaussian statistics available as an alternate mode |
| Command rate | 30 Hz in the proposal | 15 Hz default recording rate in the IEEE manuscript | dataset metadata |
| Valid depth minimum | 40 mm | hybrid description uses the shipped range | 105 mm in `hybrid_grasp.yaml` |
| Pseudo-DAgger gains | methods note describes the blob servo | target 150 mm, blend 0.6 | YAML values in Section 5.3 |

The pre-registration sweeps the hybrid entry threshold over 150, 180, and 220 mm for the sensitivity arms. The primary comparison named there uses 180 mm. That sweep is an experimental factor, not a change to the servo equation.

---

## 15. Index of sources

| Mathematics | Primary files |
|---|---|
| Observation, success, grasp-height model, hybrid definition, phase-mix equation, learned-gate specification, DAgger aggregation | [`research/paper/main.tex`](../research/paper/main.tex) |
| ACT loss, depth error, vertical servo, skill router, affine map, damped least squares, Wilson reporting | [`research/paper/ieee/main.tex`](../research/paper/ieee/main.tex) |
| Depth-contact formulation, fusion parameters, evaluation rules | [`research/paper/depth_contact/main.tex`](../research/paper/depth_contact/main.tex) |
| Successor features, latent planning objectives, planning principles | [`research/paper/bfm_planning/main.tex`](../research/paper/bfm_planning/main.tex) |
| Skill-mixture equations | [`docs/learned_gate.md`](learned_gate.md) |
| Estimators, tests, and decision rules | [`research/analysis_plan.md`](../research/analysis_plan.md), [`research/experiment_preregistration.md`](../research/experiment_preregistration.md) |
| ACT architecture, KL, L1, ensemble, preprocessing | [`so101/models/act.py`](../so101/models/act.py) |
| AdamW groups, warmup, cosine decay, episode split | [`so101/train.py`](../so101/train.py) |
| Dataset mean and standard deviation | [`so101/dataset/stats.py`](../so101/dataset/stats.py) |
| Min-max normalization and photometric augmentation | [`so101/train.py`](../so101/train.py) |
| JAX ACT loss and clipped AdamW update | [`so101/jax_train.py`](../so101/jax_train.py), [`so101/models/act_jax.py`](../so101/models/act_jax.py) |
| Residual RGB embedding | [`so101/rl/rgb_encoder.py`](../so101/rl/rgb_encoder.py) |
| Gripper command to simulated jaw angle | [`so101/sim/cube_bowl.py`](../so101/sim/cube_bowl.py) |
| Alternate depth-grasp constants | [`config/center_depth_grasp.yaml`](../config/center_depth_grasp.yaml), [`config/sim_bag_clip_grasp.yaml`](../config/sim_bag_clip_grasp.yaml), [`config/sim_tabletop_grasp.yaml`](../config/sim_tabletop_grasp.yaml) |
| Low-pass filter, free-space scale, chunk queue | [`so101/policy_wrappers.py`](../so101/policy_wrappers.py) |
| Evaluation recipes | [`config/recipes/act25.yaml`](../config/recipes/act25.yaml), [`config/recipes/act200.yaml`](../config/recipes/act200.yaml), [`config/recipes/reactive_act1.yaml`](../config/recipes/reactive_act1.yaml) |
| Depth features, servo, fusion, grasp machine | [`so101/depth_grasp.py`](../so101/depth_grasp.py), [`config/hybrid_grasp.yaml`](../config/hybrid_grasp.yaml) |
| Hybrid wrapper | [`so101/hybrid_policy.py`](../so101/hybrid_policy.py) |
| Pseudo-DAgger servo | [`so101/pseudo_dagger.py`](../so101/pseudo_dagger.py), [`config/pseudo_dagger.yaml`](../config/pseudo_dagger.yaml) |
| Leader interpolation | [`so101/leader_sync.py`](../so101/leader_sync.py) |
| Dense reward | [`so101/rl/dense_reward.py`](../so101/rl/dense_reward.py) |
| SAC residual | [`so101/rl/residual_sac.py`](../so101/rl/residual_sac.py), [`so101/rl/residual_policy.py`](../so101/rl/residual_policy.py), [`config/residual_rl.yaml`](../config/residual_rl.yaml) |
| Phase mixture | [`so101/rl/phase_mix_policy.py`](../so101/rl/phase_mix_policy.py), [`config/phase_mix.yaml`](../config/phase_mix.yaml) |
| Skill router | [`so101/rl/skill_gate.py`](../so101/rl/skill_gate.py) |
| Gripper gate | [`so101/rl/gripper_gate.py`](../so101/rl/gripper_gate.py) |
| Forward kinematics | [`so101/kinematics.py`](../so101/kinematics.py) |
| URDF inverse kinematics | [`so101/ik.py`](../so101/ik.py) |
| Learned inverse kinematics | [`so101/ik_learner.py`](../so101/ik_learner.py) |
| MuJoCo inverse kinematics | [`so101/sim/ik.py`](../so101/sim/ik.py) |
| Cube detection, affine calibration, wrist centering | [`so101/ik_pick.py`](../so101/ik_pick.py) |
| Simulation grasp check and tip map | [`so101/sim/cube_pick_check.py`](../so101/sim/cube_pick_check.py) |
| Camera projection and orientation | [`so101/sim/view_match.py`](../so101/sim/view_match.py), [`so101/sim/camera_layout.py`](../so101/sim/camera_layout.py) |
| Tick conversion and joint clamps | [`so101/sim/calibration.py`](../so101/sim/calibration.py) |
| Synthetic depth | [`so101/sim/depth.py`](../so101/sim/depth.py) |
| Depth unit scale and display stretch | [`so101/zmq_rgbd.py`](../so101/zmq_rgbd.py), [`scripts/fix_dataset_depth_scale.py`](../scripts/fix_dataset_depth_scale.py) |
| Milestone scores and shaping | [`so101/milestones.py`](../so101/milestones.py), [`so101/sim/milestone_reward.py`](../so101/sim/milestone_reward.py) |
| Idle speed, gripper events | [`so101/dataset/quality.py`](../so101/dataset/quality.py) |
| Demonstration score | [`so101/dataset/demo_score.py`](../so101/dataset/demo_score.py) |
| Home mean and interpolation | [`so101/home.py`](../so101/home.py) |
| Wilson, Fisher, Beta posterior | [`research/scripts/make_figures.py`](../research/scripts/make_figures.py), [`research/scripts/make_ieee_figures.py`](../research/scripts/make_ieee_figures.py) |
| Latent skill, rewards, cross-entropy search | [`research/paper/bfm_planning/experiment.py`](../research/paper/bfm_planning/experiment.py) |
| Contact-frame analysis | [`research/scripts/cube_contact_heatmap.py`](../research/scripts/cube_contact_heatmap.py) |
| SmolVLA, OpenVLA, Gemini planners | [`so101/models/smolvla_wrap.py`](../so101/models/smolvla_wrap.py), [`so101/models/openvla_wrap.py`](../so101/models/openvla_wrap.py), [`so101/gemini_hl_policy.py`](../so101/gemini_hl_policy.py), [`so101/gemini_skills_policy.py`](../so101/gemini_skills_policy.py) |
| Related published methods | [`docs/literature_review.md`](literature_review.md), [`docs/methods.md`](methods.md) |

---

## 16. Theories named by the project

| Theory | Role in this project |
|---|---|
| Finite-horizon partially observed decision process | Setting for the visuomotor task |
| Behaviour cloning | Supervised imitation of demonstrated actions |
| Conditional variational autoencoder | ACT latent model of action chunks |
| Evidence lower bound, realized as L1 plus weighted KL | ACT training objective |
| Reparameterization of a diagonal Gaussian | ACT latent sampling |
| Transformer attention | ACT encoder and decoder |
| Temporal ensembling | ACT inference over overlapping chunks |
| Exponential moving average | Action low-pass filters |
| Flow matching | SmolVLA training objective, used through the external trainer |
| Low-rank adaptation | OpenVLA-OFT fine-tuning configuration |
| Min-max feature scaling | Default ACT state and action normalization |
| Photometric and crop augmentation | ACT training images |
| Gradient clipping by global norm | JAX ACT update |
| Linear map from gripper command to joint angle | Simulated jaw opening |
| Dataset aggregation | DAgger, HG-DAgger, override-as-teacher, pseudo-DAgger |
| Distillation | RGB policy trained on corrected or mixed actions |
| Image-based visual servoing | Depth and blob proportional laws |
| Switched hybrid control | Gate between the learned policy and the contact law |
| Finite-state threshold automaton | Depth entry, exit, close, and release |
| Soft actor-critic | Residual learner |
| Maximum-entropy reinforcement learning | Entropy term in the SAC target and actor loss |
| Polyak averaging | SAC target-network update |
| Mixture of experts | Skill router over phase experts |
| Softmax classification and cross-entropy | Skill-router training |
| Homogeneous rigid transforms | Forward kinematics |
| Rodrigues rotation formula | Revolute joint rotation |
| Roll-pitch-yaw composition | URDF joint origins |
| Finite-difference Jacobian | Position inverse kinematics |
| Damped least squares | Inverse kinematics updates |
| Moore-Penrose inverse, regularized | Linear algebra of those updates |
| Multilayer perceptron regression | Learned inverse kinematics |
| Affine least squares | Pixel-to-robot calibration and tip-frame alignment |
| Projective homography | Calibration comparison reported by the IEEE manuscript |
| Pinhole camera model | Simulated image projection |
| Quaternion rotation algebra | Camera orientation |
| Principal component direction | Local orientation of a point cloud |
| Wilson score interval | Uncertainty of a binomial success rate |
| Fisher exact test | Pairwise comparison of success counts |
| Binomial probability | Power calculation for the Fisher test |
| Beta-Bernoulli conjugacy | Posterior over a success rate |
| Monte Carlo integration | Probability that one posterior rate exceeds another |
| Sequential hypothesis testing | Planned stopping rule for policy comparison |
| Sample mean and standard error | Uncertainty reported by the planning study |
| Successor representation and successor features | Behaviour-foundation-model value factorization |
| Forward-backward representation | Finite-rank approximation of the successor measure |
| Cross-entropy method | Latent and action search in the planning study |
| Receding-horizon replanning | Bias study of repeated latent search |
| Linear interpolation | Joint moves, leader synchronization, colour maps |
| Exponential smoothing weights | Temporal ensemble |
| Hysteresis | Gripper grasp and release events |
| Median and percentile estimators | Robust depth features |
| Servo degree normalization | Tick-to-angle conversion |
| Unit conversion by a constant factor | Depth samples converted to millimetres |
| Percentile stretch | Dashboard depth display |

This list names the theories. The equations above are the forms the project evaluates or specifies.
I went through the maths section by section. Most of it is correct, and I found a few real issues, mostly in the places where constants from different sections meet.

## Checked and correct

- **ACT:** the KL closed form, reparameterization, the warmup and cosine schedule, and the temporal-ensemble running average (it is the cumulative-weight form of the ACT Algorithm 2 weights).
- **Min-max normalization** and its inverse.
- **Kinematics:** the RPY composition, the Rodrigues expansion, the quaternion product and rotation matrix, the look-at frame (x × y = z holds), and the pinhole projection.
- **DLS IK:** Δq = Jᵀ(JJᵀ + λ²I)⁻¹e is correct. The wrist-centering gain is a valid secant/Newton step.
- **Statistics:** the Wilson interval, the Fisher hypergeometric form, the Beta posterior, and the standard error.
- **SAC:** the target, critic loss and actor loss.
- **Grasp-height model:** e_t = (z_t − z*) + η_t follows once d* = z* + δ_cam.
- **Gripper map:** the two directions of the command↔angle map (§10.8) are mutually consistent.

## Real issues

1. **L1 normalization in §3.7.** The objective is written with ‖·‖₁ (a sum over K×6 elements), but §3.6 and the code use a masked mean. These differ by about 6K. The β = 10 weight only makes sense against the mean (that is the original ACT code), so §3.7 should write L1 as the masked mean.

2. **The reward setpoint doesn't match the controller setpoint (§7.2 vs §6.8).** Phase-mix lists a reward target of 105 mm with tolerance 35 mm, so the grasp band is [70, 140]. The hybrid contact law servos to d* = 155 mm. That equilibrium is 50 mm from the reward target, outside the band, so the grasp bonus and closedness terms would never fire at the controller's resting point. Either the phase-mix reward really copies d* = 155 (the table says this for the residual YAML only), or the reward and control are mismatched.

3. **The "near" threshold collides with the valid-depth floor (§6.2, §7.7, §8.3).** d_near = 105 mm and d_min = 105 mm. If invalid pixels are discarded below d_min, the condition d_t ≤ d_near can only hold at exactly 105. In practice near is reached only through the "already grasping, so stay near" rule. The same applies to the place label ("depth ≤ near threshold") in §8.3.

4. **Discontinuous skill speed in §12.3.** For d ≥ 0.05 the step is δ/d · min(d, 0.045). Since d ≥ 0.05 > 0.045, the min is dead code and the step is always 0.045. Just below d = 0.05 the step is 0.15 × 0.05 = 0.0075, so speed jumps about 6× across the threshold. This is probably not what was intended. A continuous version would be min(0.15d, 0.045) throughout.

5. **§12.5 is not the estimator from §12.1.** The estimator is ẑ_r = (1/n)Σ r(sᵢ)B(sᵢ). The code uses the self-normalized centroid Σwᵢsᵢ / Σwᵢ. With B(s) = s, the first is a vector scaled by mean reward, while the second is a reward-weighted location. The second is the right thing for a command in [0,1]², but "sample form of the reward embedding" overstates it. Call it a self-normalized surrogate.

6. **Power claim in §11.3.** "About 85% for a 40-point gap at n = 30" depends heavily on where the gap sits. My normal-approximation estimate gives about 85–90% for 0.3 vs 0.7, but only about 60% for 0.4 vs 0.8 (Fisher is a bit lower). The text should state p₁ and p₂, or the table should be recomputed exactly. The 20-point figure of about 30% and the 15-trial figures look plausible.

## Minor and convention hazards

- **Gripper sign convention.**
  - Policy side: closed is low (c ≈ 2, empty pinch ≤ 25, router "place" when g ≤ 8).
  - Cube-pick side: open = 8, closed = 78.
  - The home gripper value 6.863 sits right at that "place" threshold.
  - The closedness formula in §6.13 uses max(g_open − g_closed, 10⁻³), which silently saturates (rather than erroring) if the cube-pick convention is ever passed in.
  - Worth stating the convention once in §1.
- **Tanh log-prob (§7.3).** The scaling by Δmax adds a constant −Σ log Δmax that is omitted. This is harmless for gradients with a fixed α, but the log-prob is then not a true density of δ.
- **Augmentation (§3.3.1).** "Contrast" and "brightness" are both pure multiplicative gains, so they are redundant (the product has a different distribution). True contrast pivots about the mean.
- **DLS units (§9.7).** J is in mm/deg, so λ = 1.5 is in mm/deg. With typical entries of about 3.5 mm/deg (≈200 mm lever arm), that is heavy damping, about 0.84 gain per iteration along a well-conditioned direction. Worth stating the unit.
- **Tick scale (§10.7).** 360/4095 matches the LeRobot convention, but a 12-bit encoder has 4096 ticks, so say explicitly that this is the convention rather than the true resolution.
- **Joint signs (§6.8).** σ = +1 on both shoulder_lift and elbow_flex is worth a sanity check against the URDF axes, since lowering the tip usually needs opposing joint senses.
- **Weights unspecified (§13.3).** "Weighted sum" of pose and cycle scores gives no weights.

Items 2 and 3 are the ones I'd check against the code first, since they affect behaviour rather than just exposition. I can derive the exact Fisher power numbers or write corrected text for §3.7 and §12.3 if you want.