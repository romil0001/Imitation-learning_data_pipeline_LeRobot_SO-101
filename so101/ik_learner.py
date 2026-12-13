"""Learned inverse kinematics for the SO-101 arm.

A small MLP maps a target gripper-tip position (mm) and the current joints to
the five arm joints. The gripper stays at the seed value. Predictions can be
refined with the URDF damped-least-squares solver.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from so101.config import project_root
from so101.ik import solve_ik_position
from so101.kinematics import ee_xyz_mm

# Typical SO-101 teleop ranges in LeRobot degrees.
_Q_LOW = np.array([-90.0, -120.0, -30.0, -40.0, -90.0, 0.0], dtype=np.float64)
_Q_HIGH = np.array([90.0, 40.0, 120.0, 120.0, 90.0, 100.0], dtype=np.float64)
_ARM = 5
_IN_DIM = 9  # target xyz + seed qpos


def default_checkpoint() -> Path:
    return project_root() / "outputs" / "ik_learner.npz"


def _as_q(q: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64).reshape(-1)
    if arr.size < 6:
        raise ValueError(f"need 6 joint values, got {arr.size}")
    return arr[:6].copy()


def _features(target_xyz_mm: Sequence[float] | np.ndarray, seed_q: np.ndarray) -> np.ndarray:
    xyz = np.asarray(target_xyz_mm, dtype=np.float64).reshape(3)
    return np.concatenate([xyz, seed_q[:6]])


@dataclass
class IKLearner:
    """Numpy MLP: (target xyz mm, seed joints) → five arm joints."""

    weights: list[np.ndarray]
    biases: list[np.ndarray]
    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: np.ndarray
    y_std: np.ndarray

    def predict_arm(self, target_xyz_mm: Sequence[float] | np.ndarray, seed_q: Sequence[float] | np.ndarray) -> np.ndarray:
        x = _features(target_xyz_mm, _as_q(seed_q))
        h = (x - self.x_mean) / self.x_std
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ w + b
            if i < len(self.weights) - 1:
                h = np.maximum(h, 0.0)
        return h * self.y_std + self.y_mean

    def predict(
        self,
        target_xyz_mm: Sequence[float] | np.ndarray,
        seed_q: Sequence[float] | np.ndarray,
        *,
        refine: bool = True,
    ) -> tuple[np.ndarray, float]:
        seed = _as_q(seed_q)
        q = seed.copy()
        arm = self.predict_arm(target_xyz_mm, seed)
        if not np.all(np.isfinite(arm)):
            arm = seed[:_ARM]
        q[:_ARM] = np.clip(arm, _Q_LOW[:_ARM] - 20.0, _Q_HIGH[:_ARM] + 20.0)
        q[5] = seed[5]
        if refine:
            q, _err = solve_ik_position(
                target_xyz_mm, q, n_iter=24, max_step_deg=4.0, damping=1.0
            )
            q[5] = seed[5]
        tip = np.asarray(ee_xyz_mm(q), dtype=np.float64)
        err = float(np.linalg.norm(tip - np.asarray(target_xyz_mm, dtype=np.float64).reshape(3)))
        return q.astype(np.float32), err

    def save(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "x_mean": self.x_mean,
            "x_std": self.x_std,
            "y_mean": self.y_mean,
            "y_std": self.y_std,
            "n_layers": np.asarray([len(self.weights)], dtype=np.int32),
        }
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            payload[f"w{i}"] = w
            payload[f"b{i}"] = b
        np.savez(out, **payload)
        meta = {
            "kind": "so101_ik_learner",
            "input": "target_xyz_mm + seed_qpos",
            "output": "shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll",
        }
        out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
        return out

    @classmethod
    def load(cls, path: Path | str | None = None) -> "IKLearner":
        src = Path(path) if path is not None else default_checkpoint()
        data = np.load(src)
        n = int(np.asarray(data["n_layers"]).reshape(-1)[0])
        return cls(
            weights=[np.asarray(data[f"w{i}"], dtype=np.float64) for i in range(n)],
            biases=[np.asarray(data[f"b{i}"], dtype=np.float64) for i in range(n)],
            x_mean=np.asarray(data["x_mean"], dtype=np.float64),
            x_std=np.asarray(data["x_std"], dtype=np.float64),
            y_mean=np.asarray(data["y_mean"], dtype=np.float64),
            y_std=np.asarray(data["y_std"], dtype=np.float64),
        )


def _init_mlp(rng: np.random.Generator, hidden: int = 64) -> tuple[list[np.ndarray], list[np.ndarray]]:
    sizes = [_IN_DIM, hidden, hidden, _ARM]
    weights: list[np.ndarray] = []
    biases: list[np.ndarray] = []
    for a, b in zip(sizes, sizes[1:]):
        weights.append(rng.normal(0.0, np.sqrt(2.0 / a), size=(a, b)))
        biases.append(np.zeros(b, dtype=np.float64))
    return weights, biases


def _train_torch(
    xn: np.ndarray,
    yn: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    hidden: int,
) -> tuple[list[np.ndarray], list[np.ndarray]] | tuple[None, None]:
    try:
        import torch
        from torch import nn
    except Exception:
        return None, None

    torch.manual_seed(int(seed))
    net = nn.Sequential(
        nn.Linear(_IN_DIM, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, _ARM),
    )
    opt = torch.optim.Adam(net.parameters(), lr=float(lr))
    x_t = torch.as_tensor(xn, dtype=torch.float32)
    y_t = torch.as_tensor(yn, dtype=torch.float32)
    n = len(xn)
    bs = max(1, int(batch_size))
    net.train()
    for _epoch in range(max(1, int(epochs))):
        order = torch.randperm(n)
        for start in range(0, n, bs):
            idx = order[start : start + bs]
            pred = net(x_t[idx])
            loss = torch.mean((pred - y_t[idx]) ** 2)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
    net.eval()
    weights: list[np.ndarray] = []
    biases: list[np.ndarray] = []
    for layer in net:
        if isinstance(layer, nn.Linear):
            # torch Linear stores (out, in); numpy path uses (in, out).
            weights.append(layer.weight.detach().cpu().numpy().T.astype(np.float64))
            biases.append(layer.bias.detach().cpu().numpy().astype(np.float64))
    return weights, biases


def _train_numpy(
    xn: np.ndarray,
    yn: np.ndarray,
    rng: np.random.Generator,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    hidden: int,
) -> tuple[list[np.ndarray], list[np.ndarray], float]:
    weights, biases = _init_mlp(rng, hidden=hidden)
    n = len(xn)
    last_loss = 0.0
    for _epoch in range(max(1, int(epochs))):
        order = rng.permutation(n)
        total = 0.0
        count = 0
        for start in range(0, n, max(1, int(batch_size))):
            idx = order[start : start + batch_size]
            xb = xn[idx]
            yb = yn[idx]
            pred, acts = _forward(xb, weights, biases)
            err = pred - yb
            total += float(np.mean(err**2))
            count += 1
            grad = (2.0 / max(1, len(xb))) * err
            for layer in range(len(weights) - 1, -1, -1):
                a_prev = acts[layer]
                gw = a_prev.T @ grad
                gb = grad.sum(axis=0)
                if layer > 0:
                    grad = (grad @ weights[layer].T) * (acts[layer] > 0.0)
                weights[layer] -= lr * np.clip(gw, -1.0, 1.0)
                biases[layer] -= lr * np.clip(gb, -1.0, 1.0)
        last_loss = total / max(1, count)
    return weights, biases, last_loss


def _forward(
    x: np.ndarray, weights: list[np.ndarray], biases: list[np.ndarray]
) -> tuple[np.ndarray, list[np.ndarray]]:
    acts = [x]
    h = x
    for i, (w, b) in enumerate(zip(weights, biases)):
        h = h @ w + b
        if i < len(weights) - 1:
            h = np.maximum(h, 0.0)
        acts.append(h)
    return h, acts


def sample_ik_pairs(
    n: int,
    *,
    seed: int = 0,
    seed_noise_deg: float = 8.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample reachable poses from URDF FK. Returns ``(features, arm_joints)``."""
    rng = np.random.default_rng(seed)
    xs = np.zeros((n, _IN_DIM), dtype=np.float64)
    ys = np.zeros((n, _ARM), dtype=np.float64)
    for i in range(n):
        q = rng.uniform(_Q_LOW, _Q_HIGH)
        xyz = np.asarray(ee_xyz_mm(q), dtype=np.float64)
        nearby = np.clip(q + rng.normal(0.0, seed_noise_deg, size=6), _Q_LOW, _Q_HIGH)
        xs[i] = np.concatenate([xyz, nearby])
        ys[i] = q[:_ARM]
    return xs, ys


def pairs_from_dataset(dataset_root: Path | str, *, max_frames: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    """Build IK pairs from recorded joint states: previous pose → current tip."""
    from so101.dataset import SO101Dataset

    ds = SO101Dataset(Path(dataset_root))
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for ep_i in range(ds.meta.episode_count):
        state = np.asarray(ds.load_episode(ep_i).state, dtype=np.float64)
        if state.ndim != 2 or state.shape[0] < 2:
            continue
        for t in range(1, state.shape[0]):
            q = state[t, :6]
            seed = state[t - 1, :6]
            xyz = np.asarray(ee_xyz_mm(q), dtype=np.float64)
            xs.append(np.concatenate([xyz, seed]))
            ys.append(q[:_ARM].copy())
            if len(xs) >= max_frames:
                return np.stack(xs), np.stack(ys)
    if not xs:
        return np.zeros((0, _IN_DIM)), np.zeros((0, _ARM))
    return np.stack(xs), np.stack(ys)


def train_ik_learner(
    *,
    samples: int = 2500,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 0,
    dataset_root: Path | str | None = None,
    hidden: int = 64,
) -> tuple[IKLearner, dict[str, float]]:
    """Fit the MLP on synthetic FK pairs, plus recorded poses when a dataset is given."""
    rng = np.random.default_rng(seed)
    xs, ys = sample_ik_pairs(max(32, int(samples)), seed=seed)
    if dataset_root is not None:
        dx, dy = pairs_from_dataset(dataset_root)
        if len(dx):
            xs = np.concatenate([xs, dx], axis=0)
            ys = np.concatenate([ys, dy], axis=0)

    x_mean = xs.mean(axis=0)
    x_std = np.maximum(xs.std(axis=0), 1e-3)
    y_mean = ys.mean(axis=0)
    y_std = np.maximum(ys.std(axis=0), 1e-3)
    xn = (xs - x_mean) / x_std
    yn = (ys - y_mean) / y_std

    n = len(xn)
    last_loss = 0.0
    weights, biases = _train_torch(
        xn, yn, epochs=epochs, batch_size=batch_size, lr=lr, seed=seed, hidden=hidden
    )
    if weights is None:
        weights, biases, last_loss = _train_numpy(
            xn,
            yn,
            rng,
            epochs=epochs,
            batch_size=batch_size,
            lr=min(float(lr), 3e-4),
            hidden=hidden,
        )
    else:
        pred, _acts = _forward(xn, weights, biases)
        last_loss = float(np.mean((pred - yn) ** 2))

    model = IKLearner(weights, biases, x_mean, x_std, y_mean, y_std)
    # Hold-out style check on fresh FK samples.
    tx, ty = sample_ik_pairs(128, seed=seed + 17)
    pred = np.stack([model.predict_arm(row[:3], row[3:]) for row in tx])
    joint_mae = float(np.mean(np.abs(pred - ty)))
    tip_err = []
    for row, arm in zip(tx, pred):
        q = np.concatenate([arm, [row[8]]])
        tip = np.asarray(ee_xyz_mm(q), dtype=np.float64)
        tip_err.append(float(np.linalg.norm(tip - row[:3])))
    metrics = {
        "train_mse": float(last_loss),
        "joint_mae_deg": joint_mae,
        "tip_mae_mm": float(np.mean(tip_err)),
        "n_train": float(n),
    }
    return model, metrics


def load_ik_learner(path: Path | str | None = None) -> IKLearner:
    return IKLearner.load(path)


def ik_for_command(
    model: IKLearner,
    state: Sequence[float] | np.ndarray,
    action: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Tip XYZ of ``action`` plus learned joints that reach that tip from ``state``."""
    target = np.asarray(ee_xyz_mm(action), dtype=np.float32)
    pred, err = model.predict(target, state, refine=True)
    return target, np.asarray(pred, dtype=np.float32), float(err)
