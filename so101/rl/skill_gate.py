"""Tiny phase router: features → probabilities over far / mid / near / place.

Trained by imitating depth+gripper labels on demonstrations. At runtime the
argmax picks which expert runs. Gripper close and a held grasp stay discrete.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PHASES: tuple[str, ...] = ("far", "mid", "near", "place")


def arm_mix_weights(
    probs: dict[str, float],
    depth_mm: float | None,
    *,
    far_enter_mm: float,
    near_enter_mm: float,
    geometric_phase: str,
) -> dict[str, float]:
    """Weights for the arm mixture. Place mass joins ACT until a grasp is held.

    Depth-grasp is only mixed once the geometric phase is already ``near``, so
    the contact state machine is not stepped just to score a blend. Gripper
    commands are not part of this mix.
    """
    far = float(probs.get("far", 0.0)) + float(probs.get("place", 0.0))
    mid = float(probs.get("mid", 0.0))
    near = float(probs.get("near", 0.0))
    if depth_mm is None or float(depth_mm) > float(far_enter_mm):
        near = 0.0
    elif float(depth_mm) <= float(near_enter_mm):
        far = 0.0
    if geometric_phase != "near":
        mid += near
        near = 0.0
    total = far + mid + near
    if total <= 1e-8:
        return {}
    return {"far": far / total, "mid": mid / total, "near": near / total}


def mix_arm(actions: dict[str, np.ndarray], weights: dict[str, float], *, n_arm: int = 5) -> np.ndarray:
    """Weighted sum of arm joints. Caller keeps the gripper from the discrete expert."""
    names = [name for name in ("far", "mid", "near") if weights.get(name, 0.0) > 0.0 and name in actions]
    if not names:
        raise ValueError("arm mix needs at least one expert")
    base = np.asarray(actions[names[0]], dtype=np.float32).reshape(-1).copy()
    acc = np.zeros(min(n_arm, base.shape[0]), dtype=np.float32)
    for name in names:
        arm = np.asarray(actions[name], dtype=np.float32).reshape(-1)
        acc += float(weights[name]) * arm[: acc.shape[0]]
    base[: acc.shape[0]] = acc
    return base


@dataclass
class SkillGateConfig:
    obs_dim: int = 9
    hidden: int = 32
    far_enter_mm: float = 1000.0
    near_enter_mm: float = 105.0
    gripper_closed: float = 1.0
    gripper_open: float = 55.0
    # Jaw this close to closed, after a near frame, counts as place.
    place_gripper_max: float = 8.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SkillGateConfig:
        fields = cls.__dataclass_fields__
        return cls(**{k: v for k, v in data.items() if k in fields})


class _GateNet(nn.Module):
    def __init__(self, obs_dim: int, n_phases: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_phases),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def label_phase(
    depth_mm: float | None,
    gripper: float,
    *,
    far_enter_mm: float,
    near_enter_mm: float,
    place_gripper_max: float,
    seen_near: bool,
) -> tuple[str, bool]:
    """Teacher label from geometry. Returns (phase, seen_near)."""
    near_now = depth_mm is not None and float(depth_mm) <= float(near_enter_mm)
    seen = bool(seen_near or near_now)
    if seen and float(gripper) <= float(place_gripper_max):
        return "place", seen
    if depth_mm is None or float(depth_mm) > float(far_enter_mm):
        return "far", seen
    if near_now:
        return "near", seen
    return "mid", seen


class SkillGate:
    def __init__(self, cfg: SkillGateConfig | None = None, *, device: str = "cpu") -> None:
        self.cfg = cfg or SkillGateConfig()
        self.device = device
        self.net = _GateNet(self.cfg.obs_dim, len(PHASES), self.cfg.hidden).to(device)
        self.net.eval()

    def probs(self, feat: np.ndarray) -> dict[str, float]:
        x = torch.as_tensor(np.asarray(feat, dtype=np.float32).reshape(1, -1), device=self.device)
        with torch.no_grad():
            p = torch.softmax(self.net(x), dim=-1).cpu().numpy().reshape(-1)
        return {name: float(p[i]) for i, name in enumerate(PHASES)}

    def phase_for(
        self,
        feat: np.ndarray,
        *,
        grasp_held: bool = False,
    ) -> tuple[str, dict[str, float]]:
        weights = self.probs(feat)
        if grasp_held:
            return "place", weights
        # Contact / approach routing ignores the place head until the jaw has stalled.
        pick = max(("far", "mid", "near"), key=lambda name: weights[name])
        return pick, weights

    def save(self, directory: str | Path) -> None:
        dest = Path(directory)
        dest.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), dest / "skill_gate.pt")
        (dest / "config.json").write_text(json.dumps(asdict(self.cfg), indent=2) + "\n")

    @classmethod
    def load(cls, directory: str | Path, *, device: str = "cpu") -> SkillGate:
        dest = Path(directory)
        raw = json.loads((dest / "config.json").read_text())
        gate = cls(SkillGateConfig.from_dict(raw), device=device)
        state = torch.load(dest / "skill_gate.pt", map_location=device, weights_only=True)
        gate.net.load_state_dict(state)
        gate.net.eval()
        return gate


def _depth_mm(frame: np.ndarray, *, min_mm: float, max_mm: float) -> float | None:
    from so101.depth_grasp import nearest_depth_blob

    blob = nearest_depth_blob(frame, min_mm=min_mm, max_mm=max_mm, roi_frac=0.7, band_mm=40.0)
    if blob is None:
        return None
    return float(blob[2])


def collect_demo_rows(
    dataset_dir: Path,
    cfg: SkillGateConfig,
    *,
    stride: int = 16,
    max_per_episode: int = 48,
    min_mm: float = 40.0,
    max_mm: float = 1200.0,
    target_mm: float = 105.0,
    depth_scale_mm: float = 200.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (features, class index) from demonstration wrist depth + joints."""
    from so101.dataset import SO101Dataset

    ds = SO101Dataset(dataset_dir)
    xs: list[np.ndarray] = []
    ys: list[int] = []
    index = {name: i for i, name in enumerate(PHASES)}
    for ep_i in range(ds.meta.episode_count):
        ep = ds.load_episode(ep_i)
        if ep.depth_path is None or not ep.depth_path.is_file():
            continue
        state = np.asarray(ep.state)
        depth = np.load(ep.depth_path, mmap_mode="r")
        n = min(len(state), len(depth))
        seen_near = False
        taken = 0
        for t in range(0, n, max(1, int(stride))):
            if taken >= int(max_per_episode):
                break
            taken += 1
            frame = np.asarray(depth[t])
            med = _depth_mm(frame, min_mm=min_mm, max_mm=max_mm)
            q = np.asarray(state[t], dtype=np.float32).reshape(-1)[:6]
            grip = float(q[5]) if q.size > 5 else float(cfg.gripper_open)
            phase, seen_near = label_phase(
                med,
                grip,
                far_enter_mm=cfg.far_enter_mm,
                near_enter_mm=cfg.near_enter_mm,
                place_gripper_max=cfg.place_gripper_max,
                seen_near=seen_near,
            )
            if med is None:
                depth_n, ox, oy = 1.0, 0.0, 0.0
            else:
                from so101.depth_grasp import nearest_depth_blob

                blob = nearest_depth_blob(
                    frame, min_mm=min_mm, max_mm=max_mm, roi_frac=0.7, band_mm=40.0
                )
                if blob is None:
                    depth_n, ox, oy = 1.0, 0.0, 0.0
                else:
                    ox, oy, med = blob
                    depth_n = float(np.clip((med - target_mm) / depth_scale_mm, -3.0, 3.0))
            feat = np.array([depth_n, ox, oy, *q.tolist()], dtype=np.float32)
            xs.append(feat)
            ys.append(index[phase])
    if not xs:
        raise RuntimeError(f"No depth frames under {dataset_dir}")
    return np.stack(xs), np.asarray(ys, dtype=np.int64)


def train_skill_gate(
    dataset_dir: Path,
    output_dir: Path,
    cfg: SkillGateConfig | None = None,
    *,
    steps: int = 400,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 0,
) -> dict[str, float]:
    """Imitate demo phase labels. Returns train accuracy."""
    cfg = cfg or SkillGateConfig()
    torch.manual_seed(seed)
    x, y = collect_demo_rows(dataset_dir, cfg)
    gate = SkillGate(cfg, device="cpu")
    opt = torch.optim.Adam(gate.net.parameters(), lr=lr)
    xt = torch.as_tensor(x)
    yt = torch.as_tensor(y)
    gate.net.train()
    n = xt.shape[0]
    last_loss = 0.0
    for step in range(int(steps)):
        idx = torch.randint(0, n, (min(batch_size, n),))
        logits = gate.net(xt[idx])
        loss = F.cross_entropy(logits, yt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        last_loss = float(loss.item())
        if step % 100 == 0 or step + 1 == steps:
            print(f"skill-gate step {step}/{steps} loss={last_loss:.4f} n={n}", flush=True)
    gate.net.eval()
    with torch.no_grad():
        pred = gate.net(xt).argmax(dim=-1)
        acc = float((pred == yt).float().mean().item())
    gate.save(output_dir)
    counts = {PHASES[i]: int((y == i).sum()) for i in range(len(PHASES))}
    summary = {"accuracy": acc, "loss": last_loss, "n": float(n), **{f"n_{k}": float(v) for k, v in counts.items()}}
    (Path(output_dir) / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"skill-gate accuracy={acc:.3f} counts={counts} → {output_dir}", flush=True)
    return summary
