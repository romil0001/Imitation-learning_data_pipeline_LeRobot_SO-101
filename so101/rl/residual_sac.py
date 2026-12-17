"""Small residual Soft Actor-Critic (joint-space deltas on top of a base policy)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from so101.rl.rgb_encoder import TinyRgbEncoder, preprocess_rgb, select_rgb


@dataclass
class ResidualSACConfig:
    # Prop features from DenseDepthReward (depth_n, ox, oy, qpos[6]).
    prop_dim: int = 9
    # When use_rgb: obs = prop ⊕ rgb_embed. obs_dim is derived if 0.
    obs_dim: int = 9
    act_dim: int = 6
    hidden: int = 128
    use_rgb: bool = False
    rgb_embed_dim: int = 32
    rgb_size: int = 64
    max_delta_deg: float = 4.0
    gamma: float = 0.99
    tau: float = 0.005
    lr: float = 3e-4
    alpha: float = 0.05
    batch_size: int = 64
    buffer_size: int = 50_000
    update_every: int = 1
    updates_per_step: int = 1
    start_learning_after: int = 256
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.use_rgb:
            self.obs_dim = int(self.prop_dim) + int(self.rgb_embed_dim)
        elif int(self.obs_dim) <= 0:
            self.obs_dim = int(self.prop_dim)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResidualSACConfig:
        fields = cls.__dataclass_fields__
        cfg = cls(**{k: v for k, v in data.items() if k in fields})
        cfg.__post_init__()
        return cfg


class _MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _GaussianActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int, max_delta: float) -> None:
        super().__init__()
        self.max_delta = float(max_delta)
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(obs)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), -5.0, 2.0)
        return mu, log_std

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, log_std = self.forward(obs)
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        z = dist.rsample()
        action = torch.tanh(z) * self.max_delta
        log_prob = dist.log_prob(z) - torch.log(1.0 - torch.tanh(z).pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob

    def mean_action(self, obs: torch.Tensor) -> torch.Tensor:
        mu, _ = self.forward(obs)
        return torch.tanh(mu) * self.max_delta


class _Replay:
    def __init__(
        self,
        capacity: int,
        prop_dim: int,
        act_dim: int,
        *,
        use_rgb: bool = False,
        rgb_size: int = 64,
    ) -> None:
        self.capacity = int(capacity)
        self.prop_dim = int(prop_dim)
        self.use_rgb = bool(use_rgb)
        self.rgb_size = int(rgb_size)
        self.prop = np.zeros((capacity, prop_dim), dtype=np.float32)
        self.next_prop = np.zeros((capacity, prop_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, 1), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        if self.use_rgb:
            self.rgb = np.zeros((capacity, 3, self.rgb_size, self.rgb_size), dtype=np.uint8)
            self.next_rgb = np.zeros((capacity, 3, self.rgb_size, self.rgb_size), dtype=np.uint8)
        else:
            self.rgb = None
            self.next_rgb = None
        self.i = 0
        self.size = 0

    def add(
        self,
        prop: np.ndarray,
        act: np.ndarray,
        rew: float,
        next_prop: np.ndarray,
        done: bool,
        rgb: np.ndarray | None = None,
        next_rgb: np.ndarray | None = None,
    ) -> None:
        self.prop[self.i] = prop
        self.act[self.i] = act
        self.rew[self.i, 0] = rew
        self.next_prop[self.i] = next_prop
        self.done[self.i, 0] = float(done)
        if self.use_rgb and self.rgb is not None and self.next_rgb is not None:
            if rgb is not None:
                self.rgb[self.i] = rgb
            if next_rgb is not None:
                self.next_rgb[self.i] = next_rgb
        self.i = (self.i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch: int) -> tuple[np.ndarray, ...]:
        idx = np.random.randint(0, self.size, size=batch)
        if self.use_rgb and self.rgb is not None and self.next_rgb is not None:
            return (
                self.prop[idx],
                self.act[idx],
                self.rew[idx],
                self.next_prop[idx],
                self.done[idx],
                self.rgb[idx],
                self.next_rgb[idx],
            )
        return (
            self.prop[idx],
            self.act[idx],
            self.rew[idx],
            self.next_prop[idx],
            self.done[idx],
        )


class ResidualSAC:
    """Learn joint residuals δa; final command = clip(base + δa).

    Observation is depth/joint props, optionally concatenated with a tiny RGB
    embedding from wrist (or first) camera.
    """

    def __init__(self, cfg: ResidualSACConfig | None = None) -> None:
        self.cfg = cfg or ResidualSACConfig()
        self.cfg.__post_init__()
        device = torch.device(self.cfg.device)
        self.device = device
        self.use_rgb = bool(self.cfg.use_rgb)
        o, a, h = self.cfg.obs_dim, self.cfg.act_dim, self.cfg.hidden
        self.encoder: TinyRgbEncoder | None = None
        if self.use_rgb:
            self.encoder = TinyRgbEncoder(embed_dim=self.cfg.rgb_embed_dim).to(device)
        self.actor = _GaussianActor(o, a, h, self.cfg.max_delta_deg).to(device)
        self.q1 = _MLP(o + a, 1, h).to(device)
        self.q2 = _MLP(o + a, 1, h).to(device)
        self.q1_t = _MLP(o + a, 1, h).to(device)
        self.q2_t = _MLP(o + a, 1, h).to(device)
        self.q1_t.load_state_dict(self.q1.state_dict())
        self.q2_t.load_state_dict(self.q2.state_dict())
        enc_params = list(self.encoder.parameters()) if self.encoder is not None else []
        self.opt_actor = torch.optim.Adam(
            list(self.actor.parameters()) + enc_params, lr=self.cfg.lr
        )
        self.opt_q = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()) + enc_params,
            lr=self.cfg.lr,
        )
        self.buffer = _Replay(
            self.cfg.buffer_size,
            self.cfg.prop_dim,
            a,
            use_rgb=self.use_rgb,
            rgb_size=self.cfg.rgb_size,
        )
        self._steps = 0

    def _rgb_chw_u8(
        self,
        image_rgb: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...] | None,
        camera_names: Sequence[str] | None = None,
    ) -> np.ndarray | None:
        frame = select_rgb(image_rgb, camera_names)
        if frame is None:
            return None
        # Store as uint8 CHW for the buffer (preprocess then unscale).
        chw = preprocess_rgb(frame, size=self.cfg.rgb_size)
        return np.clip(chw * 255.0, 0, 255).astype(np.uint8)

    def fuse_torch(
        self,
        prop: torch.Tensor,
        rgb_u8: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """prop: B×prop_dim; rgb_u8: B×3×H×W uint8/float → B×obs_dim."""
        if not self.use_rgb or self.encoder is None:
            return prop
        if rgb_u8 is None:
            zeros = torch.zeros(
                prop.shape[0],
                self.cfg.rgb_embed_dim,
                device=prop.device,
                dtype=prop.dtype,
            )
            return torch.cat([prop, zeros], dim=-1)
        x = rgb_u8.float() / 255.0
        emb = self.encoder(x)
        return torch.cat([prop, emb], dim=-1)

    def encode_obs(
        self,
        prop: np.ndarray,
        image_rgb: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...] | None = None,
        camera_names: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Numpy convenience: fused observation for logging / last_features."""
        p = np.asarray(prop, dtype=np.float32).reshape(-1)
        if not self.use_rgb or self.encoder is None:
            return p[: self.cfg.obs_dim].copy()
        rgb = self._rgb_chw_u8(image_rgb, camera_names)
        prop_t = torch.as_tensor(p[: self.cfg.prop_dim], dtype=torch.float32, device=self.device).unsqueeze(0)
        rgb_t = None
        if rgb is not None:
            rgb_t = torch.as_tensor(rgb, device=self.device).unsqueeze(0)
        with torch.no_grad():
            obs = self.fuse_torch(prop_t, rgb_t)
        return obs.squeeze(0).cpu().numpy().astype(np.float32)

    def act(
        self,
        prop: np.ndarray,
        *,
        deterministic: bool = False,
        image_rgb: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...] | None = None,
        camera_names: Sequence[str] | None = None,
    ) -> np.ndarray:
        p = np.asarray(prop, dtype=np.float32).reshape(-1)[: self.cfg.prop_dim]
        prop_t = torch.as_tensor(p, dtype=torch.float32, device=self.device).unsqueeze(0)
        rgb_t = None
        if self.use_rgb:
            rgb = self._rgb_chw_u8(image_rgb, camera_names)
            if rgb is not None:
                rgb_t = torch.as_tensor(rgb, device=self.device).unsqueeze(0)
        with torch.no_grad():
            obs = self.fuse_torch(prop_t, rgb_t)
            if deterministic:
                a = self.actor.mean_action(obs)
            else:
                a, _ = self.actor.sample(obs)
        return a.squeeze(0).cpu().numpy().astype(np.float32)

    def push(
        self,
        prop: np.ndarray,
        act: np.ndarray,
        rew: float,
        next_prop: np.ndarray,
        done: bool,
        *,
        image_rgb: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...] | None = None,
        next_image_rgb: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...] | None = None,
        camera_names: Sequence[str] | None = None,
    ) -> None:
        p = np.asarray(prop, dtype=np.float32).reshape(-1)[: self.cfg.prop_dim]
        np_ = np.asarray(next_prop, dtype=np.float32).reshape(-1)[: self.cfg.prop_dim]
        rgb = next_rgb = None
        if self.use_rgb:
            rgb = self._rgb_chw_u8(image_rgb, camera_names)
            next_rgb = self._rgb_chw_u8(next_image_rgb, camera_names)
            if rgb is None:
                rgb = np.zeros((3, self.cfg.rgb_size, self.cfg.rgb_size), dtype=np.uint8)
            if next_rgb is None:
                next_rgb = np.zeros((3, self.cfg.rgb_size, self.cfg.rgb_size), dtype=np.uint8)
        self.buffer.add(p, act, rew, np_, done, rgb=rgb, next_rgb=next_rgb)
        self._steps += 1

    def update(self) -> dict[str, float]:
        if self.buffer.size < max(self.cfg.start_learning_after, self.cfg.batch_size):
            return {}
        stats: dict[str, float] = {}
        for _ in range(int(self.cfg.updates_per_step)):
            batch = self.buffer.sample(self.cfg.batch_size)
            if self.use_rgb:
                prop, act, rew, next_prop, done, rgb, next_rgb = batch
                rgb_t = torch.as_tensor(rgb, device=self.device)
                next_rgb_t = torch.as_tensor(next_rgb, device=self.device)
            else:
                prop, act, rew, next_prop, done = batch
                rgb_t = next_rgb_t = None
            prop_t = torch.as_tensor(prop, device=self.device)
            act_t = torch.as_tensor(act, device=self.device)
            rew_t = torch.as_tensor(rew, device=self.device)
            next_prop_t = torch.as_tensor(next_prop, device=self.device)
            done_t = torch.as_tensor(done, device=self.device)

            obs_t = self.fuse_torch(prop_t, rgb_t)
            with torch.no_grad():
                next_obs = self.fuse_torch(next_prop_t, next_rgb_t)
                next_a, next_logp = self.actor.sample(next_obs)
                q1_n = self.q1_t(torch.cat([next_obs, next_a], dim=-1))
                q2_n = self.q2_t(torch.cat([next_obs, next_a], dim=-1))
                q_n = torch.min(q1_n, q2_n) - self.cfg.alpha * next_logp
                target = rew_t + (1.0 - done_t) * self.cfg.gamma * q_n

            q1 = self.q1(torch.cat([obs_t, act_t], dim=-1))
            q2 = self.q2(torch.cat([obs_t, act_t], dim=-1))
            q_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
            self.opt_q.zero_grad()
            q_loss.backward()
            self.opt_q.step()

            obs_pi = self.fuse_torch(prop_t, rgb_t)
            new_a, logp = self.actor.sample(obs_pi)
            q1_pi = self.q1(torch.cat([obs_pi, new_a], dim=-1))
            q2_pi = self.q2(torch.cat([obs_pi, new_a], dim=-1))
            q_pi = torch.min(q1_pi, q2_pi)
            actor_loss = (self.cfg.alpha * logp - q_pi).mean()
            self.opt_actor.zero_grad()
            actor_loss.backward()
            self.opt_actor.step()

            with torch.no_grad():
                for p, pt in zip(self.q1.parameters(), self.q1_t.parameters(), strict=True):
                    pt.data.mul_(1.0 - self.cfg.tau).add_(self.cfg.tau * p.data)
                for p, pt in zip(self.q2.parameters(), self.q2_t.parameters(), strict=True):
                    pt.data.mul_(1.0 - self.cfg.tau).add_(self.cfg.tau * p.data)

            stats = {
                "q_loss": float(q_loss.item()),
                "actor_loss": float(actor_loss.item()),
                "buffer": float(self.buffer.size),
                "use_rgb": float(self.use_rgb),
            }
        return stats

    def empty_buffer(self) -> None:
        self.buffer = _Replay(
            self.cfg.buffer_size,
            self.cfg.prop_dim,
            self.cfg.act_dim,
            use_rgb=self.use_rgb,
            rgb_size=self.cfg.rgb_size,
        )

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        blob: dict[str, Any] = {
            "actor": self.actor.state_dict(),
            "q1": self.q1.state_dict(),
            "q2": self.q2.state_dict(),
            "cfg": asdict(self.cfg),
        }
        if self.encoder is not None:
            blob["encoder"] = self.encoder.state_dict()
        torch.save(blob, path / "residual_sac.pt")
        (path / "config.json").write_text(json.dumps(asdict(self.cfg), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path | str, device: str | None = None) -> ResidualSAC:
        path = Path(path)
        ckpt_file = path / "residual_sac.pt" if path.is_dir() else path
        blob = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        cfg = ResidualSACConfig.from_dict(blob.get("cfg") or {})
        if device:
            cfg.device = device
        agent = cls(cfg)
        agent.actor.load_state_dict(blob["actor"])
        agent.q1.load_state_dict(blob["q1"])
        agent.q2.load_state_dict(blob["q2"])
        agent.q1_t.load_state_dict(blob["q1"])
        agent.q2_t.load_state_dict(blob["q2"])
        if agent.encoder is not None and "encoder" in blob:
            agent.encoder.load_state_dict(blob["encoder"])
        return agent
