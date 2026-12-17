"""Load and train the built-in learned policies. Imports of torch/LeRobot stay inside functions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from so101.algorithms.registry import LoadContext, TrainContext


def load_act(ctx: LoadContext) -> Any:
    from so101.models.act import ACTPolicy, find_policy_weights
    from so101.models.lerobot_act_wrap import LeRobotACTPolicyWrap, resolve_lerobot_act_dir

    ckpt = Path(ctx.checkpoint) if ctx.checkpoint else ctx.root / "outputs" / "train" / f"act_{ctx.dataset_name}"
    lerobot_dir = resolve_lerobot_act_dir(ckpt)
    if lerobot_dir is not None:
        return LeRobotACTPolicyWrap.load(
            lerobot_dir,
            device=ctx.device,
            task=ctx.task,
            camera_names=ctx.camera_names,
            image_height=ctx.image_height,
            image_width=ctx.image_width,
        )
    find_policy_weights(ckpt)
    return ACTPolicy.load(ckpt, device=ctx.device)


def _is_smolvla_pretrained_dir(path: Path) -> bool:
    """True if ``path/config.json`` is a LeRobot SmolVLA config (has ``type: smolvla``)."""
    cfg = path / "config.json"
    if not cfg.is_file():
        return False
    try:
        import json

        data = json.loads(cfg.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return str(data.get("type") or "").lower() == "smolvla"


def _normalize_smolvla_checkpoint(path: Path) -> Path | None:
    """Map a train-run dir or checkpoint root to the HF ``pretrained_model`` folder.

    Accepts:
    - ``.../pretrained_model`` (already loadable)
    - ``.../checkpoints/<step>`` (has ``pretrained_model/``)
    - ``.../smolvla_<job>`` train output (has ``checkpoints/last`` or numbered steps)

    Rejects native ACT run dirs (they also have ``config.json`` but no ``type`` field).
    """
    if not path.is_dir():
        return None
    if _is_smolvla_pretrained_dir(path):
        return path
    nested = path / "pretrained_model"
    if _is_smolvla_pretrained_dir(nested):
        return nested
    last = path / "checkpoints" / "last" / "pretrained_model"
    if _is_smolvla_pretrained_dir(last):
        return last.resolve()
    ckpts = sorted(
        p for p in path.glob("checkpoints/*/pretrained_model") if _is_smolvla_pretrained_dir(p)
    )
    if ckpts:
        # Prefer numeric step dirs over a dangling ``last`` name when both appear in the glob.
        numeric = [p for p in ckpts if p.parent.name.isdigit()]
        return (numeric[-1] if numeric else ckpts[-1]).resolve()
    return None


def _resolve_smolvla_checkpoint(root: Path, checkpoint: str, dataset_name: str) -> Path:
    candidates: list[Path] = []
    if checkpoint:
        explicit = Path(checkpoint)
        resolved = _normalize_smolvla_checkpoint(explicit)
        if resolved is not None:
            return resolved
        raise FileNotFoundError(
            f"Path {explicit} is not a SmolVLA pretrained_model "
            "(ACT run dirs are rejected). Pick outputs/train/smolvla_* "
            f"(e.g. smolvla_{dataset_name}_v2)."
        )
    candidates = [
        root / "outputs" / "train" / f"smolvla_{dataset_name}_v2",
        root / "outputs" / "train" / f"smolvla_{dataset_name}",
        root
        / "outputs"
        / "train"
        / f"smolvla_{dataset_name}_v2"
        / "checkpoints"
        / "last"
        / "pretrained_model",
        root
        / "outputs"
        / "train"
        / f"smolvla_{dataset_name}"
        / "checkpoints"
        / "last"
        / "pretrained_model",
    ]
    for candidate in candidates:
        resolved = _normalize_smolvla_checkpoint(candidate)
        if resolved is not None:
            return resolved
    raise FileNotFoundError(
        f"No SmolVLA checkpoint under outputs/train/smolvla_{dataset_name}[_v2]. "
        "Convert + train first: bash scripts/13_convert_lerobot.sh && bash scripts/14_train_smolvla.sh"
    )


def load_smolvla(ctx: LoadContext) -> Any:
    from so101.models.smolvla_wrap import SmolVLAPolicyWrap

    ckpt = _resolve_smolvla_checkpoint(ctx.root, ctx.checkpoint, ctx.dataset_name)
    return SmolVLAPolicyWrap.load(
        ckpt,
        device=ctx.device,
        task=ctx.task,
        camera_names=ctx.camera_names,
        image_height=ctx.image_height,
        image_width=ctx.image_width,
    )


def _is_openvla_pretrained_dir(path: Path) -> bool:
    """True if ``path/config.json`` is a LeRobot OpenVLA-OFT config (``type: openvla_oft``)."""
    cfg = path / "config.json"
    if not cfg.is_file():
        return False
    try:
        import json

        data = json.loads(cfg.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return str(data.get("type") or "").lower() == "openvla_oft"


def _normalize_openvla_checkpoint(path: Path) -> Path | None:
    """Map a train-run dir or checkpoint root to the HF ``pretrained_model`` folder.

    Accepts:
    - ``.../pretrained_model`` (already loadable)
    - ``.../checkpoints/<step>`` (has ``pretrained_model/``)
    - ``.../openvla_<job>`` train output (has ``checkpoints/last`` or numbered steps)

    Rejects ACT and SmolVLA run dirs.
    """
    if not path.is_dir():
        return None
    if _is_openvla_pretrained_dir(path):
        return path
    nested = path / "pretrained_model"
    if _is_openvla_pretrained_dir(nested):
        return nested
    last = path / "checkpoints" / "last" / "pretrained_model"
    if _is_openvla_pretrained_dir(last):
        return last.resolve()
    ckpts = sorted(
        p for p in path.glob("checkpoints/*/pretrained_model") if _is_openvla_pretrained_dir(p)
    )
    if ckpts:
        numeric = [p for p in ckpts if p.parent.name.isdigit()]
        return (numeric[-1] if numeric else ckpts[-1]).resolve()
    return None


def _resolve_openvla_checkpoint(root: Path, checkpoint: str, dataset_name: str) -> Path:
    if checkpoint:
        explicit = Path(checkpoint)
        resolved = _normalize_openvla_checkpoint(explicit)
        if resolved is not None:
            return resolved
        raise FileNotFoundError(
            f"Path {explicit} is not an OpenVLA-OFT pretrained_model "
            "(ACT/SmolVLA run dirs are rejected). Pick outputs/train/openvla_* "
            f"(e.g. openvla_{dataset_name})."
        )
    candidates = [
        root / "outputs" / "train" / f"openvla_{dataset_name}_v2",
        root / "outputs" / "train" / f"openvla_{dataset_name}",
        root
        / "outputs"
        / "train"
        / f"openvla_{dataset_name}_v2"
        / "checkpoints"
        / "last"
        / "pretrained_model",
        root
        / "outputs"
        / "train"
        / f"openvla_{dataset_name}"
        / "checkpoints"
        / "last"
        / "pretrained_model",
    ]
    for candidate in candidates:
        resolved = _normalize_openvla_checkpoint(candidate)
        if resolved is not None:
            return resolved
    raise FileNotFoundError(
        f"No OpenVLA checkpoint under outputs/train/openvla_{dataset_name}[_v2]. "
        "Convert + train first: bash scripts/13_convert_lerobot.sh && bash scripts/14_train_openvla.sh"
    )


def load_openvla(ctx: LoadContext) -> Any:
    from so101.models.openvla_wrap import OpenVLAPolicyWrap

    ckpt = _resolve_openvla_checkpoint(ctx.root, ctx.checkpoint, ctx.dataset_name)
    return OpenVLAPolicyWrap.load(
        ckpt,
        device=ctx.device,
        task=ctx.task,
        camera_names=ctx.camera_names,
        image_height=ctx.image_height,
        image_width=ctx.image_width,
    )


def load_hybrid(ctx: LoadContext) -> Any:
    from so101.algorithms.registry import get
    from so101.grasp_config import load_grasp_config
    from so101.hybrid_policy import HybridGraspPolicy

    base_name = ctx.policy_base.strip().lower()
    if base_name == "hybrid":
        raise ValueError("--policy-base cannot be hybrid")
    try:
        base_algo = get(base_name)
    except ValueError as exc:
        from so101.algorithms.registry import names

        raise ValueError(
            f"Unknown --policy-base {ctx.policy_base!r}. ML algorithms: {', '.join(names('ml'))}"
        ) from exc
    if base_algo.family != "ml" or base_algo.load is None:
        from so101.algorithms.registry import names

        raise ValueError(
            f"--policy-base {ctx.policy_base!r} is not an ML policy. "
            f"ML algorithms: {', '.join(names('ml'))}"
        )
    base = base_algo.load(ctx)
    return HybridGraspPolicy(base, grasp_cfg=load_grasp_config(ctx.grasp_config or None))


def load_center_depth(ctx: LoadContext) -> Any:
    """ACT (or policy_base) approach + center-first depth grasp (mid-frame, then dive, then close)."""
    from so101.algorithms.registry import get
    from so101.grasp_config import load_grasp_config
    from so101.hybrid_policy import HybridGraspPolicy

    base_name = (ctx.policy_base or "act").strip().lower()
    if base_name in {"center-depth", "center_depth", "hybrid", "depth-only", "depth_only"}:
        base_name = "act"
    try:
        base_algo = get(base_name)
    except ValueError as exc:
        from so101.algorithms.registry import names

        raise ValueError(
            f"Unknown --policy-base {ctx.policy_base!r}. ML algorithms: {', '.join(names('ml'))}"
        ) from exc
    if base_algo.family != "ml" or base_algo.load is None:
        raise ValueError(f"center-depth needs an ML --policy-base, got {ctx.policy_base!r}")
    base = base_algo.load(ctx)

    grasp_path = (ctx.grasp_config or "").strip() or "config/center_depth_grasp.yaml"
    gp = Path(grasp_path)
    if not gp.is_file():
        alt = ctx.root / grasp_path
        if alt.is_file():
            gp = alt
    grasp_cfg = load_grasp_config(gp if gp.is_file() else None)
    # Force center-first semantics even if YAML omitted the flags.
    grasp_cfg.center_before_depth = True
    if float(grasp_cfg.close_ox_max) <= 0.0:
        grasp_cfg.close_ox_max = 0.08
    grasp_cfg.track_enabled = True
    grasp_cfg.gain_deg_per_norm = max(float(grasp_cfg.gain_deg_per_norm), 20.0)
    print(
        f"center-depth: mid-frame |ox|≤{grasp_cfg.close_ox_max:.2f} before depth dive; "
        f"target={grasp_cfg.target_mm:.0f}±{grasp_cfg.tol_mm:.0f}mm "
        f"lateral_gain={grasp_cfg.gain_deg_per_norm}",
        flush=True,
    )
    return HybridGraspPolicy(base, grasp_cfg=grasp_cfg)


def load_depth_only(ctx: LoadContext) -> Any:
    """Hold current joints; wrist-depth blob tracking drives approach + close (no RGB policy)."""
    import numpy as np

    from so101.dataset.schema import JOINT_NAMES
    from so101.grasp_config import load_grasp_config
    from so101.hybrid_policy import HybridGraspPolicy

    class _HoldBase:
        def __init__(self) -> None:
            self.cfg = type("Cfg", (), {"use_depth": False, "depth_camera_name": "wrist"})()

        def reset(self) -> None:
            return None

        def select_action(
            self,
            image_rgb: Any,
            state: Any,
            depth_u16: Any = None,
        ) -> Any:
            del image_rgb, depth_u16
            return np.asarray(state, dtype=np.float32).reshape(6).copy()

    grasp_path = (ctx.grasp_config or "").strip() or "config/hybrid_grasp.yaml"
    gp = Path(grasp_path)
    if not gp.is_file():
        alt = ctx.root / grasp_path
        if alt.is_file():
            gp = alt
    grasp_cfg = load_grasp_config(gp if gp.is_file() else None)
    # Keep yaml enter/target/tol so we servo to target_mm instead of
    # closing immediately on the first in-band blob (~116 mm on this setup).
    # Stronger steps so motion is obvious without an RGB base policy.
    grasp_cfg.gain_deg_per_mm = max(float(grasp_cfg.gain_deg_per_mm), 0.25)
    grasp_cfg.gain_deg_per_norm = max(float(grasp_cfg.gain_deg_per_norm), 12.0)
    grasp_cfg.max_delta_deg = max(float(grasp_cfg.max_delta_deg), 8.0)

    class _DepthOnlyPolicy(HybridGraspPolicy):
        """Keep jaws open until the depth controller enters closing/done."""

        def select_action(
            self,
            image_rgb: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...],
            state: np.ndarray,
            depth_u16: np.ndarray | None = None,
        ) -> np.ndarray:
            out = super().select_action(image_rgb, state, depth_u16=depth_u16)
            if self.grasp.phase in {"idle", "grasping"}:
                out[JOINT_NAMES.index("gripper")] = float(self.grasp.cfg.gripper_open)
            return out

    return _DepthOnlyPolicy(_HoldBase(), grasp_cfg=grasp_cfg)


def _resolve_act_like_base_name(ctx: LoadContext, *, policy_label: str) -> str:
    """Pick ML base for residual / phase-mix; force ACT when checkpoint looks like ACT."""
    from so101.algorithms.registry import get

    base_name = (ctx.policy_base or "act").strip().lower()
    if base_name in {
        "residual-rl",
        "residual_rl",
        "hybrid",
        "phase-mix",
        "phase_mix",
    }:
        base_name = "act"
    ckpt = Path(ctx.checkpoint) if ctx.checkpoint else Path()
    act_like = (
        (ckpt / "best_val" / "model.pt").is_file()
        or (ckpt / "last" / "model.pt").is_file()
        or (ckpt / "model.pt").is_file()
        or (ckpt / "best_val" / "model.msgpack").is_file()
    )
    if base_name == "smolvla" and act_like:
        base_name = "act"
    base_algo = get(base_name)
    if base_algo.family != "ml" or base_algo.load is None:
        raise ValueError(f"{policy_label} needs an ML --policy-base, got {ctx.policy_base!r}")
    return base_name


def load_residual_rl(ctx: LoadContext) -> Any:
    """ACT (or policy_base) + trained residual SAC (deterministic at eval)."""
    import yaml

    from so101.algorithms.registry import get
    from so101.rl.dense_reward import DenseDepthReward, DenseDepthRewardConfig
    from so101.rl.residual_policy import ResidualRLPolicy
    from so101.rl.residual_sac import ResidualSAC

    base_name = _resolve_act_like_base_name(ctx, policy_label="residual-rl")
    base = get(base_name).load(ctx)
    res_path = (ctx.residual_checkpoint or "").strip()
    if not res_path:
        default = ctx.root / "outputs" / "train" / "residual_rl_act"
        res_path = str(default)
    dev = ctx.device if ctx.device in {"cpu", "cuda", "mps"} else "cpu"
    agent = ResidualSAC.load(res_path, device=dev)

    raw: dict[str, Any] = {}
    cfg_path = ctx.root / "config" / "residual_rl.yaml"
    if cfg_path.is_file():
        loaded = yaml.safe_load(cfg_path.read_text()) or {}
        if isinstance(loaded, dict):
            raw = loaded
    from so101.grasp_config import load_grasp_config

    ctrl = raw.get("control") or {}
    reward_cfg = DenseDepthRewardConfig.from_dict(raw.get("reward") or {})
    grasp_path = (
        (ctx.grasp_config or "").strip()
        or str(raw.get("grasp_config") or "config/hybrid_grasp.yaml")
    )
    if grasp_path and not Path(grasp_path).is_file():
        alt = ctx.root / grasp_path
        if alt.is_file():
            grasp_path = str(alt)
    grasp_cfg = load_grasp_config(grasp_path or None) if grasp_path else None
    # hybrid_grasp.yaml owns depth target / jaws; reward weights stay in residual_rl.yaml.
    if grasp_cfg is not None:
        reward_cfg.apply_grasp(grasp_cfg)
    reward_fn = DenseDepthReward(reward_cfg)
    auto_close_tol = float(
        ctrl.get("auto_close_tol_mm", getattr(grasp_cfg, "tol_mm", reward_cfg.grasp_depth_tol_mm))
    )
    return ResidualRLPolicy(
        base,
        agent,
        reward_fn,
        explore=False,
        base_scale=float(ctrl.get("base_scale", 1.0)),
        residual_scale=float(ctrl.get("residual_scale", 1.0)),
        low_pass_alpha=float(ctrl.get("low_pass_alpha", 0.0)),
        auto_close=bool(ctrl.get("auto_close", True)),
        auto_close_tol_mm=auto_close_tol,
        gripper_closed=float(
            getattr(grasp_cfg, "gripper_closed", None)
            if grasp_cfg is not None
            else ctrl.get("gripper_closed", reward_cfg.gripper_closed)
        ),
        gripper_open=float(
            getattr(grasp_cfg, "gripper_open", None)
            if grasp_cfg is not None
            else ctrl.get("gripper_open", reward_cfg.gripper_open)
        ),
        stall_gap=float(
            getattr(grasp_cfg, "stall_gap", None)
            if grasp_cfg is not None
            else ctrl.get("stall_gap", reward_cfg.stall_gap)
        ),
        hold_close_frames=int(
            getattr(grasp_cfg, "hold_close_frames", None)
            if grasp_cfg is not None
            else ctrl.get("hold_close_frames", 40)
        ),
        grasp_cfg=grasp_cfg,
        camera_names=ctx.camera_names,
    )


def _load_skill_gate(ctx: LoadContext, raw: dict[str, Any], phases: dict[str, Any]) -> Any:
    gate_raw = raw.get("skill_gate") or {}
    if gate_raw.get("enabled") is False:
        return None
    rel = str(gate_raw.get("path") or "outputs/train/skill_gate")
    path = Path(rel)
    if not path.is_file() and not (path / "skill_gate.pt").is_file():
        alt = ctx.root / rel
        path = alt
    if not (path / "skill_gate.pt").is_file():
        print(f"Skill gate weights not found at {path} — using depth thresholds.", flush=True)
        return None
    from so101.rl.skill_gate import SkillGate

    dev = ctx.device if ctx.device in {"cpu", "cuda", "mps"} else "cpu"
    gate = SkillGate.load(path, device="cpu" if dev == "mps" else dev)
    print(f"Skill gate: {path} (far/mid/near/place)", flush=True)
    del phases
    return gate


def load_phase_mix(ctx: LoadContext) -> Any:
    """ACT + residual SAC mid-band + depth-grasp near contact (deterministic at eval)."""
    import yaml

    from so101.algorithms.registry import get
    from so101.grasp_config import load_grasp_config
    from so101.rl.dense_reward import DenseDepthReward, DenseDepthRewardConfig
    from so101.rl.phase_mix_policy import PhaseMixPolicy
    from so101.rl.residual_sac import ResidualSAC

    base_name = _resolve_act_like_base_name(ctx, policy_label="phase-mix")
    base = get(base_name).load(ctx)

    mix_cfg_path = ctx.root / "config" / "phase_mix.yaml"
    raw: dict[str, Any] = {}
    if mix_cfg_path.is_file():
        loaded = yaml.safe_load(mix_cfg_path.read_text()) or {}
        if isinstance(loaded, dict):
            raw = loaded
    phases = raw.get("phases") or {}
    ctrl = raw.get("control") or {}
    reward_cfg = DenseDepthRewardConfig.from_dict(raw.get("reward") or {})

    grasp_path = (ctx.grasp_config or "").strip() or str(raw.get("grasp_config") or "")
    if grasp_path and not Path(grasp_path).is_file():
        alt = ctx.root / grasp_path
        if alt.is_file():
            grasp_path = str(alt)
    grasp_cfg = load_grasp_config(grasp_path or None)

    res_path = (ctx.residual_checkpoint or "").strip()
    if not res_path:
        res_path = str(ctx.root / "outputs" / "train" / "phase_mix_act")
    dev = ctx.device if ctx.device in {"cpu", "cuda", "mps"} else "cpu"
    agent = ResidualSAC.load(res_path, device=dev)

    return PhaseMixPolicy(
        base,
        agent,
        DenseDepthReward(reward_cfg),
        grasp_cfg=grasp_cfg,
        explore=False,
        far_enter_mm=float(phases.get("far_enter_mm", 280.0)),
        near_enter_mm=float(phases.get("near_enter_mm", 180.0)),
        base_scale=float(ctrl.get("base_scale", 1.0)),
        residual_scale=float(ctrl.get("residual_scale", 1.0)),
        low_pass_alpha=float(ctrl.get("low_pass_alpha", 0.0)),
        approach_dampen_mm=float(ctrl.get("approach_dampen_mm", 260.0)),
        approach_dampen_scale=float(ctrl.get("approach_dampen_scale", 0.35)),
        auto_close=bool(ctrl.get("auto_close", True)),
        auto_close_tol_mm=float(ctrl.get("auto_close_tol_mm", 40.0)),
        gripper_closed=float(
            ctrl.get("gripper_closed", (raw.get("reward") or {}).get("gripper_closed", 2.0))
        ),
        gripper_open=float(
            ctrl.get("gripper_open", (raw.get("reward") or {}).get("gripper_open", 55.0))
        ),
        stall_gap=float(ctrl.get("stall_gap", (raw.get("reward") or {}).get("stall_gap", 2.5))),
        hold_close_frames=int(ctrl.get("hold_close_frames", 20)),
        skill_gate=_load_skill_gate(ctx, raw, phases),
        camera_names=ctx.camera_names,
    )


def wrap_gemini_hl(policy: Any, ctx: LoadContext) -> Any:
    """Wrap a loaded policy with GeminiHLPolicy for two-stage language chaining."""
    from so101.gemini_hl_policy import GeminiHLConfig, GeminiHLPolicy

    if isinstance(policy, GeminiHLPolicy):
        return policy
    cfg_kwargs: dict[str, Any] = {
        "target_task": ctx.task or "Place keys into metal cup",
        "camera_names": tuple(ctx.camera_names),
    }
    if ctx.target_name.strip():
        cfg_kwargs["target_name"] = ctx.target_name.strip()
    if ctx.clear_prompt.strip():
        cfg_kwargs["clear_prompt_template"] = ctx.clear_prompt.strip()
    if ctx.gemini_model.strip():
        cfg_kwargs["model"] = ctx.gemini_model.strip()
    if ctx.gemini_poll_s is not None:
        cfg_kwargs["poll_interval_s"] = float(ctx.gemini_poll_s)
    return GeminiHLPolicy(policy, cfg=GeminiHLConfig(**cfg_kwargs))


def load_gemini_smolvla(ctx: LoadContext) -> Any:
    """Load SmolVLA (with optional HybridGraspPolicy when grasp_config is set) + GeminiHLPolicy."""
    if ctx.grasp_config.strip():
        from dataclasses import replace

        base_ctx = replace(ctx, policy_base="smolvla")
        base = load_hybrid(base_ctx)
    else:
        base = load_smolvla(ctx)
    return wrap_gemini_hl(base, ctx)


def resolve_act_backend(algo: str, backend: str) -> str:
    """``act-jax`` always trains the Flax tiny backbone. ``--backend jax`` on ``act`` does the same."""
    chosen = "jax" if algo == "act-jax" else backend
    if chosen not in ("torch", "jax"):
        raise ValueError(f"ACT backend must be 'torch' or 'jax', got {chosen!r}")
    return chosen


def train_act(ctx: TrainContext) -> Path:
    from so101.train import train_from_env

    backend = resolve_act_backend(ctx.algo, ctx.backend)
    return train_from_env(
        dataset_name=ctx.dataset_name,
        steps=ctx.steps,
        batch_size=ctx.batch_size,
        output_dir=ctx.output_dir,
        val_frac=ctx.val_frac,
        seed=ctx.seed,
        eval_every=ctx.eval_every,
        backend=backend,
        corrections_name=ctx.corrections_name,
        init_checkpoint=ctx.init_checkpoint,
        cameras=ctx.cameras,
    )
