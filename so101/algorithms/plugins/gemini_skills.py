"""Gemini discrete skills → joint-space executor (no SmolVLA)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

from so101.algorithms.registry import Algorithm, LoadContext, register
from so101.gemini_client import (
    GeminiTaskClient,
    default_gemini_skills_config_path,
    load_gemini_hl_config,
    require_api_key,
)
from so101.gemini_skills_policy import GeminiSkillsPolicy


def _resolve_config_path(ctx: LoadContext) -> Path:
    raw = (getattr(ctx, "gemini_config", None) or "").strip()
    if raw:
        p = Path(raw)
        if not p.is_file():
            raise FileNotFoundError(f"Gemini skills config not found: {p}")
        return p
    return default_gemini_skills_config_path(Path(ctx.root))


def _load_place_qpos(root: Path) -> np.ndarray | None:
    path = root / "config" / "place_qpos.yaml"
    if not path.is_file():
        from so101.home import load_home_qpos

        return load_home_qpos(root)
    try:
        data = yaml.safe_load(path.read_text()) or {}
    except (OSError, yaml.YAMLError):
        return None
    raw = data.get("qpos") if isinstance(data, dict) else None
    if raw is None:
        return None
    q = np.asarray(raw, dtype=np.float32).reshape(-1)
    return q[:6] if q.size >= 6 else None


def _load(ctx: LoadContext) -> Any:
    from so101.grasp_config import load_grasp_config
    from so101.depth_grasp import DepthGraspController
    from so101.policy_wrappers import apply_inference_recipe
    from so101.recipe import RecipeConfig

    cfg_path = _resolve_config_path(ctx)
    hl_cfg = load_gemini_hl_config(cfg_path if cfg_path.is_file() else None)
    api_key = require_api_key()

    grasp_path = (ctx.grasp_config or "").strip() or "config/hybrid_grasp.yaml"
    gp = Path(grasp_path)
    if not gp.is_file():
        alt = Path(ctx.root) / grasp_path
        if alt.is_file():
            gp = alt
    grasp_cfg = load_grasp_config(gp if gp.is_file() else None)
    grasp = DepthGraspController(grasp_cfg)

    client = GeminiTaskClient(
        api_key=api_key,
        model=hl_cfg.model,
        max_side=hl_cfg.max_side,
        jpeg_quality=hl_cfg.jpeg_quality,
        max_task_chars=hl_cfg.max_task_chars,
        max_reason_chars=hl_cfg.max_reason_chars,
        fallback_task=hl_cfg.fallback_skill or hl_cfg.fallback_task or "HOLD",
        backoff_s=hl_cfg.backoff_s,
    )
    place = _load_place_qpos(Path(ctx.root))
    policy = GeminiSkillsPolicy(
        client,
        hl_cfg,
        grasp_controller=grasp,
        place_qpos=place,
        async_refresh=True,
    )
    return apply_inference_recipe(
        policy,
        RecipeConfig(
            name="gemini_skills",
            n_action_steps=None,
            async_replan=False,
            low_pass_alpha=0.25,
            freespace_scale=1.0,
        ),
    )


register(
    Algorithm(
        name="gemini-skills",
        family="ml",
        summary=(
            "Gemini outputs discrete skills (MOVE_LEFT/GRASP/LIFT/PLACE); "
            "a joint-space executor moves the arm (depth-grasp for GRASP). No SmolVLA."
        ),
        run=(
            "eval:  export GEMINI_API_KEY=... && python -m so101 eval "
            "--policy gemini-skills --gemini-config config/gemini_skills.yaml "
            "--protocol config/eval/bag_clip_in_bowl.yaml --yes\n"
            "train: n/a (scripted + depth-grasp)"
        ),
        module="so101.algorithms.plugins.gemini_skills",
        load=_load,
        train=None,
    )
)
