"""Gemini free-tier high-level language planner over SmolVLA joints."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from so101.algorithms.registry import Algorithm, LoadContext, register
from so101.gemini_client import (
    GeminiTaskClient,
    default_gemini_config_path,
    load_gemini_hl_config,
    require_api_key,
)
from so101.gemini_hl_policy import GeminiHlPolicy


def _resolve_config_path(ctx: LoadContext) -> Path:
    raw = (getattr(ctx, "gemini_config", None) or "").strip()
    if raw:
        p = Path(raw)
        if not p.is_file():
            raise FileNotFoundError(f"Gemini config not found: {p}")
        return p
    return default_gemini_config_path(Path(ctx.root))


def _load(ctx: LoadContext) -> Any:
    from so101.algorithms.registry import get, names

    base_name = (ctx.policy_base or "smolvla").strip().lower()
    if base_name in {"gemini", "hybrid", "gemfuse"}:
        raise ValueError("--policy-base for gemini must be smolvla (language-conditioned)")
    if base_name != "smolvla":
        raise ValueError(
            f"--policy gemini requires --policy-base smolvla (got {ctx.policy_base!r}). "
            "ACT ignores language task text."
        )
    try:
        base_algo = get(base_name)
    except ValueError as exc:
        raise ValueError(
            f"Unknown --policy-base {ctx.policy_base!r}. ML algorithms: {', '.join(names('ml'))}"
        ) from exc
    if base_algo.family != "ml" or base_algo.load is None:
        raise ValueError(f"--policy-base {ctx.policy_base!r} is not a loadable ML policy")

    cfg_path = _resolve_config_path(ctx)
    hl_cfg = load_gemini_hl_config(cfg_path if cfg_path.is_file() else None)
    if (ctx.task or "").strip():
        hl_cfg = replace(hl_cfg, fallback_task=ctx.task.strip())

    # Fail fast if the key is missing (before loading heavy SmolVLA weights).
    api_key = require_api_key()
    base = base_algo.load(ctx)
    client = GeminiTaskClient(
        api_key=api_key,
        model=hl_cfg.model,
        max_side=hl_cfg.max_side,
        jpeg_quality=hl_cfg.jpeg_quality,
        max_task_chars=hl_cfg.max_task_chars,
        max_reason_chars=hl_cfg.max_reason_chars,
        fallback_task=hl_cfg.fallback_task,
        backoff_s=hl_cfg.backoff_s,
    )
    initial = (ctx.task or hl_cfg.fallback_task or "Place bag clip in bowl").strip()
    policy = GeminiHlPolicy(base, client, hl_cfg, initial_task=initial, async_refresh=True)
    # SmolVLA joint targets are noisy without post-smoothing; EMA + per-step cap.
    from so101.policy_wrappers import apply_inference_recipe
    from so101.recipe import RecipeConfig

    return apply_inference_recipe(
        policy,
        RecipeConfig(
            name="gemini_smooth",
            n_action_steps=None,
            async_replan=False,
            low_pass_alpha=0.18,
            freespace_scale=1.0,
        ),
    )


register(
    Algorithm(
        name="gemini",
        family="ml",
        summary=(
            "Free-tier Gemini high-level planner: sets SmolVLA language task from "
            "camera frames; joints stay on the local SmolVLA checkpoint."
        ),
        run=(
            "eval:  export GEMINI_API_KEY=... && python -m so101 eval --policy gemini "
            "--policy-base smolvla --checkpoint <smolvla_dir> "
            "--gemini-config config/gemini_hl.yaml\n"
            "train: use SmolVLA (bash scripts/13_convert_lerobot.sh && "
            "bash scripts/14_train_smolvla.sh)"
        ),
        module="so101.algorithms.plugins.gemini",
        load=_load,
        train=None,
    )
)
