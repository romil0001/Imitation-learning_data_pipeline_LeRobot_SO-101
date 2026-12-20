"""Merge two compatible LeRobot SmolVLA checkpoints with weighted interpolation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any

from so101.algorithms.loaders import _normalize_smolvla_checkpoint

VALID_STATS_MODES = ("mixture", "linear", "a_only", "b_only")
QUANTILE_SUFFIXES = ("q01", "q10", "q50", "q90", "q99")


@dataclass
class MergeResult:
    """Summary of a merged SmolVLA checkpoint export."""

    out_dir: Path
    pretrained_dir: Path
    ckpt_a: Path
    ckpt_b: Path
    weight_a: float
    weight_b: float
    stats_mode: str
    total_tensors: int
    merged_tensors: int
    unchanged_tensors: int
    merged_stats_summary: dict[str, dict[str, list[float]]]


def _merge_stat_tensors(
    stats_a: dict[str, Any],
    stats_b: dict[str, Any],
    wa: float,
    wb: float,
    mode: str,
) -> dict[str, Any]:
    """Merge normalizer or unnormalizer safetensor dictionaries consistently."""
    import torch

    if mode not in VALID_STATS_MODES:
        raise ValueError(f"Unsupported stats_mode {mode!r}; expected one of {VALID_STATS_MODES}")
    if set(stats_a) != set(stats_b):
        raise ValueError("Normalizer stat keys differ between checkpoints")

    if mode == "a_only":
        return {k: v.clone() for k, v in stats_a.items()}
    if mode == "b_only":
        return {k: v.clone() for k, v in stats_b.items()}

    out: dict[str, torch.Tensor] = {}
    prefixes = sorted({k.rsplit(".", 1)[0] for k in stats_a if "." in k})
    handled: set[str] = set()

    for prefix in prefixes:
        mean_k, std_k = f"{prefix}.mean", f"{prefix}.std"
        min_k, max_k = f"{prefix}.min", f"{prefix}.max"
        count_k = f"{prefix}.count"

        if mean_k in stats_a and std_k in stats_a:
            ma = stats_a[mean_k].float()
            mb = stats_b[mean_k].float()
            sa = stats_a[std_k].float()
            sb = stats_b[std_k].float()
            mu = wa * ma + wb * mb
            if mode == "mixture":
                var = wa * (sa**2 + (ma - mu) ** 2) + wb * (sb**2 + (mb - mu) ** 2)
                std = torch.sqrt(torch.clamp(var, min=1e-12))
            else:
                std = wa * sa + wb * sb
            out[mean_k] = mu.to(stats_a[mean_k].dtype)
            out[std_k] = std.to(stats_a[std_k].dtype)
            handled.update((mean_k, std_k))

        if min_k in stats_a:
            out[min_k] = torch.minimum(stats_a[min_k], stats_b[min_k])
            handled.add(min_k)
        if max_k in stats_a:
            out[max_k] = torch.maximum(stats_a[max_k], stats_b[max_k])
            handled.add(max_k)
        if count_k in stats_a:
            out[count_k] = (stats_a[count_k].float() + stats_b[count_k].float()).to(
                stats_a[count_k].dtype
            )
            handled.add(count_k)

        for q in QUANTILE_SUFFIXES:
            qk = f"{prefix}.{q}"
            if qk in stats_a:
                out[qk] = (wa * stats_a[qk].float() + wb * stats_b[qk].float()).to(
                    stats_a[qk].dtype
                )
                handled.add(qk)

    for k in sorted(stats_a):
        if k not in handled:
            out[k] = (wa * stats_a[k].float() + wb * stats_b[k].float()).to(stats_a[k].dtype)

    return out


def _resolve_pretrained(path: str | Path, label: str) -> Path:
    resolved = _normalize_smolvla_checkpoint(Path(path))
    if resolved is None:
        raise FileNotFoundError(f"Checkpoint {label} is not a valid SmolVLA checkpoint: {path}")
    return resolved


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _validate_configs(dir_a: Path, dir_b: Path) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    cfg_a = _read_json(dir_a / "config.json")
    cfg_b = _read_json(dir_b / "config.json")
    if str(cfg_a.get("type") or "").lower() != "smolvla":
        raise ValueError(f"Checkpoint A is not smolvla: {dir_a}")
    if str(cfg_b.get("type") or "").lower() != "smolvla":
        raise ValueError(f"Checkpoint B is not smolvla: {dir_b}")

    compat_keys = (
        "input_features",
        "output_features",
        "chunk_size",
        "empty_cameras",
        "max_state_dim",
        "max_action_dim",
        "normalization_mapping",
    )
    for key in compat_keys:
        if cfg_a.get(key) != cfg_b.get(key):
            raise ValueError(
                f"Incompatible config key {key!r} between checkpoints: {cfg_a.get(key)!r} != {cfg_b.get(key)!r}"
            )

    state_files: list[str] = []
    for proc_name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        pa_path = dir_a / proc_name
        pb_path = dir_b / proc_name
        if not pa_path.is_file() or not pb_path.is_file():
            raise FileNotFoundError(f"Missing {proc_name} in checkpoint A or B")
        pa = _read_json(pa_path)
        pb = _read_json(pb_path)
        steps_a = pa.get("steps") or []
        steps_b = pb.get("steps") or []
        sig_a = [(s.get("registry_name"), s.get("state_file")) for s in steps_a]
        sig_b = [(s.get("registry_name"), s.get("state_file")) for s in steps_b]
        if sig_a != sig_b:
            raise ValueError(f"{proc_name} steps differ between checkpoints: {sig_a} != {sig_b}")
        for _, sf in sig_a:
            if sf and sf not in state_files:
                state_files.append(str(sf))

    return cfg_a, cfg_b, state_files


def _extract_stats_summary(stats: dict[str, Any]) -> dict[str, dict[str, list[float]]]:
    summary: dict[str, dict[str, list[float]]] = {}
    for feat in ("action", "observation.state"):
        entry: dict[str, list[float]] = {}
        for stat_name in ("mean", "std"):
            k = f"{feat}.{stat_name}"
            if k in stats:
                entry[stat_name] = [round(float(x), 4) for x in stats[k].detach().cpu().tolist()]
        if entry:
            summary[feat] = entry
    return summary


def merge_smolvla_checkpoints(
    ckpt_a: str | Path,
    ckpt_b: str | Path,
    out_dir: str | Path,
    *,
    weight_a: float = 0.6,
    weight_b: float = 0.4,
    stats_mode: str = "mixture",
    step_name: str = "000000",
    overwrite: bool = False,
) -> MergeResult:
    """Blend two compatible SmolVLA checkpoints and write a loadable HF/LeRobot directory."""
    import torch
    from safetensors.torch import load_file, save_file

    if stats_mode not in VALID_STATS_MODES:
        raise ValueError(f"Unsupported stats_mode {stats_mode!r}; expected one of {VALID_STATS_MODES}")
    if weight_a < 0 or weight_b < 0 or (weight_a + weight_b) <= 0:
        raise ValueError(f"Weights must be non-negative and sum > 0, got {weight_a}, {weight_b}")

    total_w = float(weight_a) + float(weight_b)
    wa = float(weight_a) / total_w
    wb = float(weight_b) / total_w

    dir_a = _resolve_pretrained(ckpt_a, "A")
    dir_b = _resolve_pretrained(ckpt_b, "B")
    _, _, state_files = _validate_configs(dir_a, dir_b)

    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        if not overwrite:
            raise FileExistsError(f"Output directory already exists and is non-empty: {out_path}")
        step_dir = out_path / "checkpoints" / step_name
        last_link = out_path / "checkpoints" / "last"
        if step_dir.exists():
            shutil.rmtree(step_dir)
        if last_link.is_symlink() or last_link.exists():
            if last_link.is_dir() and not last_link.is_symlink():
                shutil.rmtree(last_link)
            else:
                last_link.unlink()

    sd_a = load_file(str(dir_a / "model.safetensors"))
    sd_b = load_file(str(dir_b / "model.safetensors"))
    if set(sd_a) != set(sd_b):
        missing_b = sorted(set(sd_a) - set(sd_b))
        missing_a = sorted(set(sd_b) - set(sd_a))
        raise ValueError(f"Model tensor keys mismatch: -B={missing_b[:5]}, -A={missing_a[:5]}")

    merged_sd: dict[str, torch.Tensor] = {}
    merged_tensors = 0
    unchanged_tensors = 0
    for key in sorted(sd_a):
        ta = sd_a[key]
        tb = sd_b[key]
        if ta.shape != tb.shape:
            raise ValueError(f"Shape mismatch for {key}: {tuple(ta.shape)} != {tuple(tb.shape)}")
        if torch.equal(ta, tb):
            merged_sd[key] = ta.clone()
            unchanged_tensors += 1
        else:
            merged_sd[key] = (wa * ta.float() + wb * tb.float()).to(ta.dtype)
            merged_tensors += 1

    pretrained_dir = out_path / "checkpoints" / step_name / "pretrained_model"
    pretrained_dir.mkdir(parents=True, exist_ok=True)
    save_file(merged_sd, str(pretrained_dir / "model.safetensors"))

    merged_summary: dict[str, dict[str, list[float]]] = {}
    for sf in state_files:
        fa = dir_a / sf
        fb = dir_b / sf
        if not fa.is_file() or not fb.is_file():
            raise FileNotFoundError(f"Missing referenced processor state file {sf!r}")
        sa = load_file(str(fa))
        sb = load_file(str(fb))
        merged_stats = _merge_stat_tensors(sa, sb, wa, wb, stats_mode)
        save_file(merged_stats, str(pretrained_dir / sf))
        if not merged_summary:
            merged_summary = _extract_stats_summary(merged_stats)

    for cfg_name in ("config.json", "policy_preprocessor.json", "policy_postprocessor.json"):
        shutil.copy2(dir_a / cfg_name, pretrained_dir / cfg_name)

    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "ckpt_a": str(dir_a),
        "ckpt_b": str(dir_b),
        "weight_a": wa,
        "weight_b": wb,
        "stats_mode": stats_mode,
        "step_name": step_name,
        "total_tensors": len(merged_sd),
        "merged_tensors": merged_tensors,
        "unchanged_tensors": unchanged_tensors,
        "merged_stats_summary": merged_summary,
    }
    meta_json = json.dumps(meta, indent=2) + "\n"
    (pretrained_dir / "merge_meta.json").write_text(meta_json)
    (out_path / "merge_meta.json").write_text(meta_json)

    last_link = out_path / "checkpoints" / "last"
    if last_link.is_symlink() or last_link.exists():
        last_link.unlink()
    last_link.symlink_to(step_name)

    return MergeResult(
        out_dir=out_path,
        pretrained_dir=pretrained_dir,
        ckpt_a=dir_a,
        ckpt_b=dir_b,
        weight_a=wa,
        weight_b=wb,
        stats_mode=stats_mode,
        total_tensors=len(merged_sd),
        merged_tensors=merged_tensors,
        unchanged_tensors=unchanged_tensors,
        merged_stats_summary=merged_summary,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge two compatible SmolVLA checkpoints.")
    parser.add_argument("--ckpt-a", required=True, help="First SmolVLA checkpoint (weight-a)")
    parser.add_argument("--ckpt-b", required=True, help="Second SmolVLA checkpoint (weight-b)")
    parser.add_argument("--out", required=True, help="Output run directory under outputs/train/")
    parser.add_argument("--weight-a", type=float, default=0.6, help="Weight for checkpoint A (default: 0.6)")
    parser.add_argument("--weight-b", type=float, default=0.4, help="Weight for checkpoint B (default: 0.4)")
    parser.add_argument(
        "--stats-mode",
        choices=VALID_STATS_MODES,
        default="mixture",
        help="How to merge normalizer/unnormalizer stats (default: mixture)",
    )
    parser.add_argument("--step-name", default="000000", help="Checkpoint step directory name (default: 000000)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing merged checkpoint directory")
    args = parser.parse_args(argv)

    res = merge_smolvla_checkpoints(
        args.ckpt_a,
        args.ckpt_b,
        args.out,
        weight_a=args.weight_a,
        weight_b=args.weight_b,
        stats_mode=args.stats_mode,
        step_name=args.step_name,
        overwrite=args.overwrite,
    )
    print(f"Merged SmolVLA checkpoint saved to: {res.pretrained_dir}")
    print(
        f"Weights: A={res.weight_a:.2f} ({res.ckpt_a}) | B={res.weight_b:.2f} ({res.ckpt_b}) | stats_mode={res.stats_mode}"
    )
    print(
        f"Tensors: total={res.total_tensors}, merged={res.merged_tensors}, unchanged={res.unchanged_tensors}"
    )
    for feat, vals in res.merged_stats_summary.items():
        print(f"  {feat}.mean = {vals.get('mean')}")
        print(f"  {feat}.std  = {vals.get('std')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
