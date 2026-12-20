"""Unit tests for SmolVLA checkpoint weight and normalizer merging."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

from so101.algorithms.loaders import _normalize_smolvla_checkpoint
from so101.models.merge_smolvla import merge_smolvla_checkpoints


def _make_fake_smolvla_ckpt(
    ckpt_dir: Path,
    *,
    expert_val: float,
    proj_val: float,
    vlm_val: float,
    mean: list[float],
    std: list[float],
    count: float,
    proj_shape: tuple[int, int] = (4, 6),
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "type": "smolvla",
        "chunk_size": 50,
        "empty_cameras": 0,
        "max_state_dim": 32,
        "max_action_dim": 32,
        "input_features": {"observation.state": {"type": "STATE", "shape": [6]}},
        "output_features": {"action": {"type": "ACTION", "shape": [6]}},
        "normalization_mapping": {"VISUAL": "IDENTITY", "STATE": "MEAN_STD", "ACTION": "MEAN_STD"},
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg))

    pre_sf = "policy_preprocessor_step_5_normalizer_processor.safetensors"
    post_sf = "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    (ckpt_dir / "policy_preprocessor.json").write_text(
        json.dumps(
            {
                "name": "policy_preprocessor",
                "steps": [
                    {"registry_name": "to_batch_processor", "config": {}},
                    {"registry_name": "normalizer_processor", "config": {}, "state_file": pre_sf},
                ],
            }
        )
    )
    (ckpt_dir / "policy_postprocessor.json").write_text(
        json.dumps(
            {
                "name": "policy_postprocessor",
                "steps": [
                    {"registry_name": "unnormalizer_processor", "config": {}, "state_file": post_sf},
                ],
            }
        )
    )

    model_sd = {
        "model.vlm_with_expert.vlm.weight": torch.full((4, 4), vlm_val, dtype=torch.float32),
        "model.vlm_with_expert.lm_expert.layers.0.weight": torch.full(
            (4, 4), expert_val, dtype=torch.bfloat16
        ),
        "model.action_in_proj.weight": torch.full(proj_shape, proj_val, dtype=torch.float32),
    }
    safetensors_torch.save_file(model_sd, str(ckpt_dir / "model.safetensors"))

    mean_t = torch.tensor(mean, dtype=torch.float32)
    std_t = torch.tensor(std, dtype=torch.float32)
    stats = {}
    for feat in ("action", "observation.state"):
        stats[f"{feat}.mean"] = mean_t.clone()
        stats[f"{feat}.std"] = std_t.clone()
        stats[f"{feat}.min"] = mean_t - 2.0 * std_t
        stats[f"{feat}.max"] = mean_t + 2.0 * std_t
        stats[f"{feat}.q50"] = mean_t.clone()
        stats[f"{feat}.count"] = torch.tensor([count], dtype=torch.float32)

    safetensors_torch.save_file(stats, str(ckpt_dir / pre_sf))
    safetensors_torch.save_file(stats, str(ckpt_dir / post_sf))
    return ckpt_dir


def test_merge_60_40_weights_and_mixture_stats(tmp_path: Path) -> None:
    ckpt_a = _make_fake_smolvla_ckpt(
        tmp_path / "a" / "pretrained_model",
        expert_val=1.0,
        proj_val=10.0,
        vlm_val=3.5,
        mean=[10.0, -20.0, 0.0, 0.0, 0.0, 0.0],
        std=[4.0, 6.0, 2.0, 2.0, 2.0, 2.0],
        count=100.0,
    )
    ckpt_b = _make_fake_smolvla_ckpt(
        tmp_path / "b" / "pretrained_model",
        expert_val=2.0,
        proj_val=20.0,
        vlm_val=3.5,
        mean=[0.0, 10.0, 0.0, 0.0, 0.0, 0.0],
        std=[2.0, 8.0, 2.0, 2.0, 2.0, 2.0],
        count=300.0,
    )

    out_dir = tmp_path / "merged_out"
    res = merge_smolvla_checkpoints(
        ckpt_a, ckpt_b, out_dir, weight_a=60.0, weight_b=40.0, stats_mode="mixture"
    )

    assert res.weight_a == pytest.approx(0.6)
    assert res.weight_b == pytest.approx(0.4)
    assert res.total_tensors == 3
    assert res.merged_tensors == 2
    assert res.unchanged_tensors == 1
    assert (res.pretrained_dir / "merge_meta.json").is_file()
    assert (out_dir / "merge_meta.json").is_file()

    sd_m = safetensors_torch.load_file(str(res.pretrained_dir / "model.safetensors"))
    assert sd_m["model.vlm_with_expert.vlm.weight"].dtype == torch.float32
    assert torch.equal(
        sd_m["model.vlm_with_expert.vlm.weight"], torch.full((4, 4), 3.5, dtype=torch.float32)
    )
    assert sd_m["model.vlm_with_expert.lm_expert.layers.0.weight"].dtype == torch.bfloat16
    expected_expert = torch.tensor(0.6 * 1.0 + 0.4 * 2.0, dtype=torch.bfloat16)
    assert torch.allclose(
        sd_m["model.vlm_with_expert.lm_expert.layers.0.weight"].float(),
        expected_expert.float(),
        atol=1e-2,
    )
    assert torch.allclose(
        sd_m["model.action_in_proj.weight"],
        torch.full((4, 6), 0.6 * 10.0 + 0.4 * 20.0, dtype=torch.float32),
    )

    exp_mu0 = 0.6 * 10.0 + 0.4 * 0.0
    exp_std0 = math.sqrt(0.6 * (4.0**2 + (10.0 - exp_mu0) ** 2) + 0.4 * (2.0**2 + (0.0 - exp_mu0) ** 2))
    exp_mu1 = 0.6 * (-20.0) + 0.4 * 10.0
    exp_std1 = math.sqrt(0.6 * (6.0**2 + (-20.0 - exp_mu1) ** 2) + 0.4 * (8.0**2 + (10.0 - exp_mu1) ** 2))

    for sf in (
        "policy_preprocessor_step_5_normalizer_processor.safetensors",
        "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
    ):
        st = safetensors_torch.load_file(str(res.pretrained_dir / sf))
        assert st["action.mean"][0].item() == pytest.approx(exp_mu0, rel=1e-5)
        assert st["action.std"][0].item() == pytest.approx(exp_std0, rel=1e-5)
        assert st["action.mean"][1].item() == pytest.approx(exp_mu1, rel=1e-5)
        assert st["action.std"][1].item() == pytest.approx(exp_std1, rel=1e-5)
        assert st["action.count"].item() == pytest.approx(400.0)
        assert st["action.min"][0].item() == pytest.approx(-4.0)
        assert st["action.max"][0].item() == pytest.approx(18.0)


def test_merge_checkpoint_discovered_by_loader(tmp_path: Path) -> None:
    ckpt_a = _make_fake_smolvla_ckpt(
        tmp_path / "a",
        expert_val=1.0,
        proj_val=1.0,
        vlm_val=1.0,
        mean=[0.0] * 6,
        std=[1.0] * 6,
        count=10.0,
    )
    ckpt_b = _make_fake_smolvla_ckpt(
        tmp_path / "b",
        expert_val=2.0,
        proj_val=2.0,
        vlm_val=1.0,
        mean=[2.0] * 6,
        std=[3.0] * 6,
        count=20.0,
    )
    out_dir = tmp_path / "smolvla_merged"
    res = merge_smolvla_checkpoints(ckpt_a, ckpt_b, out_dir)
    resolved = _normalize_smolvla_checkpoint(out_dir)
    assert resolved == res.pretrained_dir.resolve()


def test_merge_stats_modes_linear_and_a_only(tmp_path: Path) -> None:
    ckpt_a = _make_fake_smolvla_ckpt(
        tmp_path / "a",
        expert_val=1.0,
        proj_val=1.0,
        vlm_val=1.0,
        mean=[10.0] * 6,
        std=[4.0] * 6,
        count=10.0,
    )
    ckpt_b = _make_fake_smolvla_ckpt(
        tmp_path / "b",
        expert_val=2.0,
        proj_val=2.0,
        vlm_val=1.0,
        mean=[0.0] * 6,
        std=[2.0] * 6,
        count=20.0,
    )

    out_lin = tmp_path / "out_lin"
    merge_smolvla_checkpoints(ckpt_a, ckpt_b, out_lin, weight_a=0.6, weight_b=0.4, stats_mode="linear")
    st_lin = safetensors_torch.load_file(
        str(out_lin / "checkpoints" / "000000" / "pretrained_model" / "policy_preprocessor_step_5_normalizer_processor.safetensors")
    )
    assert st_lin["action.std"][0].item() == pytest.approx(0.6 * 4.0 + 0.4 * 2.0, rel=1e-5)

    out_a = tmp_path / "out_a"
    merge_smolvla_checkpoints(ckpt_a, ckpt_b, out_a, weight_a=0.6, weight_b=0.4, stats_mode="a_only")
    st_a = safetensors_torch.load_file(
        str(out_a / "checkpoints" / "000000" / "pretrained_model" / "policy_preprocessor_step_5_normalizer_processor.safetensors")
    )
    assert st_a["action.mean"][0].item() == pytest.approx(10.0)
    assert st_a["action.std"][0].item() == pytest.approx(4.0)
    assert st_a["action.count"].item() == pytest.approx(10.0)


def test_merge_rejects_incompatible_shapes_and_existing_output(tmp_path: Path) -> None:
    ckpt_a = _make_fake_smolvla_ckpt(
        tmp_path / "a",
        expert_val=1.0,
        proj_val=1.0,
        vlm_val=1.0,
        mean=[0.0] * 6,
        std=[1.0] * 6,
        count=10.0,
        proj_shape=(4, 6),
    )
    ckpt_b_bad = _make_fake_smolvla_ckpt(
        tmp_path / "b_bad",
        expert_val=2.0,
        proj_val=2.0,
        vlm_val=1.0,
        mean=[0.0] * 6,
        std=[1.0] * 6,
        count=10.0,
        proj_shape=(8, 6),
    )
    with pytest.raises(ValueError, match="Shape mismatch"):
        merge_smolvla_checkpoints(ckpt_a, ckpt_b_bad, tmp_path / "out_bad")

    ckpt_b_ok = _make_fake_smolvla_ckpt(
        tmp_path / "b_ok",
        expert_val=2.0,
        proj_val=2.0,
        vlm_val=1.0,
        mean=[0.0] * 6,
        std=[1.0] * 6,
        count=10.0,
        proj_shape=(4, 6),
    )
    out_dir = tmp_path / "out_exists"
    merge_smolvla_checkpoints(ckpt_a, ckpt_b_ok, out_dir)
    with pytest.raises(FileExistsError):
        merge_smolvla_checkpoints(ckpt_a, ckpt_b_ok, out_dir, overwrite=False)
    res2 = merge_smolvla_checkpoints(ckpt_a, ckpt_b_ok, out_dir, overwrite=True)
    assert res2.pretrained_dir.is_dir()
