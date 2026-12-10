"""OpenVLA-OFT checkpoint path resolution (reject ACT / SmolVLA)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from so101.algorithms.loaders import (
    _normalize_openvla_checkpoint,
    _resolve_openvla_checkpoint,
)


def test_normalize_rejects_act_and_smolvla(tmp_path: Path) -> None:
    act = tmp_path / "act_run"
    act.mkdir()
    (act / "config.json").write_text(json.dumps({"n_joints": 6}))
    assert _normalize_openvla_checkpoint(act) is None

    smol = tmp_path / "smol"
    smol.mkdir()
    (smol / "config.json").write_text(json.dumps({"type": "smolvla"}))
    assert _normalize_openvla_checkpoint(smol) is None


def test_normalize_accepts_openvla_oft(tmp_path: Path) -> None:
    d = tmp_path / "pretrained_model"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"type": "openvla_oft"}))
    assert _normalize_openvla_checkpoint(d) == d


def test_normalize_train_run_last(tmp_path: Path) -> None:
    nested = tmp_path / "openvla_job" / "checkpoints" / "last" / "pretrained_model"
    nested.mkdir(parents=True)
    (nested / "config.json").write_text(json.dumps({"type": "openvla_oft"}))
    assert _normalize_openvla_checkpoint(tmp_path / "openvla_job") == nested.resolve()


def test_resolve_errors_on_smolvla_path(tmp_path: Path) -> None:
    smol = tmp_path / "smolvla_x"
    smol.mkdir()
    (smol / "config.json").write_text(json.dumps({"type": "smolvla"}))
    with pytest.raises(FileNotFoundError, match="not an OpenVLA"):
        _resolve_openvla_checkpoint(tmp_path, str(smol), "so101_bag_clip_bowl")
