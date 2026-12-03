"""Phase router: labels and a tiny fit on synthetic features."""

from __future__ import annotations

import numpy as np
import torch

from so101.rl.skill_gate import (
    PHASES,
    SkillGate,
    SkillGateConfig,
    arm_mix_weights,
    label_phase,
    mix_arm,
)


def test_label_phase_bands() -> None:
    phase, seen = label_phase(None, 40.0, far_enter_mm=1000, near_enter_mm=200, place_gripper_max=8, seen_near=False)
    assert phase == "far" and seen is False
    phase, seen = label_phase(500, 40.0, far_enter_mm=1000, near_enter_mm=200, place_gripper_max=8, seen_near=False)
    assert phase == "mid" and seen is False
    phase, seen = label_phase(110, 40.0, far_enter_mm=1000, near_enter_mm=200, place_gripper_max=8, seen_near=False)
    assert phase == "near" and seen is True
    phase, seen = label_phase(400, 2.0, far_enter_mm=1000, near_enter_mm=200, place_gripper_max=8, seen_near=True)
    assert phase == "place" and seen is True


def test_arm_mix_keeps_gripper_out_of_the_blend() -> None:
    weights = arm_mix_weights(
        {"far": 0.2, "mid": 0.3, "near": 0.4, "place": 0.1},
        depth_mm=800.0,
        far_enter_mm=1000.0,
        near_enter_mm=200.0,
        geometric_phase="mid",
    )
    assert weights["near"] == 0.0
    assert abs(sum(weights.values()) - 1.0) < 1e-5
    far = np.array([0, 0, 0, 0, 0, 55], dtype=np.float32)
    mid = np.array([10, 10, 10, 10, 10, 1], dtype=np.float32)
    mixed = mix_arm({"far": far, "mid": mid}, weights)
    assert abs(float(mixed[0]) - 10.0 * weights["mid"]) < 1e-4
    # Gripper slot is copied from the first expert, then the caller overwrites it.
    assert mixed.shape == (6,)


def test_gate_probs_sum_to_one(tmp_path) -> None:
    gate = SkillGate(SkillGateConfig(hidden=8), device="cpu")
    # One step of fit so weights are finite.
    opt = torch.optim.Adam(gate.net.parameters(), lr=1e-2)
    x = torch.randn(16, 9)
    y = torch.randint(0, len(PHASES), (16,))
    gate.net.train()
    loss = torch.nn.functional.cross_entropy(gate.net(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    gate.net.eval()
    probs = gate.probs(np.zeros(9, dtype=np.float32))
    assert set(probs) == set(PHASES)
    assert abs(sum(probs.values()) - 1.0) < 1e-4
    phase, weights = gate.phase_for(np.zeros(9, dtype=np.float32), grasp_held=True)
    assert phase == "place"
    assert weights["place"] >= 0.0
    gate.save(tmp_path)
    loaded = SkillGate.load(tmp_path)
    again = loaded.probs(np.zeros(9, dtype=np.float32))
    for name in PHASES:
        assert abs(again[name] - probs[name]) < 1e-5
