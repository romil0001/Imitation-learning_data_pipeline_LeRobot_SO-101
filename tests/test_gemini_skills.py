"""Gemini discrete skills: parse mapping + joint executor."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from so101.gemini_client import (
    GeminiHlConfig,
    GeminiPlan,
    load_gemini_hl_config,
    normalize_skill,
    parse_plan_json,
)
from so101.gemini_skills_policy import GeminiSkillsPolicy


class _MockPlanClient:
    def __init__(self, plans: list[GeminiPlan] | None = None) -> None:
        self.plans = list(plans or [])
        self.calls = 0
        self.last_reason = ""

    def generate_plan(self, images, *, prompt: str, on_error_plan=None):
        del images, prompt
        self.calls += 1
        if self.plans:
            plan = self.plans.pop(0)
            self.last_reason = plan.reason
            return plan
        return on_error_plan or GeminiPlan(task="HOLD", skill="HOLD")


class _FakeGrasp:
    def __init__(self) -> None:
        self.calls = 0
        self.phase = "idle"
        self.grasp_held = None

    def reset(self) -> None:
        self.phase = "idle"
        self.grasp_held = None

    def override(self, action, state, depth_u16):
        del depth_u16
        self.calls += 1
        self.phase = "grasping"
        out = np.asarray(state, dtype=np.float32).reshape(6).copy()
        out[5] = 15.0
        return out


def test_normalize_skill_enum_and_aliases() -> None:
    assert normalize_skill("MOVE_LEFT") == "MOVE_LEFT"
    assert normalize_skill("left") == "MOVE_LEFT"
    assert normalize_skill("Move left toward bag clip") == "MOVE_LEFT"
    assert normalize_skill("Close gripper on bag clip") == "GRASP"
    assert normalize_skill("Lift up") == "LIFT"
    assert normalize_skill("Lower into bowl") == "PLACE"
    assert normalize_skill("wait") == "HOLD"
    assert normalize_skill("") == "HOLD"


def test_parse_plan_json_skill_fields() -> None:
    plan = parse_plan_json(
        '{"skill":"MOVE_RIGHT","dx":0.5,"dy":-0.2,"dz":0,"reason":"clip on right"}'
    )
    assert plan.skill == "MOVE_RIGHT"
    assert plan.dx == 0.5
    assert abs(plan.dy - (-0.2)) < 1e-6
    assert "right" in plan.reason
    # Legacy task → skill
    legacy = parse_plan_json('{"task":"Move left toward bag clip to grasp","reason":"x"}')
    assert legacy.skill == "MOVE_LEFT"


def test_load_gemini_skills_yaml() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = load_gemini_hl_config(root / "config" / "gemini_skills.yaml")
    assert cfg.model
    assert cfg.period_s > 0
    assert cfg.pan_delta_deg > 0
    assert "MOVE_LEFT" in cfg.prompt


def test_move_left_changes_pan() -> None:
    client = _MockPlanClient([GeminiPlan(task="MOVE_LEFT", skill="MOVE_LEFT", reason="go left")])
    cfg = GeminiHlConfig(period_s=100.0, pan_delta_deg=2.0, fallback_skill="HOLD")
    policy = GeminiSkillsPolicy(client, cfg, async_refresh=False)
    policy.reset()
    state = np.zeros(6, dtype=np.float32)
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    out = policy.select_action(img, state)
    assert out[0] < state[0]
    assert policy.skill == "MOVE_LEFT"
    assert client.calls == 1


def test_hold_equals_state() -> None:
    client = _MockPlanClient([GeminiPlan(task="HOLD", skill="HOLD")])
    cfg = GeminiHlConfig(period_s=100.0)
    policy = GeminiSkillsPolicy(client, cfg, async_refresh=False)
    policy.reset()
    state = np.array([1, 2, 3, 4, 5, 6], dtype=np.float32)
    out = policy.select_action(np.zeros((4, 4, 3), dtype=np.uint8), state)
    np.testing.assert_allclose(out, state)


def test_place_moves_toward_target() -> None:
    client = _MockPlanClient([GeminiPlan(task="PLACE", skill="PLACE")])
    cfg = GeminiHlConfig(period_s=100.0, place_step_deg=3.0, gripper_closed=15.0, gripper_open=55.0)
    place = np.array([10, -90, 20, 100, 0, 15], dtype=np.float32)
    policy = GeminiSkillsPolicy(client, cfg, place_qpos=place, async_refresh=False)
    policy.reset()
    state = np.zeros(6, dtype=np.float32)
    out = policy.select_action(np.zeros((4, 4, 3), dtype=np.uint8), state)
    assert out[0] > 0  # stepped toward pan=10
    assert out[5] == cfg.gripper_closed  # still carrying


def test_grasp_calls_depth_controller() -> None:
    client = _MockPlanClient([GeminiPlan(task="GRASP", skill="GRASP")])
    cfg = GeminiHlConfig(period_s=100.0)
    grasp = _FakeGrasp()
    policy = GeminiSkillsPolicy(client, cfg, grasp_controller=grasp, async_refresh=False)
    policy.reset()
    depth = np.full((16, 16), 120, dtype=np.uint16)
    state = np.zeros(6, dtype=np.float32)
    out = policy.select_action(np.zeros((4, 4, 3), dtype=np.uint8), state, depth_u16=depth)
    assert grasp.calls == 1
    assert out[5] == 15.0


def test_plugin_registers() -> None:
    from so101.algorithms.registry import ensure_registered, get

    ensure_registered()
    algo = get("gemini-skills")
    assert algo.load is not None
    assert "skill" in algo.summary.lower() or "MOVE_LEFT" in algo.summary
