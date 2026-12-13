"""Gemini high-level planner: config parse, mocked client, policy refresh."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from so101.gemini_client import (
    GeminiClientError,
    GeminiHlConfig,
    GeminiTaskClient,
    load_gemini_hl_config,
    parse_plan_json,
    parse_task_json,
    require_api_key,
    rgb_to_jpeg_bytes,
)
from so101.gemini_hl_policy import GeminiHlPolicy


class _StubSmol:
    def __init__(self, task: str = "Place bag clip in bowl") -> None:
        self.cfg = type("Cfg", (), {"task": task, "use_depth": False, "depth_camera_name": "wrist"})()
        self.resets = 0
        self.calls = 0

    def reset(self) -> None:
        self.resets += 1

    def select_action(self, image_rgb, state, depth_u16=None):
        del image_rgb, depth_u16
        self.calls += 1
        return np.asarray(state, dtype=np.float32).reshape(6).copy()


class _MockClient:
    def __init__(self, tasks: list[str] | None = None, *, fail_with: Exception | None = None) -> None:
        self.tasks = list(tasks or [])
        self.fail_with = fail_with
        self.calls = 0
        self.last_on_error: str | None = None
        self.last_reason: str = ""

    def generate_task(self, images, *, prompt: str, on_error_task: str | None = None) -> str:
        del images, prompt
        self.calls += 1
        self.last_on_error = on_error_task
        if self.fail_with is not None:
            # Mimic GeminiTaskClient keep-on-error behavior for policy tests that inject failures
            # via a raising client — policy expects generate_task to return a string.
            raise self.fail_with
        if self.tasks:
            self.last_reason = "mock reason"
            return self.tasks.pop(0)
        return on_error_task or "Place bag clip in bowl"


def test_parse_task_json_plain_and_fenced() -> None:
    assert parse_task_json('{"task":"Place bag clip in bowl"}') == "Place bag clip in bowl"
    assert parse_task_json('```json\n{"task":"Pick clip"}\n```') == "Pick clip"
    assert parse_task_json("Pick up the clip") == "Pick up the clip"
    assert parse_task_json("line1\nline2\n{broken", fallback="fb") == "fb"
    assert len(parse_task_json('{"task":"' + ("x" * 200) + '"}', max_chars=80)) == 80


def test_parse_plan_json_includes_reason() -> None:
    plan = parse_plan_json(
        '{"reason":"Clip is on the left mark, gripper open.","task":"Pick up the bag clip"}'
    )
    assert plan.task == "Pick up the bag clip"
    assert "left mark" in plan.reason
    assert parse_plan_json('{"task":"Go"}', fallback="fb").reason == ""


def test_load_gemini_hl_config_yaml(tmp_path: Path) -> None:
    p = tmp_path / "g.yaml"
    p.write_text("model: gemini-3.5-flash-lite\nperiod_s: 3.5\nfallback_task: Hello\n", encoding="utf-8")
    cfg = load_gemini_hl_config(p)
    assert cfg.model == "gemini-3.5-flash-lite"
    assert cfg.period_s == 3.5
    assert cfg.fallback_task == "Hello"


def test_require_api_key_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("so101.gemini_client._load_dotenv_key", lambda _env_var="GEMINI_API_KEY": "")
    with pytest.raises(GeminiClientError, match="GEMINI_API_KEY"):
        require_api_key()


def test_rgb_to_jpeg_bytes_roundtrip() -> None:
    img = np.zeros((40, 60, 3), dtype=np.uint8)
    img[..., 0] = 200
    data = rgb_to_jpeg_bytes(img, max_side=32, quality=80)
    assert data[:2] == b"\xff\xd8"
    assert len(data) > 20


def test_policy_reset_forces_refresh_and_sets_task() -> None:
    base = _StubSmol(task="init")
    client = _MockClient(tasks=["Grasp the clip", "Place in bowl"])
    cfg = GeminiHlConfig(period_s=100.0, fallback_task="init")
    policy = GeminiHlPolicy(base, client, cfg, initial_task="init", async_refresh=False)
    assert base.cfg.task == "init"

    policy.reset()
    assert base.resets == 1
    img = np.zeros((24, 32, 3), dtype=np.uint8)
    state = np.zeros(6, dtype=np.float32)
    out = policy.select_action(img, state)
    assert out.shape == (6,)
    assert client.calls == 1
    assert policy.task == "Grasp the clip"
    assert base.cfg.task == "Grasp the clip"
    assert base.calls == 1

    # Within period: no second Gemini call
    policy.select_action(img, state)
    assert client.calls == 1


def test_policy_period_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    base = _StubSmol()
    client = _MockClient(tasks=["A", "B"])
    cfg = GeminiHlConfig(period_s=5.0, fallback_task="fb")
    policy = GeminiHlPolicy(base, client, cfg, initial_task="fb", async_refresh=False)
    # _maybe_refresh reads monotonic twice per refresh (due check + last_call).
    clock = {"t": 100.0}

    def fake_mono() -> float:
        return float(clock["t"])

    monkeypatch.setattr("so101.gemini_hl_policy.time.monotonic", fake_mono)
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    state = np.zeros(6, dtype=np.float32)
    policy.reset()
    policy.select_action(img, state)
    assert policy.task == "A"
    assert client.calls == 1

    clock["t"] = 102.0  # still inside period_s=5
    policy.select_action(img, state)
    assert client.calls == 1
    assert policy.task == "A"

    clock["t"] = 106.0  # past period
    policy.select_action(img, state)
    assert client.calls == 2
    assert policy.task == "B"


def test_client_keeps_prior_task_on_429(monkeypatch: pytest.MonkeyPatch) -> None:
    class _BoomModels:
        def generate_content(self, **kwargs):
            del kwargs
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

    class _BoomClient:
        models = _BoomModels()

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    client = GeminiTaskClient(
        api_key="test-key",
        client=_BoomClient(),
        fallback_task="fallback",
        backoff_s=1.0,
    )
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    out = client.generate_task([img], prompt="hi", on_error_task="prior task")
    assert out == "prior task"
    # While in backoff, keep prior again without calling
    out2 = client.generate_task([img], prompt="hi", on_error_task="prior task")
    assert out2 == "prior task"


def test_gemini_plugin_rejects_non_smolvla(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    from so101.algorithms.registry import LoadContext, ensure_registered, get

    ensure_registered()
    assert get("gemini").load is not None
    ctx = LoadContext(
        checkpoint="",
        dataset_name="so101_bag_clip_bowl",
        root=tmp_path,
        device="cpu",
        task="Place bag clip in bowl",
        camera_names=("wrist",),
        image_height=48,
        image_width=64,
        grasp_config="",
        policy_base="act",
        gemini_config="",
    )
    with pytest.raises(ValueError, match="smolvla"):
        get("gemini").load(ctx)


def test_repo_default_gemini_config_loads() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = load_gemini_hl_config(root / "config" / "gemini_hl.yaml")
    assert cfg.model
    assert cfg.period_s > 0
