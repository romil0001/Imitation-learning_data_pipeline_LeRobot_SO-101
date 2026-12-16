"""Tests for two-stage Gemini high-level language chaining."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from so101.algorithms import LoadContext, get, load_policy, register, unregister
from so101.algorithms.registry import Algorithm
from so101.dataset import JOINT_NAMES, DatasetMeta, EpisodeWriter, SO101Dataset
from so101.dataset.combine import mix_datasets
from so101.depth_grasp import DepthGraspConfig
from so101.gemini_hl_policy import GeminiHLConfig, GeminiHLPolicy, VLMDecision, parse_vlm_json
from so101.hybrid_policy import HybridGraspPolicy


class _StubSmolVLA:
    def __init__(self, task: str = "initial") -> None:
        self.cfg = type(
            "Cfg",
            (),
            {"use_depth": False, "depth_camera_name": "wrist", "task": task},
        )()
        self.resets = 0
        self.seen_tasks: list[str] = []

    def reset(self) -> None:
        self.resets += 1

    def select_action(self, image_rgb, state, depth_u16=None):
        del image_rgb, depth_u16
        self.seen_tasks.append(self.cfg.task)
        return np.asarray(state, dtype=np.float32).copy()


def test_parse_vlm_json_handles_fences_and_defaults() -> None:
    d1 = parse_vlm_json('```json\n{"covered": true, "occluder": "blue cup", "reason": "blocks keys"}\n```')
    assert d1 == VLMDecision(covered=True, occluder="blue cup", reason="blocks keys")

    d2 = parse_vlm_json('{"covered": true, "occluder": ""}')
    assert d2.covered is True
    assert d2.occluder == "object"

    d3 = parse_vlm_json('{"covered": false, "occluder": ""}')
    assert d3.covered is False


def test_two_stage_chaining_clear_then_grasp_with_hysteresis() -> None:
    base = _StubSmolVLA()
    t = [0.0]
    responses = [
        {"covered": True, "occluder": "red cloth", "reason": "cloth on keys"},
        {"covered": True, "occluder": "red cloth", "reason": "still covered"},
        {"covered": False, "occluder": "", "reason": "keys exposed"},
        {"covered": False, "occluder": "", "reason": "still exposed"},
    ]
    seen_frames: list[int] = []

    def vlm(frame: np.ndarray, prompt: str) -> dict[str, object]:
        del prompt
        seen_frames.append(int(frame[0, 0, 0]))
        return responses.pop(0)

    policy = GeminiHLPolicy(
        base,
        cfg=GeminiHLConfig(
            target_task="pick up the keys and put them in the bowl",
            target_name="keys",
            clear_prompt_template="pick up the {occluder} and place it to the left",
            camera_names=("wrist", "overhead"),
            poll_interval_s=1.0,
            confirm_frames=2,
        ),
        vlm_fn=vlm,
        now=lambda: t[0],
        sync=True,
    )
    wrist = np.full((16, 16, 3), 10, dtype=np.uint8)
    overhead = np.full((16, 16, 3), 77, dtype=np.uint8)
    state = np.zeros(6, dtype=np.float32)

    # Poll 1: covered (1/2) -> stays in grasp
    t[0] = 0.0
    policy.select_action([wrist, overhead], state)
    assert policy.stage == "grasp"
    assert base.seen_tasks[-1] == "pick up the keys and put them in the bowl"

    # Throttled call at t=0.5 -> no VLM poll
    t[0] = 0.5
    policy.select_action([wrist, overhead], state)
    assert len(seen_frames) == 1

    # Poll 2 at t=1.1: covered (2/2) -> switches to clear and resets base
    t[0] = 1.1
    policy.select_action([wrist, overhead], state)
    assert policy.stage == "clear"
    assert base.resets == 1
    assert base.seen_tasks[-1] == "pick up the red cloth and place it to the left"

    # Poll 3 at t=2.2: exposed (1/2) -> stays in clear
    t[0] = 2.2
    policy.select_action([wrist, overhead], state)
    assert policy.stage == "clear"

    # Poll 4 at t=3.3: exposed (2/2) -> switches back to grasp and resets base
    t[0] = 3.3
    policy.select_action([wrist, overhead], state)
    assert policy.stage == "grasp"
    assert base.resets == 2
    assert base.seen_tasks[-1] == "pick up the keys and put them in the bowl"
    assert seen_frames == [77, 77, 77, 77]


def test_gemini_wraps_hybrid_and_preserves_depth_cfg() -> None:
    smolvla = _StubSmolVLA()
    hybrid = HybridGraspPolicy(smolvla, grasp_cfg=DepthGraspConfig(enter_mm=150.0, target_mm=90.0))
    policy = GeminiHLPolicy(
        hybrid,
        cfg=GeminiHLConfig(
            target_task="pick up the keys and put them in the bowl",
            confirm_frames=1,
            poll_interval_s=0.0,
        ),
        vlm_fn=lambda _f, _p: {"covered": True, "occluder": "pen"},
        sync=True,
    )
    assert policy.cfg.use_depth is True
    assert policy.cfg.depth_camera_name == "wrist"

    img = np.zeros((16, 16, 3), dtype=np.uint8)
    state = np.zeros(6, dtype=np.float32)
    depth = np.full((16, 16), 500, dtype=np.uint16)
    policy.select_action([img, img], state, depth_u16=depth)
    assert smolvla.cfg.task == "pick up the pen and place it to the left"


def test_async_polling_does_not_block_and_survives_errors() -> None:
    base = _StubSmolVLA()
    gate = threading.Event()
    calls = [0]

    def vlm(frame: np.ndarray, prompt: str) -> VLMDecision:
        del frame, prompt
        calls[0] += 1
        if calls[0] == 1:
            gate.wait(timeout=2.0)
            return VLMDecision(covered=True, occluder="box")
        raise RuntimeError("transient API error")

    t = [0.0]
    policy = GeminiHLPolicy(
        base,
        cfg=GeminiHLConfig(
            target_task="pick up the keys and put them in the bowl",
            confirm_frames=1,
            poll_interval_s=0.5,
        ),
        vlm_fn=vlm,
        now=lambda: t[0],
        sync=False,
    )
    try:
        img = np.zeros((16, 16, 3), dtype=np.uint8)
        state = np.zeros(6, dtype=np.float32)

        t0 = time.perf_counter()
        policy.select_action([img, img], state)
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.2  # non-blocking while gate is held

        gate.set()
        # Wait briefly for worker future to complete, then harvest on next step.
        for _ in range(50):
            if policy._inflight is not None and policy._inflight[1].done():
                break
            time.sleep(0.01)

        t[0] = 1.0
        policy.select_action([img, img], state)
        assert policy.stage == "clear"
        assert base.seen_tasks[-1] == "pick up the box and place it to the left"

        # Second poll raises; stage stays clear without crashing.
        for _ in range(50):
            if policy._inflight is not None and policy._inflight[1].done():
                break
            time.sleep(0.01)
        t[0] = 2.0
        policy.select_action([img, img], state)
        assert policy.stage == "clear"
    finally:
        policy.close()


def test_load_policy_with_hl_gemini_flag() -> None:
    register(
        Algorithm(
            name="_test_vla_hl",
            family="ml",
            summary="test stub",
            run="test",
            module="test",
            load=lambda ctx: _StubSmolVLA(task=ctx.task),
        )
    )
    try:
        ctx = LoadContext(
            checkpoint="",
            dataset_name="so101_d405_demo",
            root=Path("/tmp/so101"),
            device="cpu",
            task="pick up keys",
            camera_names=("wrist", "overhead"),
            image_height=24,
            image_width=32,
            grasp_config="",
            policy_base="smolvla",
            hl_policy="gemini",
            clear_prompt="push the {occluder} aside",
            gemini_poll_s=2.0,
            target_name="keys",
        )
        pol = load_policy("_test_vla_hl", ctx)
        try:
            assert isinstance(pol, GeminiHLPolicy)
            assert pol.cfg.target_task == "pick up keys"
            assert pol.cfg.clear_prompt_template == "push the {occluder} aside"
            assert pol.cfg.poll_interval_s == 2.0
            assert pol.cfg.target_name == "keys"
        finally:
            pol.close()
        assert get("gemini-hl").load is not None
    finally:
        unregister("_test_vla_hl")


def test_mix_datasets_preserves_per_episode_tasks(tmp_path: Path) -> None:
    def _make_ds(name: str, task: str) -> Path:
        root = tmp_path / name
        ds = SO101Dataset.create(
            root,
            DatasetMeta(
                name=name,
                fps=15,
                joint_names=list(JOINT_NAMES),
                camera_name="wrist",
                camera_width=32,
                camera_height=24,
                task=task,
                episode_count=0,
            ),
        )
        w = EpisodeWriter(ds, 0)
        w.add_frame(np.zeros(6, np.float32), np.ones(6, np.float32), 0.0, np.zeros((24, 32, 3), np.uint8))
        w.save()
        return root

    ds_a = _make_ds("grasp", "pick up the keys and put them in the bowl")
    ds_b = _make_ds("clear", "push the object aside")
    mixed_root = mix_datasets([ds_a, ds_b], tmp_path / "mixed")

    mixed = SO101Dataset(mixed_root)
    assert mixed.meta.episode_count == 2
    assert mixed.load_episode(0).task == "pick up the keys and put them in the bowl"
    assert mixed.load_episode(1).task == "push the object aside"
    assert mixed.load_episode(1).source == "teleop"
