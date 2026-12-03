"""Allowlisted bash script launcher for the operator dashboard."""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

# Optional env keys operators may override when launching from the UI.
ALLOWED_ENV_KEYS = frozenset(
    {
        "DATASET_NAME",
        "NUM_EPISODES",
        "DURATION",
        "CONFIG",
        "OUTPUT_DIR",
        "POLICY_PATH",
        "RESIDUAL_CKPT",
        "EPISODE",
        "FOLLOWER_PORT",
        "LEADER_PORT",
    }
)

# Allowlisted lab scripts (id → metadata). Paths are relative to scripts/.
SCRIPT_CATALOG: tuple[dict, ...] = (
    # Operate
    {
        "id": "teleoperate",
        "file": "06_teleoperate.sh",
        "label": "Teleoperate",
        "category": "operate",
        "needs_leader": True,
        "description": "Leader + follower teleop (Rerun off; use dashboard feeds).",
    },
    {
        "id": "record",
        "file": "08_record.sh",
        "label": "Record demos",
        "category": "operate",
        "needs_leader": True,
        "description": "Record LeRobot episodes: Space=start, C=save, B=redo, A=quit.",
    },
    {
        "id": "replay",
        "file": "12_replay.sh",
        "label": "Replay episode",
        "category": "operate",
        "needs_leader": False,
        "description": "Replay a saved episode on the follower.",
    },
    # Eval / collect
    {
        "id": "eval",
        "file": "17_eval.sh",
        "label": "Eval (prompt)",
        "category": "eval",
        "needs_leader": False,
        "description": "Interactive eval prompt (ACT / hybrid / protocols).",
    },
    {
        "id": "eval_act",
        "file": "11_eval_act.sh",
        "label": "Eval ACT",
        "category": "eval",
        "needs_leader": False,
        "description": "Run ACT eval with defaults.",
    },
    {
        "id": "eval_hybrid",
        "file": "15_eval_hybrid.sh",
        "label": "Eval hybrid",
        "category": "eval",
        "needs_leader": False,
        "description": "ACT + depth grasp hybrid eval.",
    },
    {
        "id": "dagger",
        "file": "18_dagger.sh",
        "label": "DAgger collect",
        "category": "eval",
        "needs_leader": True,
        "description": "On-policy DAgger collection with leader corrections.",
    },
    # Train
    {
        "id": "train_act",
        "file": "10_train_act.sh",
        "label": "Train ACT",
        "category": "train",
        "needs_leader": False,
        "description": "Train ACT on the current dataset.",
    },
    {
        "id": "convert",
        "file": "13_convert_lerobot.sh",
        "label": "Convert dataset",
        "category": "train",
        "needs_leader": False,
        "description": "Convert / prepare LeRobot dataset artifacts.",
    },
    {
        "id": "train_smolvla",
        "file": "14_train_smolvla.sh",
        "label": "Train SmolVLA",
        "category": "train",
        "needs_leader": False,
        "description": "Fine-tune SmolVLA.",
    },
    {
        "id": "train_dagger",
        "file": "19_train_dagger.sh",
        "label": "Train DAgger",
        "category": "train",
        "needs_leader": False,
        "description": "Train on DAgger-augmented data.",
    },
    {
        "id": "pseudo_dagger",
        "file": "22_pseudo_dagger.sh",
        "label": "Pseudo-DAgger",
        "category": "train",
        "needs_leader": False,
        "description": "Pseudo-DAgger residual / correction loop.",
    },
    {
        "id": "residual_rl",
        "file": "24_residual_rl.sh",
        "label": "Phase-mix / residual RL",
        "category": "train",
        "needs_leader": False,
        "description": "Online SAC residual / phase-mix training (follower + depth).",
    },
    # Setup
    {
        "id": "find_port",
        "file": "01_find_port.sh",
        "label": "Find USB ports",
        "category": "setup",
        "needs_leader": False,
        "description": "Detect follower/leader serial ports.",
    },
    {
        "id": "setup_follower",
        "file": "02_setup_motors_follower.sh",
        "label": "Setup follower motors",
        "category": "setup",
        "needs_leader": False,
        "description": "Configure follower bus IDs.",
    },
    {
        "id": "setup_leader",
        "file": "03_setup_motors_leader.sh",
        "label": "Setup leader motors",
        "category": "setup",
        "needs_leader": True,
        "description": "Configure leader bus IDs.",
    },
    {
        "id": "calibrate_follower",
        "file": "04_calibrate_follower.sh",
        "label": "Calibrate follower",
        "category": "setup",
        "needs_leader": False,
        "description": "Calibrate follower arm.",
    },
    {
        "id": "calibrate_leader",
        "file": "05_calibrate_leader.sh",
        "label": "Calibrate leader",
        "category": "setup",
        "needs_leader": True,
        "description": "Calibrate leader arm.",
    },
    {
        "id": "find_cameras",
        "file": "07_find_cameras.sh",
        "label": "Find cameras",
        "category": "setup",
        "needs_leader": False,
        "description": "Discover local / ZMQ cameras into camera.env.",
    },
    # Tools
    {
        "id": "rescore",
        "file": "20_rescore_compare.sh",
        "label": "Rescore / compare",
        "category": "tools",
        "needs_leader": False,
        "description": "Rescore or compare eval runs.",
    },
    {
        "id": "ethernet_link",
        "file": "21_use_ethernet_link.sh",
        "label": "Prefer Ethernet ZMQ",
        "category": "tools",
        "needs_leader": False,
        "description": "Point camera.env at the Ethernet Omen link.",
    },
)


@dataclass
class ScriptProcess:
    pid: int
    script_id: str
    label: str
    cmd: list[str]
    started_at: float
    popen: subprocess.Popen | None = field(default=None, repr=False)


_lock = threading.Lock()
_current: ScriptProcess | None = None


def _by_id() -> dict[str, dict]:
    return {s["id"]: s for s in SCRIPT_CATALOG}


def list_scripts(root: Path) -> list[dict]:
    scripts_dir = root / "scripts"
    out: list[dict] = []
    for meta in SCRIPT_CATALOG:
        path = scripts_dir / meta["file"]
        item = dict(meta)
        item["path"] = str(path)
        item["exists"] = path.is_file()
        out.append(item)
    return out


def _status_unlocked() -> dict:
    global _current
    cur = _current
    if cur is None:
        return {"running": False, "pid": None, "info": None}
    alive = cur.popen is not None and cur.popen.poll() is None
    if not alive:
        _current = None
        return {"running": False, "pid": None, "info": None}
    return {
        "running": True,
        "pid": cur.pid,
        "info": {
            "id": cur.script_id,
            "label": cur.label,
            "started_at": cur.started_at,
            "elapsed_s": round(time.time() - cur.started_at, 1),
            "cmd": cur.cmd,
        },
    }


def script_status() -> dict:
    with _lock:
        return _status_unlocked()


def options_payload(root: Path) -> dict:
    return {
        "scripts": list_scripts(root),
        "categories": ["operate", "eval", "train", "setup", "tools"],
        "allowed_env_keys": sorted(ALLOWED_ENV_KEYS),
        "status": script_status(),
    }


def _sanitize_env(extra: dict | None) -> dict[str, str]:
    if not extra:
        return {}
    out: dict[str, str] = {}
    for key, value in extra.items():
        k = str(key).strip()
        if k not in ALLOWED_ENV_KEYS:
            raise ValueError(f"env key not allowed: {k}")
        out[k] = str(value)
    return out


def start_script(
    root: Path,
    *,
    script_id: str,
    env: dict | None = None,
    extra_args: str = "",
) -> dict:
    global _current

    meta = _by_id().get((script_id or "").strip())
    if meta is None:
        raise ValueError(f"unknown script id: {script_id!r}")

    script_path = (root / "scripts" / meta["file"]).resolve()
    if not script_path.is_file():
        raise FileNotFoundError(f"script missing: {script_path}")
    scripts_root = (root / "scripts").resolve()
    try:
        script_path.relative_to(scripts_root)
    except ValueError as e:
        raise ValueError("script path escapes scripts/") from e

    args: list[str] = []
    if extra_args and extra_args.strip():
        try:
            args = shlex.split(extra_args.strip())
        except ValueError as e:
            raise ValueError(f"invalid extra_args: {e}") from e
        for a in args:
            if any(c in a for c in ";|&`$<>\\\n") or ".." in a:
                raise ValueError(f"extra arg not allowed: {a}")

    with _lock:
        st = _status_unlocked()
        if st.get("running") and _current is not None and _current.popen and _current.popen.poll() is None:
            raise RuntimeError(
                f"script already running: {_current.script_id} (pid={_current.pid})"
            )

        cmd = ["bash", str(script_path), *args]
        run_env = os.environ.copy()
        run_env["PYTHONPATH"] = str(root) + (
            os.pathsep + run_env["PYTHONPATH"] if run_env.get("PYTHONPATH") else ""
        )
        # Non-interactive: skip hardware Enter prompts; avoid nested dashboard popups.
        run_env["INTERACTIVE"] = "0"
        run_env["DASHBOARD_LAUNCH"] = "1"
        run_env.update(_sanitize_env(env))

        session_log = root / "outputs" / "session.log"
        session_log.parent.mkdir(parents=True, exist_ok=True)
        log_f = open(session_log, "a", encoding="utf-8")  # noqa: SIM115
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        log_f.write(f"\n===== {stamp} dashboard:{meta['id']} =====\n")
        log_f.write(f"$ {' '.join(cmd)}\n")
        log_f.flush()

        popen = subprocess.Popen(
            cmd,
            cwd=str(root),
            env=run_env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        _current = ScriptProcess(
            pid=popen.pid,
            script_id=meta["id"],
            label=meta["label"],
            cmd=cmd,
            started_at=time.time(),
            popen=popen,
        )
        threading.Thread(
            target=_wait_and_close,
            args=(popen, log_f),
            daemon=True,
        ).start()
        return {
            "ok": True,
            "pid": popen.pid,
            "id": meta["id"],
            "label": meta["label"],
            "cmd": cmd,
        }


def _wait_and_close(popen: subprocess.Popen, log_f) -> None:
    global _current
    try:
        popen.wait()
    finally:
        try:
            log_f.close()
        except OSError:
            pass
        with _lock:
            if _current is not None and _current.pid == popen.pid:
                _current = None


def stop_script() -> dict:
    global _current
    with _lock:
        cur = _current
        if cur is None or cur.popen is None:
            return {"ok": True, "stopped": False, "hint": "no dashboard-launched script"}
        from dashboard.process_stop import stop_process_group

        # SIGINT first so robot scripts park to rest before disconnect.
        stop_process_group(cur.popen, soft_timeout_s=15.0, term_timeout_s=3.0)
        stopped_id = cur.script_id
        pid = cur.pid
        _current = None
        return {"ok": True, "stopped": True, "id": stopped_id, "pid": pid}
