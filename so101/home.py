"""Slow joint-space return to a start / home pose."""

from __future__ import annotations

import signal
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from so101.hardware import action_dict_from_qpos, read_follower_qpos

REST_QPOS_REL = Path("config/rest_qpos.yaml")
HOME_QPOS_REL = Path("config/home_qpos.yaml")


def _qpos_config_path(rel: Path, root: Path | None = None) -> Path:
    from so101.config import project_root

    base = Path(root) if root is not None else project_root()
    return base / rel


def rest_qpos_path(root: Path | None = None) -> Path:
    return _qpos_config_path(REST_QPOS_REL, root)


def home_qpos_path(root: Path | None = None) -> Path:
    return _qpos_config_path(HOME_QPOS_REL, root)


def _load_qpos_yaml(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    try:
        data = yaml.safe_load(path.read_text()) or {}
    except (OSError, yaml.YAMLError):
        return None
    raw = data.get("qpos") if isinstance(data, dict) else None
    if raw is None:
        return None
    q = np.asarray(raw, dtype=np.float32).reshape(-1)
    if q.size < 6:
        return None
    return q[:6]


def _save_qpos_yaml(
    path: Path,
    qpos: np.ndarray | list[float] | tuple[float, ...],
    header: str,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    vals = ", ".join(f"{float(x):.3f}" for x in np.asarray(qpos, dtype=np.float64).reshape(-1)[:6])
    path.write_text(f"{header}qpos: [{vals}]\n")
    return path


def load_rest_qpos(root: Path | None = None) -> np.ndarray | None:
    """Ctrl-C park pose from config/rest_qpos.yaml, if present."""
    return _load_qpos_yaml(rest_qpos_path(root))


def save_rest_qpos(qpos: np.ndarray | list[float] | tuple[float, ...], root: Path | None = None) -> Path:
    return _save_qpos_yaml(
        rest_qpos_path(root),
        qpos,
        "# Ctrl-C / power-down park pose (degrees).\n"
        "# Update: python -m so101 capture-home --rest\n",
    )


def load_home_qpos(root: Path | None = None) -> np.ndarray | None:
    """Episode start/end pose from config/home_qpos.yaml, if present."""
    return _load_qpos_yaml(home_qpos_path(root))


def save_home_qpos(qpos: np.ndarray | list[float] | tuple[float, ...], root: Path | None = None) -> Path:
    return _save_qpos_yaml(
        home_qpos_path(root),
        qpos,
        "# Episode start / between-episode pose (degrees).\n"
        "# Update: python -m so101 capture-home\n"
        "# Used by eval, record, dagger, distill, residual-rl (preferred over dataset mean).\n",
    )


def resolve_rest_qpos(
    root: Path | None = None,
    fallback: np.ndarray | list[float] | tuple[float, ...] | None = None,
) -> np.ndarray | None:
    """Prefer config/rest_qpos.yaml, else protocol/dataset home."""
    rest = load_rest_qpos(root)
    if rest is not None:
        return rest
    if fallback is None:
        return None
    return np.asarray(fallback, dtype=np.float32).reshape(-1)


def resolve_episode_home(
    root: Path | None = None,
    fallback: np.ndarray | list[float] | tuple[float, ...] | None = None,
) -> np.ndarray | None:
    """Prefer config/home_qpos.yaml, else ``fallback`` (protocol / dataset mean)."""
    home = load_home_qpos(root)
    if home is not None:
        return home
    if fallback is None:
        return None
    return np.asarray(fallback, dtype=np.float32).reshape(-1)


def _term_as_keyboard_interrupt(signum: int, frame: Any) -> None:  # noqa: ARG001
    """Dashboard stop sends SIGTERM; treat it like Ctrl-C so ``finally`` parks."""
    raise KeyboardInterrupt()


def install_shutdown_interrupt() -> None:
    """Map SIGTERM → KeyboardInterrupt so eval/record park on dashboard Stop."""
    try:
        signal.signal(signal.SIGTERM, _term_as_keyboard_interrupt)
    except (ValueError, OSError):
        pass


def move_to_rest(
    follower: Any,
    root: Path | None = None,
    *,
    fallback: np.ndarray | list[float] | tuple[float, ...] | None = None,
    n_steps: int = 80,
    dt: float = 0.04,
    sleep: Callable[[float], None],
) -> np.ndarray | None:
    """Slowly park at rest before a script starts (and reuse target on exit)."""
    install_shutdown_interrupt()
    target = resolve_rest_qpos(root, fallback)
    if target is None or follower is None:
        return None
    print(
        "Moving to rest pose "
        f"{[round(float(x), 3) for x in np.asarray(target).reshape(-1)[:6]]}…",
        flush=True,
    )
    interpolate_to_qpos(follower, target, n_steps=n_steps, dt=dt, sleep=sleep)
    return np.asarray(target, dtype=np.float32).reshape(-1)


def mean_start_qpos(dataset: Any) -> np.ndarray:
    n = int(dataset.meta.episode_count)
    if n < 1:
        raise ValueError("Dataset has no episodes to take a start pose from")
    acc = np.zeros(6, dtype=np.float64)
    for i in range(n):
        acc += np.asarray(dataset.load_episode(i).state[0], dtype=np.float64)
    return (acc / n).astype(np.float32)


def interpolate_to_qpos(
    follower: Any,
    target: np.ndarray,
    *,
    n_steps: int = 80,
    dt: float = 0.04,
    sleep: Callable[[float], None],
) -> None:
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    # Bus-only read so park still works when ZMQ cameras are stale.
    current = read_follower_qpos(follower)
    target = np.asarray(target, dtype=np.float32).reshape(-1)
    if target.shape[0] != current.shape[0]:
        raise ValueError(f"home qpos length {target.shape[0]} != {current.shape[0]}")
    for i in range(1, n_steps + 1):
        alpha = i / n_steps
        q = (1.0 - alpha) * current + alpha * target
        follower.send_action(action_dict_from_qpos(q))
        if dt > 0:
            sleep(dt)


def safe_power_down(
    follower: Any,
    target: np.ndarray | None,
    *,
    n_steps: int = 100,
    dt: float = 0.05,
    sleep: Callable[[float], None],
    hold_s: float = 0.3,
) -> None:
    """Slowly park at ``target`` before torque-off disconnect (Ctrl-C / exit).

    Avoids slamming the arm onto the table when ``disconnect()`` drops torque
    mid-pose. SIGINT/SIGTERM are ignored during the park so a held Ctrl-C or
    dashboard Stop cannot abort the move mid-way.
    """
    if follower is None:
        return
    if target is not None:
        print(
            "Slow power-down — moving to rest pose "
            f"{[round(float(x), 3) for x in np.asarray(target).reshape(-1)[:6]]} "
            "(please wait; stop ignored until parked)…",
            flush=True,
        )
    else:
        print(
            "Slow power-down — holding current pose "
            "(please wait; stop ignored until parked)…",
            flush=True,
        )

    prev_int: Any = None
    prev_term: Any = None
    try:
        prev_int = signal.signal(signal.SIGINT, signal.SIG_IGN)
        prev_term = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    except (ValueError, OSError):
        # Not on main thread — still attempt park without ignoring signals.
        prev_int = None
        prev_term = None

    try:
        if target is not None:
            interpolate_to_qpos(follower, target, n_steps=n_steps, dt=dt, sleep=sleep)
            if hold_s > 0:
                sleep(hold_s)
        else:
            # Hold current pose briefly so the bus isn't cut mid-command.
            q = read_follower_qpos(follower)
            for _ in range(max(1, int(0.5 / max(dt, 1e-3)))):
                follower.send_action(action_dict_from_qpos(q))
                if dt > 0:
                    sleep(dt)
        print("Parked at rest — disconnecting.", flush=True)
    except KeyboardInterrupt:
        # Should be rare with signals ignored; still disconnect cleanly.
        print("Park interrupted — disconnecting.", flush=True)
    except Exception as exc:  # noqa: BLE001 — best-effort shutdown
        print(f"Power-down failed ({exc}); disconnecting anyway.", flush=True)
    finally:
        for sig, prev in ((signal.SIGINT, prev_int), (signal.SIGTERM, prev_term)):
            if prev is None:
                continue
            try:
                signal.signal(sig, prev)
            except (ValueError, OSError):
                pass
