"""Graceful stop for dashboard-launched robot process groups."""

from __future__ import annotations

import os
import signal
import subprocess


def stop_process_group(
    popen: subprocess.Popen,
    *,
    soft_timeout_s: float = 15.0,
    term_timeout_s: float = 3.0,
) -> None:
    """SIGINT (park) → wait → SIGTERM → wait → SIGKILL.

    Robot entrypoints map SIGTERM to KeyboardInterrupt and ignore both signals
    while ``safe_power_down`` runs. Soft timeout must cover the full park
    (~100 × 0.05s ≈ 5s plus disconnect).
    """
    pid = int(popen.pid)
    for sig, wait_s in (
        (signal.SIGINT, soft_timeout_s),
        (signal.SIGTERM, term_timeout_s),
    ):
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            return
        try:
            popen.wait(timeout=wait_s)
            return
        except subprocess.TimeoutExpired:
            continue
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    try:
        popen.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass
