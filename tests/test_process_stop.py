"""Dashboard graceful process-group stop order."""

from __future__ import annotations

import signal
import subprocess
from unittest.mock import MagicMock, call, patch

from dashboard.process_stop import stop_process_group


def test_stop_process_group_sigint_then_term_then_kill() -> None:
    popen = MagicMock()
    popen.pid = 4242
    popen.wait.side_effect = [
        subprocess.TimeoutExpired(cmd="x", timeout=1),
        subprocess.TimeoutExpired(cmd="x", timeout=1),
        None,
    ]
    with patch("dashboard.process_stop.os.killpg") as killpg:
        stop_process_group(popen, soft_timeout_s=0.01, term_timeout_s=0.01)
    assert killpg.call_args_list == [
        call(4242, signal.SIGINT),
        call(4242, signal.SIGTERM),
        call(4242, signal.SIGKILL),
    ]


def test_stop_process_group_returns_after_sigint() -> None:
    popen = MagicMock()
    popen.pid = 7
    popen.wait.return_value = 0
    with patch("dashboard.process_stop.os.killpg") as killpg:
        stop_process_group(popen, soft_timeout_s=0.01, term_timeout_s=0.01)
    killpg.assert_called_once_with(7, signal.SIGINT)
