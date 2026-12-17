"""No-admin Omen agent: poll the Mac command broker and run shell commands.

Requires only outbound HTTP to the Mac (no Windows OpenSSH Server / no Admin).

On Omen (normal user):
  conda activate omen-d405
  python omen/remote_agent.py --mac http://192.168.0.120:8766

On Mac:
  python scripts/omen_broker.py
  python scripts/omen_run.py "cd Developer/SO101_Visuomotor_Manipulation && git status"
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_TOKEN = "so101-omen-local"
DEFAULT_REPO = Path(__file__).resolve().parents[1]


def _http_json(url: str, payload: dict | None = None, timeout: float = 10.0) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="GET" if data is None else "POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_cmd(cmd: str, cwd: Path, timeout_s: float) -> dict:
    try:
        proc = subprocess.run(
            cmd,
            shell=True,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout[-200_000:],
            "stderr": proc.stderr[-50_000:],
        }
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or "") if isinstance(e.stdout, str) else ""
        err = (e.stderr or "") if isinstance(e.stderr, str) else ""
        return {
            "ok": False,
            "returncode": -1,
            "stdout": out[-200_000:],
            "stderr": (err + f"\n(timeout after {timeout_s}s)")[-50_000:],
        }
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "returncode": -1, "stdout": "", "stderr": str(e)}


def main() -> int:
    p = argparse.ArgumentParser(description="Omen remote agent (no Windows admin)")
    p.add_argument("--mac", default="http://192.168.0.120:8766", help="Mac broker base URL")
    p.add_argument("--token", default=DEFAULT_TOKEN)
    p.add_argument("--cwd", default=str(DEFAULT_REPO), help="Default working directory")
    p.add_argument("--poll", type=float, default=1.0, help="Seconds between polls")
    p.add_argument("--once", action="store_true", help="Process one job then exit")
    args = p.parse_args()

    base = args.mac.rstrip("/")
    cwd = Path(args.cwd)
    print(f"Omen agent → {base}  cwd={cwd}", flush=True)
    print("Leave this running. On Mac: python scripts/omen_run.py \"git status\"", flush=True)

    while True:
        try:
            job = _http_json(f"{base}/claim", {"token": args.token}, timeout=15.0)
        except urllib.error.URLError as e:
            print(f"broker unreachable ({e}); retry…", flush=True)
            time.sleep(max(args.poll, 2.0))
            continue
        except Exception as e:  # noqa: BLE001
            print(f"claim error: {e}", flush=True)
            time.sleep(max(args.poll, 2.0))
            continue

        if not job.get("job"):
            if args.once:
                return 0
            time.sleep(args.poll)
            continue

        j = job["job"]
        jid = j["id"]
        cmd = j["cmd"]
        job_cwd = Path(j.get("cwd") or cwd)
        timeout_s = float(j.get("timeout_s") or 600)
        print(f"[{jid}] $ {cmd}   (cwd={job_cwd})", flush=True)
        result = run_cmd(cmd, job_cwd, timeout_s)
        print(
            f"[{jid}] exit={result['returncode']} ok={result['ok']}",
            flush=True,
        )
        try:
            _http_json(
                f"{base}/result",
                {"token": args.token, "id": jid, **result},
                timeout=30.0,
            )
        except Exception as e:  # noqa: BLE001
            print(f"[{jid}] failed to post result: {e}", flush=True)
        if args.once:
            return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
