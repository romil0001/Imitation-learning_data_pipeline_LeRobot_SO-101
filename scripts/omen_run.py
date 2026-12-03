#!/usr/bin/env python3
"""Enqueue a shell command for the Omen agent and print the result."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request

TOKEN = "so101-omen-local"
DEFAULT_CWD = r"C:\Users\romil\Developer\SO101_Visuomotor_Manipulation"


def post(url: str, payload: dict, timeout: float = 650.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    p = argparse.ArgumentParser(description="Run a command on Omen via the local broker")
    p.add_argument("cmd", help="Shell command to run on Omen")
    p.add_argument("--broker", default="http://127.0.0.1:8766")
    p.add_argument("--cwd", default=DEFAULT_CWD)
    p.add_argument("--timeout", type=float, default=600.0)
    args = p.parse_args()
    base = args.broker.rstrip("/")

    enq = post(
        f"{base}/enqueue",
        {"token": TOKEN, "cmd": args.cmd, "cwd": args.cwd, "timeout_s": args.timeout},
        timeout=10.0,
    )
    if not enq.get("ok"):
        print(f"enqueue failed: {enq}", file=sys.stderr)
        return 2
    jid = enq["id"]
    print(f"queued {jid}: {args.cmd}", flush=True)
    wait = post(
        f"{base}/wait",
        {"token": TOKEN, "id": jid, "timeout_s": args.timeout + 30},
        timeout=args.timeout + 60,
    )
    if not wait.get("ok"):
        print(f"wait failed: {wait}", file=sys.stderr)
        print("Is omen\\start_remote_agent.bat running on the Omen?", file=sys.stderr)
        return 3
    result = wait["result"]
    sys.stdout.write(result.get("stdout") or "")
    err = result.get("stderr") or ""
    if err:
        sys.stderr.write(err if err.endswith("\n") else err + "\n")
    code = int(result.get("returncode") or 0)
    return 0 if result.get("ok") else (code if code else 1)


if __name__ == "__main__":
    raise SystemExit(main())
