"""Mac-side command broker for the no-admin Omen agent.

Run on Mac:
  python scripts/omen_broker.py --bind 0.0.0.0 --port 8766

Then queue commands:
  python scripts/omen_run.py "git -C C:/Users/romil/Developer/SO101_Visuomotor_Manipulation status"
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

TOKEN = "so101-omen-local"
_lock = threading.Lock()
_pending: list[dict[str, Any]] = []
_results: dict[str, dict[str, Any]] = {}
_claimed_at: dict[str, float] = {}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: object) -> None:
        print(f"broker {self.address_string()} {fmt % args}", flush=True)

    def _read_json(self) -> dict[str, Any]:
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return {}
        return json.loads(self.rfile.read(n).decode("utf-8"))

    def _send(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _check_token(self, data: dict[str, Any]) -> bool:
        return data.get("token") == TOKEN

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            with _lock:
                self._send(
                    200,
                    {
                        "ok": True,
                        "pending": len(_pending),
                        "results": len(_results),
                    },
                )
            return
        self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        data = self._read_json()
        if self.path == "/enqueue":
            if not self._check_token(data):
                self._send(403, {"ok": False, "error": "bad token"})
                return
            cmd = str(data.get("cmd") or "").strip()
            if not cmd:
                self._send(400, {"ok": False, "error": "cmd required"})
                return
            job = {
                "id": uuid.uuid4().hex[:10],
                "cmd": cmd,
                "cwd": data.get("cwd"),
                "timeout_s": float(data.get("timeout_s") or 600),
                "ts": time.time(),
            }
            with _lock:
                _pending.append(job)
            self._send(200, {"ok": True, "id": job["id"]})
            return

        if self.path == "/claim":
            if not self._check_token(data):
                self._send(403, {"ok": False, "error": "bad token"})
                return
            with _lock:
                job = _pending.pop(0) if _pending else None
                if job:
                    _claimed_at[job["id"]] = time.time()
            self._send(200, {"ok": True, "job": job})
            return

        if self.path == "/result":
            if not self._check_token(data):
                self._send(403, {"ok": False, "error": "bad token"})
                return
            jid = str(data.get("id") or "")
            if not jid:
                self._send(400, {"ok": False, "error": "id required"})
                return
            with _lock:
                _results[jid] = {
                    "ok": bool(data.get("ok")),
                    "returncode": data.get("returncode"),
                    "stdout": data.get("stdout") or "",
                    "stderr": data.get("stderr") or "",
                    "ts": time.time(),
                }
                _claimed_at.pop(jid, None)
            self._send(200, {"ok": True})
            return

        if self.path == "/wait":
            if not self._check_token(data):
                self._send(403, {"ok": False, "error": "bad token"})
                return
            jid = str(data.get("id") or "")
            timeout_s = float(data.get("timeout_s") or 600)
            deadline = time.time() + timeout_s
            while time.time() < deadline:
                with _lock:
                    if jid in _results:
                        self._send(200, {"ok": True, "result": _results.pop(jid)})
                        return
                time.sleep(0.2)
            self._send(408, {"ok": False, "error": "timeout waiting for omen agent"})
            return

        self._send(404, {"ok": False, "error": "not found"})


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--bind", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8766)
    args = p.parse_args()
    httpd = ThreadingHTTPServer((args.bind, args.port), Handler)
    print(f"Omen broker  http://{args.bind}:{args.port}", flush=True)
    print("Queue a command:  python scripts/omen_run.py \"git status\"", flush=True)
    print("Omen agent:       python omen/remote_agent.py --mac http://<mac-ip>:8766", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nbroker stopped", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
