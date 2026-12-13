"""Republish dashboard MJPEG tiles as a local ZMQ PUB (Omen JSON shape).

Use when Wi-Fi keeps the dashboard's long-lived Omen SUB alive but new client
connections to the Omen fail (``No route to host``). Eval/record then prefer
``127.0.0.1`` via ``resolve_zmq_host``.

  python -m so101.zmq_dashboard_relay
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any


def _status(dashboard: str, timeout: float = 2.0) -> dict[str, Any]:
    with urllib.request.urlopen(f"{dashboard.rstrip('/')}/api/status", timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _mjpeg_loop(
    url: str,
    name: str,
    store: dict[str, bytes],
    lock: threading.Lock,
    stop: threading.Event,
) -> None:
    boundary = b"--frame"
    while not stop.is_set():
        try:
            with urllib.request.urlopen(url, timeout=10) as resp:
                buf = b""
                while not stop.is_set():
                    chunk = resp.read(4096)
                    if not chunk:
                        break
                    buf += chunk
                    while True:
                        start = buf.find(b"\xff\xd8")
                        if start < 0:
                            buf = buf[-1024:]
                            break
                        end = buf.find(b"\xff\xd9", start + 2)
                        if end < 0:
                            if start > 0:
                                buf = buf[start:]
                            break
                        jpeg = buf[start : end + 2]
                        buf = buf[end + 2 :]
                        # Skip blank "offline" placeholders if huge stream hiccup — still publish.
                        with lock:
                            store[name] = jpeg
                        # Drop trailing multipart headers noise.
                        if boundary in buf[:64]:
                            buf = buf[buf.find(boundary) :]
        except Exception:
            time.sleep(0.4)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dashboard", default="http://127.0.0.1:8080")
    p.add_argument("--bind", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--fps", type=float, default=15.0)
    args = p.parse_args(argv)

    try:
        import zmq
    except ImportError:
        print("pyzmq required (conda env lerobot)", file=sys.stderr)
        return 1

    try:
        st = _status(args.dashboard)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"Dashboard not reachable at {args.dashboard}: {exc}", file=sys.stderr)
        return 1

    cam = st.get("camera") or {}
    names = [n for n in (cam.get("names") or [cam.get("name") or "wrist"]) if n]
    # RGB only from MJPEG tiles (depth colormap tiles end with _depth — skip for policy RGB).
    rgb_names = [n for n in names if not str(n).endswith("_depth")]
    if not rgb_names:
        print("No camera names in dashboard /api/status", file=sys.stderr)
        return 1

    store: dict[str, bytes] = {}
    lock = threading.Lock()
    stop = threading.Event()
    threads: list[threading.Thread] = []
    for name in rgb_names:
        url = f"{args.dashboard.rstrip('/')}/mjpeg/{name}"
        t = threading.Thread(
            target=_mjpeg_loop, args=(url, name, store, lock, stop), daemon=True, name=f"mjpeg-{name}"
        )
        t.start()
        threads.append(t)

    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.PUB)
    sock.setsockopt(zmq.CONFLATE, True)
    endpoint = f"tcp://{args.bind}:{args.port}"
    try:
        sock.bind(endpoint)
    except zmq.ZMQError as exc:
        print(f"Bind failed {endpoint}: {exc}", file=sys.stderr)
        stop.set()
        return 1

    print(f"ZMQ PUB {endpoint} ← dashboard {args.dashboard} cams={rgb_names}", flush=True)
    dt = 1.0 / max(args.fps, 1.0)
    n = 0
    t0 = time.time()
    try:
        while True:
            with lock:
                images = {k: base64.b64encode(v).decode("ascii") for k, v in store.items() if v}
            if images:
                sock.send_string(json.dumps({"images": images, "ts": time.time(), "offline": []}))
                n += 1
                if n % 30 == 0:
                    print(f"relayed {n} ({n / max(time.time() - t0, 1e-3):.1f} fps) keys={list(images)}", flush=True)
            time.sleep(dt)
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        stop.set()
        sock.close(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
