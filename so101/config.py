"""Load ports.env and camera.env (same keys as scripts/_common.sh)."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        raise FileNotFoundError(f"Missing env file {path}")
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip().strip('"').strip("'")
    return out


LOCAL_ZMQ_RELAY_HOSTS = frozenset({"127.0.0.1", "localhost"})


def zmq_host_candidates(env: dict[str, str]) -> list[str]:
    """Ordered ZMQ hosts: ZMQ_HOSTS (comma list) else ZMQ_HOST. Skips CHANGE_ME."""
    raw = env.get("ZMQ_HOSTS", "").strip()
    if raw:
        hosts = [part.strip() for part in raw.split(",") if part.strip()]
    else:
        single = env.get("ZMQ_HOST", "").strip()
        hosts = [single] if single else []
    return [h for h in hosts if h and not h.startswith("CHANGE_ME")]


def tcp_reachable(host: str, port: int, timeout: float = 0.35) -> bool:
    if not host or host.startswith("CHANGE_ME"):
        return False
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def resolve_zmq_host(
    env: dict[str, str],
    *,
    port: int | None = None,
    timeout: float = 0.35,
    allow_local_relay: bool = True,
) -> str:
    """Pick first reachable ZMQ host.

    Clients (eval/record) prefer a live dashboard localhost relay when
    ``allow_local_relay`` is True — Wi-Fi often keeps an established dashboard
    SUB alive while new connections to the Omen fail with "No route to host".

    Dashboard itself must call with ``allow_local_relay=False`` so it still
    dials the Omen and can feed the relay.
    """
    candidates = zmq_host_candidates(env)
    if not candidates:
        raise ValueError(
            "Set ZMQ_HOST or ZMQ_HOSTS (e.g. 192.168.2.2,192.168.0.59) to the HP Omen IP(s)"
        )
    p = int(port if port is not None else env.get("ZMQ_PORT", "5555") or "5555")
    remote = [h for h in candidates if h not in LOCAL_ZMQ_RELAY_HOSTS]
    ordered: list[str] = []
    if allow_local_relay:
        # Prefer explicit localhost entries, then the hardcoded relay bind.
        for h in candidates:
            if h in LOCAL_ZMQ_RELAY_HOSTS and h not in ordered:
                ordered.append(h)
        if "127.0.0.1" not in ordered:
            ordered.append("127.0.0.1")
    ordered.extend(h for h in remote if h not in ordered)
    for host in ordered:
        if tcp_reachable(host, p, timeout=timeout):
            return host
    return (remote or candidates)[0]


def zmq_link_mode(host: str, env: dict[str, str] | None = None) -> str:
    """Classify active ZMQ path: relay | ethernet | wifi | lan | unknown.

    Convention: first *remote* entry in ZMQ_HOSTS is the direct Ethernet link;
    later remote entries are Wi-Fi / other LAN. Falls back to 192.168.2.x ⇒ ethernet.
    """
    if not host or host.startswith("CHANGE_ME"):
        return "unknown"
    if host in LOCAL_ZMQ_RELAY_HOSTS:
        return "relay"
    candidates = [h for h in zmq_host_candidates(env or {}) if h not in LOCAL_ZMQ_RELAY_HOSTS]
    if candidates:
        if host == candidates[0]:
            return "ethernet"
        if host in candidates[1:]:
            return "wifi"
    if host.startswith("192.168.2."):
        return "ethernet"
    if host.startswith("192.168."):
        return "wifi"
    return "lan"


def _as_bool(value: str, default: bool = False) -> bool:
    if value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class PortsConfig:
    follower_port: str
    leader_port: str
    follower_id: str = "my_follower_arm"
    leader_id: str = "my_leader_arm"
    follower_p: int = 10
    follower_i: int = 0
    follower_d: int = 48
    follower_bus_retries: int = 8


@dataclass(frozen=True)
class CameraSettings:
    backend: str
    name: str
    width: int
    height: int
    fps: int
    zmq_host: str = ""
    zmq_port: int = 5555
    opencv_index: int = 0
    serial: str = ""
    use_depth: bool = False


def load_ports(path: Path | None = None) -> PortsConfig:
    path = path or Path(project_root() / "config" / "ports.env")
    env = load_env_file(path)
    follower = env.get("FOLLOWER_PORT", "")
    leader = env.get("LEADER_PORT", "")
    if not follower or not leader:
        raise ValueError(f"FOLLOWER_PORT and LEADER_PORT must be set in {path}")
    if follower.startswith("CHANGE_ME") or leader.startswith("CHANGE_ME"):
        raise ValueError(f"Replace CHANGE_ME placeholders in {path}")
    if follower == leader:
        raise ValueError(f"FOLLOWER_PORT and LEADER_PORT must be different (got {follower})")
    return PortsConfig(
        follower_port=follower,
        leader_port=leader,
        follower_id=env.get("FOLLOWER_ID", "my_follower_arm"),
        leader_id=env.get("LEADER_ID", "my_leader_arm"),
        follower_p=int(env.get("FOLLOWER_P", "10")),
        follower_i=int(env.get("FOLLOWER_I", "0")),
        follower_d=int(env.get("FOLLOWER_D", "48")),
        follower_bus_retries=int(env.get("FOLLOWER_BUS_RETRIES", "8")),
    )


def camera_name_list(env: dict[str, str]) -> list[str]:
    raw = env.get("CAMERA_NAMES", "").strip()
    if raw:
        names = [part.strip() for part in raw.split(",") if part.strip()]
        if names:
            return names
    return [env.get("CAMERA_NAME", "front")]


def ensure_local_zmq_relay(
    *,
    port: int = 5555,
    dashboard: str = "http://127.0.0.1:8080",
) -> bool:
    """If the operator dashboard is up but localhost ZMQ is not, start an MJPEG→ZMQ bridge.

    Safe no-op when the relay (or dashboard's built-in PUB) is already bound.
    Returns True when ``127.0.0.1:port`` is reachable afterward.
    """
    if tcp_reachable("127.0.0.1", port, timeout=0.2):
        return True
    # Dashboard HTTP up?
    try:
        hostport = dashboard.split("://", 1)[-1].rstrip("/")
        dash_host, dash_port_s = hostport.split(":", 1) if ":" in hostport else (hostport, "80")
        if not tcp_reachable(dash_host, int(dash_port_s), timeout=0.2):
            return False
    except Exception:
        return False
    log = project_root() / "outputs" / "zmq_dashboard_relay.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "so101.zmq_dashboard_relay",
        "--dashboard",
        dashboard,
        "--bind",
        "127.0.0.1",
        "--port",
        str(int(port)),
    ]
    try:
        with log.open("a", encoding="utf-8") as fh:
            fh.write(f"\n# spawn {' '.join(cmd)}\n")
            subprocess.Popen(
                cmd,
                cwd=str(project_root()),
                stdout=fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env={**os.environ, "PYTHONPATH": str(project_root())},
            )
    except OSError:
        return False
    for _ in range(20):
        if tcp_reachable("127.0.0.1", port, timeout=0.2):
            return True
        time.sleep(0.15)
    return tcp_reachable("127.0.0.1", port, timeout=0.2)


def _zmq_packet_has_depth(host: str, port: int, timeout_ms: int = 1200) -> bool:
    """Return True when a ZMQ publisher on this host includes depth frames."""
    try:
        import json

        import zmq
    except ImportError:
        return False
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.SUB)
    try:
        sock.setsockopt(zmq.SUBSCRIBE, b"")
        sock.setsockopt(zmq.RCVTIMEO, int(timeout_ms))
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(f"tcp://{host}:{int(port)}")
        data = json.loads(sock.recv_string())
        depths = data.get("depths") or {}
        return bool(depths)
    except Exception:
        return False
    finally:
        sock.close(0)


def resolve_depth_zmq_host(camera_host: str, port: int) -> str:
    """Use a publisher that includes depth when the camera host is an RGB-only relay."""
    if camera_host not in LOCAL_ZMQ_RELAY_HOSTS:
        return camera_host
    if _zmq_packet_has_depth(camera_host, port):
        return camera_host
    env = load_env_file(project_root() / "config" / "camera.env")
    notes: list[str] = []
    for _attempt in range(8):
        reachable_remote = ""
        for candidate in zmq_host_candidates(env):
            if candidate in LOCAL_ZMQ_RELAY_HOSTS:
                continue
            reachable = tcp_reachable(candidate, port, timeout=0.6)
            has_depth = reachable and _zmq_packet_has_depth(candidate, port, timeout_ms=2000)
            notes.append(f"{candidate}:reach={int(reachable)} depth={int(has_depth)}")
            if not reachable:
                continue
            if not reachable_remote:
                reachable_remote = candidate
            if has_depth:
                print("Depth host candidates: " + "; ".join(notes), flush=True)
                return candidate
        if reachable_remote:
            print("Depth host candidates: " + "; ".join(notes), flush=True)
            return reachable_remote
        time.sleep(0.25)
    print("Depth host candidates: " + "; ".join(notes), flush=True)
    return camera_host


def _zmq_has_frame(host: str, port: int, timeout_ms: int = 900) -> bool:
    """Return True when a ZMQ publisher on this host delivers a frame."""
    try:
        import zmq
    except ImportError:
        return True
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.SUB)
    try:
        sock.setsockopt(zmq.SUBSCRIBE, b"")
        sock.setsockopt(zmq.RCVTIMEO, int(timeout_ms))
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(f"tcp://{host}:{int(port)}")
        sock.recv()
        return True
    except Exception:
        return False
    finally:
        sock.close(0)


def _live_zmq_host(host: str, env: dict[str, str], port: int) -> str:
    """Skip a reachable local relay that is not publishing camera frames."""
    if host not in LOCAL_ZMQ_RELAY_HOSTS or _zmq_has_frame(host, port):
        return host
    for candidate in zmq_host_candidates(env):
        if candidate in LOCAL_ZMQ_RELAY_HOSTS:
            continue
        if tcp_reachable(candidate, port, timeout=0.4) and _zmq_has_frame(candidate, port, timeout_ms=1200):
            return candidate
    return host


def load_cameras(path: Path | None = None) -> list[CameraSettings]:
    path = path or Path(project_root() / "config" / "camera.env")
    env = load_env_file(path)
    backend = env.get("CAMERA_BACKEND", "opencv")
    serial = env.get("CAMERA_SERIAL", "")
    zmq_port = int(env.get("ZMQ_PORT", "5555"))
    if backend == "zmq":
        # Prefer dashboard localhost relay when Omen rejects new Wi-Fi clients.
        ensure_local_zmq_relay(port=zmq_port)
        try:
            host = _live_zmq_host(resolve_zmq_host(env, port=zmq_port), env, zmq_port)
        except ValueError as exc:
            raise ValueError(f"{exc} (in {path})") from exc
    else:
        host = env.get("ZMQ_HOST", "")
    if backend == "intelrealsense" and (not serial or serial.startswith("CHANGE_ME")):
        raise ValueError(f"Set CAMERA_SERIAL in {path}")
    if backend == "opencv" and not env.get("CAMERA_INDEX"):
        # default index 0 is allowed if key missing; example files omit it when using zmq
        pass
    shared = dict(
        backend=backend,
        width=int(env.get("CAMERA_WIDTH", "640")),
        height=int(env.get("CAMERA_HEIGHT", "480")),
        fps=int(env.get("CAMERA_FPS", "15")),
        zmq_host=host,
        zmq_port=zmq_port,
        opencv_index=int(env.get("CAMERA_INDEX", "0")),
        serial=serial,
        use_depth=_as_bool(env.get("CAMERA_USE_DEPTH", "false")),
    )
    return [CameraSettings(name=name, **shared) for name in camera_name_list(env)]


def load_camera(path: Path | None = None) -> CameraSettings:
    cameras = load_cameras(path)
    if not cameras:
        raise ValueError("No cameras configured")
    return cameras[0]
