"""Capture the follower's current joints as protocol home_qpos."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

from so101.dataset.schema import JOINT_NAMES
from so101.hardware import qpos_from_obs


def format_home_qpos_line(qpos: np.ndarray | list[float] | tuple[float, ...]) -> str:
    vals = ", ".join(f"{float(x):.3f}" for x in np.asarray(qpos, dtype=np.float64).reshape(-1))
    return f"home_qpos: [{vals}]"


def write_home_qpos_to_protocol(path: str | Path, qpos: np.ndarray | list[float] | tuple[float, ...]) -> str:
    """Insert or replace ``home_qpos`` in a protocol YAML. Returns the written line."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    line = format_home_qpos_line(qpos)
    text = path.read_text()
    if re.search(r"^home_qpos:\s*", text, flags=re.MULTILINE):
        text = re.sub(r"^home_qpos:\s*.*$", line, text, count=1, flags=re.MULTILINE)
    elif re.search(r"^home_steps:\s*", text, flags=re.MULTILINE):
        text = re.sub(
            r"(^home_steps:\s*.*$)",
            line + r"\n\1",
            text,
            count=1,
            flags=re.MULTILINE,
        )
    else:
        text = line + "\n" + text
    path.write_text(text)
    return line


def capture_follower_qpos(follower: Any) -> np.ndarray:
    return np.asarray(qpos_from_obs(follower.get_observation()), dtype=np.float32)


def _protocol_paths(root: Path, protocol: str | Path) -> list[Path]:
    """Primary protocol plus other eval YAMLs that carry home_qpos."""
    primary = Path(protocol)
    if not primary.is_file():
        primary = root / protocol
    paths = [primary]
    eval_dir = root / "config" / "eval"
    if eval_dir.is_dir():
        for extra in sorted(eval_dir.glob("*.yaml")):
            if extra.resolve() not in {p.resolve() for p in paths}:
                paths.append(extra)
    return paths


def capture_home_from_env(
    *,
    protocol: str = "config/eval/bag_clip_in_bowl.yaml",
    confirm: bool = True,
    write: bool = True,
    as_rest: bool = False,
) -> np.ndarray:
    """Read live follower joints; write episode home and/or Ctrl-C rest pose."""
    from so101.config import load_ports, project_root
    from so101.hardware import make_follower
    from so101.home import save_home_qpos, save_rest_qpos

    root = project_root()
    ports = load_ports()
    kind = "Ctrl-C rest / park pose" if as_rest else "episode start/end (home) pose"
    print("CAPTURE HOME: FOLLOWER USB + 12V ON. Leader can be OFF.")
    print(f"Move the follower to the {kind} you want, then continue.")
    print(f"Joints: {list(JOINT_NAMES)}")
    if not as_rest:
        print("Writes: config/home_qpos.yaml + all config/eval/*.yaml + rest_qpos.yaml")
    if confirm:
        input("Pose the arm, then press Enter to capture (Ctrl-C to abort) ")
    follower = make_follower(ports, camera=None, with_cameras=False)
    follower.connect()
    try:
        q = capture_follower_qpos(follower)
    finally:
        try:
            follower.disconnect()
        except Exception as exc:  # noqa: BLE001
            print(f"disconnect: {exc}", flush=True)
    print("Captured qpos:")
    for name, val in zip(JOINT_NAMES, q, strict=True):
        print(f"  {name:16s} {float(val):8.3f}")
    print(format_home_qpos_line(q))
    if write:
        if as_rest:
            path = save_rest_qpos(q, root)
            print(f"Wrote Ctrl-C rest pose → {path}")
        else:
            home_path = save_home_qpos(q, root)
            print(f"Wrote episode home → {home_path}")
            for proto_path in _protocol_paths(root, protocol):
                if not proto_path.is_file():
                    continue
                line = write_home_qpos_to_protocol(proto_path, q)
                print(f"Wrote {line} → {proto_path}")
            # Also refresh park pose so Ctrl-C matches the captured home unless
            # a dedicated rest pose was set separately via --rest.
            path = save_rest_qpos(q, root)
            print(f"Also wrote Ctrl-C rest pose → {path}")
    return q
