#!/usr/bin/env python3
"""Rescale stored episode depth (uint16 mm) when CAMERA_DEPTH_SCALE was wrong.

Historical recordings used raw Z16 that was ~10× real millimeters. This multiplies
every ``*_depth.npy`` by ``--scale`` (default 0.1) and records the factor in
``meta.json`` so a second run is a no-op.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


META_KEY = "depth_unit_scale_applied"


def _load_meta(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text())


def _save_meta(path: Path, meta: dict) -> None:
    path.write_text(json.dumps(meta, indent=2) + "\n")


def fix_dataset(ds_root: Path, *, scale: float, dry_run: bool) -> dict:
    meta_path = ds_root / "meta.json"
    meta = _load_meta(meta_path)
    if not meta.get("use_depth"):
        return {"dataset": ds_root.name, "skipped": "use_depth=false"}
    already = float(meta.get(META_KEY, 0.0) or 0.0)
    if already and abs(already - scale) < 1e-12:
        return {"dataset": ds_root.name, "skipped": f"already scaled ×{already}"}
    if already:
        return {
            "dataset": ds_root.name,
            "skipped": f"meta has {META_KEY}={already}; refusing to apply ×{scale}",
        }

    files = sorted((ds_root / "episodes").glob("*/*_depth.npy"))
    if not files:
        return {"dataset": ds_root.name, "skipped": "no *_depth.npy"}

    changed = 0
    bytes_written = 0
    sample_before = None
    sample_after = None
    # Sample medians from the first file only (mmap) so large datasets stay fast.
    first = np.load(files[0], mmap_mode="r")
    valid = first[(first > 0) & (first < 20000)]
    if valid.size:
        sample_before = float(np.median(valid))
        sample_after = float(np.median(np.clip(valid.astype(np.float32) * scale, 0, 65535)))
    if dry_run:
        return {
            "dataset": ds_root.name,
            "files": len(files),
            "dry_run": True,
            "scale": scale,
            "median_mm_before": None if sample_before is None else round(sample_before, 1),
            "median_mm_after": None if sample_after is None else round(sample_after, 1),
            "bytes": 0,
        }
    for path in files:
        z = np.load(path)
        out = np.clip(z.astype(np.float32) * scale, 0, 65535).astype(np.uint16)
        np.save(path, out)
        changed += 1
        bytes_written += path.stat().st_size

    if not dry_run:
        meta[META_KEY] = float(scale)
        _save_meta(meta_path, meta)

    return {
        "dataset": ds_root.name,
        "files": changed,
        "dry_run": dry_run,
        "scale": scale,
        "median_mm_before": None if sample_before is None else round(sample_before, 1),
        "median_mm_after": None if sample_after is None else round(sample_after, 1),
        "bytes": bytes_written,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset",
        action="append",
        default=[],
        help="Dataset folder name under data/datasets (repeatable). Default: all with use_depth.",
    )
    p.add_argument("--scale", type=float, default=0.1, help="Multiply depth by this (default 0.1)")
    p.add_argument("--dry-run", action="store_true", help="Report only; do not write")
    p.add_argument(
        "--datasets-root",
        type=Path,
        default=ROOT / "data" / "datasets",
        help="Datasets root",
    )
    args = p.parse_args()
    root: Path = args.datasets_root
    if args.dataset:
        names = args.dataset
    else:
        names = sorted(
            d.name
            for d in root.iterdir()
            if d.is_dir() and (d / "meta.json").is_file()
        )

    print(f"scale={args.scale}  dry_run={args.dry_run}  root={root}")
    for name in names:
        ds = root / name
        if not ds.is_dir():
            print(f"MISSING {name}")
            continue
        # Follow symlink targets (e.g. so101_d405_demo).
        info = fix_dataset(ds.resolve(), scale=float(args.scale), dry_run=bool(args.dry_run))
        print(json.dumps(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
