"""Stack a teleop dataset and a DAgger correction dataset into one training root."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, replace
from pathlib import Path

from so101.dataset.reader import SO101Dataset, episode_dir
from so101.dataset.schema import DatasetMeta


@dataclass(frozen=True)
class CombineResult:
    root: Path
    n_base: int
    n_corrections: int
    correction_indices: tuple[int, ...]

    @property
    def episode_count(self) -> int:
        return self.n_base + self.n_corrections


def _same_layout(a: DatasetMeta, b: DatasetMeta) -> None:
    if a.names() != b.names():
        raise ValueError(f"Camera mismatch: base {list(a.names())} vs corrections {list(b.names())}")
    if (a.camera_width, a.camera_height, a.fps) != (b.camera_width, b.camera_height, b.fps):
        raise ValueError("fps or image size differs between base and corrections")
    if bool(a.use_depth) != bool(b.use_depth):
        raise ValueError(f"use_depth base={a.use_depth} corrections={b.use_depth}")
    if list(a.joint_names) != list(b.joint_names):
        raise ValueError("joint_names differ between base and corrections")


def combine_datasets(base: Path, corrections: Path, dest: Path) -> CombineResult:
    """Copy base episodes, then correction episodes. Rewrites episode indices.

    Correction episodes are marked source=dagger so training can force them
    into the train split. dest is replaced.
    """
    base_ds = SO101Dataset(base)
    corr_ds = SO101Dataset(corrections)
    _same_layout(base_ds.meta, corr_ds.meta)
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    out = SO101Dataset.create(
        dest,
        replace(base_ds.meta, name=dest.name, episode_count=0),
    )
    mapping: list[dict[str, int | str]] = []
    index = 0

    def _copy(src_ds: SO101Dataset, kind: str, n: int) -> None:
        nonlocal index
        for src_i in range(n):
            src = episode_dir(src_ds.root, src_i)
            dst = episode_dir(out.root, index)
            shutil.copytree(src, dst)
            raw = json.loads((dst / "episode.json").read_text())
            raw["index"] = index
            if kind == "dagger":
                raw["source"] = "dagger"
                raw["intervention"] = True
            (dst / "episode.json").write_text(json.dumps(raw, indent=2) + "\n")
            mapping.append({"index": index, "from": kind, "source_index": src_i})
            index += 1

    _copy(base_ds, "base", base_ds.meta.episode_count)
    n_base = index
    _copy(corr_ds, "dagger", corr_ds.meta.episode_count)
    n_corr = index - n_base
    out.meta = replace(out.meta, episode_count=index)
    out.save_meta()
    correction_indices = tuple(range(n_base, index))
    (dest / "combine.json").write_text(
        json.dumps(
            {
                "base": str(Path(base).resolve()),
                "corrections": str(Path(corrections).resolve()),
                "n_base": n_base,
                "n_corrections": n_corr,
                "correction_indices": list(correction_indices),
                "episodes": mapping,
            },
            indent=2,
        )
        + "\n"
    )
    return CombineResult(
        root=dest,
        n_base=n_base,
        n_corrections=n_corr,
        correction_indices=correction_indices,
    )


@dataclass(frozen=True)
class MergeResult:
    root: Path
    n_a: int
    n_b: int
    sources: tuple[str, str]

    @property
    def episode_count(self) -> int:
        return self.n_a + self.n_b


def merge_demo_datasets(a: Path, b: Path, dest: Path) -> MergeResult:
    """Stack two demo datasets end-to-end. Preserves episode source/tags.

    Unlike ``combine_datasets``, does not rewrite the second corpus as dagger.
    ``dest`` is replaced.
    """
    a_ds = SO101Dataset(a)
    b_ds = SO101Dataset(b)
    _same_layout(a_ds.meta, b_ds.meta)
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    out = SO101Dataset.create(
        dest,
        replace(a_ds.meta, name=dest.name, episode_count=0),
    )
    mapping: list[dict[str, int | str]] = []
    index = 0

    def _copy(src_ds: SO101Dataset, label: str, n: int) -> None:
        nonlocal index
        for src_i in range(n):
            src = episode_dir(src_ds.root, src_i)
            dst = episode_dir(out.root, index)
            shutil.copytree(src, dst)
            raw = json.loads((dst / "episode.json").read_text())
            raw["index"] = index
            (dst / "episode.json").write_text(json.dumps(raw, indent=2) + "\n")
            mapping.append({"index": index, "from": label, "source_index": src_i})
            index += 1

    _copy(a_ds, "a", a_ds.meta.episode_count)
    n_a = index
    _copy(b_ds, "b", b_ds.meta.episode_count)
    n_b = index - n_a
    out.meta = replace(out.meta, episode_count=index)
    out.save_meta()
    (dest / "merge.json").write_text(
        json.dumps(
            {
                "a": str(Path(a).resolve()),
                "b": str(Path(b).resolve()),
                "n_a": n_a,
                "n_b": n_b,
                "episodes": mapping,
            },
            indent=2,
        )
        + "\n"
    )
    return MergeResult(
        root=dest,
        n_a=n_a,
        n_b=n_b,
        sources=(str(Path(a).resolve()), str(Path(b).resolve())),
    )


def mix_datasets(sources: list[Path], dest: Path) -> Path:
    """Concatenate multiple task datasets into one training root, preserving per-episode tasks.

    Unlike ``combine_datasets`` (which tags the second dataset as ``source="dagger"``),
    this keeps each episode's original ``source`` and ``task`` so SmolVLA can be
    fine-tuned on a mix of primary grasp demos and clearing/push-aside demos.
    """
    if not sources:
        raise ValueError("sources must contain at least one dataset path")
    datasets = [SO101Dataset(Path(s)) for s in sources]
    ref_meta = datasets[0].meta
    for ds in datasets[1:]:
        _same_layout(ref_meta, ds.meta)

    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    out = SO101Dataset.create(
        dest,
        replace(ref_meta, name=dest.name, episode_count=0),
    )
    index = 0
    for ds in datasets:
        for src_i in range(ds.meta.episode_count):
            src = episode_dir(ds.root, src_i)
            dst = episode_dir(out.root, index)
            shutil.copytree(src, dst)
            raw = json.loads((dst / "episode.json").read_text())
            raw["index"] = index
            if not raw.get("task"):
                raw["task"] = ds.meta.task
            (dst / "episode.json").write_text(json.dumps(raw, indent=2) + "\n")
            index += 1
    out.meta = replace(out.meta, episode_count=index)
    out.save_meta()
    return dest

