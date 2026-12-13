"""Kaggle GPU smoke/train for OpenVLA-OFT LoRA on the SO-101 LeRobot dataset.

Attach the uploaded dataset (so101-bag-clip-bowl-lerobot). Internet must be on
so the job can install LeRobot + the OpenVLA-OFT plugin and download
openvla/openvla-7b.

A T4 has 14.56 GiB. OpenVLA-7B in bfloat16 uses about 14.2 GiB, so LoRA wrapping
runs out of memory. Frozen linear layers are stored in 4-bit, gradient
checkpointing is enabled, and the vision backbone runs on the second T4.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

STEPS = int(os.environ.get("STEPS", "20"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "1"))
PEFT_R = int(os.environ.get("PEFT_R", "16"))
SAVE_FREQ = int(os.environ.get("SAVE_FREQ", "10"))
WORK = Path("/kaggle/working")
BASE = WORK / "openvla-7b"
OUT = WORK / "openvla_kaggle"
RUNNER = WORK / "run_openvla_train.py"

RUNNER_SRC = r'''
"""Apply 4-bit storage to frozen OpenVLA linears, then run lerobot-train."""
from __future__ import annotations

import sys

import torch
from torch import nn


SKIP = ("action_head", "proprio_projector", "film")


def quantize_frozen_linears(module: nn.Module, prefix: str = "") -> int:
    import bitsandbytes as bnb

    replaced = 0
    for name, child in list(module.named_children()):
        full = f"{prefix}.{name}" if prefix else name
        if any(part in full for part in SKIP):
            continue
        if isinstance(child, nn.Linear):
            quantized = bnb.nn.Linear4bit(
                child.in_features,
                child.out_features,
                bias=child.bias is not None,
                compute_dtype=torch.float16,
                compress_statistics=True,
                quant_type="nf4",
            )
            weight = child.weight.data.detach().to(torch.float16).contiguous().cpu()
            quantized.weight = bnb.nn.Params4bit(
                weight,
                requires_grad=False,
                quant_type="nf4",
                compress_statistics=True,
            )
            if child.bias is not None:
                quantized.bias = nn.Parameter(child.bias.data.detach().cpu(), requires_grad=False)
            device = child.weight.device
            quantized = quantized.to(device)
            setattr(module, name, quantized)
            replaced += 1
        else:
            replaced += quantize_frozen_linears(child, full)
    return replaced


def enable_memory_savers(model: nn.Module) -> None:
    checked = 0
    for module in model.modules():
        if module.__class__.__name__ == "LlamaModel" and hasattr(module, "gradient_checkpointing_enable"):
            if hasattr(module, "enable_input_require_grads"):
                module.enable_input_require_grads()
            module.gradient_checkpointing_enable()
            if hasattr(module, "config"):
                module.config.use_cache = False
            checked += 1
        if hasattr(module, "set_grad_checkpointing"):
            module.set_grad_checkpointing(True)
            checked += 1
    print(f"enabled gradient checkpointing on {checked} modules", flush=True)


def place_vision_on_second_gpu(model: nn.Module) -> None:
    if torch.cuda.device_count() < 2:
        print("second GPU not visible; vision stays on cuda:0", flush=True)
        return
    vision = None
    for module in model.modules():
        if module.__class__.__name__ == "FusedVisionBackbone":
            vision = module
            break
    if vision is None:
        print("vision backbone not found", flush=True)
        return
    original = vision.forward

    def _vision_to_second_gpu() -> None:
        # Later setup may move the policy back to cuda:0. Place weights and the
        # non-persistent mean/std buffers on the vision GPU at call time.
        vision.to("cuda:1")
        for module in vision.modules():
            if getattr(module, "mean", None) is not None:
                module.mean = module.mean.to("cuda:1")
            if getattr(module, "std", None) is not None:
                module.std = module.std.to("cuda:1")

    def forward(images, condition=None):
        _vision_to_second_gpu()
        images = images.to("cuda:1", non_blocking=True)
        if condition is not None:
            condition = condition.to("cuda:1", non_blocking=True)
        return original(images, condition).to("cuda:0", non_blocking=True)

    _vision_to_second_gpu()

    vision.forward = forward
    print(
        "vision on cuda:1; "
        f"cuda0 {torch.cuda.memory_allocated(0) / 1024**3:.2f} GiB, "
        f"cuda1 {torch.cuda.memory_allocated(1) / 1024**3:.2f} GiB",
        flush=True,
    )


def patch_peft_wrap() -> None:
    from lerobot.policies.pretrained import PreTrainedPolicy

    original = PreTrainedPolicy.wrap_with_peft

    def wrap_with_peft(self, *args, **kwargs):
        print("quantizing frozen linears to 4-bit for T4 memory", flush=True)
        n = quantize_frozen_linears(self)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            alloc = torch.cuda.memory_allocated() / 1024**3
            print(f"quantized {n} linears; cuda allocated {alloc:.2f} GiB", flush=True)
        else:
            print(f"quantized {n} linears", flush=True)
        wrapped = original(self, *args, **kwargs)
        enable_memory_savers(wrapped)
        place_vision_on_second_gpu(wrapped)
        return wrapped

    PreTrainedPolicy.wrap_with_peft = wrap_with_peft


def main() -> None:
    patch_peft_wrap()
    sys.argv = ["lerobot-train", *sys.argv[1:]]
    from lerobot.scripts.lerobot_train import main as train_main

    train_main()


if __name__ == "__main__":
    main()
'''


def run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, env=env)


def find_dataset_root() -> Path:
    hits = list(Path("/kaggle/input").glob("**/meta/info.json"))
    if not hits:
        raise SystemExit("No LeRobot dataset under /kaggle/input (need meta/info.json)")
    return hits[0].parent.parent


def main() -> None:
    print("python", sys.version, flush=True)
    run(["nvidia-smi"])
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1")
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "lerobot[peft,training]==0.6.1",
            "timm>=1.0.0,<1.1.0",
            "transformers>=5.4.0,<5.6.0",
            "bitsandbytes",
        ]
    )
    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "git+https://github.com/tc-huang/lerobot-policy-openvla-oft.git",
        ]
    )
    # Kaggle ships torchao 0.10.0; current PEFT rejects versions at or below 0.16.0.
    # LoRA does not need torchao, and the local env trains without it.
    run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"])

    ds_root = find_dataset_root()
    print("dataset", ds_root, flush=True)

    if not (BASE / "config.json").is_file():
        run(
            [
                sys.executable,
                "-m",
                "lerobot_policy_openvla_oft.convert_checkpoint",
                "--base",
                "--repo-id",
                "openvla/openvla-7b",
                "--output-dir",
                str(BASE),
            ]
        )

    if OUT.exists():
        import shutil

        shutil.rmtree(OUT)

    RUNNER.write_text(RUNNER_SRC)
    train = [
        sys.executable,
        str(RUNNER),
        f"--policy.path={BASE}",
        "--dataset.repo_id=local/so101_bag_clip_bowl",
        f"--dataset.root={ds_root}",
        f"--batch_size={BATCH_SIZE}",
        f"--steps={STEPS}",
        f"--output_dir={OUT}",
        "--job_name=openvla_kaggle",
        "--policy.device=cuda",
        "--policy.push_to_hub=false",
        "--peft.method_type=LORA",
        f"--peft.r={PEFT_R}",
        "--wandb.enable=false",
        "--num_workers=0",
        f"--save_freq={SAVE_FREQ}",
    ]
    run(train, env=os.environ.copy())
    print("done", OUT, flush=True)
    for p in sorted(OUT.rglob("adapter_model.safetensors")):
        print("checkpoint", p, p.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
