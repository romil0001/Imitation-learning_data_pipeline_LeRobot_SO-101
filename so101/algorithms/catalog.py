"""Built-in setup routines and learned policies, in lab order."""

from __future__ import annotations

from so101.algorithms.loaders import (
    load_act,
    load_center_depth,
    load_depth_only,
    load_gemini_smolvla,
    load_hybrid,
    load_openvla,
    load_phase_mix,
    load_residual_rl,
    load_smolvla,
    train_act,
)
from so101.algorithms.registry import Algorithm


def builtin_algorithms() -> list[Algorithm]:
    setup = [
        Algorithm(
            name="find-port",
            family="setup",
            summary="Find the follower and leader USB serial ports and write config/ports.env.",
            run="bash scripts/01_find_port.sh",
            module="scripts/01_find_port.sh",
        ),
        Algorithm(
            name="setup-motors-follower",
            family="setup",
            summary="Assign follower motor IDs 1–6 (shoulder_pan through gripper). Power only the follower.",
            run="bash scripts/02_setup_motors_follower.sh",
            module="scripts/02_setup_motors_follower.sh",
        ),
        Algorithm(
            name="setup-motors-leader",
            family="setup",
            summary="Assign leader motor IDs 7–12. Power only the leader.",
            run="bash scripts/03_setup_motors_leader.sh",
            module="scripts/03_setup_motors_leader.sh",
        ),
        Algorithm(
            name="calibrate-follower",
            family="setup",
            summary="Record follower joint ranges. One arm powered, 12V STS3215 only.",
            run="bash scripts/04_calibrate_follower.sh",
            module="scripts/04_calibrate_follower.sh",
        ),
        Algorithm(
            name="calibrate-leader",
            family="setup",
            summary="Record leader joint ranges. One arm powered, 12V STS3215 only.",
            run="bash scripts/05_calibrate_leader.sh",
            module="scripts/05_calibrate_leader.sh",
        ),
        Algorithm(
            name="find-cameras",
            family="setup",
            summary="List cameras so config/camera.env can point at the Omen ZMQ stream.",
            run="bash scripts/07_find_cameras.sh",
            module="scripts/07_find_cameras.sh",
        ),
        Algorithm(
            name="omen-publish",
            family="setup",
            summary="Stream wrist RGB, wrist depth, and overhead JPEG from the Windows sensing PC.",
            run="python omen/publish_d405.py  (setup: omen\\\\setup_omen.bat; check: --self-check)",
            module="omen/publish_d405.py",
        ),
        Algorithm(
            name="link-check",
            family="setup",
            summary="From the Mac, prove wrist RGB, overhead RGB, and wrist depth are arriving over ZMQ.",
            run="python -m so101 link-check   # or bash scripts/16_test_link.sh",
            module="so101.link_check",
        ),
        Algorithm(
            name="teleoperate",
            family="setup",
            summary="Leader drives the follower live, with no dataset logging.",
            run="bash scripts/06_teleoperate.sh",
            module="scripts/06_teleoperate.sh",
        ),
        Algorithm(
            name="record",
            family="setup",
            summary="Log leader actions, follower state, and cameras into data/datasets/<name>/.",
            run="python -m so101 record",
            module="so101.record",
        ),
        Algorithm(
            name="qa",
            family="setup",
            summary=(
                "Idle-trim + grasp/release/home QA; writes data/datasets/<name>_trimmed/ "
                "(excludes distill/pseudo_dagger by default)."
            ),
            run="bash scripts/27_qa_trim.sh",
            module="so101.dataset.quality",
        ),
        Algorithm(
            name="dagger",
            family="setup",
            summary=(
                "Human-gated DAgger: policy drives until p; leader syncs to follower; "
                "c records only correction frames."
            ),
            run="bash scripts/18_dagger.sh",
            module="so101.dagger",
        ),
        Algorithm(
            name="pseudo-dagger",
            family="setup",
            summary=(
                "Depth pseudo-DAgger: wrist-depth blob servo auto-corrects approach "
                "(no leader) and logs frames for fine-tune."
            ),
            run="bash scripts/22_pseudo_dagger.sh",
            module="so101.pseudo_dagger",
        ),
        Algorithm(
            name="replay",
            family="setup",
            summary="Play one episode's action.npy open-loop on the follower.",
            run="python -m so101 replay",
            module="so101.replay",
        ),
        Algorithm(
            name="home",
            family="setup",
            summary="Move the follower in joint space to the mean demonstration start pose.",
            run="Called by eval before a rollout (so101.home.interpolate_to_qpos).",
            module="so101.home",
        ),
        Algorithm(
            name="depth-grasp",
            family="setup",
            summary="Near contact, override vertical joints from wrist depth (mm) and close the gripper.",
            run=(
                "Tuned in config/hybrid_grasp.yaml. Via hybrid / phase-mix, or alone:\n"
                "python -m so101 eval --policy depth-only --grasp-config config/hybrid_grasp.yaml"
            ),
            module="so101.depth_grasp",
        ),
        Algorithm(
            name="hybrid",
            family="setup",
            summary="ML policy for approach and place; depth-grasp takes the contact phase.",
            run=(
                "python -m so101 eval --policy hybrid --policy-base act "
                "--grasp-config config/hybrid_grasp.yaml"
            ),
            module="so101.hybrid_policy",
            load=load_hybrid,
        ),
        Algorithm(
            name="gemini-hl",
            family="setup",
            summary="Gemini VLM overhead chaining (clear occluder -> grasp target) driving a VLA policy.",
            run=(
                "python -m so101 eval --policy gemini-hl "
                '--task "pick up the keys and put them in the bowl"'
            ),
            module="so101.gemini_hl_policy",
            load=load_gemini_smolvla,
        ),
        Algorithm(
            name="protocol",
            family="setup",
            summary="Repeat independent trials per scene condition and record binary y/n success.",
            run="python -m so101 eval --protocol config/eval/bag_clip_in_bowl.yaml",
            module="so101.eval_protocol",
        ),
        Algorithm(
            name="convert",
            family="setup",
            summary="Export demonstrations to LeRobot format (RGB only) for SmolVLA fine-tuning.",
            run="python -m so101 convert",
            module="so101.convert_lerobot",
        ),
    ]
    ml = [
        Algorithm(
            name="act",
            family="ml",
            summary=(
                "Action Chunking Transformer, PyTorch ResNet18, chunks of 100. "
                "Uses wrist depth when the dataset has it. Supports HG-DAgger fine-tune "
                "via --corrections / --init-checkpoint."
            ),
            run=(
                "train: python -m so101 train --algo act\n"
                "dagger: bash scripts/18_dagger.sh && bash scripts/19_train_dagger.sh\n"
                "eval:  python -m so101 eval --policy act"
            ),
            module="so101.models.act",
            load=load_act,
            train=train_act,
        ),
        Algorithm(
            name="act-jax",
            family="ml",
            summary="Same ACT objective with a Flax tiny vision backbone. The checkpoint config selects this backend at eval.",
            run=(
                "train: python -m so101 train --algo act-jax\n"
                "eval:  python -m so101 eval --policy act"
            ),
            module="so101.models.act_jax",
            load=load_act,
            train=train_act,
        ),
        Algorithm(
            name="smolvla",
            family="ml",
            summary="Language-conditioned vision-language-action policy. Wrist depth is not a model input.",
            run=(
                "train: bash scripts/13_convert_lerobot.sh && bash scripts/14_train_smolvla.sh\n"
                'eval:  python -m so101 eval --policy smolvla --task "Place bag clip in bowl"'
            ),
            module="so101.models.smolvla_wrap",
            load=load_smolvla,
            train=None,
        ),
        Algorithm(
            name="openvla",
            family="ml",
            summary=(
                "OpenVLA-OFT (LeRobot plugin) language-conditioned VLA. "
                "Fine-tune is CUDA-only; wrist depth is not a model input."
            ),
            run=(
                "train: bash scripts/13_convert_lerobot.sh && bash scripts/14_train_openvla.sh  # CUDA required\n"
                'eval:  python -m so101 eval --policy openvla --task "Place bag clip in bowl"'
            ),
            module="so101.models.openvla_wrap",
            load=load_openvla,
            train=None,
        ),
        Algorithm(
            name="depth-only",
            family="ml",
            summary=(
                "Wrist-depth blob tracking only (no RGB ACT): pan to center, "
                "servo to target_mm, stall-close. Place the wrist over the object first."
            ),
            run=(
                "eval:  python -m so101 eval --policy depth-only "
                "--grasp-config config/hybrid_grasp.yaml --duration 60 -y"
            ),
            module="so101.depth_grasp",
            load=load_depth_only,
            train=None,
        ),
        Algorithm(
            name="center-depth",
            family="ml",
            summary=(
                "ACT approach + center-first depth grasp: keep wrist blob mid-frame, "
                "then depth servo, then close only when centered."
            ),
            run=(
                "eval:  YES=1 INTERACTIVE=0 POLICY=center-depth POLICY_BASE=act "
                "GRASP_CONFIG=$PWD/config/center_depth_grasp.yaml "
                "CONTROL_MODE=act25 bash scripts/11_eval_act.sh"
            ),
            module="so101.depth_grasp",
            load=load_center_depth,
            train=None,
        ),
        Algorithm(
            name="residual-rl",
            family="ml",
            summary=(
                "ACT base + residual SAC with dense wrist-depth rewards "
                "(center blob, approach target depth, grasp bonus)."
            ),
            run=(
                "train: bash scripts/24_residual_rl.sh\n"
                "eval:  python -m so101 eval --policy residual-rl "
                "--residual-checkpoint outputs/train/residual_rl_act"
            ),
            module="so101.rl",
            load=load_residual_rl,
            train=None,
        ),
        Algorithm(
            name="phase-mix",
            family="ml",
            summary=(
                "Depth-gated mix: far=ACT, mid=ACT+residual SAC, near=depth-grasp. "
                "SAC learns only in the mid band."
            ),
            run=(
                "train: bash scripts/24_residual_rl.sh\n"
                "eval:  python -m so101 eval --policy phase-mix "
                "--residual-checkpoint outputs/train/phase_mix_act "
                "--grasp-config config/hybrid_grasp.yaml\n"
                "distill: bash scripts/26_distill_phase_mix.sh  "
                "# then TRAIN=1 … to BC one ACT on teacher rollouts"
            ),
            module="so101.rl.phase_mix_policy",
            load=load_phase_mix,
            train=None,
        ),
    ]
    return setup + ml
