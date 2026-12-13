"""Provenance tags stamped by record / dagger / eval / replay-capture scripts."""

from __future__ import annotations


def _policy_framework_tags(policy: str, policy_base: str = "") -> list[str]:
    kind = (policy or "").strip().lower() or "unknown"
    base = (policy_base or "").strip().lower()
    tags = [f"policy_{kind}"]
    if kind == "hybrid" and base:
        tags.append(f"framework_{base}")
    else:
        tags.append(f"framework_{kind}")
    return tags


def collection_tags(condition: str = "", *, sim: bool = False) -> list[str]:
    if sim:
        tags = [
            "success_collection",
            "method_sim_teleop",
            "framework_so101",
            "gripper_pinc_mujoco",
        ]
    else:
        tags = ["success_collection", "method_teleop", "framework_so101"]
    cond = (condition or "").strip()
    if cond:
        # Match eval episode tag style: condition=clip=left
        if not cond.startswith("condition="):
            cond = f"condition={cond}"
        tags.append(cond)
    return tags


def dagger_tags(policy: str, policy_base: str = "") -> list[str]:
    return [
        "method_dagger",
        "intervention",
        "framework_so101",
        *_policy_framework_tags(policy, policy_base),
    ]


def pseudo_dagger_tags(policy: str = "act") -> list[str]:
    return [
        "method_pseudo_dagger",
        "intervention",
        "framework_so101",
        "expert_depth_servo",
        *_policy_framework_tags(policy, ""),
    ]


def eval_tags(policy: str, policy_base: str = "") -> list[str]:
    return [
        "success_eval",
        "framework_so101",
        *_policy_framework_tags(policy, policy_base),
    ]


def distill_tags(policy: str = "phase-mix") -> list[str]:
    kind = (policy or "phase-mix").strip().lower().replace("_", "-")
    return [
        "method_distill",
        "framework_so101",
        f"teacher_{kind}",
        *_policy_framework_tags(kind, ""),
    ]


def replay_capture_tags() -> list[str]:
    return ["method_replay_capture", "framework_so101"]


def sim_replay_tags(base: str = "scripted") -> list[str]:
    kind = (base or "scripted").strip().lower() or "scripted"
    return [
        "method_sim_replay",
        "framework_so101",
        f"sim_base_{kind}",
        "open_loop_real",
    ]


def derived_tags(source: str, intervention: bool) -> list[str]:
    """Fallback badges for episodes recorded before tags existed."""
    tags: list[str] = ["framework_so101"]
    src = (source or "teleop").strip().lower()
    if src == "teleop":
        tags.extend(["success_collection", "method_teleop"])
    elif src == "dagger":
        tags.extend(["method_dagger", "intervention"])
    elif src == "pseudo_dagger":
        tags.extend(["method_pseudo_dagger", "intervention", "expert_depth_servo"])
    elif src == "replay_capture":
        tags.append("method_replay_capture")
    elif src == "sim_replay":
        tags.extend(["method_sim_replay", "open_loop_real"])
    elif src == "distill":
        tags.extend(["method_distill", "teacher_phase-mix"])
    else:
        tags.append(f"method_{src}")
    if intervention and "intervention" not in tags:
        tags.append("intervention")
    return tags


def effective_tags(
    tags: list[str] | tuple[str, ...] | None,
    *,
    source: str = "teleop",
    intervention: bool = False,
) -> list[str]:
    if tags:
        return list(dict.fromkeys(str(t) for t in tags if str(t).strip()))
    return derived_tags(source, intervention)
