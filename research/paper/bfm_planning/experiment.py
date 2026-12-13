#!/usr/bin/env python3
"""Controlled study of planning in a behaviour-foundation latent space.

The environment is a continuous point-mass. A frozen behaviour foundation
model exposes goal-reaching skills: a latent command z is executed as a
closed-loop controller that drives the state toward z and holds there.
New objectives are specified only at test time.

The study measures four quantities that govern whether planning in that
latent space is worth its cost:

1. reward-inference error versus the number of reward samples;
2. return versus planner evaluations, for latent search and action search;
3. return versus latent-sequence length, on a stationary task and on a
   compositional task;
4. return versus model bias, with an open-loop commitment and with
   receding-horizon replanning.

Every number written by this script is produced by the rollouts below.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
TAB = ROOT / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

DT_SPEED = 0.045
HOLD_RADIUS = 0.05
EPISODE = 80
START = np.array([0.12, 0.12])


def clip_state(p):
    return np.clip(p, 0.0, 1.0)


def bfm_step(p, z, speed=DT_SPEED):
    """One closed-loop step of the skill indexed by latent command z."""
    delta = z - p
    dist = np.linalg.norm(delta, axis=-1, keepdims=True)
    direction = delta / np.maximum(dist, 1e-8)
    step = np.minimum(dist, speed)
    move = direction * step
    # Settle once the commanded behaviour has been realised.
    move = np.where(dist < HOLD_RADIUS, 0.15 * delta, move)
    return clip_state(p + move)


def rollout_latent(p0, commands, hold, dynamics_bias=0.0, noise=0.0, rng=None, horizon=EPISODE):
    """Execute a sequence of latent commands. commands: (N, K, 2)."""
    p = np.repeat(np.asarray(p0, dtype=float)[None, :], commands.shape[0], axis=0)
    traj = [p.copy()]
    k = commands.shape[1]
    for i in range(k):
        z = commands[:, i, :]
        for _ in range(hold):
            if len(traj) > horizon:
                break
            p = bfm_step(p, z)
            if dynamics_bias:
                p = clip_state(p + np.array([dynamics_bias, 0.0]))
            if noise and rng is not None:
                p = clip_state(p + rng.normal(0.0, noise, size=p.shape))
            traj.append(p.copy())
        if len(traj) > horizon:
            break
    while len(traj) <= horizon:
        # Hold the last command if the sequence is shorter than the horizon.
        z = commands[:, -1, :]
        p = bfm_step(p, z)
        if dynamics_bias:
            p = clip_state(p + np.array([dynamics_bias, 0.0]))
        traj.append(p.copy())
    return np.stack(traj[: horizon + 1], axis=1)  # (N, T+1, 2)


def rollout_actions(p0, actions, dynamics_bias=0.0):
    """Execute raw velocity commands. actions: (N, T, 2)."""
    p = np.repeat(p0[None, :], actions.shape[0], axis=0)
    traj = [p.copy()]
    for t in range(actions.shape[1]):
        a = actions[:, t, :]
        n = np.linalg.norm(a, axis=-1, keepdims=True)
        a = a * np.minimum(1.0, DT_SPEED / np.maximum(n, 1e-8))
        p = clip_state(p + a)
        if dynamics_bias:
            p = clip_state(p + np.array([dynamics_bias, 0.0]))
        traj.append(p.copy())
    return np.stack(traj, axis=1)


def reward_goal(traj, goal):
    d2 = np.sum((traj - goal) ** 2, axis=-1)
    return np.exp(-d2 / (2 * 0.09**2))


def score_goal(traj, goal):
    return reward_goal(traj, goal).sum(axis=1)


# Waypoint task: a bonus is collected only if A is visited before B is reached.
WA = np.array([0.18, 0.86])
WB = np.array([0.86, 0.84])


def score_waypoint(traj):
    da = np.linalg.norm(traj - WA, axis=-1)
    db = np.linalg.norm(traj - WB, axis=-1)
    near_a = da < 0.10
    near_b = db < 0.10
    visited_a = np.maximum.accumulate(near_a, axis=1)
    # Bonus for the first arrival at A, and for occupying B after A.
    bonus_a = near_a.any(axis=1).astype(float) * 8.0
    # Require A to have been visited on a strictly earlier step.
    prior_a = np.concatenate(
        [np.zeros((traj.shape[0], 1), dtype=bool), visited_a[:, :-1]], axis=1
    )
    bonus_b = (near_b & prior_a).sum(axis=1) * 0.35
    shaping = (-0.15 * da - 0.05 * db).sum(axis=1)
    return bonus_a + bonus_b + shaping


OBS_C = np.array([0.50, 0.48])
OBS_R = 0.16
GOAL_OBS = np.array([0.86, 0.86])


def score_obstacle(traj):
    goal = score_goal(traj, GOAL_OBS)
    inside = np.linalg.norm(traj - OBS_C, axis=-1) < OBS_R
    # The penalty is large enough that a direct transit through the region
    # scores below a detour that still settles on the goal.
    return goal - 4.0 * inside.sum(axis=1)


def infer_latent(goal_or_reward, n, rng, task="goal"):
    """Reward-weighted state average, the sample estimator used by FB inference.

    States are drawn uniformly. The inferred latent is the reward-weighted
    mean of those states, which is the command a goal-reaching foundation
    model can execute. Negative rewards are clipped at zero so the estimator
    follows the positive mass of the objective.
    """
    states = rng.uniform(0.0, 1.0, size=(n, 2))
    if task == "goal":
        r = np.exp(-np.sum((states - goal_or_reward) ** 2, axis=-1) / (2 * 0.09**2))
    elif task == "obstacle":
        r = np.exp(-np.sum((states - GOAL_OBS) ** 2, axis=-1) / (2 * 0.09**2))
        r = r - 4.0 * (np.linalg.norm(states - OBS_C, axis=-1) < OBS_R)
    else:
        # Instantaneous surrogate: prefer A and B, which a constant command
        # cannot visit in order.
        da = np.linalg.norm(states - WA, axis=-1)
        db = np.linalg.norm(states - WB, axis=-1)
        r = np.exp(-da**2 / (2 * 0.10**2)) + np.exp(-db**2 / (2 * 0.10**2))
    w = np.clip(r, 0.0, None)
    if w.sum() < 1e-8:
        return states.mean(axis=0)
    return (w[:, None] * states).sum(axis=0) / w.sum()


def cem_latent(score_fn, knots, hold, budget, rng, p0=START, bias=0.0, pop=32):
    """Cross-entropy search over a sequence of latent commands.

    budget counts scored candidate sequences. Each candidate costs
    knots * hold model transitions, recorded by the caller.
    The first population is drawn uniformly so sparse compositional
    rewards are not missed by a search centred on the workspace middle.
    """
    mean = np.full((knots, 2), 0.5)
    std = np.full((knots, 2), 0.32)
    best = None
    best_score = -1e18
    evaluated = 0
    elite_n = max(4, pop // 4)
    first = True
    while evaluated < budget:
        n = min(pop, budget - evaluated)
        if first:
            samples = rng.uniform(0.0, 1.0, size=(n, knots, 2))
            first = False
        else:
            samples = rng.normal(mean, std, size=(n, knots, 2))
        samples = np.clip(samples, 0.0, 1.0)
        traj = rollout_latent(p0, samples, hold, dynamics_bias=bias)
        scores = score_fn(traj)
        evaluated += n
        order = np.argsort(scores)[::-1]
        elite = samples[order[: min(elite_n, n)]]
        mean = elite.mean(axis=0)
        std = elite.std(axis=0) + 0.03
        if scores[order[0]] > best_score:
            best_score = float(scores[order[0]])
            best = samples[order[0]].copy()
    transitions = evaluated * knots * hold
    return best, best_score, evaluated, transitions


def cem_actions(score_fn, budget, rng, p0=START, pop=24, horizon=EPISODE):
    mean = np.zeros((horizon, 2))
    std = np.full((horizon, 2), 0.03)
    best = None
    best_score = -1e18
    evaluated = 0
    elite_n = max(3, pop // 4)
    while evaluated < budget:
        n = min(pop, budget - evaluated)
        samples = rng.normal(mean, std, size=(n, horizon, 2))
        traj = rollout_actions(p0, samples)
        scores = score_fn(traj)
        evaluated += n
        order = np.argsort(scores)[::-1]
        elite = samples[order[: min(elite_n, n)]]
        mean = elite.mean(axis=0)
        std = elite.std(axis=0) + 0.002
        if scores[order[0]] > best_score:
            best_score = float(scores[order[0]])
            best = samples[order[0]].copy()
    transitions = evaluated * horizon
    return best, best_score, evaluated, transitions


def execute_latent_plan(commands, hold, score_fn):
    traj = rollout_latent(START, commands[None, ...], hold)
    return float(score_fn(traj)[0]), traj[0]


def execute_action_plan(actions, score_fn):
    traj = rollout_actions(START, actions[None, ...])
    return float(score_fn(traj)[0]), traj[0]


def replan_latent(score_fn, knots, hold, budget_each, rng, bias, commit):
    """Receding-horizon latent CEM. Replans from the true state."""
    p = START.copy()
    traj = [p.copy()]
    steps = 0
    transitions = 0
    while steps < EPISODE:
        def shifted(score, origin):
            def wrapped(batch_traj):
                return score(batch_traj)
            return wrapped

        # Plan from the current true state by temporarily starting rollouts there.
        remaining = EPISODE - steps
        mean_plan, _, _, used = cem_latent_from(
            score_fn, knots, hold, budget_each, rng, p, bias, horizon=remaining
        )
        transitions += used
        # Execute only the first `commit` steps of the plan on the true dynamics.
        cmd = mean_plan
        local = rollout_latent(p, cmd[None, ...], hold, horizon=remaining)[0]
        take = min(commit, EPISODE - steps, local.shape[0] - 1)
        for i in range(1, take + 1):
            p = local[i]
            traj.append(p.copy())
        steps += take
        if take == 0:
            break
    while len(traj) <= EPISODE:
        traj.append(traj[-1].copy())
    arr = np.stack(traj[: EPISODE + 1], axis=0)[None, ...]
    return float(score_fn(arr)[0]), transitions


def cem_latent_from(score_fn, knots, hold, budget, rng, p0, bias, horizon=EPISODE):
    mean = np.full((knots, 2), 0.5)
    std = np.full((knots, 2), 0.32)
    best = None
    best_score = -1e18
    evaluated = 0
    pop = 32
    elite_n = 8
    first = True
    while evaluated < budget:
        n = min(pop, budget - evaluated)
        if first:
            samples = rng.uniform(0.0, 1.0, size=(n, knots, 2))
            first = False
        else:
            samples = rng.normal(mean, std, size=(n, knots, 2))
        samples = np.clip(samples, 0.0, 1.0)
        traj = rollout_latent(p0, samples, hold, dynamics_bias=bias, horizon=horizon)
        scores = score_fn(traj)
        evaluated += n
        order = np.argsort(scores)[::-1]
        elite = samples[order[: min(elite_n, n)]]
        mean = elite.mean(axis=0)
        std = elite.std(axis=0) + 0.03
        if scores[order[0]] > best_score:
            best_score = float(scores[order[0]])
            best = samples[order[0]].copy()
    return best, best_score, evaluated, evaluated * knots * hold


def mean_se(xs):
    a = np.asarray(xs, dtype=float)
    return float(a.mean()), float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0


def study_inference(rng):
    goal = np.array([0.82, 0.78])
    ns = [4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096]
    rows = []
    for n in ns:
        errs = []
        rets = []
        for _ in range(48):
            z = infer_latent(goal, n, rng, task="goal")
            errs.append(float(np.linalg.norm(z - goal)))
            cmd = z[None, None, :]
            traj = rollout_latent(START, cmd, EPISODE)
            rets.append(float(score_goal(traj, goal)[0]))
        em, es = mean_se(errs)
        rm, rs = mean_se(rets)
        rows.append({"n": n, "error_mean": em, "error_se": es, "return_mean": rm, "return_se": rs})
    # Reference: execute the true goal as the latent command.
    traj = rollout_latent(START, goal[None, None, :], EPISODE)
    oracle = float(score_goal(traj, goal)[0])
    return {"rows": rows, "oracle_return": oracle, "goal": goal.tolist()}


def study_budget(rng):
    goal = np.array([0.82, 0.78])
    budgets = [24, 48, 96, 192, 384]
    hold = 20
    knots = 1
    out = {"budgets": budgets, "latent": [], "action": [], "zero_shot": None}
    zs = []
    for seed in range(16):
        local = np.random.default_rng(1000 + seed)
        z = infer_latent(goal, 256, local, task="goal")
        traj = rollout_latent(START, z[None, None, :], EPISODE)
        zs.append(float(score_goal(traj, goal)[0]))
    out["zero_shot"] = {"return_mean": mean_se(zs)[0], "return_se": mean_se(zs)[1]}

    for budget in budgets:
        lat_r, lat_t, lat_c = [], [], []
        act_r, act_t, act_c = [], [], []
        for seed in range(12):
            local = np.random.default_rng(2000 + 17 * seed + budget)
            t0 = time.perf_counter()
            plan, _, _, trans = cem_latent(
                lambda tr: score_goal(tr, goal), knots, hold, budget, local
            )
            lat_t.append(time.perf_counter() - t0)
            ret, _ = execute_latent_plan(plan, hold, lambda tr: score_goal(tr, goal))
            lat_r.append(ret)
            lat_c.append(trans)

            local = np.random.default_rng(3000 + 17 * seed + budget)
            t0 = time.perf_counter()
            plan, _, _, trans = cem_actions(lambda tr: score_goal(tr, goal), budget, local)
            act_t.append(time.perf_counter() - t0)
            ret, _ = execute_action_plan(plan, lambda tr: score_goal(tr, goal))
            act_r.append(ret)
            act_c.append(trans)
        out["latent"].append(
            {
                "budget": budget,
                "return_mean": mean_se(lat_r)[0],
                "return_se": mean_se(lat_r)[1],
                "transitions_mean": float(np.mean(lat_c)),
                "seconds_mean": float(np.mean(lat_t)),
            }
        )
        out["action"].append(
            {
                "budget": budget,
                "return_mean": mean_se(act_r)[0],
                "return_se": mean_se(act_r)[1],
                "transitions_mean": float(np.mean(act_c)),
                "seconds_mean": float(np.mean(act_t)),
            }
        )
    return out


def study_knots(rng):
    goal = np.array([0.82, 0.78])
    knot_list = [1, 2, 3, 4, 6]
    budget = 512
    out = {"knots": knot_list, "goal": [], "waypoint": [], "obstacle": []}
    tasks = {
        "goal": (lambda tr: score_goal(tr, goal), lambda tr: score_goal(tr, goal)),
        "waypoint": (score_waypoint, score_waypoint),
        "obstacle": (score_obstacle, score_obstacle),
    }
    for name, (score_fn, _) in tasks.items():
        for knots in knot_list:
            # One command is held for the whole episode. A sequence holds each
            # command long enough for the skill to arrive (about 24 steps across
            # the workspace) so later commands are not issued mid-motion.
            hold = EPISODE if knots == 1 else 24
            rets = []
            costs = []
            for seed in range(12):
                local = np.random.default_rng(4000 + 31 * seed + 7 * knots + len(name))
                plan, _, _, trans = cem_latent(score_fn, knots, hold, budget, local)
                ret, _ = execute_latent_plan(plan, hold, score_fn)
                rets.append(ret)
                costs.append(trans)
            row = {
                "knots": knots,
                "hold": hold,
                "return_mean": mean_se(rets)[0],
                "return_se": mean_se(rets)[1],
                "transitions_mean": float(np.mean(costs)),
            }
            if name == "waypoint":
                row["recovered_fraction"] = float(np.mean(np.asarray(rets) > 12.0))
            out[name].append(row)
            continue
            out[name].append(
                {
                    "knots": knots,
                    "hold": hold,
                    "return_mean": mean_se(rets)[0],
                    "return_se": mean_se(rets)[1],
                    "transitions_mean": float(np.mean(costs)),
                }
            )
    # Constant-latent and zero-shot references on each task.
    refs = {}
    for name, score_fn, task, target in (
        ("goal", lambda tr: score_goal(tr, goal), "goal", goal),
        ("waypoint", score_waypoint, "waypoint", None),
        ("obstacle", score_obstacle, "obstacle", None),
    ):
        zs = []
        for seed in range(16):
            local = np.random.default_rng(5000 + seed)
            z = infer_latent(target if target is not None else goal, 512, local, task=task)
            traj = rollout_latent(START, z[None, None, :], EPISODE)
            zs.append(float(score_fn(traj)[0]))
        refs[name] = {"return_mean": mean_se(zs)[0], "return_se": mean_se(zs)[1]}
    out["zero_shot"] = refs
    return out


def study_model_error(rng):
    biases = [0.0, 0.004, 0.008, 0.012, 0.016]
    knots = 2
    hold = 24
    budget = 512
    out = {"biases": biases, "open_loop": [], "replan": []}
    for bias in biases:
        open_r, open_c = [], []
        rep_r, rep_c = [], []
        for seed in range(10):
            local = np.random.default_rng(6000 + seed + int(bias * 10000))
            plan, _, _, trans = cem_latent(
                score_obstacle, knots, hold, budget, local, bias=bias
            )
            # Execute the chosen plan on the unbiased environment.
            ret, _ = execute_latent_plan(plan, hold, score_obstacle)
            open_r.append(ret)
            open_c.append(trans)

            local = np.random.default_rng(7000 + seed + int(bias * 10000))
            ret, trans = replan_latent(
                score_obstacle, knots, hold, budget_each=128, rng=local, bias=bias, commit=hold
            )
            rep_r.append(ret)
            rep_c.append(trans)
        out["open_loop"].append(
            {
                "bias": bias,
                "return_mean": mean_se(open_r)[0],
                "return_se": mean_se(open_r)[1],
                "transitions_mean": float(np.mean(open_c)),
            }
        )
        out["replan"].append(
            {
                "bias": bias,
                "return_mean": mean_se(rep_r)[0],
                "return_se": mean_se(rep_r)[1],
                "transitions_mean": float(np.mean(rep_c)),
            }
        )
    return out


def study_trajectories(rng):
    """One representative trajectory per method on the obstacle task, for the figure."""
    goal_plan, _, _, _ = cem_latent(score_obstacle, 3, 24, 512, np.random.default_rng(11))
    _, lat_traj = execute_latent_plan(goal_plan, 24, score_obstacle)
    z = infer_latent(None, 512, np.random.default_rng(12), task="obstacle")
    zs_traj = rollout_latent(START, z[None, None, :], EPISODE)[0]
    actions, _, _, _ = cem_actions(score_obstacle, 192, np.random.default_rng(13))
    _, act_traj = execute_action_plan(actions, score_obstacle)
    return {
        "latent": lat_traj.tolist(),
        "zero_shot": zs_traj.tolist(),
        "action": act_traj.tolist(),
        "latent_commands": goal_plan.tolist(),
        "zero_shot_command": z.tolist(),
    }


def main():
    t0 = time.perf_counter()
    rng = np.random.default_rng(0)
    results = {
        "inference": study_inference(rng),
        "budget": study_budget(rng),
        "knots": study_knots(rng),
        "model_error": study_model_error(rng),
        "trajectories": study_trajectories(rng),
    }
    results["wall_seconds"] = time.perf_counter() - t0
    path = TAB / "results.json"
    path.write_text(json.dumps(results, indent=2))
    print(json.dumps({k: results[k] for k in ("wall_seconds",)}, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
