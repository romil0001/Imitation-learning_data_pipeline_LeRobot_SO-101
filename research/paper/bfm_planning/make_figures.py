#!/usr/bin/env python3
"""Figures and LaTeX tables from the controlled BFM planning study."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
TAB = ROOT / "tables"
FIG.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "figure.dpi": 140,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def load():
    return json.loads((TAB / "results.json").read_text())


def errbar(ax, x, rows, key="return_mean", se="return_se", **kwargs):
    y = [r[key] for r in rows]
    e = [r[se] for r in rows]
    ax.errorbar(x, y, yerr=e, capsize=2, **kwargs)
    return y


def fig_inference(res):
    rows = res["inference"]["rows"]
    n = [r["n"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7))
    axes[0].errorbar(
        n,
        [r["error_mean"] for r in rows],
        yerr=[r["error_se"] for r in rows],
        marker="o",
        color="#1f4e79",
        capsize=2,
    )
    axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel("Reward samples n")
    axes[0].set_ylabel("Latent error")
    axes[0].set_title("Inference error falls with sample size")
    axes[1].errorbar(
        n,
        [r["return_mean"] for r in rows],
        yerr=[r["return_se"] for r in rows],
        marker="o",
        color="#1f4e79",
        capsize=2,
        label="Zero-shot command",
    )
    axes[1].axhline(
        res["inference"]["oracle_return"],
        color="#8a4b08",
        linestyle="--",
        label="Command the true goal",
    )
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel("Reward samples n")
    axes[1].set_ylabel("Episode return")
    axes[1].set_title("Return on the stationary goal task")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "inference.pdf")
    fig.savefig(FIG / "inference.png")
    plt.close(fig)


def fig_budget(res):
    b = res["budget"]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    errbar(
        ax,
        b["budgets"],
        b["latent"],
        marker="o",
        color="#1f4e79",
        label="Latent CEM",
    )
    errbar(
        ax,
        b["budgets"],
        b["action"],
        marker="s",
        color="#8a4b08",
        label="Action CEM",
    )
    ax.axhline(
        b["zero_shot"]["return_mean"],
        color="#3d6b4f",
        linestyle="--",
        label="Zero-shot, 256 samples",
    )
    ax.set_xlabel("Scored candidate sequences")
    ax.set_ylabel("Episode return")
    ax.set_title("Stationary goal: return versus search budget")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "budget.pdf")
    fig.savefig(FIG / "budget.png")
    plt.close(fig)


def fig_knots(res):
    k = res["knots"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharex=True)
    titles = {
        "goal": "Stationary goal",
        "waypoint": "Ordered waypoints",
        "obstacle": "Penalised region",
    }
    for ax, name in zip(axes, ("goal", "waypoint", "obstacle")):
        errbar(
            ax,
            k["knots"],
            k[name],
            marker="o",
            color="#1f4e79",
            label="Latent sequence search",
        )
        ax.axhline(
            k["zero_shot"][name]["return_mean"],
            color="#3d6b4f",
            linestyle="--",
            label="Zero-shot command",
        )
        ax.set_title(titles[name])
        ax.set_xlabel("Latent commands in the plan")
        ax.set_xticks(k["knots"])
    axes[0].set_ylabel("Episode return")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / "knots.pdf")
    fig.savefig(FIG / "knots.png")
    plt.close(fig)


def fig_model(res):
    m = res["model_error"]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    errbar(
        ax,
        m["biases"],
        m["open_loop"],
        marker="o",
        color="#1f4e79",
        label="Open-loop latent plan",
    )
    errbar(
        ax,
        m["biases"],
        m["replan"],
        marker="s",
        color="#8a4b08",
        label="Replan after each skill",
    )
    ax.set_xlabel("Planner model bias (position units per step)")
    ax.set_ylabel("Episode return")
    ax.set_title("Penalised region: return versus model bias")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "model_error.pdf")
    fig.savefig(FIG / "model_error.png")
    plt.close(fig)


def fig_traj(res):
    tr = res["trajectories"]
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    circle = plt.Circle((0.50, 0.48), 0.16, color="#c47b7b", alpha=0.35, label="Penalised region")
    ax.add_patch(circle)
    for key, color, label in (
        ("zero_shot", "#3d6b4f", "Zero-shot"),
        ("latent", "#1f4e79", "Latent sequence"),
        ("action", "#8a4b08", "Action search"),
    ):
        xy = np.asarray(tr[key])
        ax.plot(xy[:, 0], xy[:, 1], color=color, label=label, linewidth=1.6)
        ax.scatter(xy[0, 0], xy[0, 1], color=color, s=12)
    ax.scatter([0.86], [0.86], marker="*", s=70, color="#222222", label="Goal", zorder=3)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")
    ax.set_xlabel("x position")
    ax.set_ylabel("y position")
    ax.set_title("Executed paths on the penalised-region task")
    ax.legend(frameon=False, loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "trajectories.pdf")
    fig.savefig(FIG / "trajectories.png")
    plt.close(fig)


def fmt(mean, se):
    return f"{mean:.2f} $\\pm$ {se:.2f}"


def write_tables(res):
    lines = [
        "\\begin{tabular}{@{}rrrr@{}}",
        "\\toprule",
        "Samples $n$ & Latent error & Return & Oracle return \\\\",
        "\\midrule",
    ]
    oracle = res["inference"]["oracle_return"]
    for r in res["inference"]["rows"]:
        lines.append(
            f"{r['n']} & {fmt(r['error_mean'], r['error_se'])} & "
            f"{fmt(r['return_mean'], r['return_se'])} & {oracle:.2f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    (TAB / "inference.tex").write_text("\n".join(lines))

    lines = [
        "\\begin{tabular}{@{}rrrrr@{}}",
        "\\toprule",
        "Candidates & Latent return & Latent transitions & Action return & Action transitions \\\\",
        "\\midrule",
    ]
    for lat, act in zip(res["budget"]["latent"], res["budget"]["action"]):
        lines.append(
            f"{lat['budget']} & {fmt(lat['return_mean'], lat['return_se'])} & "
            f"{lat['transitions_mean']:.0f} & {fmt(act['return_mean'], act['return_se'])} & "
            f"{act['transitions_mean']:.0f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    (TAB / "budget.tex").write_text("\n".join(lines))

    lines = [
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        "Task & Commands & Hold & Return & Transitions \\\\",
        "\\midrule",
    ]
    labels = {"goal": "Stationary goal", "waypoint": "Ordered waypoints", "obstacle": "Penalised region"}
    for name in ("goal", "waypoint", "obstacle"):
        zs = res["knots"]["zero_shot"][name]
        lines.append(
            f"{labels[name]} & zero-shot & -- & {fmt(zs['return_mean'], zs['return_se'])} & -- \\\\"
        )
        for r in res["knots"][name]:
            lines.append(
                f"{labels[name]} & {r['knots']} & {r['hold']} & "
                f"{fmt(r['return_mean'], r['return_se'])} & {r['transitions_mean']:.0f} \\\\"
            )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    (TAB / "knots.tex").write_text("\n".join(lines))

    lines = [
        "\\begin{tabular}{@{}rrr@{}}",
        "\\toprule",
        "Bias & Open-loop return & Replanned return \\\\",
        "\\midrule",
    ]
    for a, b in zip(res["model_error"]["open_loop"], res["model_error"]["replan"]):
        lines.append(
            f"{a['bias']:.3f} & {fmt(a['return_mean'], a['return_se'])} & "
            f"{fmt(b['return_mean'], b['return_se'])} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    (TAB / "model_error.tex").write_text("\n".join(lines))


def main():
    res = load()
    fig_inference(res)
    fig_budget(res)
    fig_knots(res)
    fig_model(res)
    fig_traj(res)
    write_tables(res)
    print("wrote figures and tables")


if __name__ == "__main__":
    main()
