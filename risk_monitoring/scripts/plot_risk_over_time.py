"""
Risk over time of one monitor run, read from its run file (run.npz): CVaR alone (risk_over_time.png), CVaR and the loss
of the recorded future over time (risk_vs_recorded.png), and CVaR against the loss of the recorded future per cycle
without gap (predicted_vs_recorded.png). Shows the first plan.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CVAR_COLOR     = "#257de0"
FAIL_COLOR     = "#ec4647"
RECORDED_COLOR = "0.2"
GAP_COLOR      = "0.85"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="Run file (run.npz).")
    return p.parse_args()


def shade_gaps(ax, run, label=None):
    """One band per cycle with a gap, as wide as the spacing between cycles."""
    half = np.median(np.diff(run["time"])) / 2
    for n, t in enumerate(run["time"][run["gap"]]):
        ax.axvspan(t - half, t + half, color=GAP_COLOR, lw=0, label=label if n == 0 else None)


def tint_fail_zone(ax):
    """Light band above 0: losses there mean the human comes inside the separation distance."""
    low, high = ax.get_ylim()
    ax.axhspan(0.0, high, color=FAIL_COLOR, alpha=0.08, lw=0, zorder=0)
    ax.set_ylim(low, high)


def plot_cvar(ax, run, alpha, with_recorded=False):
    t = run["time"]
    shade_gaps(ax, run, "data gap")
    ax.axhline(0.0, color="k", lw=0.8)
    if with_recorded:
        ax.plot(t, run["true_loss"], color=RECORDED_COLOR, lw=1.2, marker="o", ms=2.5, label="recorded future")
    ax.plot(t, run["cvar"][:, 0], color=CVAR_COLOR, lw=1.5, marker="o", ms=3, label=f"CVaR$_{{{alpha:g}}}$")
    ax.set_ylabel("loss [m]" if with_recorded else f"CVaR$_{{{alpha:g}}}$ [m]")
    ax.grid(color="0.92", lw=0.6)
    tint_fail_zone(ax)
    handles, labels = ax.get_legend_handles_labels()
    keep = [(h, l) for h, l in zip(handles, labels) if with_recorded or l == "data gap"]
    if keep:
        ax.legend(*zip(*keep), loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8, frameon=False)


def plot_predicted_vs_recorded(ax, run, alpha):
    keep        = ~run["gap"]
    recorded    = run["true_loss"][keep]
    risk        = run["cvar"][keep, 0]
    low         = min(recorded.min(), risk.min()) - 0.1
    high        = max(recorded.max(), risk.max()) + 0.1
    ax.fill_between([0.0, high], low, 0.0, color=FAIL_COLOR, alpha=0.12, lw=0)
    ax.text(high - 0.03, low + 0.03, "missed", ha="right", va="bottom", color=FAIL_COLOR, fontsize=9)
    ax.plot([low, high], [low, high], color="0.5", lw=0.8, ls="--")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.axvline(0.0, color="k", lw=0.8)
    ax.scatter(recorded, risk, s=18, color=CVAR_COLOR, edgecolor="white", lw=0.5, zorder=3)
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_aspect("equal")
    ax.set_xlabel("loss of the recorded future [m]")
    ax.set_ylabel(f"CVaR$_{{{alpha:g}}}$ [m]")
    ax.grid(color="0.92", lw=0.6)


def main() -> None:
    args  = parse_args()
    run   = dict(np.load(args.run))
    alpha = float(run["alpha"])
    out   = args.run.parent

    fig, ax = plt.subplots(figsize=(12, 3.2))
    plot_cvar(ax, run, alpha)
    ax.set_xlabel("time [s]")
    fig.tight_layout()
    fig.savefig(out / "risk_over_time.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 3.6))
    plot_cvar(ax, run, alpha, with_recorded=True)
    ax.set_xlabel("time [s]")
    fig.tight_layout()
    fig.savefig(out / "risk_vs_recorded.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    plot_predicted_vs_recorded(ax, run, alpha)
    fig.tight_layout()
    fig.savefig(out / "predicted_vs_recorded.png", dpi=150)
    plt.close(fig)
    print(f"Plots in {out}")


if __name__ == "__main__":
    main()
