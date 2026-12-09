"""
Plots of one monitor run, read from its run file (run.npz): the timeline, and with the losses of all sampled futures
stored also their distributions and the convergence of CVaR with the number of futures. Shows the first plan.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from risk_monitoring import cvar

CVAR_COLOR     = "#257de0"
VAR_COLOR      = "#f47230"
RECORDED_COLOR = "#00b894"
FAIL_COLOR     = "#ec4647"
GAP_COLOR      = "0.85"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="Run file (run.npz).")
    p.add_argument("--title", default="", help="Title above the plots.")
    return p.parse_args()


def shade(ax, time, mask, color, alpha=1.0):
    """Shades the cycles where `mask` is True over the full height of `ax`."""
    ax.fill_between(time, 0, 1, where=mask, step="mid", transform=ax.get_xaxis_transform(), color=color,
                    alpha=alpha, lw=0)


def plot_timeline(run, alpha, title, path):
    rows = 3 if "losses" in run else 2
    fig, axes = plt.subplots(rows, 1, figsize=(12, 2.7 * rows), sharex=True)
    t, risk, var = run["time"], run["cvar"][:, 0], run["var"][:, 0]
    ax_d, ax_r = axes[0], axes[1]

    ax_d.plot(t, run["d_now"], color="0.2", lw=0.8)
    ax_d.set_ylabel("closest surface\ndistance now [m]")
    ax_d.set_title("(a) closest distance between a human segment and a robot segment, recorded")

    shade(ax_r, t, risk > 0.0, FAIL_COLOR, alpha=0.15)
    ax_r.plot(t, run["true_loss"], color=RECORDED_COLOR, lw=0.8, label="recorded future")
    ax_r.plot(t, var, color=VAR_COLOR, lw=0.8, label=f"VaR$_{{{alpha:g}}}$")
    ax_r.plot(t, risk, color=CVAR_COLOR, lw=1.0, label=f"CVaR$_{{{alpha:g}}}$")
    ax_r.axhline(0.0, color="k", lw=0.8)
    ax_r.set_ylabel("loss = worst Z\nin the window [m]")
    ax_r.set_title("(b) risk of the sampled futures and loss of the recorded future (red: CVaR > 0, plan fails)")
    ax_r.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=9)

    if "losses" in run:
        ax_p = axes[2]
        ax_p.plot(t, (run["losses"][:, 0] > 0.0).mean(axis=1), color=CVAR_COLOR, lw=0.8)
        ax_p.set_ylim(-0.02, 1.02)
        ax_p.set_ylabel("share of futures\nwith loss > 0")
        ax_p.set_title("(c) share of sampled futures that come inside the separation distance")
    axes[-1].set_xlabel("time [s]")

    for ax in axes:
        shade(ax, t, run["gap"], GAP_COLOR)
        ax.grid(color="0.92", lw=0.6)
    fig.suptitle(f"{title}  (grey: gap in the human or joint data inside the window)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def example_cycles(risk):
    """The cycles with the highest CVaR, the CVaR closest to 0 and the median CVaR."""
    order = np.argsort(risk)
    return {"highest CVaR": order[-1], "CVaR closest to 0": int(np.abs(risk).argmin()),
            "median CVaR": order[len(order) // 2]}


def plot_distributions(run, alpha, title, path):
    t, losses, risk, var, true_loss = (run["time"], run["losses"][:, 0], run["cvar"][:, 0], run["var"][:, 0],
                                       run["true_loss"])
    fig  = plt.figure(figsize=(13, 7.5))
    grid = fig.add_gridspec(2, 3)
    for column, (name, i) in enumerate(example_cycles(risk).items()):
        ax = fig.add_subplot(grid[0, column])
        ax.hist(losses[i], bins=60, color="0.65")
        ax.axvline(var[i], color=VAR_COLOR, lw=1.5, ls="--", label=f"VaR = {var[i]:.3f} m")
        ax.axvline(risk[i], color=CVAR_COLOR, lw=1.5, label=f"CVaR = {risk[i]:.3f} m")
        ax.axvline(true_loss[i], color=RECORDED_COLOR, lw=1.5, ls=":", label=f"recorded = {true_loss[i]:.3f} m")
        ax.set_title(f"(a) {name}, t = {t[i]:.1f} s")
        ax.set_xlabel("loss of a sampled future [m]")
        ax.set_ylabel("number of futures" if column == 0 else "")
        ax.legend(fontsize=8)

    ax   = fig.add_subplot(grid[1, :])
    bins = np.histogram_bin_edges(np.concatenate([risk, true_loss]), bins=80)
    ax.hist(risk, bins=bins, histtype="step", lw=1.5, color=CVAR_COLOR, label=f"CVaR$_{{{alpha:g}}}$")
    ax.hist(true_loss, bins=bins, histtype="step", lw=1.5, color=RECORDED_COLOR, label="loss of the recorded future")
    ax.axvline(0.0, color="k", lw=0.8)
    ax.set_xlabel("[m]  (right of 0: inside the separation distance)")
    ax.set_ylabel("number of cycles")
    ax.set_title("(b) all cycles")
    ax.legend()
    fig.suptitle(f"{title}  ({losses.shape[1]} sampled futures per cycle)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_convergence(run, alpha, title, path):
    t, losses, risk = run["time"], run["losses"][:, 0], run["cvar"][:, 0]
    M     = losses.shape[1]
    sizes = np.unique(np.geomspace(min(10, M), M, 80).astype(int))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True)
    for ax, (name, i) in zip(axes, example_cycles(risk).items()):
        estimate = [cvar(losses[i, :m], alpha)[1] for m in sizes]
        ax.plot(sizes, estimate, color=CVAR_COLOR, lw=1.2)
        ax.axhline(risk[i], color="0.4", lw=0.8, ls="--", label=f"with all {M}: {risk[i]:.3f} m")
        ax.set_xscale("log")
        ax.set_title(f"{name}, t = {t[i]:.1f} s")
        ax.set_xlabel("number of sampled futures m")
        ax.grid(color="0.92", lw=0.6)
        ax.legend(fontsize=8)
    axes[0].set_ylabel(f"CVaR$_{{{alpha:g}}}$ from the first m futures [m]")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    args  = parse_args()
    run   = dict(np.load(args.run))
    alpha = float(run["alpha"])
    out   = args.run.parent
    plot_timeline(run, alpha, args.title, out / "timeline.png")
    if "losses" in run:
        plot_distributions(run, alpha, args.title, out / "distributions.png")
        plot_convergence(run, alpha, args.title, out / "convergence.png")
    print(f"Plots in {out}")


if __name__ == "__main__":
    main()
