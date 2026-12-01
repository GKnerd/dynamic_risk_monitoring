"""
The monitor over one processed recording: at each cycle, the CVaR of the cost over sampled human futures for the next
window. Saves the result to an npz file, writes three plots and prints a summary.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from risk_monitoring import Capsules, NoisyTruth, SSMParameters, cvar, load_recording, run_monitor, window_length

CVAR_COLOR     = "#257de0"
VAR_COLOR      = "#f47230"
RECORDED_COLOR = "#00b894"
FAIL_COLOR     = "#ec4647"
GAP_COLOR      = "0.85"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path, help="Data folder of a processed recording.")
    p.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config" / "fer_stage1.json")
    p.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    p.add_argument("--samples", type=int, help="Sampled futures per cycle. Default: risk.samples from the config.")
    p.add_argument("--alpha", type=float, help="CVaR level. Default: risk.alpha from the config.")
    p.add_argument("--chunk", type=int, default=4, help="Cycles computed at once.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--every", type=int, default=1, help="Run only every N-th cycle.")
    p.add_argument("--out", type=Path, help="Output folder. Default: <recording>_monitor next to the recording.")
    return p.parse_args()


def shade(ax, time, mask, color, alpha=1.0):
    """Shades the cycles where `mask` is True over the full height of `ax`."""
    ax.fill_between(time, 0, 1, where=mask, step="mid", transform=ax.get_xaxis_transform(), color=color,
                    alpha=alpha, lw=0)


def plot_timeline(result, title, path, plt):
    fig, (ax_d, ax_r, ax_p) = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    t = result.time
    ax_d.plot(t, result.d_now, color="0.2", lw=0.8)
    ax_d.set_ylabel("closest surface\ndistance now [m]")
    ax_d.set_title("(a) closest distance between a body point and a capsule surface, recorded")

    shade(ax_r, t, result.cvar > 0.0, FAIL_COLOR, alpha=0.15)
    ax_r.plot(t, result.true_loss, color=RECORDED_COLOR, lw=0.8, label="recorded future")
    ax_r.plot(t, result.var, color=VAR_COLOR, lw=0.8, label=f"VaR$_{{{result.alpha:g}}}$")
    ax_r.plot(t, result.cvar, color=CVAR_COLOR, lw=1.0, label=f"CVaR$_{{{result.alpha:g}}}$")
    ax_r.axhline(0.0, color="k", lw=0.8)
    ax_r.set_ylabel("loss = worst Z\nin the window [m]")
    ax_r.set_title("(b) risk of the sampled futures and loss of the recorded future (red: CVaR > 0, plan fails)")
    ax_r.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=9)

    ax_p.plot(t, (result.losses > 0.0).mean(axis=1), color=CVAR_COLOR, lw=0.8)
    ax_p.set_ylim(-0.02, 1.02)
    ax_p.set_ylabel("share of futures\nwith loss > 0")
    ax_p.set_xlabel("time [s]")
    ax_p.set_title("(c) share of sampled futures that come inside the separation distance")

    for ax in (ax_d, ax_r, ax_p):
        shade(ax, t, result.gap, GAP_COLOR)
        ax.grid(color="0.92", lw=0.6)
    fig.suptitle(f"{title}  (grey: gap in the human or robot data inside the window)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def example_cycles(result):
    """The cycles with the highest CVaR, the CVaR closest to 0 and the median CVaR."""
    order = np.argsort(result.cvar)
    return {"highest CVaR":      order[-1],
            "CVaR closest to 0": int(np.abs(result.cvar).argmin()),
            "median CVaR":       order[len(order) // 2]}


def plot_distributions(result, title, path, plt):
    fig  = plt.figure(figsize=(13, 7.5))
    grid = fig.add_gridspec(2, 3)
    for column, (name, i) in enumerate(example_cycles(result).items()):
        ax = fig.add_subplot(grid[0, column])
        ax.hist(result.losses[i], bins=60, color="0.65")
        ax.axvline(result.var[i], color=VAR_COLOR, lw=1.5, ls="--", label=f"VaR = {result.var[i]:.3f} m")
        ax.axvline(result.cvar[i], color=CVAR_COLOR, lw=1.5, label=f"CVaR = {result.cvar[i]:.3f} m")
        ax.axvline(result.true_loss[i], color=RECORDED_COLOR, lw=1.5, ls=":",
                   label=f"recorded = {result.true_loss[i]:.3f} m")
        ax.set_title(f"(a) {name}, t = {result.time[i]:.1f} s")
        ax.set_xlabel("loss of a sampled future [m]")
        ax.set_ylabel("number of futures" if column == 0 else "")
        ax.legend(fontsize=8)

    ax   = fig.add_subplot(grid[1, :])
    bins = np.histogram_bin_edges(np.concatenate([result.cvar, result.true_loss]), bins=80)
    ax.hist(result.cvar, bins=bins, histtype="step", lw=1.5, color=CVAR_COLOR, label=f"CVaR$_{{{result.alpha:g}}}$")
    ax.hist(result.true_loss, bins=bins, histtype="step", lw=1.5, color=RECORDED_COLOR,
            label="loss of the recorded future")
    ax.axvline(0.0, color="k", lw=0.8)
    ax.set_xlabel("[m]  (right of 0: inside the separation distance)")
    ax.set_ylabel("number of cycles")
    ax.set_title("(b) all cycles")
    ax.legend()
    fig.suptitle(f"{title}  ({result.losses.shape[1]} sampled futures per cycle)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_convergence(result, title, path, plt):
    M     = result.losses.shape[1]
    sizes = np.unique(np.geomspace(min(10, M), M, 80).astype(int))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True)
    for ax, (name, i) in zip(axes, example_cycles(result).items()):
        estimate = [cvar(result.losses[i, :m], result.alpha)[1] for m in sizes]
        ax.plot(sizes, estimate, color=CVAR_COLOR, lw=1.2)
        ax.axhline(result.cvar[i], color="0.4", lw=0.8, ls="--", label=f"with all {M}: {result.cvar[i]:.3f} m")
        ax.set_xscale("log")
        ax.set_title(f"{name}, t = {result.time[i]:.1f} s")
        ax.set_xlabel("number of sampled futures m")
        ax.grid(color="0.92", lw=0.6)
        ax.legend(fontsize=8)
    axes[0].set_ylabel(f"CVaR$_{{{result.alpha:g}}}$ from the first m futures [m]")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    args      = parse_args()
    config    = json.loads(args.config.read_text())
    params    = SSMParameters(**config["ssm"])
    capsules  = Capsules.from_config(config["capsules"])
    rec       = load_recording(args.recording)
    predictor = NoisyTruth.from_config(config["predictor"]["sigma_m"], rec.human_names)
    window_s  = config["predictor"]["window_s"]
    n_samples = args.samples or config["risk"]["samples"]
    alpha     = args.alpha or config["risk"]["alpha"]
    out       = args.out or args.recording.with_name(f"{args.recording.name}_monitor")
    out.mkdir(parents=True, exist_ok=True)

    cycles  = np.arange(0, len(rec.time) - window_length(rec, window_s) + 1, args.every)
    start   = time.perf_counter()
    result  = run_monitor(rec, capsules, params, predictor, window_s, n_samples, alpha, device=args.device,
                          chunk=args.chunk, seed=args.seed, cycles=cycles)
    runtime = time.perf_counter() - start
    np.savez(out / "monitor.npz", **{**vars(result), "losses": result.losses.astype(np.float32)})

    fail   = result.cvar > 0.0
    breach = result.true_loss > 0.0
    miss   = breach & ~fail
    print(f"{len(cycles)} cycles (one every {args.every} samples) over {result.time[-1] - result.time[0]:.1f} s, "
          f"{n_samples} sampled futures each, window {window_s:g} s, alpha {alpha:g}, device {args.device}")
    print(f"Runtime {runtime:.1f} s, {1e3 * runtime / len(cycles):.1f} ms per cycle")
    print(f"Plan fails (CVaR > 0) in {fail.mean():.1%} of the cycles ({fail[~result.gap].mean():.1%} outside gaps)")
    print(f"Recorded future comes inside the separation distance (loss > 0) in {breach.mean():.1%} of the cycles")
    print(f"Misses (recorded loss > 0 but CVaR <= 0): {miss.sum()} cycles, {miss.mean():.1%} "
          f"({miss[~result.gap].sum()} outside gaps)")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"matplotlib not found, no plots. Result in {out}")
        return

    title = f"{args.recording.name}: monitor, window {window_s:g} s"
    plot_timeline(result, title, out / "timeline.png", plt)
    plot_distributions(result, title, out / "distributions.png", plt)
    plot_convergence(result, title, out / "convergence.png", plt)
    print(f"Result and plots in {out}")


if __name__ == "__main__":
    main()
