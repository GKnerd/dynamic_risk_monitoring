"""
The cost Z = S_p - d along one processed recording, with the recorded human positions (no prediction, no sampling).
Writes per time sample the worst pair of body point and capsule to a CSV, a plot, and prints a summary.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from risk_monitoring import Capsules, SSMParameters, cost, load_recording


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path, help="Data folder of a processed recording.")
    p.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config" / "fer_stage1.json")
    p.add_argument("--out", type=Path, help="Output folder. Default: <recording>_cost next to the recording.")
    return p.parse_args()


def main() -> None:
    args     = parse_args()
    config   = json.loads(args.config.read_text())
    params   = SSMParameters(**config["ssm"])
    capsules = Capsules.from_config(config["capsules"])
    rec      = load_recording(args.recording)
    out      = args.out or args.recording.with_name(f"{args.recording.name}_cost")
    out.mkdir(parents=True, exist_ok=True)

    result      = cost(rec, capsules, params)
    T, J, S     = result.z.shape
    flat        = result.z.reshape(T, -1).argmax(axis=1)
    worst_j     = flat // S
    worst_s     = flat % S
    rows        = np.arange(T)
    z_max       = result.z[rows, worst_j, worst_s]
    d_worst     = result.d[rows, worst_j, worst_s]
    v_r_worst   = result.v_r[rows, worst_j, worst_s]
    d_min       = result.d.min(axis=(1, 2))
    names       = capsules.names()

    with (out / "cost.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "z_max_m", "d_m", "v_r_m_s", "body_point", "capsule", "d_min_m", "gap"])
        for i in range(T):
            writer.writerow([f"{rec.time[i]:.4f}", f"{z_max[i]:.4f}", f"{d_worst[i]:.4f}", f"{v_r_worst[i]:.4f}",
                             rec.human_names[worst_j[i]], names[worst_s[i]], f"{d_min[i]:.4f}", int(rec.gap[i])])

    inside = z_max > 0.0
    print(f"{T} samples, {rec.time[-1]:.1f} s, {J} body points, {S} capsules")
    print(f"Z > 0 in {inside.mean():.1%} of the samples ({inside[~rec.gap].mean():.1%} outside gaps)")
    print(f"Z max {z_max.max():.3f} m at t = {rec.time[z_max.argmax()]:.2f} s; closest surface distance "
          f"{d_min.min():.3f} m at t = {rec.time[d_min.argmin()]:.2f} s")
    print("Worst pairs while Z > 0 (share of those samples):")
    pairs, counts = np.unique([f"{rec.human_names[j]} / {names[s]}" for j, s in zip(worst_j[inside], worst_s[inside])],
                              return_counts=True)
    for k in np.argsort(counts)[::-1][:8]:
        print(f"  {pairs[k]:40s} {counts[k] / inside.sum():.1%}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"matplotlib not found, no plot. CSV in {out}")
        return

    fig, (ax_z, ax_d) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ax_z.plot(rec.time, z_max, lw=0.8)
    ax_z.axhline(0.0, color="k", lw=0.8)
    ax_z.set_ylabel("Z max [m]")
    ax_d.plot(rec.time, d_min, lw=0.8)
    ax_d.set_ylabel("closest surface distance [m]")
    ax_d.set_xlabel("time [s]")
    for ax in (ax_z, ax_d):
        ax.fill_between(rec.time, 0, 1, where=rec.gap, transform=ax.get_xaxis_transform(), color="0.85", lw=0)
    ax_z.set_title(f"{args.recording.name}: Z = S_p - d, worst pair per sample (grey: gap)")
    fig.tight_layout()
    fig.savefig(out / "cost.png", dpi=150)
    print(f"CSV and plot in {out}")


if __name__ == "__main__":
    main()
