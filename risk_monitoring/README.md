# risk_monitoring

Tail risk of the ISO 10218-2 separation distance over sampled human futures, computed on processed recordings.
Plain Python and NumPy, no ROS.

## What it computes

The recording holds, on one 15 Hz time grid and in one frame, the positions of 11 body points of the person (Vive
trackers: head, chest, pelvis, shoulders, elbows, wrists, hands) and the origins of the robot frames. The robot is
modelled as 7 capsules: a line segment between two robot frame origins, with a radius.

**Cost Z.** For one body point and one capsule, `Z = S_p - d`:

- `d` is the distance from the body point to the capsule surface.
- `S_p` is the protective separation distance of ISO 10218-2 (Annex L, linear form):
  `S_p = v_h (T_r + T_s) + v_r T_r + B + C`, where `v_r` is the speed of the closest capsule point towards the body
  point (negative when it moves away).

`Z > 0` means the body point is closer to the capsule than the separation distance allows.

**Cycle.** One run of the monitor at one time sample `t` of the recording. It looks at the window from `t` to
`t + window_s` (1 s, that is 16 time samples) and asks: is the robot motion in this window safe, given where the
person may go?

**Sampled future.** One guess of where the 11 body points will be at each time sample of the window. The monitor
draws `M` such futures per cycle. The robot motion in the window is the recorded one.

**Loss of a sampled future.** The worst `Z` in that future, over all time samples of the window, all body points
and all capsules. One number in metres per future: how far the person comes inside the separation distance in the
worst moment (negative: how far outside they stay at best).

**VaR and CVaR.** The `M` losses of a cycle form a distribution. With `alpha = 0.1`:

- `VaR_alpha` is the loss that 90 % of the futures stay at or below.
- `CVaR_alpha` is the mean loss of the worst 10 % of the futures. It is never below VaR.

**Fail.** A cycle fails when `CVaR_alpha > 0`: on average, the worst 10 % of the futures come inside the separation
distance. A cycle passes when `CVaR_alpha <= 0`.

**Recorded future and misses.** The monitor also computes the loss of the future that actually happened (the
recorded positions). A miss is a cycle where the recorded future comes inside the separation distance (loss > 0)
while the monitor passed the cycle (CVaR <= 0).

**NoisyTruth.** There is no predictor yet. `NoisyTruth` stands in for one: each sampled future is the recorded
future plus one random offset per body point, drawn from a normal distribution with spread `sigma` and scaled
linearly with lead time, from 0 now to the full offset at the end of the window. Every sampled future therefore starts at the recorded pose,
and no loss is below the worst `Z` of the present moment. The samples are centred on what
really happened, so results with `NoisyTruth` test the code (shapes, cost, VaR, CVaR, plots), not the risk. Few or
no misses are expected by construction.

## Running

Only in the Docker image, from the repository root:

```bash
R=$(pwd)
docker run --rm -u $(id -u):$(id -g) \
    -v $R/risk_monitoring:/home/drm_ros2/risk_monitoring -v $R/data:/home/drm_ros2/data \
    --entrypoint bash dynamic_risk_monitoring/ros:jazzy_x86_64 \
    -c "cd /home/drm_ros2/risk_monitoring && MPLCONFIGDIR=/tmp PYTHONPATH=src python3 -B <script and arguments>"
```

with one of:

```bash
# cost along the recording, recorded positions only (no sampling)
scripts/cost_along_recording.py /home/drm_ros2/data/<recording>

# the monitor over the recording
scripts/monitor_recording.py /home/drm_ros2/data/<recording> --samples 2000 --every 5

# tests
-m pytest
```

Options of `monitor_recording.py`:

| Option      | Default                       | Meaning                                                    |
|-------------|-------------------------------|------------------------------------------------------------|
| `--config`  | `config/fer_stage1.json`      | Parameters, see below.                                     |
| `--device`  | `cpu`                         | `gpu` runs on CuPy; needs CuPy in the image and `--gpus all` on `docker run`. |
| `--samples` | `risk.samples` of the config  | Sampled futures `M` per cycle.                             |
| `--alpha`   | `risk.alpha` of the config    | CVaR level.                                                |
| `--chunk`   | 4                             | Cycles computed at once. Lower it if memory runs out.      |
| `--seed`    | 0                             | Seed of the random offsets.                                |
| `--every`   | 1                             | Run only every N-th cycle, for quick runs.                 |
| `--out`     | `<recording>_monitor`         | Output folder, next to the recording.                      |

## Configuration (`config/fer_stage1.json`)

| Name                | Value             | Meaning                                                                      |
|---------------------|-------------------|------------------------------------------------------------------------------|
| `ssm.T_r`           | 0.2 s             | Reaction time of the robot system.                                           |
| `ssm.T_s`           | 0.3 s             | Stopping time of the robot.                                                  |
| `ssm.B`             | 0.15 m            | Stopping distance of the robot.                                              |
| `ssm.C`             | 0.0 m             | Intrusion distance (how far a body part can reach past the detected point).  |
| `ssm.v_h`           | 1.6 m/s           | Speed of the person towards the robot (ISO 10218-2 value).                   |
| `capsules`          | 7 capsules        | `[start frame, end frame, radius]`; radius 0.08 m, 0.10 m for the hand.      |
| `predictor.window_s`| 1.0 s             | Length of the window each cycle looks ahead.                                 |
| `predictor.sigma_m` | 0.05 to 0.15 m    | Spread of the NoisyTruth offset per body point at the end of the window.     |
| `risk.alpha`        | 0.1               | CVaR level: the worst 10 % of the futures.                                   |
| `risk.samples`      | 10000             | Sampled futures `M` per cycle.                                               |

`T_r`, `T_s`, `B`, `C`, the capsule radii and `sigma_m` are placeholders until measured. With these values
`S_p = 0.95 m + 0.2 s * v_r`: a body point less than about 0.95 m from a standing robot already gives `Z > 0`.

## Outputs

`cost_along_recording.py` writes to `<recording>_cost/`:

- `cost.csv`: per time sample the worst `Z`, the body point and capsule it comes from, its `d` and `v_r`, the
  closest surface distance and the gap flag.
- `cost.png`: the worst `Z` and the closest surface distance over time.

`monitor_recording.py` writes to `<recording>_monitor/` and prints the share of failing cycles, the share where the
recorded future comes inside the separation distance, the misses and the runtime.

- `monitor.npz`: the result per cycle: `cycles` (sample index), `time` [s], `losses` (cycles x samples, float32)
  [m], `var`, `cvar`, `true_loss` (loss of the recorded future) and `d_now` (closest surface distance at `t`), all
  in metres, `gap`, `alpha`, `window_s`.
- `timeline.png`, over time: (a) the closest surface distance now; (b) CVaR, VaR and the loss of the recorded
  future, with the 0 line and the failing cycles shaded red; (c) the share of sampled futures with loss > 0.
  Grey marks cycles whose window holds a gap in the human or robot data; results there are not reliable.
- `distributions.png`: (a) histograms of the sampled losses at three cycles (highest CVaR, CVaR closest to 0,
  median CVaR), with VaR, CVaR and the loss of the recorded future marked; (b) histograms over all cycles of CVaR
  and of the loss of the recorded future.
- `convergence.png`: for the same three cycles, CVaR computed from only the first `m` sampled futures, `m` from 10
  to `M`. Where the curve stops moving, more samples no longer change the result.
