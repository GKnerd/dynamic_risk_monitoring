# risk_monitoring

Tail risk of the ISO 10218-2 separation distance over sampled human futures, one cycle at a time. Plain Python,
NumPy, SciPy and Pinocchio, no ROS. The monitor makes neither human futures nor robot plans: a predictor hands it
sampled futures and a planner candidate trajectories. For offline runs, `../mock_feed` plays both roles from a
processed recording.

## What it computes

**Input per cycle** (`CycleInput`): the time `t`, the sample times of the predicted steps, `M` sampled human futures
(body point positions at these times), the measured joint state, and `N` candidate plans (joint trajectories). The
robot description (URDF text) and the pose of the robot base are given once, when the monitor is built.

**Robot.** Each plan is interpolated at the sample times (cubic Hermite on positions and velocities; before its
first point it holds the first, after its last point the last). Joints the plan does not move hold their value from
the joint state. Pinocchio gives the positions of the robot frames and their velocities `J(q) q_dot`. The robot is
modelled as 7 capsules: a line segment between two frames, with a radius.

**Person.** A stickman of 10 segments between the 11 body points (radius 0).

**Cost Z.** For one human segment and one robot segment, `Z = S_p - d`:

- `d` is the distance between the two segment surfaces.
- `S_p` is the protective separation distance of ISO 10218-2 (Annex L, linear form):
  `S_p = v_h (T_r + T_s) + v_r T_r + B + C`, where `v_r` is the speed of the closest robot point towards the closest
  human point (negative when it moves away).

`Z > 0` means the person is closer to the robot than the separation distance allows.

**Loss of a sampled future.** The worst `Z` in that future, over all sample times, human segments and robot
segments. One number in metres per future.

**VaR and CVaR.** The `M` losses of a plan form a distribution. With `alpha = 0.1`, `VaR_alpha` is the loss that
90 % of the futures stay at or below, and `CVaR_alpha` the mean loss of the worst 10 %. A plan passes when
`CVaR_alpha <= 0`.

**Result per cycle** (`CycleResult`): per plan `var`, `cvar`, `passed`, and the `M` losses.

## Running

Only in the Docker image (Pinocchio comes from its ROS packages), from the repository root:

```bash
R=$(pwd)
docker run --rm --gpus all -u $(id -u):$(id -g) \
    -v $R/risk_monitoring:/home/drm_ros2/risk_monitoring -v $R/mock_feed:/home/drm_ros2/mock_feed \
    -v $R/data:/home/drm_ros2/data -v $HOME/Data:/home/drm_ros2/Data:ro \
    -e PYTHONPATH=/home/drm_ros2/risk_monitoring/src:/home/drm_ros2/mock_feed/src -e MPLCONFIGDIR=/tmp \
    --entrypoint bash dynamic_risk_monitoring/ros:jazzy_x86_64 \
    -c "source /opt/ros/jazzy/setup.bash && cd /home/drm_ros2 && python3 -B <script and arguments>"
```

with one of:

```bash
# the monitor over a recording, played by the mock feed; writes data/runs/<scenario>/run.npz
mock_feed/scripts/run_monitor.py /home/drm_ros2/Data/processed/<scenario> --every 5

# plots of a run
risk_monitoring/scripts/plot_run.py data/runs/<scenario>/run.npz --title "<scenario>"

# tests
-m pytest risk_monitoring/tests
```

Options of `run_monitor.py`:

| Option             | Default                                  | Meaning                                               |
|--------------------|------------------------------------------|-------------------------------------------------------|
| `--data`           | the one data folder under `processed/`   | Processed data folder of the scenario.                |
| `--feed-config`    | `mock_feed/config/v5.json`               | Window, number of samples, NoisyTruth spread.         |
| `--monitor-config` | `risk_monitoring/config/fer_stage1.json` | Parameters, see below.                                |
| `--device`         | `cpu`                                    | `gpu` runs on CuPy; needs `--gpus all` on `docker run`. |
| `--batch`          | 250                                      | Sampled futures computed at once.                     |
| `--seed`           | 0                                        | Seed of the NoisyTruth offsets.                       |
| `--every`          | 1                                        | Run only every N-th cycle, for quick runs.            |
| `--save-losses`    | off                                      | Also store the loss of every sampled future.          |
| `--out`            | `data/runs/<scenario>`                   | Output folder.                                        |

## Configuration (`config/fer_stage1.json`)

| Name             | Value          | Meaning                                                                      |
|------------------|----------------|------------------------------------------------------------------------------|
| `ssm.T_r`        | 0.2 s          | Reaction time of the robot system.                                           |
| `ssm.T_s`        | 0.3 s          | Stopping time of the robot.                                                  |
| `ssm.B`          | 0.15 m         | Stopping distance of the robot.                                              |
| `ssm.C`          | 0.0 m          | Intrusion distance.                                                          |
| `ssm.v_h`        | 1.6 m/s        | Speed of the person towards the robot (ISO 10218-2 value).                   |
| `capsules`       | 7 segments     | Robot: `[start frame, end frame, radius]`; 0.08 m, 0.10 m for the hand.      |
| `human_segments` | 10 segments    | Person: `[start body point, end body point, radius]`; radius 0.              |
| `risk.alpha`     | 0.1            | CVaR level: the worst 10 % of the futures.                                   |

`T_r`, `T_s`, `B`, `C` and the radii are placeholders until measured.

## Outputs

`run_monitor.py` writes `run.npz` and prints the share of failing cycles, the share where the recorded future comes
inside the separation distance, the misses (recorded loss > 0 while CVaR <= 0) and the runtime per cycle. Per cycle:
`t` and `time` [s], `var`, `cvar`, `passed` (cycles x plans), `gap`, `true_loss` (loss of the recorded future, with
the same cost as the monitor) and `d_now` (closest surface distance at `t`), and with `--save-losses` `losses`
(cycles x plans x samples, float32). Also `alpha`, `samples`, `window_steps` and `runtime`.

`plot_run.py` writes next to the run file:

- `timeline.png`: (a) the closest surface distance now; (b) CVaR, VaR and the loss of the recorded future, failing
  cycles shaded red; (c) with stored losses, the share of sampled futures with loss > 0. Grey marks cycles whose
  window holds a gap in the human or joint data.
- With stored losses, `distributions.png` (sampled losses at three cycles, and CVaR and recorded loss over all
  cycles) and `convergence.png` (CVaR from the first `m` sampled futures).
