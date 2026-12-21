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
first point it holds the first, after its last point the last, with zero velocity). Joints the plan does not move
hold their value from the joint state. The robot is modelled as the 11 capsules of `fer_ssm` without the base: a
line segment between two points fixed in a robot frame, with a radius. Pinocchio gives the positions of the capsule
end points and their linear velocity Jacobians `J`.

**Person.** A stickman of 10 segments between the 11 body points (radius 0).

**Cost Z.** For one human segment and one robot segment, `Z = S_p - d`:

- `d` is the distance between the two segment surfaces.
- `S_p` is the protective separation distance of ISO 10218-2:2025 Annex L in the integral form, computed as in
  `fer_ssm` (see its README): `S_p = S_h + S_r + S_s + C + Z_d + Z_r`, with
  - `S_h = v_h (T_r + T_s)`.
  - `S_r`, the path of the closest robot point over `T_r` with every arm joint at its maximum acceleration towards
    the person: `max(0, u^T J q_dot T_r + T_r^2 / 2 sum_i a_i |J_i^T u|)`, where `u` is the unit vector from the
    closest robot point to the closest human point and `J` the Jacobian of that point (linear along the capsule).
    Where the two segments touch, `u` is undefined and the worst direction is used instead:
    `|J q_dot| T_r + T_r^2 / 2 sum_i a_i |J_i|`, the larger of the capsule's two end points.
  - `T_s` and `S_s` from a controlled stop. Braking starts after `T_r`, each joint then at `q_dot + a T_r` in its
    direction of motion (positive at rest), capped at its maximum velocity. Each joint brakes linearly at its maximum
    deceleration `d`: it stops after `|v| / d` and turns by `v^2 / (2 d)`. `T_s` is the largest stopping time. `S_s`
    integrates the speed of each capsule (its faster end point) along this braking path, by the trapezoid rule over
    `braking_steps`.

`Z > 0` means the person is closer to the robot than the separation distance allows.

Unlike `fer_ssm`, the robot state at each sample time comes from the plan, not from the measured joint state, and
the person from each sampled future, not from the trackers. `T_s`, `S_s` and the worst-direction `S_r` depend on the
robot only, so they are computed once per plan and sample time; only the direction-dependent `S_r` is computed per
sampled future.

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

| Name                   | Value                                 | Meaning                                                      |
|------------------------|---------------------------------------|--------------------------------------------------------------|
| `ssm.v_h`              | 1.6 m/s                               | Speed of the person towards the robot (ISO 10218-2 L.2 f).   |
| `ssm.T_r`              | 0.048 s                               | Reaction time of the robot system.                           |
| `ssm.C`                | 0.0 m                                 | Intrusion distance.                                          |
| `ssm.Z_d`              | 0.0 m                                 | Position uncertainty of the person.                          |
| `ssm.Z_r`              | 0.0 m                                 | Position uncertainty of the robot.                           |
| `ssm.arm_joints`       | `fer_joint1` .. `fer_joint7`          | Joints with the limits below; the others neither accelerate nor count. |
| `ssm.max_acceleration` | 15, 7.5, 10, 12.5, 15, 20, 20 rad/s^2 | Reaction phase, per arm joint.                               |
| `ssm.max_velocity`     | 2.175 (joints 1-4), 2.61 (5-7) rad/s  | Cap of the joint speed when braking starts.                  |
| `ssm.max_deceleration` | 15, 7.5, 10, 12.5, 15, 20, 20 rad/s^2 | Controlled stop, per arm joint.                              |
| `ssm.braking_steps`    | 10                                    | Samples of the braking path for the `S_s` integral.          |
| `capsules`             | 11 capsules                           | Robot: `[frame, start point, end point, radius]`, points in the frame; radii 0.02 to 0.06 m. |
| `human_segments`       | 10 segments                           | Person: `[start body point, end body point, radius]`; radius 0. |
| `risk.alpha`           | 0.1                                   | CVaR level: the worst 10 % of the futures.                   |

The SSM values and capsules are those of `fer_ssm` (`config/fer_ssm.yaml`): the joint limits of libfranka 0.9.2 and
the FER self-collision capsules of `franka_description`. `T_r` is a placeholder, as in `fer_ssm`; `C`, `Z_d` and
`Z_r` are not yet determined.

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
