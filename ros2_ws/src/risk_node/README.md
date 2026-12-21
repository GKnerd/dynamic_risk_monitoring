# risk_node

Two ROS 2 nodes for the live risk of a human-robot coexistence run:

- `risk_node` runs the risk monitor of `risk_monitoring` on every InterACT prediction and publishes the VaR and CVaR
  of the loss for the plan the robot executes.
- `risk_plot` draws these values, and the margin of the classical SSM node `fer_ssm`, in a rolling matplotlib window.
  It runs in its own process, so it cannot slow the risk node down.

For all curves, a value above 0 means the person is closer than the protective separation distance allows.

## What risk_node computes

Per message on `/interact_feed/prediction` (15 Hz):

1. **Sampled futures.** The message holds a mean and a spread per step and body point (see `interact_feed`). The node
   draws `samples` futures from it, as `mock_feed`'s NoisyTruth does: each future draws one offset per body point,
   `eps ~ N(0, I)` per axis, and adds `sigma_k,j * eps` at step `k`. So each sampled path stays smooth in time, and at
   each step the samples have exactly the mean and spread of the message. The body points are mapped by name into
   the order the monitor expects.
2. **Times.** Step `k` (1 .. 15) lies `k/15 s` after the time the message is processed, on the node clock.
3. **Plan.** One plan, the one the robot executes (see below).
4. **Monitor.** `RiskMonitor.step` with these inputs and the latest `/fer/joint_states`. The human data is already in
   `base`, the root link of the URDF, so the base pose of the monitor is the identity.
5. **Output.** VaR and CVaR of the loss over the sampled futures, at `alpha` of the settings file.

**Which plan runs.** The same rule as `mock_feed.executed_plans` uses offline: a plan on `/display_planned_path`
counts as executed when its first point lies within `START_TOLERANCE` (0.01 rad, taken from `mock_feed.plans`) of the
measured arm pose when it arrives. MoveIt also publishes plans that start elsewhere; these are ignored. An executed
plan starts at its arrival time and replaces the previous one. It is used until its last point; after that, and
before the first one, the plan is a single point that holds the measured pose.

The monitor is built when `/robot_description` arrives. Predictions before that, or before the first joint state,
are skipped with a warning.

## Topics

| Topic                          | Type                            | Content                                       |
|--------------------------------|---------------------------------|-----------------------------------------------|
| in `/interact_feed/prediction` | `std_msgs/Float32MultiArray`    | 660 floats, (step, point, value) in `base`    |
| in `/fer/joint_states`         | `sensor_msgs/JointState`        | measured arm pose                             |
| in `/display_planned_path`     | `moveit_msgs/DisplayTrajectory` | MoveIt's planned paths                        |
| in `/robot_description`        | `std_msgs/String`               | URDF (transient local)                        |
| out `/risk/cvar`               | `std_msgs/Float32`              | CVaR of the loss [m], one per prediction      |
| out `/risk/var`                | `std_msgs/Float32`              | VaR of the loss [m], one per prediction       |

`risk_plot` subscribes to `/risk/cvar`, `/risk/var` and `/fer_ssm/margin` (`std_msgs/Float64`, `d - S_p` of
`fer_ssm`, drawn negated as `S_p - d`). Messages carry no time stamp, so each value is drawn at its arrival time on
the node clock. A topic that never arrives just leaves its curve empty.

## Parameters (`config/risk_node.yaml`)

| Node        | Name       | Default      | Meaning                                                            |
|-------------|------------|--------------|--------------------------------------------------------------------|
| `risk_node` | `config`   | see below    | Monitor settings file: alpha, SSM values, robot capsules, person   |
| `risk_node` | `samples`  | 1000         | Sampled futures per prediction                                     |
| `risk_node` | `device`   | `gpu`        | `cpu` or `gpu`; `gpu` needs `--gpus all` on `docker run`           |
| `risk_plot` | `window_s` | 20.0         | Seconds of history shown                                           |

`config` defaults to `/home/drm_ros2/risk_monitoring/config/fer_stage1.json`, where `docker/run_container.sh` mounts
`risk_monitoring`. The settings file is read the same way as `mock_feed/scripts/run_monitor.py` reads it.

Every 5 s the risk node logs the mean and maximum compute time per cycle. When a cycle takes longer than the 66 ms
between predictions, predictions that arrive meanwhile are dropped except the latest, which runs next.

## Running

In the Docker image (`docker/run_container.sh`). The image has `moveit_msgs` (`ros-jazzy-moveit-msgs`, in
`docker/Dockerfile`), for the node and for `ros2 bag play` to publish `/display_planned_path`. `risk_monitoring` and
`mock_feed` are not installed in the image; put them on the Python path:

```bash
export PYTHONPATH=/home/drm_ros2/risk_monitoring/src:/home/drm_ros2/mock_feed/src:$PYTHONPATH
cd /home/drm_ros2/ros2_ws && colcon build --symlink-install --merge-install --packages-select risk_node
source install/setup.bash

# terminal 1: the prediction in `base`
ros2 launch interact_feed interact_feed.launch.py
# terminal 2: risk node and plot (use_plot:=false for the risk node only)
ros2 launch risk_node risk_node.launch.py
# terminal 3: the bag, from its start (robot_description and tf_static are only there)
ros2 bag play /home/drm_ros2/Data/rosbags_real/2026-11-26_1522_coexistence_11trk_georg_v5_with_interact --clock 1000 \
    --topics /tf /tf_static /fer/joint_states /display_planned_path /robot_description \
             /interact/prediction_trajectory /interact/model_input

# tests
colcon test --merge-install --packages-select risk_node && colcon test-result --verbose
```

Launch arguments: `use_sim_time` (default `true`), `log_level` (default `info`), `params_file` (default
`config/risk_node.yaml`), `use_plot` (default `true`; the plot needs a display).

## Measured on the v5 bag

70 s of replay from the start of `2026-11-26_1522_coexistence_11trk_georg_v5_with_interact`, 1000 sampled futures,
RTX 4070 Laptop GPU:

| device | compute time per cycle            | `/risk/cvar` rate   |
|--------|-----------------------------------|---------------------|
| `gpu`  | 70 ms mean, 96 ms max             | 14.2 Hz (sim time)  |
| `cpu`  | about 614 ms (offline probe)      | not run; unusable at 15 Hz |

On the GPU a cycle is longer than the 66.7 ms between predictions, so `/risk/cvar` stays below 15 Hz. The first GPU
cycle took about 7 s. An offline probe on the FER URDF splits a cycle, per plan, into 26 ms on the robot side
(braking paths and Jacobians, a Python loop over Pinocchio) and about 50 ms for the 1000 sampled futures on the GPU.

CVaR ranged from -0.88 to 0.35 m, median -0.09 m, and was above 0 in 44 % of the cycles; VaR in 41 %.

## Known limits

- On the GPU a cycle takes about 70 ms, more than the 66.7 ms between predictions, so some predictions are dropped.
  About a third of it is the robot side, a Python loop over Pinocchio per sample time and braking step.
- On the GPU the first cycle takes about 7 s, most likely CuPy preparing its GPU code on first use; predictions
  during it are dropped.
- `/fer/joint_states` carries the 7 arm joints only. The finger joints of the URDF are held at 0; no capsule of
  `fer_stage1.json` depends on them (the last two are fixed in `fer_hand`).
- A prediction waits for the running cycle to end and its times count from then: up to one cycle late (about 70 ms on
  the GPU, 614 ms on the CPU).
- An executed plan starts when the node processes it, up to one cycle after its arrival. On the CPU, when two plans
  arrive during one cycle, the second is checked against a pose that may already follow the first and is then
  missed. In the v5 bag MoveIt sends some plans twice, about 130 ms apart; on the CPU the first copy is used. On the
  GPU, the node took the same 30 plans in the first 64 s as the offline rule.
- The sampled futures keep one offset per body point over all steps (as NoisyTruth). The message gives the spread
  per step only, not how the steps relate; drawing a new offset per step would keep the spread per step but could
  change the CVaR, since the loss is the worst step.
