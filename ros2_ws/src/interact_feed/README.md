# interact_feed

ROS 2 node that turns the InterACT prediction of the old deployment (`hpp_deployment`) into a Gaussian future of the
11 body points in the robot base frame `base`: a mean position and an isotropic spread per predicted step and point.

## What it computes

InterACT predicts 9 joints for 15 steps, at `t + k/15 s` for `k = 1 .. 15`, in the frame `seyond`. The joints are
`[Neck, L_Sh, R_Sh, L_El, R_El, L_Wr, R_Wr, L_Hand, R_Hand]`; the skeleton mapper of `hpp_deployment` fills them
from the trackers of the same names, and the Neck from the head tracker.

**Mean.** The arm points (shoulders, elbows, wrists, hands) are the predicted joints, transformed into `base`. head,
chest and pelvis are their current tracker positions (TF, in `base`), moved by the predicted Neck displacement:
`p_k = p_now + neck_k - neck_now`, where `neck_now` is the Neck of the latest `/interact/model_input`.

**Spread.** At step `k`, point `j` gets `sigma_j k / 15` per axis, so `sigma_j` is the spread at `t + 1 s`. The
values come from `config/interact_v5.yaml` (parameters `sigma_m.<point>`).

A prediction is skipped, with a throttled warning, while no model input has arrived or a transform is missing.

## Topics

| Topic                               | Type                                | Content                                 |
|-------------------------------------|-------------------------------------|-----------------------------------------|
| in `/interact/prediction_trajectory`  | `std_msgs/Float32MultiArray`        | 405 floats, (15, 9, 3) in `seyond`      |
| in `/interact/model_input`            | `std_msgs/Float32MultiArray`        | 27 floats, (9, 3); the Neck is used     |
| in `/tf`, `/tf_static`                | `tf2_msgs/TFMessage`                | `base` <- `seyond`, head, chest, pelvis trackers |
| out `/interact_feed/prediction`       | `std_msgs/Float32MultiArray`        | 660 floats, layout below                |
| out `/interact_feed/uncertainty`      | `visualization_msgs/MarkerArray`    | RViz view, frame `base`                 |

`/interact_feed/prediction` has `layout.dim = [("step", 15, 660), ("point", 11, 44), ("value", 4, 4)]` (label,
size, stride), with `value = (x, y, z, sigma)` in `base` [m]. Element `(k, j, v)` is `data[44 k + 4 j + v]`; step
index `k = 0` is `t + 1/15 s`. The point order is fixed:

```
0 head  1 chest  2 pelvis
3 left_shoulder  4 left_elbow  5 left_wrist  6 left_hand
7 right_shoulder  8 right_elbow  9 right_wrist  10 right_hand
```

`interact_feed.prediction.from_message` unpacks it into the mean (15, 11, 3) and the spread (15, 11).

`/interact_feed/uncertainty`: namespace `path`, the mean path of each point; namespace `spread`, one sphere of radius
`sphere_sigmas * sigma` (parameter, default 1) per point at 0.33, 0.67 and 1 s, more opaque near now; namespace
`skeleton`, the mean stickman at the last step. Markers live 0.2 s.

## Running

In the Docker image, with `ros2_ws` mounted at `/home/drm_ros2/ros2_ws`:

```bash
cd /home/drm_ros2/ros2_ws && colcon build --symlink-install --merge-install --packages-select interact_feed
source install/setup.bash
ros2 launch interact_feed interact_feed.launch.py            # use_sim_time:=true by default

# with a bag replay
ros2 bag play <bag> --clock 1000 --topics /tf /tf_static /interact/prediction_trajectory /interact/model_input

# tests
colcon test --merge-install --packages-select interact_feed && colcon test-result --verbose
```

## Fitting sigma

`scripts/fit_interact_sigma.py` reads a bag with the InterACT outputs (`/tf`, `/tf_static` and the two InterACT
topics; the InterACT messages carry no stamp, so their bag receive time is their time `t`). For each prediction it
builds the mean as the node does and compares it with the trackers at `t + k/15 s`, interpolated in time and
transformed into `base`. Predictions whose window leaves the tracker data or crosses a tracker gap longer than 50 ms
are skipped. Per point, `sigma_j^2 = sum e^2 / sum (k/15)^2` over all predictions, steps and axes (maximum
likelihood for `e ~ N(0, (sigma_j k/15)^2)` per axis). It writes `config/interact_v5.yaml`, or a numbered new name
if that file exists.

```bash
cd /home/drm_ros2/ros2_ws/src/interact_feed
python3 -B scripts/fit_interact_sigma.py /home/drm_ros2/Data/rosbags_real/2026-11-26_1522_coexistence_11trk_georg_v5_with_interact
```

The values in `config/interact_v5.yaml` are fitted in-sample on the v5 recording (3611 of 4594 predictions used)
and assume a Gaussian per axis. The errors are not Gaussian: the median is about half and the 99th percentile about
1.1 times what the fitted Gaussian gives. Per-axis absolute error at `t + 1 s` [m]:

| point          | sigma | p50   | Gaussian p50 | p99   | Gaussian p99 |
|----------------|-------|-------|--------------|-------|--------------|
| head           | 0.260 | 0.085 | 0.175        | 0.737 | 0.671        |
| chest          | 0.221 | 0.073 | 0.149        | 0.639 | 0.570        |
| pelvis         | 0.214 | 0.068 | 0.145        | 0.615 | 0.552        |
| left_shoulder  | 0.277 | 0.084 | 0.187        | 0.779 | 0.713        |
| left_elbow     | 0.294 | 0.096 | 0.198        | 0.831 | 0.758        |
| left_wrist     | 0.323 | 0.108 | 0.218        | 0.898 | 0.832        |
| left_hand      | 0.340 | 0.111 | 0.229        | 0.949 | 0.876        |
| right_shoulder | 0.228 | 0.079 | 0.154        | 0.659 | 0.587        |
| right_elbow    | 0.263 | 0.101 | 0.177        | 0.756 | 0.677        |
| right_wrist    | 0.294 | 0.115 | 0.198        | 0.844 | 0.757        |
| right_hand     | 0.315 | 0.122 | 0.212        | 0.889 | 0.810        |

The Gaussian quantiles are those of `|e|`: `0.674 sigma` and `2.576 sigma`. The two predictions skipped for an error
above 2 m both come from right elbow tracker glitches about 220 s into the recording: in one the tracker jumps by 18 m
for one sample inside the truth window, in the other the model input holds the elbow at a position 20 m off. With them
the right elbow sigma would be 0.445 m.
