# SuperOdom offline SC-PGO

Loop closure for an existing SuperOdom trajectory; no odometry replay or endpoint
equality assumption. Scan Context proposes historical keyframes, coarse-to-fine
ICP checks local submaps, and a robust GTSAM SE(3) graph corrects all keyframes.
Interpolated world-frame corrections preserve the full input pose timestamps
and high-frequency relative motion between graph keyframes. Batch Levenberg–
Marquardt replaces SC-PGO's online iSAM2 scheduling for offline processing.

Build in the existing SuperOdom workspace with `colcon build --packages-select
superodom_sc_pgo --cmake-args -DBUILD_TESTING=ON`. Run `ctest --test-dir
build/superodom_sc_pgo --output-on-failure`.

Alternatively, build from the SuperOdom root with `podman build -f
superodom_sc_pgo/Dockerfile -t memo/superodom:sc-pgo-v1 .` (the default base image
is the calibrated SuperOdom image already used for these recordings). This
container includes the backend, configuration and geometry/graph regression test.

Run `ros2 run superodom_sc_pgo sc_pgo_offline request.yaml`. Request format:

```yaml
odometry: /mission/slam/odometry.csv
lidar: /mission/lidar
output: /mission/slam/sc_pgo
config: /ws/install/superodom_sc_pgo/share/superodom_sc_pgo/config/offline.yaml
T_body_lidar: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
overrides: {}  # optional values from config/offline.yaml
```

Odometry columns: `timestamp,x,y,z,qw,qx,qy,qz`. These are body poses in any fixed
world frame. The scan index `lidar_timestamps.csv` names little-endian float32
XYZI binary scans in the native LiDAR frame. `T_body_lidar` maps LiDAR points to
the body frame; it must be the actual mount, not necessarily identity. Scans
are timestamp matched within 50 ms. Current cached scans are rigid sweeps, not
deskewed, and the report records that limitation. For future live integration,
world-frame registered scans must be transformed back with the matching pose.

Defaults are maintained here, not in downstream data-processing packages.
Candidates must be separated by both time and path length. ICP uses independent
forward/reverse overlap, inlier RMSE and above-ground support checks, with Huber
loop factors. Similar vegetation can still produce false matches: inspect
`candidates.csv`, final `loops.csv` residuals and the rebuilt map before accepting
as reference data. No accepted loop is a valid outcome, not a reason to force a
start/end constraint. Loop closure cannot restore unobserved scene geometry.

Outputs: full `odometry.csv`, optimized `keyframes.csv`, `candidates.csv`,
`loops.csv`, `report.json`, and `effective_config.yaml`. The caller owns map
accumulation and preview rendering using this final full trajectory. Output is
an experiment alongside the frontend; never overwrite frontend products.

The reference Scan Context sources and license are retained; see THIRD_PARTY.md.
