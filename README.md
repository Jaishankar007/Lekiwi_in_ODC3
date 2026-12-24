# Objective 4 Combined (`Objective_4_Combined/`)

Unified integration of `Mobile_manipulator` (excluding `objective_2_Gireeshan`) and Jaishankar's `Warehouse-mujoco-slam` modules (excluding `nav_map3d`).

## Modules
- `sensor_suite.py`: Toggleable sensor suite (`2d_rgbd` physical 2D LiDAR + Base/Wrist RGB-D cameras <-> `3d_multiring` 24-ring 360° LiDAR, live toggle key `6`). Keeps wrist RGB-D active on demand whenever `PickController` runs.
- `dwa_navigator.py`: Dual-layer EDT costmap + 8-connected A\* + path smoother + Holonomic DWA (`planner=dwa`) with `1.0 cm` fine yaw docking handoff (`DOCK_ENGAGE_RADIUS = 0.18 m`), or centerline A\* (`planner=astar`).
- `combined_explorer.py`: Multi-phase autonomous exploration (`LIDAR -> DEPTH -> WRIST_DEPTH`) with selectable frontier engine: `bfs` (Reachable-BFS) or `naive_aa` (Quin et al. Naive Active Area incremental detector + `robust_dynamic`).
- `state_estimator.py`: 5-state 2D EKF fusing noisy 3-wheel LeKiwi / TidyBot encoders + IMU (`imu_quat`, `imu_gyro`).
- `grid_slam.py` & `mcl_localizer.py`: Log-odds correlative scan-matching `GridSLAM` and 300-particle vectorized `ParticleLocalizer` (MCL).
- `ergochair_actor.py` + `ergochair.xml`: Converts all 48 existing ODC3 chairs into selectable movable dynamic obstacles (`Ctrl + right-double-click` any chair or press `7` to cycle nearest; `Y/H/U/J` & `,/.` to move/rotate; `I` to auto-patrol) + IMU sensors + dual-robot selector (`1 / lekiwi`, `2 / tidybot`). Fallback spawns `Ergochair` in `warehouse`.
- `run_combined.py`: Single CLI runner supporting `interactive`, `explore`, `demo_dynamic`, and `change_detect` (Objective 1).

## Quick Commands (Default Workspace: `odc3`)
```powershell
# Interactive ODC3 with DWA + EKF + GridSLAM + ANY Selectable Moving Chair (press '6' for sensor toggle, '7' or Ctrl+double-click to select any chair)
.\.venv\Scripts\python.exe Objective_4_Combined\run_combined.py --robot 1 --planner dwa --use-ekf --use-slam

# Auto-patrol Dynamic Chair Demo on ODC3 (Stanford TidyBot + 3D multi-ring LiDAR + Holonomic DWA)
.\.venv\Scripts\python.exe Objective_4_Combined\run_combined.py --robot 2 --lidar-mode 3d_multiring --planner dwa --mode demo_dynamic

# Autonomous full frontier exploration on ODC3 using NaiveAA + multi-phase coverage
.\.venv\Scripts\python.exe Objective_4_Combined\run_combined.py --env odc3 --robot 2 --lidar-mode 2d_rgbd --mode explore --frontier naive_aa

# Object Change Detection workflow (Objective 1 on ODC3 with TidyBot)
.\.venv\Scripts\python.exe Objective_4_Combined\run_combined.py --env odc3 --robot 2 --mode change_detect
```
