# Objective 4 Combined — Features, Commands & Parameters

Run all commands from the repository root (`F:\Project\UST\Mobile_manipulator`).

---

## Completed & Verified Features

### 1. Autonomous Full Frontier Exploration (100% ODC3) *(Verified)*
Explores the entire ODC3 workspace (`LIDAR -> Base Depth -> Wrist Depth` for TidyBot) and saves `.npz`, `_lidar.png`, `_depth.png`, and `_frontier.png` inside `Objective_4_Combined\maps\` upon completion.

```powershell
.\.venv\Scripts\python.exe Objective_4_Combined\run_combined.py --env odc3 --robot 1 --mode explore --frontier bfs
```
- Optional combinations: `--env odc3_random`, `--robot 2`, `--frontier naive_aa`, `--planner astar`, `--save-map Objective_4_Combined\maps\custom.npz`, `--speed 2.0`, `--headless`

---

### 2. Autonomous Vision-Guided Pick and Place *(Verified)*
Right-double-click on or near a floor object (`pick_red_cube`, `pick_green_cube`, `pick_blue_cyl`, `pick_yellow_cube`) to drive over, identify it via Wrist RGB-D (`CameraObjectDetector`), grasp it, and right-double-click any floor spot while holding to place it there.

```powershell
.\.venv\Scripts\python.exe Objective_4_Combined\run_combined.py --env odc3 --robot 1 --mode interactive
```
- Press `9` in the MuJoCo window to show/hide the live Wrist RGB-D detection feed.
- Optional combinations: `--env odc3_random`, `--robot 2`, `--planner astar`, `--use-ekf --use-slam`

---

### 3. 3D Room Scanning & Object Change Detection (100% ODC3) *(Verified)*
Runs Scan 1 (`LIDAR + Depth` 3D colored point cloud), repositions floor props randomly (or waits for manual moves), resets to initial pose, runs Scan 2, and outputs moved object coordinates (`change_report.json` & `diff_3d.png`) in `Objective_4_Combined\scans\`.

```powershell
.\.venv\Scripts\python.exe Objective_4_Combined\run_combined.py --env odc3 --robot 1 --mode change_detect
```
- **Manual move mode** (drag objects after Scan 1, then press `G` or `Enter` for Scan 2):
  ```powershell
  .\.venv\Scripts\python.exe Objective_4_Combined\run_combined.py --env odc3 --robot 1 --mode change_detect --manual-change
  ```
- **Explicit scripted object moves:**
  ```powershell
  .\.venv\Scripts\python.exe Objective_4_Combined\run_combined.py --env odc3 --robot 1 --mode change_detect --demo-move floor_red_box:6.10:-0.75:0.06
  ```
- Optional combinations: `--env odc3_random`, `--robot 2`, `--random-seed 42`, `--speed 2.0`, `--headless`

---

## Remaining Features to Test / Verify

### 4. Autonomous Navigation & Obstacle Avoidance
Drives autonomously using the dual-layer EDT costmap + Holonomic DWA (`dwa`) or Centerline A* (`astar`) while avoiding moving ODC3 chairs.

```powershell
.\.venv\Scripts\python.exe Objective_4_Combined\run_combined.py --env odc3 --robot 1 --mode demo_dynamic --planner dwa
```
- Interactive mode: right-double-click empty floor to set a navigation goal; press `7` or `Ctrl + Right-double-click` any chair to select it, `Y/H/U/J` & `,/.` to move/rotate it, `I` to toggle auto-patrol, and `K` to toggle obstacle avoidance.
- Optional combinations: `--env odc3_random`, `--planner astar`, `--chair-name <substr>`, `--auto-chair`, `--no-dynamic-chairs`

---

### 5. Real-Time Dual-Sensor Mapping (`2d_rgbd` ↔ `3d_multiring` + EKF / GridSLAM / MCL)
Switches live between planar 2D LiDAR + RGB-D cameras (`2d_rgbd`) and 24-ring 360° 3D LiDAR (`3d_multiring`), with optional EKF + IMU, Correlative Scan-Matching GridSLAM, and Particle Filter MCL localization.

```powershell
.\.venv\Scripts\python.exe Objective_4_Combined\run_combined.py --env odc3 --robot 1 --lidar-mode 2d_rgbd --use-ekf --use-slam
```
- Press `6` in the MuJoCo window to toggle `2d_rgbd` ↔ `3d_multiring` live.
- Optional combinations: `--lidar-mode 3d_multiring`, `--use-mcl`, `--mcl-map <path.npz>`

---

### 6. Multi-Robot Support (Robot 1 LeKiwi + Robot 2 Stanford TidyBot)
Switches seamlessly between LeKiwi (`1` / `lekiwi`) and Stanford TidyBot (`2` / `tidybot`), automatically adjusting base kinematics, collision radius, Z-clearance, and Wrist Depth exploration.

```powershell
.\.venv\Scripts\python.exe Objective_4_Combined\run_combined.py --env odc3 --robot 2 --lidar-mode 2d_rgbd --planner dwa
```
- Compare with LeKiwi: replace `--robot 2` with `--robot 1`.

---

### 7. Interactive Teleoperation & Simulation Workspaces *(Workspaces Verified; Display Teleop Pending QA)*
Switch between proper ODC3 chair positions (`odc3`) and freshly randomized collision-free ODC3 chair positions on every launch (`odc3_random`), with full keyboard teleoperation.

- **ODC3 with proper chair positions:**
  ```powershell
  .\.venv\Scripts\python.exe Objective_4_Combined\run_combined.py --env odc3 --robot 1
  ```
- **ODC3 with random chair positions (different layout each run):**
  ```powershell
  .\.venv\Scripts\python.exe Objective_4_Combined\run_combined.py --env odc3_random --robot 1
  ```

---

## All Tunable CLI Parameters (`run_combined.py`)

| Parameter | Allowed Values / Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--env` | `odc3`, `odc3_random` | `odc3` | Workspace chair layout: proper ODC3 chairs (`odc3`) or collision-free random chairs every run (`odc3_random`). |
| `--robot` | `1`, `lekiwi`, `2`, `tidybot`, `stanford`, `standford` | `1` (`lekiwi`) | Select robot platform: LeKiwi (`1`) or Stanford TidyBot (`2`). |
| `--mode` | `interactive`, `explore`, `demo_dynamic`, `change_detect` | `interactive` | Run teleop/click nav/pick-place, full frontier exploration, patrolling chair demo, or 2-scan 3D change detection. |
| `--lidar-mode` | `2d_rgbd`, `3d_multiring` | `2d_rgbd` | Planar 2D LiDAR + RGB-D cameras vs 24-ring 360° 3D LiDAR (toggle live with `6`). |
| `--planner` | `dwa`, `astar` | `dwa` | Local/global planner: EDT Costmap + Holonomic DWA (`dwa`) or Centerline A* (`astar`). |
| `--frontier` | `bfs`, `naive_aa` | `bfs` | Exploration frontier detector: Reachable-BFS (`bfs`) or Naive Active Area (`naive_aa`). |
| `--use-ekf` | flag | off | Enable 5-state EKF + IMU pose estimation. |
| `--use-slam` | flag | off | Enable correlative scan-matching GridSLAM. |
| `--use-mcl` | flag | off | Enable 300-particle Monte Carlo Localization (MCL). |
| `--mcl-map` | `<path.npz>` | `None` | Pre-saved GridSLAM `.npz` map path for `--use-mcl`. |
| `--dynamic-chair` | flag | auto in ODC3 `interactive`/`demo_dynamic` | Enable movable ODC3 chairs. |
| `--no-dynamic-chairs` | flag | off | Keep all 48 ODC3 chairs static. |
| `--random-chairs` | flag | off | Randomize ODC3 chairs even when `--env odc3` is specified. |
| `--chair-seed` | `<int>` | `None` | Fixed RNG seed for reproducible random chair layouts (`None` = random every run). |
| `--chair-name` | `<string>` | `None` | Initial ODC3 chair name substring to pre-select. |
| `--auto-chair` | flag | off (`on` in `demo_dynamic`) | Auto-patrol the selected chair across the aisle. |
| `--demo-move` | `<name>:<x>:<y>[:z]` (repeatable) | `[]` | Explicit object placement(s) between Scan 1 and Scan 2 in `--mode change_detect`. |
| `--manual-change` | flag | off | Pause after Scan 1 in `change_detect` for manual dragging/moves instead of auto-randomizing. |
| `--random-seed` | `<int>` | `None` | Fixed RNG seed for post-Scan-1 random prop moves in `--mode change_detect`. |
| `--save-map` | `<path.npz>` | `Objective_4_Combined\maps\<env>_<robot>_map.npz` | Custom output path for 2D maps saved upon `--mode explore` completion. |
| `--speed` | `<float>` | `1.0` | MuJoCo viewer playback speed multiplier. |
| `--max-steps` | `<int>` | `300000` | Maximum simulation steps before exit. |
| `--headless` | flag | off | Run without MuJoCo or OpenCV GUI windows. |

---

## Live Interactive Keyboard & Mouse Controls

| Control | Action |
| :--- | :--- |
| **Right Double-Click** (empty floor) | Autonomous navigation to clicked floor spot (when gripper is empty) |
| **Right Double-Click** (on/near floor prop) | Autonomous vision-guided pick (Wrist RGB-D) |
| **Right Double-Click** (any floor spot while holding) | Autonomous placement at clicked floor spot |
| **Arrow Keys** / **`N`**, **`M`** | Drive forward/back, turn left/right, strafe left/right |
| **`W`/`S`**, **`A`/`D`**, **`R`/`F`** | Move arm X, Y, Z in base frame |
| **`Q`/`E`**, **`T`/`G`**, **`Z`/`X`** | Wrist Yaw, Pitch, Roll |
| **`O`** / **`C`** | Open / Close gripper |
| **`Backspace`** | Reset robot pose |
| **`6`** | Live toggle sensor suite (`2d_rgbd` ↔ `3d_multiring`) |
| **`7`** or **`Ctrl + Right Double-Click`** | Select nearest / clicked ODC3 chair |
| **`Y`/`H`**, **`U`/`J`**, **`,`/`.`**, **`I`** | Move selected chair (`+X/-X`, `+Y/-Y`), rotate, or toggle auto-patrol |
| **`L`** / **`V`** / **`K`** | Toggle LiDAR / LiDAR dots / Obstacle avoidance |
| **`P`** / **`8`** / **`9`** | Toggle 2D occupancy map / Base RGB-D window / Wrist RGB-D window |
