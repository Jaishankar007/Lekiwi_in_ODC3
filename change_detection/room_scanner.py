"""
Objective 1: Autonomous 3D Room Scanning (RGB-D Point Cloud) & Moved Object Detection.

Ported to ODC3 (with chairs) and Warehouse, with interchangeable robots:
  1 / lekiwi  -> LeKiwi Robot (low chassis cameras; scans floor & lower bays)
  2 / tidybot -> Stanford TidyBot (elevated forward wrist camera; scans tabletops & floor)

Workflow (`--mode full`, default):
  1. Selected robot autonomously explores the room (LiDAR -> Base Depth -> Wrist Depth),
     storing a colored 3D point cloud (.ply/.npz) and displaying the 3D point cloud.
  2. Simulation pauses in interactive mode so you can move any object(s) on desks or floor
     (Ctrl + Right/Left-Drag in MuJoCo, or terminal `move <name> <x> <y> [z]`).
  3. Press Enter in terminal (or 'G' in MuJoCo window) to run Scan 2 autonomously from
     where Scan 1 finished.
  4. Compares Scan 1 vs Scan 2 purely from 3D point clouds to determine whether any
     object moved, and visualizes exact From -> To 3D positions.
"""

import argparse
import json
import os
import queue
import sys
import threading
import time
import xml.etree.ElementTree as ET
import mujoco
import mujoco.viewer
import numpy as np

OBJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(OBJ_DIR)
SCANS_DIR = os.path.join(OBJ_DIR, "scans")
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from Objective_4_Combined import config
from Objective_4_Combined.control.tidybot_controller import TidyBotController
from Objective_4_Combined.map.occupancy_grid import OccupancyGridMap
from Objective_4_Combined.navigation.frontier_explorer import FrontierExplorer
from Objective_4_Combined.navigation.goal_navigator import AutonomousNavigator
from Objective_4_Combined.change_detection.change_detector import detect_object_changes, format_change_report
from Objective_4_Combined.change_detection.point_cloud import (
    PointCloudAccumulator,
    load_point_cloud,
    load_scan_data,
    save_point_cloud,
    visualize_changes_3d,
    visualize_point_cloud,
)
from Objective_4_Combined.change_detection.scan_profiles import SCAN_ROBOT_PROFILES, apply_base_spawn as _apply_base_spawn
from Objective_4_Combined.sensors.camera_rgbd import CameraRGBD
from Objective_4_Combined.sensors.lidar_2d import Lidar2D
from Objective_4_Combined.utils.visualizer import ViewerManager

ROBOT_ALIASES = {
    "1": "lekiwi",
    "lekiwi": "lekiwi",
    "2": "tidybot",
    "tidybot": "tidybot",
    "stanford": "tidybot",
    "standford": "tidybot",
}

# Movable freejoint props placed cleanly along ODC3 floor aisles (accessible to both LeKiwi & TidyBot)
ODC3_DEMO_PROPS = [
    ("floor_red_box",    "box",      (6.75, -1.10, 0.06),  (0.065, 0.065, 0.06), "0.92 0.16 0.16 1"),
    ("floor_blue_cyl",   "cylinder", (6.75,  1.10, 0.065), (0.058, 0.065),       "0.14 0.45 0.92 1"),
    ("floor_green_box",  "box",      (5.20, -1.70, 0.06),  (0.065, 0.065, 0.06), "0.16 0.80 0.28 1"),
    ("floor_orange_box", "box",      (3.10, -2.30, 0.06),  (0.065, 0.065, 0.06), "0.95 0.50 0.12 1"),
    ("floor_yellow_box", "box",      (4.80,  1.70, 0.06),  (0.065, 0.065, 0.06), "0.95 0.82 0.14 1"),
    ("floor_purple_box", "box",      (1.90,  2.30, 0.06),  (0.065, 0.065, 0.06), "0.70 0.22 0.86 1"),
]


def _resolve_robot_choice(raw_robot: str | None, env_name: str, headless: bool) -> str:
    """Resolves `--robot` (1/lekiwi or 2/tidybot) or prompts interactively."""
    if raw_robot is not None:
        key = raw_robot.strip().lower()
        if key not in ROBOT_ALIASES:
            raise ValueError(f"Invalid --robot '{raw_robot}'. Use: 1/lekiwi or 2/tidybot.")
        return ROBOT_ALIASES[key]

    default_bot = "lekiwi"
    if headless or not sys.stdin.isatty():
        return default_bot

    print(f"\nSelect scanning robot for '{env_name}':")
    print("  1. LeKiwi Robot (omni-drive + low chassis camera) [recommended]")
    print("  2. Stanford TidyBot (planar base + elevated wrist camera)")
    try:
        ans = input(f"Enter choice [1/2] (default {'2' if default_bot == 'tidybot' else '1'}): ").strip().lower()
    except EOFError:
        ans = ""
    if not ans:
        return default_bot
    return ROBOT_ALIASES.get(ans, default_bot)


def _load_objective1_model(
    scene_xml_path: str,
    robot_type: str,
    inject_odc3_props: bool = True,
    random_chairs: bool = False,
    chair_seed: int | None = None,
) -> tuple[mujoco.MjModel, tuple[float, float, float] | None]:
    """Loads workspace XML with selectable robot (`lekiwi` or `tidybot`) and ODC3 tabletop props."""
    is_odc3 = "odc3" in os.path.basename(scene_xml_path).lower()
    if robot_type == "lekiwi" and not (is_odc3 and (inject_odc3_props or random_chairs)):
        return mujoco.MjModel.from_xml_path(scene_xml_path), None

    tree = ET.parse(scene_xml_path)
    root = tree.getroot()
    spawn_override: tuple[float, float, float] | None = None

    if robot_type != "lekiwi":
        target_xml = SCAN_ROBOT_PROFILES[robot_type]["xml_file"]
        for inc in root.findall("include"):
            if inc.get("file") in ("lekiwi_robot.xml", "lekiwi.xml"):
                inc.set("file", target_xml)
        for kf in list(root.findall("keyframe")):
            root.remove(kf)
        if is_odc3:
            spawn_override = (6.95, -2.00, float(np.pi))

    if is_odc3 and inject_odc3_props:
        wb = root.find("worldbody")
        if wb is not None:
            for name, gtype, pos, size, rgba in ODC3_DEMO_PROPS:
                body = ET.SubElement(
                    wb, "body", {"name": name, "pos": f"{pos[0]} {pos[1]} {pos[2]}"}
                )
                ET.SubElement(body, "freejoint")
                ET.SubElement(
                    body,
                    "geom",
                    {
                        "type": gtype,
                        "size": " ".join(str(s) for s in size),
                        "mass": "0.08",
                        "rgba": rgba,
                        "friction": "1.2 0.01 0.001",
                    },
                )

    tmp_xml = os.path.join(REPO_ROOT, f"_tmp_obj4_scan_{robot_type}.xml")
    tree.write(tmp_xml, encoding="unicode")
    try:
        if random_chairs and is_odc3:
            from Objective_4_Combined.ergochair_actor import randomize_odc3_chairs_in_spec
            spec = mujoco.MjSpec.from_file(tmp_xml)
            randomize_odc3_chairs_in_spec(spec, seed=chair_seed)
            model = spec.compile()
        else:
            model = mujoco.MjModel.from_xml_path(tmp_xml)
    finally:
        if os.path.exists(tmp_xml):
            os.remove(tmp_xml)
    return model, spawn_override


def get_free_bodies(model: mujoco.MjModel) -> list[dict]:
    """Returns movable freejoint bodies (for interactive user repositioning helper only)."""
    bodies = []
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            b_id = int(model.jnt_bodyid[j])
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b_id) or f"body_{b_id}"
            qadr = int(model.jnt_qposadr[j])
            vadr = int(model.jnt_dofadr[j])
            bodies.append({"name": name, "body_id": b_id, "qpos_adr": qadr, "dof_adr": vadr})
    return bodies


def move_free_body(model: mujoco.MjModel, data: mujoco.MjData, name: str, xyz: tuple[float, float, float | None]):
    """Teleports a movable freejoint body safely to a new position in MuJoCo."""
    for info in get_free_bodies(model):
        if info["name"] == name:
            qadr = info["qpos_adr"]
            vadr = info["dof_adr"]
            new_z = float(data.qpos[qadr + 2]) if xyz[2] is None else float(xyz[2])
            data.qpos[qadr : qadr + 3] = [float(xyz[0]), float(xyz[1]), new_z]
            data.qvel[vadr : vadr + 6] = 0.0
            mujoco.mj_forward(model, data)
            print(f"[RoomEdit] Moved '{name}' -> ({xyz[0]:+.3f}, {xyz[1]:+.3f}, {new_z:+.3f})")
            return True
    print(f"[RoomEdit] Body '{name}' not found. Type 'list' to see movable objects.")
    return False


def run_single_scan(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    controller: TidyBotController,
    lidar: Lidar2D,
    cameras: CameraRGBD,
    robot_type: str,
    scan_label: str,
    voxel_size: float,
    max_steps: int,
    viewer_ctx=None,
    visualizer: ViewerManager | None = None,
    sim_speed: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Autonomously explores the room and accumulates a multi-camera 3D colored point cloud."""
    r_prof = SCAN_ROBOT_PROFILES[robot_type]
    use_wrist = bool(r_prof.get("use_wrist_cam", True))

    navigator = AutonomousNavigator()
    grid_map = OccupancyGridMap()
    explorer = FrontierExplorer(
        navigator,
        min_cluster_size=3,
        cover_depth=True,
        cover_wrist_depth=use_wrist,
        min_depth_cluster_size=8,
    )
    pc_acc = PointCloudAccumulator(
        model,
        camera_name="base",
        voxel_size=voxel_size,
        min_depth=r_prof["base_min_depth"],
        max_depth=3.5,
        max_z=1.65,
    )

    lidar_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, config.LIDAR_SITE_NAME)
    latest_lidar_ranges = None
    latest_depth_points = None
    latest_depth_free_points = None
    latest_wrist_depth_points = None
    latest_wrist_depth_free_points = None
    latest_points_3d = None
    sync_stride = 8
    target_frame_wall = (sync_stride * float(model.opt.timestep)) / max(0.1, float(sim_speed))
    frame_start = time.perf_counter()
    last_log_t = -5.0
    scan_start_sim_t = float(data.time)

    print(
        f"\n[{scan_label}] Starting autonomous 3D point cloud scan with {r_prof['label']}..."
    )
    try:
        for step_count in range(1, max_steps + 1):
            if viewer_ctx is not None and not viewer_ctx.is_running():
                break

            curr_x, curr_y, curr_yaw = controller.get_base_xy_yaw()
            vx, vy, wz = explorer.compute_velocity(
                curr_x, curr_y, curr_yaw, latest_lidar_ranges, grid_map
            )
            controller.step_base_velocity(vx, vy, wz)
            data.ctrl[:] = controller.target_ctrl
            mujoco.mj_step(model, data)

            if step_count % config.LIDAR_UPDATE_STEPS == 0:
                latest_lidar_ranges, latest_points_3d, _ = lidar.scan(data)
                curr_x, curr_y, curr_yaw = controller.get_base_xy_yaw()
                lidar_xy = (
                    float(data.site_xpos[lidar_site_id][0]),
                    float(data.site_xpos[lidar_site_id][1]),
                )
                grid_map.update(
                    curr_x,
                    curr_y,
                    curr_yaw,
                    latest_lidar_ranges,
                    latest_depth_points,
                    lidar_origin_xy=lidar_xy,
                    depth_free_xy=latest_depth_free_points,
                    wrist_depth_points_xy=latest_wrist_depth_points,
                    wrist_depth_free_xy=latest_wrist_depth_free_points,
                )
                explorer.update(grid_map, curr_x, curr_y, curr_yaw, float(data.time))

                if viewer_ctx is not None and visualizer is not None:
                    if step_count % (config.LIDAR_UPDATE_STEPS * 2) == 0:
                        grid_map.show_sensor_windows(
                            curr_x,
                            curr_y,
                            curr_yaw,
                            path_world=navigator.waypoints if navigator.active else None,
                            goal_xy=navigator.goal_xy if navigator.active else None,
                            visible=visualizer.show_map,
                            show_wrist_depth=use_wrist,
                        )
                    with viewer_ctx.lock():
                        visualizer.render_overlays(
                            viewer_ctx,
                            data,
                            latest_points_3d,
                            navigator.goal_xy if navigator.active else None,
                        )

                elapsed_scan = float(data.time) - scan_start_sim_t
                if (elapsed_scan - last_log_t) >= 5.0:
                    last_log_t = elapsed_scan
                    print(
                        f"[{scan_label}] t={elapsed_scan:5.1f}s | {explorer.phase}/{explorer.state:10s} | "
                        f"pos=({curr_x:+.2f}, {curr_y:+.2f}) | raw_pts={pc_acc.approx_points}",
                        flush=True,
                    )

                if explorer.state == "DONE":
                    break

            if step_count % (config.CAMERA_UPDATE_STEPS * 2) == 0:
                capture_3d = True
                cams_req = ["base", "wrist"] if use_wrist else ["base"]
                rgb_req = {"base", "wrist"} if (capture_3d and use_wrist) else ({"base"} if capture_3d else set())
                depth_req = {"base", "wrist"} if use_wrist else {"base"}
                rgbd = cameras.capture(
                    data,
                    cams_req,
                    rgb_cameras=rgb_req,
                    depth_cameras=depth_req,
                )
                curr_x, curr_y, _ = controller.get_base_xy_yaw()
                if "base" in rgbd and "depth" in rgbd["base"]:
                    latest_depth_points, latest_depth_free_points = (
                        cameras.depth_to_obstacle_and_free_points(
                            data,
                            rgbd["base"]["depth"],
                            "base",
                            min_range=r_prof["base_min_depth"],
                            max_range=3.2,
                        )
                    )
                    if capture_3d and "rgb" in rgbd["base"]:
                        pc_acc.add_frame(
                            data,
                            rgbd["base"]["rgb"],
                            rgbd["base"]["depth"],
                            robot_xy=(curr_x, curr_y),
                            robot_clear_radius=r_prof["obs_clear_radius"],
                            camera_name="base",
                            min_depth=r_prof["base_min_depth"],
                            max_depth=3.5,
                        )
                if use_wrist and "wrist" in rgbd and "depth" in rgbd["wrist"]:
                    latest_wrist_depth_points, latest_wrist_depth_free_points = (
                        cameras.depth_to_obstacle_and_free_points(
                            data,
                            rgbd["wrist"]["depth"],
                            "wrist",
                            min_range=r_prof["wrist_min_depth"],
                            max_range=3.4,
                        )
                    )
                    if capture_3d and "rgb" in rgbd["wrist"]:
                        pc_acc.add_frame(
                            data,
                            rgbd["wrist"]["rgb"],
                            rgbd["wrist"]["depth"],
                            robot_xy=(curr_x, curr_y),
                            robot_clear_radius=r_prof["obs_clear_radius"],
                            camera_name="wrist",
                            min_depth=r_prof["wrist_min_depth"],
                            max_depth=3.4,
                        )

            if viewer_ctx is not None and (step_count % sync_stride == 0):
                viewer_ctx.sync()
                remaining = target_frame_wall - (time.perf_counter() - frame_start)
                time.sleep(max(0.001, remaining))
                frame_start = time.perf_counter()
    finally:
        controller.step_base_velocity(0.0, 0.0, 0.0)
        data.ctrl[:] = controller.target_ctrl
        grid_map.close()

    pts, cols = pc_acc.get_point_cloud()
    cam_pos, cam_fwd = pc_acc.get_camera_poses()
    print(f"[{scan_label}] Scan finished ({explorer.state}): {len(pts)} 3D voxels captured.")
    return pts, cols, cam_pos, cam_fwd


def render_diff_markers_in_mujoco(viewer_ctx, report: dict):
    """Draws Red (old position) and Green (new position) markers inside MuJoCo viewer."""
    with viewer_ctx.lock():
        viewer_ctx.user_scn.ngeom = 0
        for item in report.get("moved", []):
            for pos, rgba in (
                (item["from_xyz"], [1.0, 0.15, 0.15, 0.85]),
                (item["to_xyz"], [0.1, 0.95, 0.25, 0.85]),
            ):
                if viewer_ctx.user_scn.ngeom >= viewer_ctx.user_scn.maxgeom:
                    break
                mujoco.mjv_initGeom(
                    viewer_ctx.user_scn.geoms[viewer_ctx.user_scn.ngeom],
                    type=mujoco.mjtGeom.mjGEOM_SPHERE,
                    size=[0.045, 0, 0],
                    pos=pos,
                    mat=np.eye(3).flatten(),
                    rgba=rgba,
                )
                viewer_ctx.user_scn.ngeom += 1
        for item in report.get("removed", []):
            if viewer_ctx.user_scn.ngeom >= viewer_ctx.user_scn.maxgeom:
                break
            mujoco.mjv_initGeom(
                viewer_ctx.user_scn.geoms[viewer_ctx.user_scn.ngeom],
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=[0.045, 0, 0],
                pos=item["center_xyz"],
                mat=np.eye(3).flatten(),
                rgba=[1.0, 0.15, 0.15, 0.85],
            )
            viewer_ctx.user_scn.ngeom += 1
        for item in report.get("added", []):
            if viewer_ctx.user_scn.ngeom >= viewer_ctx.user_scn.maxgeom:
                break
            mujoco.mjv_initGeom(
                viewer_ctx.user_scn.geoms[viewer_ctx.user_scn.ngeom],
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=[0.045, 0, 0],
                pos=item["center_xyz"],
                mat=np.eye(3).flatten(),
                rgba=[1.0, 0.65, 0.0, 0.85],
            )
            viewer_ctx.user_scn.ngeom += 1


def wait_for_object_repositioning(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    controller: TidyBotController,
    viewer_ctx,
    start_scan2_flag: dict,
):
    """Keeps physics stepping gently while user drags objects in MuJoCo or uses terminal commands."""
    cmd_queue: queue.Queue[str] = queue.Queue()
    stop_input = threading.Event()

    def _stdin_loop():
        while not stop_input.is_set():
            try:
                line = input()
                cmd_queue.put(line.strip())
                if line.strip().lower() in ("", "rescan", "scan2", "go", "done"):
                    break
            except EOFError:
                break

    print("\n================ REPOSITION OBJECTS ================")
    print("You can now change the position of objects in the room:")
    print("  1) In the MuJoCo window: hold Ctrl + Right-Drag (or Left-Drag) any object")
    print("  2) Or type in this terminal:")
    print("       list                         -> show movable objects & positions")
    print("       move <name> <x> <y> [z]      -> move object to (x, y, z)")
    print("  3) When ready for Scan 2: press ENTER here OR press 'G' in the MuJoCo window.")
    print("====================================================\n")

    t = threading.Thread(target=_stdin_loop, daemon=True)
    t.start()

    sync_stride = 8
    step_i = 0
    while viewer_ctx.is_running() and not start_scan2_flag["go"]:
        controller.step_base_velocity(0.0, 0.0, 0.0)
        data.ctrl[:] = controller.target_ctrl
        mujoco.mj_step(model, data)
        step_i += 1

        while not cmd_queue.empty():
            cmd = cmd_queue.get_nowait()
            low = cmd.lower()
            if low in ("", "rescan", "scan2", "go", "done"):
                start_scan2_flag["go"] = True
                break
            elif low == "list":
                bodies = get_free_bodies(model)
                print(f"\n[Objects] {len(bodies)} movable bodies:")
                for b in bodies:
                    q = b["qpos_adr"]
                    print(
                        f"  {b['name']:24s} pos=({data.qpos[q]:+.3f}, {data.qpos[q+1]:+.3f}, {data.qpos[q+2]:+.3f})"
                    )
            elif low.startswith("move "):
                parts = cmd.split()
                if len(parts) in (4, 5):
                    try:
                        bname = parts[1]
                        mx, my = float(parts[2]), float(parts[3])
                        mz = float(parts[4]) if len(parts) == 5 else None
                        move_free_body(model, data, bname, (mx, my, mz))
                    except ValueError:
                        print("[RoomEdit] Invalid coordinates. Usage: move <name> <x> <y> [z]")
                else:
                    print("[RoomEdit] Usage: move <name> <x> <y> [z]")
            else:
                print("[RoomEdit] Unknown command. Use 'list', 'move <name> <x> <y> [z]', or press ENTER.")

        if step_i % sync_stride == 0:
            viewer_ctx.sync()
            time.sleep(0.014)

    stop_input.set()


def parse_demo_moves(specs: list[str]) -> list[tuple[str, float, float, float | None]]:
    moves = []
    for raw in specs:
        parts = raw.split(":")
        if len(parts) not in (3, 4):
            raise ValueError(f"Invalid --demo-move '{raw}'. Expected name:x:y or name:x:y:z")
        name = parts[0]
        x, y = float(parts[1]), float(parts[2])
        z = float(parts[3]) if len(parts) == 4 else None
        moves.append((name, x, y, z))
    return moves
