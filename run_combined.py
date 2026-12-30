"""Objective 4 Combined Runner:
Unifies our Mobile_manipulator stack (excluding objective_2) with Jaishankar's modules:
- Dual Robots: 1 / lekiwi (real 3-wheel omni-drive IK) | 2 / tidybot (planar + elevated wrist)
- Dual Sensor Toggle (--lidar-mode 2d_rgbd | 3d_multiring, live toggle key `6`)
- Navigation & Avoidance: Dual-layer EDT Costmap + A* + Holonomic DWA + 1cm precision docking
- Localization & Mapping: Optional 5-state EKF + IMU + Correlative Scan-Matching GridSLAM + MCL
- Exploration: Reachable-BFS (`bfs`) or Naive Active Area (`naive_aa`) across LiDAR + Depth
- Vision Pick & Place: Camera-only wrist RGB-D 15-state PickController (double-click in MuJoCo)
- Dynamic Obstacle Demo: Optional movable `Ergochair` actor (`--dynamic-chair`, `--auto-chair`)
- Change Detection mode (`--mode change_detect`): Launches Objective 1 scan-compare workflow cleanly.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
import cv2
import mujoco
import mujoco.viewer
import numpy as np

COMB_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(COMB_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from Objective_4_Combined import config
from Objective_4_Combined.control.pick_controller import PickController
from Objective_4_Combined.control.tidybot_controller import TidyBotController
from Objective_4_Combined.map.occupancy_grid import OccupancyGridMap
from Objective_4_Combined.sensors.object_detector import CameraObjectDetector
from Objective_4_Combined.utils.input_handler import KeyboardHandler
from Objective_4_Combined.utils.visualizer import ViewerManager

from Objective_4_Combined.combined_explorer import create_combined_explorer
from Objective_4_Combined.dwa_navigator import CombinedNavigator
from Objective_4_Combined.ergochair_actor import (
    ROBOT_PROFILES,
    DynamicChairController,
    _apply_base_spawn,
    load_combined_model,
    resolve_robot_choice,
)
from Objective_4_Combined.grid_slam import GridSLAM
from Objective_4_Combined.mcl_localizer import ParticleLocalizer
from Objective_4_Combined.revolving_door_actor import (
    DOOR_DEFAULT_SPEED,
    ODC3_DOOR_XY,
    RevolvingDoorController,
)
from Objective_4_Combined.sensor_suite import UnifiedSensorSuite
from Objective_4_Combined.state_estimator import BaseStateEstimator


def _update_occupancy_grid_any_lidar(
    grid_map: OccupancyGridMap,
    rx: float,
    ry: float,
    ryaw: float,
    lidar_pkt: dict,
    lidar_origin_xy: tuple[float, float],
    depth_occ: np.ndarray | None,
    depth_free: np.ndarray | None,
    wrist_occ: np.ndarray | None,
    wrist_free: np.ndarray | None,
) -> None:
    """Update OccupancyGridMap seamlessly for both 270-ray 2D LiDAR and 360-ray 3D Multi-Ring LiDAR."""
    ranges = lidar_pkt.get("ranges_2d")
    angles = lidar_pkt.get("angles")
    max_r = float(lidar_pkt.get("max_range", config.LIDAR_MAX_RANGE))

    if ranges is not None and len(ranges) == config.LIDAR_NUM_RAYS:
        grid_map.update(
            rx, ry, ryaw, ranges, depth_occ,
            lidar_origin_xy=lidar_origin_xy,
            depth_free_xy=depth_free,
            wrist_depth_points_xy=wrist_occ,
            wrist_depth_free_xy=wrist_free,
        )
        return

    # 360-ray multi-ring projection into grid_map.lidar_grid, then fuse depth layers cleanly
    if ranges is not None and angles is not None:
        ox, oy = lidar_origin_xy
        clear_cap = min(max_r - 0.15, float(config.LIDAR_MAX_RANGE))
        for a, r in zip(angles, ranges):
            if np.isnan(r):
                continue
            ang = ryaw + float(a)
            cos_a, sin_a = math.cos(ang), math.sin(ang)
            is_hit = np.isfinite(r) and (r < max_r - 0.1)
            ray_d = min(float(r), clear_cap) if is_hit else clear_cap
            n_steps = int(ray_d / (grid_map.res * 0.5))
            if n_steps > 1:
                dists = np.linspace(grid_map.res * 0.5, ray_d - grid_map.res * 0.5, n_steps)
                xs = np.floor((ox + dists * cos_a - grid_map.origin) / grid_map.res).astype(int)
                ys = np.floor((oy + dists * sin_a - grid_map.origin) / grid_map.res).astype(int)
                v = (xs >= 0) & (xs < grid_map.dim) & (ys >= 0) & (ys < grid_map.dim)
                grid_map.lidar_grid[ys[v], xs[v]] = grid_map.FREE
            if is_hit:
                hx, hy = grid_map.world_to_grid(ox + float(r) * cos_a, oy + float(r) * sin_a)
                if grid_map.in_bounds(hx, hy):
                    grid_map.lidar_grid[hy, hx] = grid_map.OCCUPIED

    # Let OccupancyGridMap execute robot-footprint clear, depth layer updates, and layer fusion
    grid_map.update(
        rx, ry, ryaw, None, depth_occ,
        lidar_origin_xy=lidar_origin_xy,
        depth_free_xy=depth_free,
        wrist_depth_points_xy=wrist_occ,
        wrist_depth_free_xy=wrist_free,
    )


def _save_frontier_png(grid_map: OccupancyGridMap, trajectory: list[tuple[float, float]], out_png: str) -> None:
    """Saves a top-down 800x800 PNG snapshot of fused LiDAR/Depth occupancy and driven path."""
    img = np.full((grid_map.dim, grid_map.dim, 3), 140, dtype=np.uint8)
    img[grid_map.grid == grid_map.FREE] = (245, 245, 245)
    img[grid_map.lidar_grid == grid_map.OCCUPIED] = (25, 25, 25)
    img[grid_map.depth_grid == grid_map.OCCUPIED] = (140, 30, 140)
    img[grid_map.wrist_depth_grid == grid_map.OCCUPIED] = (160, 60, 20)

    if len(trajectory) > 1:
        pts = [grid_map.world_to_grid(wx, wy) for wx, wy in trajectory]
        for p1, p2 in zip(pts[:-1], pts[1:]):
            if grid_map.in_bounds(*p1) and grid_map.in_bounds(*p2):
                cv2.line(img, p1, p2, (255, 110, 20), 1)

    img = cv2.flip(img, 0)
    vis = cv2.resize(img, (800, 800), interpolation=cv2.INTER_NEAREST)
    out_dir = os.path.dirname(out_png)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(out_png, vis)
    print(f"[Map] Saved explored map PNG to '{out_png}'")


def save_exploration_outputs(
    grid_map: OccupancyGridMap,
    trajectory: list[tuple[float, float]],
    out_map_path: str,
    curr_x: float,
    curr_y: float,
    curr_yaw: float,
    include_wrist: bool = False,
) -> None:
    """Saves fused .npz + PNGs for frontier, LiDAR, Base Depth, and optional Wrist Depth."""
    grid_map.save_to_disk(out_map_path)
    stem = os.path.splitext(out_map_path)[0]
    _save_frontier_png(grid_map, trajectory, stem + "_frontier.png")
    lidar_img, base_img, wrist_img = grid_map.render_all_sensor_images(curr_x, curr_y, curr_yaw)
    cv2.imwrite(stem + "_lidar.png", lidar_img)
    cv2.imwrite(stem + "_depth.png", base_img)
    if include_wrist:
        cv2.imwrite(stem + "_wrist_depth.png", wrist_img)
        print(
            f"[Map] Saved separate sensor PNGs: '{stem}_lidar.png', "
            f"'{stem}_depth.png' & '{stem}_wrist_depth.png'"
        )
    else:
        print(f"[Map] Saved separate sensor PNGs: '{stem}_lidar.png' & '{stem}_depth.png'")


def _print_controls(lidar_mode: str, planner: str, has_chair: bool, has_door: bool = False) -> None:
    print("\n================ Objective 4 Combined ================")
    print(f"Sensor Mode : {lidar_mode}  (Press '6' in viewer to toggle 2d_rgbd <-> 3d_multiring)")
    print(f"Nav Planner : {planner}")
    print("Goal Move   : Double-click empty floor in MuJoCo (when gripper is empty)")
    print("Pick/Place  : Double-click on/near floor object to pick; double-click floor spot to place when holding")
    if has_chair:
        print("Select Chair: Ctrl + right-double-click any ODC3 chair, OR press '7' to cycle nearest chairs")
        print("Move Chair  : Y/H (+X/-X), U/J (+Y/-Y), ,/. (rotate), I (toggle auto-patrol)")
    if has_door:
        print(f"Revolving Dr: {ODC3_DOOR_XY} | Double-click across door to transit | Key '0' pauses/resumes spin")
    print("Standard    : Arrows (drive), W/S/A/D/R/F (arm), O/C (grip), L/V/K/P/8/9")
    print("======================================================\n")


def run_simulation(args) -> None:
    if args.mode == "change_detect":
        from Objective_4_Combined.change_detect_runner import run_change_detect_combined
        run_change_detect_combined(args)
        return

    os.chdir(REPO_ROOT)
    config.configure_environment(args.env)
    robot_type = resolve_robot_choice(args.robot, args.env, args.headless)
    r_prof = ROBOT_PROFILES[robot_type]

    prev_rad = config.MAP_ROBOT_RADIUS_M
    prev_zc = config.ROBOT_MAX_Z_CLEARANCE
    config.MAP_ROBOT_RADIUS_M = r_prof["map_robot_radius"]
    config.ROBOT_MAX_Z_CLEARANCE = r_prof["max_z_clearance"]

    # On ODC3 (both proper and randomized chairs), make all 48 chairs selectable & movable in interactive / demo_dynamic
    has_odc3_chairs = args.env.startswith("odc3") and (args.mode in ("interactive", "demo_dynamic")) and (not args.no_dynamic_chairs)
    add_chair = args.dynamic_chair or (args.mode == "demo_dynamic") or has_odc3_chairs
    auto_chair = args.auto_chair or (args.mode == "demo_dynamic")
    use_random_chairs = config.RANDOM_CHAIRS or bool(getattr(args, "random_chairs", False))
    use_revolving_door = bool(getattr(args, "revolving_door", False) or (args.mode == "demo_door"))

    try:
        model, spawn_override = load_combined_model(
            config.SCENE_XML_PATH,
            robot_type=robot_type,
            add_dynamic_chair=add_chair,
            add_pick_props=(args.mode != "change_detect"),
            add_imu=True,
            random_chairs=use_random_chairs,
            chair_seed=getattr(args, "chair_seed", None),
            add_revolving_door=use_revolving_door,
        )
        data = mujoco.MjData(model)
        controller = TidyBotController(model, data)

        if spawn_override is not None or r_prof["arm_qpos"] is not None:
            if spawn_override is not None:
                _apply_base_spawn(model, data, spawn_override)
            if r_prof["arm_qpos"] is not None:
                for idx, qv in enumerate(r_prof["arm_qpos"], start=1):
                    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{idx}")
                    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"joint_{idx}")
                    if jid >= 0:
                        data.qpos[int(model.jnt_qposadr[jid])] = qv
                    if aid >= 0:
                        data.ctrl[aid] = qv
                mujoco.mj_forward(model, data)
            controller._sync_ctrl_to_qpos()
            controller.target_pos_rel, controller.target_quat_rel = controller._settle_and_capture_target()

        navigator = CombinedNavigator(planner_mode=args.planner)
        pick_controller = PickController(model, data)
        grid_map = OccupancyGridMap()

        # Sensor suite (toggleable 2d_rgbd <-> 3d_multiring)
        sensors = UnifiedSensorSuite(
            model,
            exclude_body_id=controller.base_body_id,
            initial_mode=args.lidar_mode,
            multiring_max_z=r_prof["lidar_max_z"],
        )
        detector = CameraObjectDetector(model)

        # Estimation, Scan-Matching SLAM & MCL Localization
        lidar_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, config.LIDAR_SITE_NAME)
        bp0, bq0 = controller._get_base_world_pose()
        sp0 = data.site_xpos[lidar_site_id].copy()
        lidar_rel0, _ = controller._world_to_base(sp0, np.array([1.0, 0.0, 0.0, 0.0]), bp0, bq0)
        lidar_offset = (float(lidar_rel0[0]), float(lidar_rel0[1]))

        estimator = BaseStateEstimator(model, data, controller) if (args.use_ekf or args.use_slam or args.use_mcl) else None
        half_m = config.MAP_SIZE_M * 0.5
        slam = GridSLAM(res=0.08, xlim=(-half_m, half_m), ylim=(-half_m, half_m), lidar_offset=lidar_offset) if args.use_slam else None
        mcl = None
        if args.use_mcl:
            if args.mcl_map and os.path.isfile(args.mcl_map):
                loaded_slam = GridSLAM.load_map(args.mcl_map)
                mcl = ParticleLocalizer.from_slam(loaded_slam)
                x0, y0, yaw0 = controller.get_base_xy_yaw()
                mcl.reset_around(x0, y0, yaw0)
            else:
                print("[MCL] Note: --use-mcl enabled without --mcl-map; initializing MCL after SLAM builds map.")

        chair_patrol_span = 0.40 if "odc3" in args.env else 1.15
        chair_ctrl = DynamicChairController(
            model, data, auto_patrol=auto_chair, patrol_span_y=chair_patrol_span, initial_chair_name=args.chair_name
        )
        door_ctrl = RevolvingDoorController(
            model,
            data,
            door_xy=ODC3_DOOR_XY,
            speed=float(getattr(args, "door_speed", DOOR_DEFAULT_SPEED)),
        ) if use_revolving_door else None
        if door_ctrl is not None and door_ctrl.enabled:
            navigator.sync_door_zones(door_ctrl.get_door_zones(), door_ctrl.get_door_omegas())

        explorer = None
        if args.mode == "explore":
            explorer = create_combined_explorer(
                args.frontier,
                navigator,
                cover_depth=True,
                cover_wrist_depth=(robot_type == "tidybot"),
                min_cluster_size=3,
            )

        show_viewer = not args.headless
        visualizer = ViewerManager(model) if show_viewer else None
        kb = KeyboardHandler() if show_viewer else None
        if visualizer is not None and kb is not None:
            kb.start()
            _print_controls(sensors.mode, args.planner, chair_ctrl.enabled, has_door=bool(door_ctrl and door_ctrl.enabled))
            # On heavy scenes like ODC3, default extra OpenCV feeds off (toggle live with 8 / 9 / P)
            visualizer.show_base_cam = False
            visualizer.show_wrist_cam = False
            if args.mode == "explore":
                visualizer.show_map = False

        # For headless `--mode demo_dynamic`: automatically navigate down the aisle past the patrolling chair!
        if args.mode == "demo_dynamic" and not show_viewer:
            x0, y0, _ = controller.get_base_xy_yaw()
            goal_xy = (2.0, -2.0) if "odc3" in args.env else (2.2, y0)
            navigator.set_goal(goal_xy[0], goal_xy[1], grid_map=grid_map)
            print(f"[DemoDynamic] Autonomous goal -> ({goal_xy[0]:.2f}, {goal_xy[1]:.2f}) while chair patrols!")

        demo_door_legs = [(5.20, 1.95), (7.075, 0.25)]
        demo_door_stage = 0 if args.mode == "demo_door" else -1
        demo_door_wait_step = 50

        step_count = 0
        latest_lidar_pkt: dict = {"mode": sensors.mode, "ranges_2d": None, "local_points_3d": None, "world_points_3d": None}
        latest_depth_occ = None
        latest_depth_free = None
        latest_wrist_occ = None
        latest_wrist_free = None
        prev_ekf_pose = estimator.x[:3].copy() if estimator is not None else None
        key6_was_down = False
        done_explore = False
        trajectory: list[tuple[float, float]] = []
        saved_explore_outputs = False
        out_map_path = (
            args.save_map
            if args.save_map
            else os.path.join(COMB_DIR, "maps", f"{args.env}_{robot_type}_map.npz")
        )

        def _save_explore_now() -> None:
            nonlocal saved_explore_outputs
            if explorer is None or saved_explore_outputs:
                return
            cx, cy, cyaw = controller.get_base_xy_yaw()
            save_exploration_outputs(
                grid_map,
                trajectory,
                out_map_path,
                cx,
                cy,
                cyaw,
                include_wrist=(robot_type == "tidybot"),
            )
            saved_explore_outputs = True

        def _step_once() -> bool:
            nonlocal step_count, latest_lidar_pkt, latest_depth_occ, latest_depth_free, latest_wrist_occ, latest_wrist_free
            nonlocal prev_ekf_pose, key6_was_down, done_explore, mcl
            nonlocal demo_door_stage, demo_door_wait_step

            pressed = kb.pressed_keys if kb is not None else set()

            if demo_door_stage >= 0 and demo_door_stage < len(demo_door_legs):
                if not navigator.active and step_count >= demo_door_wait_step:
                    gx_d, gy_d = demo_door_legs[demo_door_stage]
                    navigator.set_goal(gx_d, gy_d, grid_map=grid_map)
                    print(f"[DemoDoor] Leg {demo_door_stage + 1}/{len(demo_door_legs)} -> ({gx_d:.2f}, {gy_d:.2f})")
                    demo_door_stage += 1
                    demo_door_wait_step = step_count + 150

            # Runtime toggle key '6' -> switch 2d_rgbd <-> 3d_multiring
            k6 = "6" in pressed
            if k6 and not key6_was_down:
                sensors.toggle_mode()
            key6_was_down = k6

            if viewer_ref[0] is not None and visualizer is not None and kb is not None:
                from pynput import keyboard as _kb
                is_hold = pick_controller.is_holding_object(controller)
                ctrl_held = any(k in pressed for k in (_kb.Key.ctrl, _kb.Key.ctrl_l, _kb.Key.ctrl_r))
                act = visualizer.check_double_click_action(viewer_ref[0], data, is_holding=is_hold, kb_handler=kb)
                if act is not None:
                    kind, payload = act
                    if ctrl_held and chair_ctrl.enabled:
                        px = float(payload[0])
                        py = float(payload[1])
                        if not chair_ctrl.select_nearest_to(px, py, max_dist=1.20):
                            print("[Chair] No chair within 1.2m of clicked spot.")
                    elif kind in ("pick", "pick_hint"):
                        pick_controller.start_pick(payload, navigator=navigator, controller=controller, grid_map=grid_map)
                    elif kind == "place":
                        pick_controller.start_place(payload, navigator=navigator, controller=controller, grid_map=grid_map)
                    elif kind == "move":
                        if pick_controller.active:
                            pick_controller.cancel("floor goal selected")
                        if demo_door_stage >= 0:
                            demo_door_stage = len(demo_door_legs)
                        if door_ctrl is not None:
                            door_ctrl.reset()
                        navigator.set_goal(float(payload[0]), float(payload[1]), grid_map=grid_map)

            if explorer is not None:
                rx, ry, ryaw = (
                    tuple(float(v) for v in estimator.x[:3])
                    if (estimator is not None and args.use_ekf and not args.use_slam)
                    else controller.get_base_xy_yaw()
                )
                sim_t = float(data.time)
                if not trajectory or math.hypot(rx - trajectory[-1][0], ry - trajectory[-1][1]) >= 0.15:
                    trajectory.append((rx, ry))
                if step_count % config.LIDAR_UPDATE_STEPS == 0:
                    explorer.update(grid_map, rx, ry, ryaw, sim_t)
                    if explorer.state == "DONE":
                        _save_explore_now()
                        return True
                vx_e, vy_e, wz_e = explorer.compute_velocity(
                    rx, ry, ryaw, latest_lidar_pkt.get("ranges_2d"), grid_map
                )
                controller.step_base_velocity(vx_e, vy_e, wz_e)
                controller.target_ctrl[:] = controller.target_ctrl
                data.ctrl[:] = controller.target_ctrl
            else:
                door_pass_vel = None
                if door_ctrl is not None and door_ctrl.enabled:
                    if navigator.active and navigator.goal_xy is not None:
                        rx_d, ry_d, ryaw_d = controller.get_base_xy_yaw()
                        door_pass_vel = door_ctrl.compute_pass_command(
                            rx_d,
                            ry_d,
                            ryaw_d,
                            (float(navigator.goal_xy[0]), float(navigator.goal_xy[1])),
                            waypoints=navigator.waypoints,
                        )
                    else:
                        door_ctrl.reset()
                controller.update(
                    pressed,
                    navigator=navigator,
                    latest_ranges_2d=latest_lidar_pkt.get("ranges_2d"),
                    avoid_enabled=(visualizer.obs_avoid_enabled if visualizer is not None else True),
                    grid_map=grid_map,
                    pick_controller=pick_controller,
                    base_vel_override=door_pass_vel,
                )

            rx_now, ry_now, _ = controller.get_base_xy_yaw()
            chair_ctrl.update(pressed, controller.target_ctrl, robot_xy=(rx_now, ry_now))
            if door_ctrl is not None and door_ctrl.enabled:
                door_ctrl.step_actuators(pressed, controller.target_ctrl)
            mujoco.mj_step(model, data)
            step_count += 1

            if estimator is not None and step_count % 5 == 0:
                estimator.step_ekf(5.0 * model.opt.timestep)

            # LiDAR & Map & DWA live obstacles (20 Hz for 2d_rgbd, 10 Hz for 3d_multiring)
            lidar_stride = config.LIDAR_UPDATE_STEPS * (2 if sensors.mode == "3d_multiring" else 1)
            if step_count % lidar_stride == 0:
                if visualizer is None or visualizer.lidar_enabled:
                    latest_lidar_pkt = sensors.scan_lidar(data)
                else:
                    latest_lidar_pkt = {"mode": sensors.mode, "ranges_2d": None, "local_points_3d": None, "world_points_3d": None}

                # Feed live 3D obstacle points (LiDAR + Depth in 2d_rgbd, or multi-ring hits in 3d_multiring)
                obs_chunks = []
                w_pts = latest_lidar_pkt.get("world_points_3d")
                if w_pts is not None and len(w_pts) > 0:
                    obs_chunks.append(w_pts)
                if latest_depth_occ is not None and len(latest_depth_occ) > 0:
                    z_col = np.full((len(latest_depth_occ), 1), 0.25, dtype=np.float64)
                    obs_chunks.append(np.hstack([latest_depth_occ, z_col]))
                navigator.update_live_obstacles(np.vstack(obs_chunks) if obs_chunks else None)
                if door_ctrl is not None and door_ctrl.enabled:
                    navigator.update_door_omegas(door_ctrl.get_door_omegas())

                # Choose pose source: SLAM/EKF when enabled, else ground-truth controller pose
                using_est = False
                if slam is not None and latest_lidar_pkt.get("ranges_2d") is not None and estimator is not None:
                    map_pose = slam.update(
                        estimator.x[:3],
                        latest_lidar_pkt["angles"],
                        latest_lidar_pkt["ranges_2d"],
                        max_range=latest_lidar_pkt["max_range"],
                        estimator=estimator,
                    )
                    rx, ry, ryaw = float(map_pose[0]), float(map_pose[1]), float(map_pose[2])
                    using_est = True
                    if args.use_mcl and mcl is None and slam.scan_count >= 15:
                        mcl = ParticleLocalizer.from_slam(slam)
                        mcl.reset_around(rx, ry, ryaw)
                elif mcl is not None and estimator is not None and prev_ekf_pose is not None and latest_lidar_pkt.get("ranges_2d") is not None:
                    delta = ParticleLocalizer.motion_delta_from_poses(prev_ekf_pose, estimator.x[:3])
                    est = mcl.update(
                        delta, latest_lidar_pkt["angles"], latest_lidar_pkt["ranges_2d"],
                        max_range=latest_lidar_pkt["max_range"], estimator=estimator,
                    )
                    prev_ekf_pose = estimator.x[:3].copy()
                    rx, ry, ryaw = float(est[0]), float(est[1]), float(est[2])
                    using_est = True
                elif estimator is not None and args.use_ekf:
                    rx, ry, ryaw = float(estimator.x[0]), float(estimator.x[1]), float(estimator.x[2])
                    using_est = True
                else:
                    rx, ry, ryaw = controller.get_base_xy_yaw()

                if using_est:
                    cy, sy = math.cos(ryaw), math.sin(ryaw)
                    lidar_xy = (
                        rx + cy * lidar_offset[0] - sy * lidar_offset[1],
                        ry + sy * lidar_offset[0] + cy * lidar_offset[1],
                    )
                else:
                    lidar_xy = (
                        float(data.site_xpos[lidar_site_id][0]),
                        float(data.site_xpos[lidar_site_id][1]),
                    )
                _update_occupancy_grid_any_lidar(
                    grid_map, rx, ry, ryaw, latest_lidar_pkt, lidar_xy,
                    latest_depth_occ, latest_depth_free, latest_wrist_occ, latest_wrist_free,
                )

                if visualizer is not None:
                    if step_count % (lidar_stride * 2) == 0:
                        grid_map.show_window(
                            rx, ry, ryaw,
                            path_world=navigator.waypoints if navigator.active else None,
                            goal_xy=navigator.goal_xy if navigator.active else None,
                            visible=visualizer.show_map,
                        )
                        if args.mode == "explore":
                            grid_map.show_sensor_windows(rx, ry, ryaw, show_wrist_depth=(robot_type == "tidybot"))

                    pick_pos = (
                        pick_controller.est_obj_pos.copy()
                        if (pick_controller.active and pick_controller.est_obj_pos is not None)
                        else (
                            pick_controller.pick_hint_w.copy()
                            if (pick_controller.active and pick_controller.pick_hint_w is not None)
                            else None
                        )
                    )
                    place_pos = (
                        np.array(
                            [
                                pick_controller.place_target_w[0],
                                pick_controller.place_target_w[1],
                                pick_controller.place_surface_z + 0.006,
                            ]
                        )
                        if (pick_controller.active and pick_controller.place_target_w is not None)
                        else None
                    )
                    with viewer_ref[0].lock():
                        visualizer.render_overlays(
                            viewer_ref[0], data, latest_lidar_pkt.get("local_points_3d"),
                            navigator.goal_xy if navigator.active else None,
                            pick_target_pos=pick_pos, place_target_pos=place_pos,
                        )
                        if chair_ctrl.enabled and viewer_ref[0].user_scn.ngeom < viewer_ref[0].user_scn.maxgeom:
                            cxyz = chair_ctrl.get_xyz()
                            if cxyz is not None:
                                mujoco.mjv_initGeom(
                                    viewer_ref[0].user_scn.geoms[viewer_ref[0].user_scn.ngeom],
                                    type=mujoco.mjtGeom.mjGEOM_SPHERE,
                                    size=[0.075, 0, 0],
                                    pos=[float(cxyz[0]), float(cxyz[1]), 1.15],
                                    mat=np.eye(3).flatten(),
                                    rgba=[1.0, 0.45, 0.05, 0.90],
                                )
                                viewer_ref[0].user_scn.ngeom += 1

            # RGB-D Cameras: depth at 5 Hz idle (20 Hz during active pick), RGB only when window/pick needs it
            need_pick_vision = pick_controller.needs_wrist_rgbd()
            cam_interval = 25 if need_pick_vision else (config.CAMERA_UPDATE_STEPS * 2)
            if step_count % cam_interval == 0:
                in_rgbd_mode = (sensors.mode == "2d_rgbd")
                show_b = visualizer.show_base_cam if visualizer is not None else False
                show_w = visualizer.show_wrist_cam if visualizer is not None else False
                need_wrist_depth = (args.mode == "explore" and robot_type == "tidybot")

                if in_rgbd_mode or need_pick_vision or show_b or show_w:
                    active_cams = []
                    rgb_cams = set()
                    depth_cams = set()
                    if in_rgbd_mode or show_b:
                        active_cams.append("base")
                        if in_rgbd_mode:
                            depth_cams.add("base")
                        if show_b:
                            rgb_cams.add("base")
                    if need_wrist_depth or need_pick_vision or show_w:
                        active_cams.append("wrist")
                        if need_wrist_depth or need_pick_vision:
                            depth_cams.add("wrist")
                        if show_w or need_pick_vision:
                            rgb_cams.add("wrist")

                    cam_out = sensors.cameras.capture(
                        data, active_cameras=active_cams, rgb_cameras=rgb_cams, depth_cameras=depth_cams
                    )

                    if in_rgbd_mode and "base" in cam_out and "depth" in cam_out["base"]:
                        latest_depth_occ, latest_depth_free = sensors.cameras.depth_to_obstacle_and_free_points(
                            data, cam_out["base"]["depth"], camera_name="base", stride=4
                        )
                    elif not in_rgbd_mode:
                        latest_depth_occ, latest_depth_free = None, None

                    if in_rgbd_mode and "wrist" in cam_out and "depth" in cam_out["wrist"]:
                        max_rw = 2.8 if robot_type == "tidybot" else 2.0
                        latest_wrist_occ, latest_wrist_free = sensors.cameras.depth_to_obstacle_and_free_points(
                            data, cam_out["wrist"]["depth"], camera_name="wrist", stride=4, max_range=max_rw
                        )
                    elif not in_rgbd_mode:
                        latest_wrist_occ, latest_wrist_free = None, None

                    if need_pick_vision and "wrist" in cam_out:
                        w_out = cam_out["wrist"]
                        if "rgb" in w_out and "depth" in w_out:
                            ee_pos_w, _ = controller._get_ee_world_pose()
                            locked_pos = pick_controller.est_obj_pos
                            hint = (
                                locked_pos
                                if locked_pos is not None
                                else pick_controller.pick_hint_w
                            )
                            dets = detector.detect_objects(
                                data, w_out["rgb"], w_out["depth"], camera_name="wrist",
                                hint_pos_w=hint, ee_pos_w=ee_pos_w,
                            )
                            target_det = None
                            if dets and hint is not None:
                                if locked_pos is not None:
                                    # Tight tracking gate once locked onto the object
                                    if float(np.linalg.norm(dets[0].center_w - locked_pos)) <= 0.11:
                                        target_det = dets[0]
                                else:
                                    # Initial click selection: pick closest detected object near user click
                                    dxy = float(np.hypot(dets[0].center_w[0] - hint[0], dets[0].center_w[1] - hint[1]))
                                    dz = abs(float(dets[0].center_w[2] - hint[2]))
                                    if dxy <= 0.25 and dz <= 0.14:
                                        target_det = dets[0]
                                if target_det is not None:
                                    pick_controller.update_vision(target_det, controller)
                            if show_w:
                                w_out["rgb"] = detector.draw_detections(w_out["rgb"], dets, target_det=target_det)

                    if visualizer is not None:
                        disp = {
                            k: v for k, v in cam_out.items()
                            if ((k == "base" and visualizer.show_base_cam) or (k == "wrist" and visualizer.show_wrist_cam))
                            and "rgb" in v
                        }
                        sensors.cameras.show_windows(disp)
                elif not in_rgbd_mode:
                    latest_depth_occ, latest_depth_free = None, None
                    latest_wrist_occ, latest_wrist_free = None, None

            return False

        viewer_ref = [None]
        try:
            if show_viewer:
                with mujoco.viewer.launch_passive(model, data, key_callback=visualizer.key_callback) as viewer:
                    viewer_ref[0] = viewer
                    while viewer.is_running() and step_count < args.max_steps:
                        t0 = time.perf_counter()
                        if _step_once():
                            break
                        if step_count % max(8, round(args.speed * 10)) == 0:
                            viewer.sync()
                        elapsed = time.perf_counter() - t0
                        sleep_t = (model.opt.timestep / max(args.speed, 0.1)) - elapsed
                        if sleep_t > 0:
                            time.sleep(sleep_t)
            else:
                while step_count < args.max_steps:
                    if _step_once():
                        break
                    if args.mode == "demo_dynamic" and not navigator.active and step_count > 100:
                        print(f"[DemoDynamic] Reached target safely around dynamic chair in {step_count} steps!")
                        break
                    if args.mode == "demo_door" and demo_door_stage >= len(demo_door_legs) and not navigator.active:
                        print(f"[DemoDoor] Completed round-trip transit through Revolving Door in {step_count} steps!")
                        break
        finally:
            if kb is not None:
                kb.stop()
            sensors.close()
            grid_map.close()

        # Print brief run summary
        rx, ry, ryaw = controller.get_base_xy_yaw()
        print(
            f"\n[Objective_4_Combined] Finished env={args.env} robot={robot_type} mode={args.mode} "
            f"sensor={sensors.mode} planner={args.planner} steps={step_count} pose=({rx:.2f}, {ry:.2f}, {ryaw:.2f})"
        )
        if slam is not None:
            print(f"[GridSLAM] scans={slam.scan_count} last_match_score={slam.last_match_score:.2f}")
        if chair_ctrl.enabled:
            print(f"[DynamicChair] final_xy={chair_ctrl.get_xy()}")
    finally:
        config.MAP_ROBOT_RADIUS_M = prev_rad
        config.ROBOT_MAX_Z_CLEARANCE = prev_zc


def main() -> None:
    parser = argparse.ArgumentParser(description="Objective 4 Combined: Integrated Mobile Manipulator Stack")
    parser.add_argument("--env", default="odc3", choices=list(config.ENV_PROFILES.keys()), help="odc3 (proper chairs) or odc3_random (random chairs each run)")
    parser.add_argument("--robot", default=None, help="1 / lekiwi (default) or 2 / tidybot")
    parser.add_argument("--lidar-mode", default="2d_rgbd", choices=["2d_rgbd", "3d_multiring"], help="Toggle sensor suite")
    parser.add_argument("--planner", default="dwa", choices=["dwa", "astar"], help="Holonomic DWA vs Centerline A*")
    parser.add_argument("--frontier", default="bfs", choices=["bfs", "naive_aa"], help="Frontier detector backend")
    parser.add_argument(
        "--mode",
        default="interactive",
        choices=["interactive", "explore", "demo_dynamic", "demo_door", "change_detect"],
        help="Workflow mode",
    )
    parser.add_argument("--revolving-door", "--rolling-door", dest="revolving_door", action="store_true", help="Attach 4-wing revolving door across ODC3 NE gateway")
    parser.add_argument("--door-speed", type=float, default=DOOR_DEFAULT_SPEED, help="Revolving door angular velocity (rad/s)")
    parser.add_argument("--use-ekf", action="store_true", help="Enable 5-state EKF + IMU pose estimation")
    parser.add_argument("--use-slam", action="store_true", help="Enable correlative scan-matching GridSLAM")
    parser.add_argument("--use-mcl", action="store_true", help="Enable Particle Filter MCL")
    parser.add_argument("--mcl-map", default=None, help="Optional saved GridSLAM .npz map path for MCL")
    parser.add_argument("--dynamic-chair", action="store_true", help="Enable movable ODC3 chairs")
    parser.add_argument("--no-dynamic-chairs", action="store_true", help="Keep all ODC3 chairs static")
    parser.add_argument("--random-chairs", action="store_true", help="Randomize ODC3 chair positions (also set by --env odc3_random)")
    parser.add_argument("--chair-seed", type=int, default=None, help="Optional RNG seed for random chair layout")
    parser.add_argument("--chair-name", default=None, help="Initial ODC3 chair name substring to select")
    parser.add_argument("--auto-chair", action="store_true", help="Auto-patrol selected chair across aisle")
    parser.add_argument("--demo-move", action="append", default=[], help="Optional explicit moves name:x:y[:z] for change_detect")
    parser.add_argument("--manual-change", action="store_true", help="Pause after Scan 1 for manual object dragging instead of random auto-move")
    parser.add_argument("--random-seed", type=int, default=None, help="Optional RNG seed for random post-Scan-1 object movement")
    parser.add_argument("--headless", action="store_true", help="Run without viewer windows")
    parser.add_argument("--speed", type=float, default=1.0, help="Viewer playback speed")
    parser.add_argument("--max-steps", type=int, default=300000, help="Max simulation steps")
    parser.add_argument("--save-map", default=None, help="Optional .npz output path for --mode explore maps")
    args = parser.parse_args()
    run_simulation(args)


if __name__ == "__main__":
    main()
