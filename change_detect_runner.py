"""Objective 4 Combined wrapper for 3D Room Scanning & Object Change Detection.

Reuses Objective 1's dual-sensor point cloud scanner and 3D change detector,
adding automatic collision-free random object movement after Scan 1 by default
(while preserving `--demo-move` and `--manual-change` options).
"""

from __future__ import annotations

import json
import math
import os
import random
import time
import mujoco
import mujoco.viewer
import numpy as np

from Objective_4_Combined import config
from Objective_4_Combined.control.tidybot_controller import TidyBotController
from Objective_4_Combined.change_detection.change_detector import detect_object_changes, format_change_report
from Objective_4_Combined.change_detection.point_cloud import (
    load_scan_data,
    save_point_cloud,
    visualize_changes_3d,
    visualize_point_cloud,
)
from Objective_4_Combined.change_detection.room_scanner import (
    _load_objective1_model,
    get_free_bodies,
    move_free_body,
    parse_demo_moves,
    render_diff_markers_in_mujoco,
    run_single_scan,
    wait_for_object_repositioning,
)
from Objective_4_Combined.change_detection.scan_profiles import (
    SCAN_ROBOT_PROFILES,
    apply_base_spawn as _apply_base_spawn,
)
from Objective_4_Combined.sensors.camera_rgbd import CameraRGBD
from Objective_4_Combined.sensors.lidar_2d import Lidar2D
from Objective_4_Combined.utils.visualizer import ViewerManager

COMB_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(COMB_DIR)
SCANS_DIR = os.path.join(COMB_DIR, "scans")


def _body_support_geoms(model: mujoco.MjModel, data: mujoco.MjData, body_id: int) -> set[int]:
    """Return geom IDs currently supporting `body_id`."""
    support: set[int] = set()
    for ci in range(data.ncon):
        c = data.contact[ci]
        b1 = int(model.geom_bodyid[c.geom1])
        b2 = int(model.geom_bodyid[c.geom2])
        if b1 == body_id and b2 != body_id:
            support.add(int(c.geom2))
        elif b2 == body_id and b1 != body_id:
            support.add(int(c.geom1))
    return support


def _is_valid_placement(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_id: int,
    support_geoms: set[int],
    is_floor_prop: bool,
) -> bool:
    """Ensure moved body touches its support surface cleanly with no obstacle/wall collisions."""
    support_hits = 0
    for ci in range(data.ncon):
        c = data.contact[ci]
        b1 = int(model.geom_bodyid[c.geom1])
        b2 = int(model.geom_bodyid[c.geom2])
        if b1 != body_id and b2 != body_id:
            continue
        other_g = int(c.geom2 if b1 == body_id else c.geom1)
        other_b = int(model.geom_bodyid[other_g])
        nz = abs(float(c.frame[2]))  # contact normal z-component
        is_floor_tile = is_floor_prop and other_b == 0 and nz > 0.90
        if other_g in support_geoms or is_floor_tile:
            if float(c.dist) < -0.005:
                return False
            support_hits += 1
        else:
            return False
    return support_hits >= 1


def randomize_objects_after_scan1(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    pts1: np.ndarray,
    robot_xy: tuple[float, float],
    robot_type: str,
    seed: int | None = None,
) -> list[str]:
    """Randomly relocate 2-3 scanned movable props to valid collision-free spots."""
    rng = random.Random(seed)
    mujoco.mj_forward(model, data)
    free_bodies = get_free_bodies(model)
    if not free_bodies:
        print("[RoomEdit] No movable freejoint objects found to randomize.")
        return []

    # Prefer props that were actually observed in Scan 1 (and within robot height visibility)
    scored: list[tuple[int, dict]] = []
    for b in free_bodies:
        q = b["qpos_adr"]
        bx, by, bz = float(data.qpos[q]), float(data.qpos[q + 1]), float(data.qpos[q + 2])
        if robot_type == "lekiwi" and bz > 0.45:
            continue
        hits = 0
        if pts1 is not None and len(pts1) > 0:
            dxy = np.hypot(pts1[:, 0] - bx, pts1[:, 1] - by)
            dz = np.abs(pts1[:, 2] - bz)
            hits = int(np.sum((dxy <= 0.16) & (dz <= 0.12)))
        scored.append((hits, b))

    if not scored:
        scored = [(0, b) for b in free_bodies]

    observed = [b for hits, b in scored if hits >= 8]
    pool = observed if len(observed) >= 2 else [b for _, b in scored]
    rng.shuffle(pool)

    num_to_move = min(len(pool), rng.randint(2, 3) if len(pool) >= 3 else len(pool))
    rx, ry = float(robot_xy[0]), float(robot_xy[1])
    moved_names: list[str] = []

    for b in pool[:num_to_move]:
        qadr = b["qpos_adr"]
        vadr = b["dof_adr"]
        orig_pos = data.qpos[qadr : qadr + 3].copy()
        orig_quat = data.qpos[qadr + 3 : qadr + 7].copy()
        x0, y0, z0 = float(orig_pos[0]), float(orig_pos[1]), float(orig_pos[2])

        mujoco.mj_forward(model, data)
        support_geoms = _body_support_geoms(model, data, b["body_id"])
        is_floor_prop = z0 <= 0.15

        # Current XY positions of all other movable props
        other_xys = [
            (float(data.qpos[o["qpos_adr"]]), float(data.qpos[o["qpos_adr"] + 1]))
            for o in free_bodies
            if o["body_id"] != b["body_id"]
        ]

        placed = False
        for _ in range(180):
            dist = rng.uniform(0.42, 0.95)
            ang = rng.uniform(-math.pi, math.pi)
            nx = x0 + dist * math.cos(ang)
            ny = y0 + dist * math.sin(ang)

            if math.hypot(nx - rx, ny - ry) < 0.55:
                continue
            if any(math.hypot(nx - ox, ny - oy) < 0.36 for ox, oy in other_xys):
                continue

            data.qpos[qadr : qadr + 3] = [nx, ny, z0]
            data.qpos[qadr + 3 : qadr + 7] = orig_quat
            data.qvel[vadr : vadr + 6] = 0.0
            mujoco.mj_forward(model, data)

            if _is_valid_placement(model, data, b["body_id"], support_geoms, is_floor_prop):
                placed = True
                moved_names.append(b["name"])
                print(
                    f"[RoomEdit] Randomly moved '{b['name']}' from ({x0:+.3f}, {y0:+.3f}) "
                    f"-> ({nx:+.3f}, {ny:+.3f}, {z0:+.3f}) [dist={dist:.2f}m]"
                )
                break

        if not placed:
            data.qpos[qadr : qadr + 3] = orig_pos
            data.qpos[qadr + 3 : qadr + 7] = orig_quat
            data.qvel[vadr : vadr + 6] = 0.0
            mujoco.mj_forward(model, data)

    return moved_names


def _reset_robot_to_initial_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    controller: TidyBotController,
    initial_pose: tuple[float, float, float],
) -> None:
    """Reset mobile base back to its initial spawn pose with zero residual velocity."""
    for jname in ("joint_x", "joint_y", "joint_th"):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            data.qvel[int(model.jnt_dofadr[jid])] = 0.0
    _apply_base_spawn(model, data, controller, initial_pose)
    controller.step_base_velocity(0.0, 0.0, 0.0)
    print(
        f"[Scan 2] Reset robot to initial position ({initial_pose[0]:+.2f}, {initial_pose[1]:+.2f}, yaw={initial_pose[2]:+.2f})"
    )


def run_change_detect_combined(args) -> None:
    """Run Objective 4 3D Room Scanning & Object Change Detection."""
    os.chdir(REPO_ROOT)
    config.configure_environment(args.env)

    raw_robot = args.robot or "1"
    robot_type = "tidybot" if raw_robot.strip().lower() in ("2", "tidybot", "stanford", "standford") else "lekiwi"
    r_prof = SCAN_ROBOT_PROFILES[robot_type]

    os.makedirs(SCANS_DIR, exist_ok=True)
    stem = f"{args.env}_{robot_type}"
    scan1_ply = os.path.join(SCANS_DIR, f"{stem}_scan1.ply")
    scan1_npz = os.path.join(SCANS_DIR, f"{stem}_scan1.npz")
    scan1_png = os.path.join(SCANS_DIR, f"{stem}_scan1_3d.png")
    scan2_ply = os.path.join(SCANS_DIR, f"{stem}_scan2.ply")
    scan2_npz = os.path.join(SCANS_DIR, f"{stem}_scan2.npz")
    diff_png = os.path.join(SCANS_DIR, f"{stem}_diff_3d.png")
    report_json = os.path.join(SCANS_DIR, f"{stem}_change_report.json")

    prev_radius = config.MAP_ROBOT_RADIUS_M
    prev_z_clear = config.ROBOT_MAX_Z_CLEARANCE
    config.MAP_ROBOT_RADIUS_M = r_prof["map_robot_radius"]
    config.ROBOT_MAX_Z_CLEARANCE = r_prof["max_z_clearance"]

    use_random_chairs = config.RANDOM_CHAIRS or bool(getattr(args, "random_chairs", False))
    model, spawn_override = _load_objective1_model(
        config.SCENE_XML_PATH,
        robot_type=robot_type,
        inject_odc3_props=True,
        random_chairs=use_random_chairs,
        chair_seed=getattr(args, "chair_seed", None),
    )
    data = mujoco.MjData(model)
    controller = TidyBotController(model, data)

    arm_qpos = r_prof.get("arm_qpos")
    if arm_qpos:
        for jname, val in arm_qpos.items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jname)
            if jid >= 0:
                data.qpos[int(model.jnt_qposadr[jid])] = float(val)
            if aid >= 0:
                controller.target_ctrl.put(aid, float(val))
                data.ctrl[aid] = float(val)
        mujoco.mj_forward(model, data)
        controller.target_pos_rel, controller.target_quat_rel = controller._settle_and_capture_target()

    if spawn_override is not None:
        _apply_base_spawn(model, data, controller, spawn_override)

    lidar = Lidar2D(model, exclude_body_id=controller.base_body_id)
    cameras = CameraRGBD(model)

    show_viewer = not args.headless
    visualizer = ViewerManager(model) if show_viewer else None
    if visualizer is not None:
        visualizer.show_base_cam = False
        visualizer.show_wrist_cam = False

    start_scan2_flag = {"go": False}

    def _key_cb(keycode: int):
        if visualizer is not None:
            visualizer.key_callback(keycode)
        if 0 <= keycode < 256 and chr(keycode).upper() == "G":
            start_scan2_flag["go"] = True

    viewer_ctx = mujoco.viewer.launch_passive(model, data, key_callback=_key_cb) if show_viewer else None
    initial_pose = controller.get_base_xy_yaw()

    try:
        pts1, rgb1, cam_p1, cam_f1 = run_single_scan(
            model, data, controller, lidar, cameras,
            robot_type=robot_type, scan_label="Scan 1",
            voxel_size=0.02, max_steps=args.max_steps,
            viewer_ctx=viewer_ctx, visualizer=visualizer, sim_speed=args.speed,
        )
        save_point_cloud(pts1, rgb1, scan1_ply, scan1_npz, cam_p1, cam_f1)
        visualize_point_cloud(
            pts1, rgb1,
            title=f"Scan 1 ({r_prof['label']}): {args.env} 3D Point Cloud",
            save_img_path=scan1_png, show_window=show_viewer,
        )

        # Reset robot back to its initial starting position before moving objects / Scan 2
        _reset_robot_to_initial_pose(model, data, controller, initial_pose)
        if viewer_ctx is not None and viewer_ctx.is_running():
            viewer_ctx.sync()

        # Between Scan 1 and Scan 2: apply explicit --demo-move, manual pause, or default RANDOM move
        demo_moves = parse_demo_moves(args.demo_move)
        if demo_moves:
            for bname, mx, my, mz in demo_moves:
                move_free_body(model, data, bname, (mx, my, mz))
            for _ in range(250):
                controller.step_base_velocity(0.0, 0.0, 0.0)
                data.ctrl[:] = controller.target_ctrl
                mujoco.mj_step(model, data)
        elif getattr(args, "manual_change", False) and viewer_ctx is not None and viewer_ctx.is_running():
            wait_for_object_repositioning(model, data, controller, viewer_ctx, start_scan2_flag)
            _reset_robot_to_initial_pose(model, data, controller, initial_pose)
        else:
            rx, ry, _ = controller.get_base_xy_yaw()
            randomize_objects_after_scan1(
                model, data, pts1, (rx, ry), robot_type=robot_type, seed=getattr(args, "random_seed", None)
            )
            for _ in range(250):
                controller.step_base_velocity(0.0, 0.0, 0.0)
                data.ctrl[:] = controller.target_ctrl
                mujoco.mj_step(model, data)

        if viewer_ctx is not None and not viewer_ctx.is_running():
            return

        pts2, rgb2, cam_p2, cam_f2 = run_single_scan(
            model, data, controller, lidar, cameras,
            robot_type=robot_type, scan_label="Scan 2",
            voxel_size=0.02, max_steps=args.max_steps,
            viewer_ctx=viewer_ctx, visualizer=visualizer, sim_speed=args.speed,
        )
        save_point_cloud(pts2, rgb2, scan2_ply, scan2_npz, cam_p2, cam_f2)

        d1_cmp = load_scan_data(scan1_npz)
        report = detect_object_changes(
            d1_cmp["points"], d1_cmp["colors"], pts2, rgb2,
            cam_pos_before=d1_cmp["cam_positions"], cam_fwd_before=d1_cmp["cam_forwards"],
            cam_pos_after=cam_p2, cam_fwd_after=cam_f2,
        )
        print(format_change_report(report))
        with open(report_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"[Report] Saved change detection report to '{report_json}'")

        if viewer_ctx is not None and viewer_ctx.is_running():
            render_diff_markers_in_mujoco(viewer_ctx, report)
            viewer_ctx.sync()

        visualize_changes_3d(pts2, rgb2, report, save_img_path=diff_png, show_window=show_viewer)

        if viewer_ctx is not None:
            print("[Done] Red spheres = old positions, Green spheres = new positions. Close MuJoCo window to exit.")
            while viewer_ctx.is_running():
                viewer_ctx.sync()
                time.sleep(0.016)
    finally:
        config.MAP_ROBOT_RADIUS_M = prev_radius
        config.ROBOT_MAX_Z_CLEARANCE = prev_z_clear
        if viewer_ctx is not None:
            viewer_ctx.close()
        cameras.close()
