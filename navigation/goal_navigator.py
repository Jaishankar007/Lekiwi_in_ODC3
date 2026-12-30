import heapq
import time
import cv2
import numpy as np
from Objective_4_Combined import config


class AutonomousNavigator:
    def __init__(self):
        self.angles = np.linspace(
            config.LIDAR_ANGLE_MIN, config.LIDAR_ANGLE_MAX, config.LIDAR_NUM_RAYS
        )
        self.cos_angles = np.cos(self.angles)
        self.sin_angles = np.sin(self.angles)

        self.front_cone_mask = np.abs(self.angles) <= np.deg2rad(50.0)
        self.left_side_mask  = (self.angles > np.deg2rad(40.0)) & (self.angles <= np.deg2rad(135.0))
        self.right_side_mask = (self.angles < -np.deg2rad(40.0)) & (self.angles >= -np.deg2rad(135.0))

        self.goal_xy: np.ndarray | None = None
        self.goal_yaw: float | None = None
        self.pos_tol: float = config.GOAL_POS_TOLERANCE
        self.yaw_tol: float = config.GOAL_YAW_TOLERANCE
        self.dock_elapsed: float = 0.0
        self.active: bool = False
        self.waypoints: list[tuple[float, float]] = []
        self.path_found: bool = True
        self.is_rotating_in_place: bool = False
        self._used_tight_infl: bool = False
        self._last_failed_plan_t: float = 0.0
        self.door_zones: list[tuple[float, float, float]] = []

        # Only pivot in place if target is behind the robot (> 50 deg) OR if A* cannot find a path
        self.behind_start_tol = np.deg2rad(50.0)
        self.behind_done_tol  = np.deg2rad(45.0)
        self.steer_deadband   = np.deg2rad(3.0)

    def set_goal(
        self,
        x: float,
        y: float,
        yaw: float | None = None,
        grid_map=None,
        pos_tol: float | None = None,
        yaw_tol: float | None = None,
    ):
        """Sets an autonomous target pose (x, y) with optional precision tolerances."""
        self.goal_xy = np.array([x, y], dtype=float)
        self.goal_yaw = yaw
        self.pos_tol = float(pos_tol) if pos_tol is not None else config.GOAL_POS_TOLERANCE
        self.yaw_tol = float(yaw_tol) if yaw_tol is not None else config.GOAL_YAW_TOLERANCE
        self.dock_elapsed = 0.0
        self.active = True
        self.path_found = True
        self.is_rotating_in_place = False
        self._last_failed_plan_t = 0.0
        self.waypoints = []
        print(f"[Nav] Autonomous goal set -> X: {x:.2f} m, Y: {y:.2f} m")

    def cancel_goal(self):
        if self.active:
            self.active = False
            self.goal_xy = None
            self.goal_yaw = None
            self.waypoints = []
            self.path_found = True
            self.is_rotating_in_place = False
            print("[Nav] Autonomous navigation cancelled (manual override).")

    @staticmethod
    def _tight_inflated_grid(grid_map) -> np.ndarray:
        """
        Tight obstacle inflation fallback when pinched:
        - 1-cell (0.10m) for compact LeKiwi (`MAP_ROBOT_RADIUS_M <= 0.24m`)
        - 2-cell (0.20m) for wider TidyBot (`MAP_ROBOT_RADIUS_M > 0.24m`) so chassis clears desks/chairs.
        """
        occ_binary = (grid_map.grid == grid_map.OCCUPIED).astype(np.uint8)
        r_cells = 2 if float(config.MAP_ROBOT_RADIUS_M) > 0.24 else 1
        k = 2 * r_cells + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        return cv2.dilate(occ_binary, kernel)

    def _run_astar_on_inflated(
        self,
        sx: int,
        sy: int,
        gx: int,
        gy: int,
        grid_map,
        goal_xy: tuple[float, float],
        inflated: np.ndarray,
        dist_cells: np.ndarray,
    ) -> tuple[list[tuple[float, float]], bool]:
        infl = inflated.copy()
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                if grid_map.in_bounds(sx + dx, sy + dy):
                    infl[sy + dy, sx + dx] = 0

        if infl[gy, gx] > 0:
            found_alt = False
            for r in range(1, 8):
                for dy in range(-r, r + 1):
                    for dx in range(-r, r + 1):
                        nx, ny = gx + dx, gy + dy
                        if grid_map.in_bounds(nx, ny) and infl[ny, nx] == 0:
                            gx, gy = nx, ny
                            found_alt = True
                            break
                    if found_alt:
                        break
                if found_alt:
                    break
            if not found_alt:
                return [goal_xy], False

        neighbors = [
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (1, 1, 1.414),
        ]

        open_heap = [(0.0, (sx, sy))]
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        g_score = {(sx, sy): 0.0}

        while open_heap:
            _, current = heapq.heappop(open_heap)
            if current == (gx, gy):
                raw_cells = []
                while current in came_from:
                    raw_cells.append(current)
                    current = came_from[current]
                raw_cells.reverse()

                if not raw_cells:
                    return [goal_xy], True

                waypoints = [grid_map.grid_to_world(cx, cy) for cx, cy in raw_cells[::3]]
                waypoints.append(grid_map.grid_to_world(gx, gy))
                return waypoints, True

            cx, cy = current
            for dx, dy, step_cost in neighbors:
                nx, ny = cx + dx, cy + dy
                if not grid_map.in_bounds(nx, ny) or infl[ny, nx] > 0:
                    continue

                clearance = dist_cells[ny, nx]
                wall_penalty = max(0.0, (7.0 - clearance)) * 0.65

                tentative_g = g_score[current] + step_cost + wall_penalty
                if tentative_g < g_score.get((nx, ny), float("inf")):
                    came_from[(nx, ny)] = current
                    g_score[(nx, ny)] = tentative_g
                    h = np.hypot(gx - nx, gy - ny)
                    heapq.heappush(open_heap, (tentative_g + h, (nx, ny)))

        return [goal_xy], False

    def _plan_astar(
        self, start_xy: tuple[float, float], goal_xy: tuple[float, float], grid_map
    ) -> tuple[list[tuple[float, float]], bool]:
        """
        Centerline-preferring 8-connected A* with 1-cell fallback when pinched.
        Returns: (waypoints, path_found_flag)
        """
        sx, sy = grid_map.world_to_grid(*start_xy)
        gx, gy = grid_map.world_to_grid(*goal_xy)

        if not grid_map.in_bounds(sx, sy) or not grid_map.in_bounds(gx, gy):
            self._used_tight_infl = False
            return [goal_xy], False

        free_for_dt = (grid_map.grid != grid_map.OCCUPIED).astype(np.uint8)
        infl_std = grid_map.get_inflated_grid()
        if self.door_zones:
            from Objective_4_Combined.revolving_door_actor import apply_door_costmap_mask
            occ_cleared = (grid_map.grid == grid_map.OCCUPIED).copy()
            apply_door_costmap_mask(occ_cleared, None, grid_map, self.door_zones)
            r_cells = 2
            k_sz = 2 * r_cells + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
            infl_std = cv2.dilate(occ_cleared.astype(np.uint8), kernel)
            free_for_dt = (~occ_cleared).astype(np.uint8)
        dist_cells = cv2.distanceTransform(free_for_dt, cv2.DIST_L2, 5)

        wps, ok = self._run_astar_on_inflated(
            sx, sy, gx, gy, grid_map, goal_xy, infl_std, dist_cells
        )
        if ok:
            self._used_tight_infl = False
            return wps, True

        tight_infl = self._tight_inflated_grid(grid_map)
        if self.door_zones:
            tight_k = 2 * (2 if float(config.MAP_ROBOT_RADIUS_M) > 0.24 else 1) + 1
            tight_infl = cv2.dilate(occ_cleared.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tight_k, tight_k)))
        wps_tight, ok_tight = self._run_astar_on_inflated(
            sx, sy, gx, gy, grid_map, goal_xy, tight_infl, dist_cells
        )
        self._used_tight_infl = ok_tight
        return wps_tight, ok_tight

    def _is_path_still_valid(self, grid_map) -> bool:
        if not self.waypoints or not self.path_found:
            return False
        inflated = (
            self._tight_inflated_grid(grid_map)
            if self._used_tight_infl
            else grid_map.get_inflated_grid()
        )
        for wx, wy in self.waypoints:
            gx, gy = grid_map.world_to_grid(wx, wy)
            if grid_map.in_bounds(gx, gy) and inflated[gy, gx] > 0:
                return False
        return True

    def compute_velocity(
        self,
        curr_x: float,
        curr_y: float,
        curr_yaw: float,
        ranges_2d: np.ndarray | None,
        avoid_enabled: bool = True,
        grid_map=None,
    ) -> tuple[float, float, float]:
        if not self.active or self.goal_xy is None:
            return 0.0, 0.0, 0.0

        goal_tuple = (float(self.goal_xy[0]), float(self.goal_xy[1]))
        dist_to_final = float(np.hypot(goal_tuple[0] - curr_x, goal_tuple[1] - curr_y))
        yaw_err = (
            float((self.goal_yaw - curr_yaw + np.pi) % (2 * np.pi) - np.pi)
            if self.goal_yaw is not None
            else 0.0
        )

        # Final goal arrival check (enforce both position and yaw tolerance when goal_yaw is set)
        if dist_to_final <= self.pos_tol and (
            self.goal_yaw is None or abs(yaw_err) <= self.yaw_tol
        ):
            print(f"[Nav] Reached target location ({curr_x:.2f}, {curr_y:.2f})!")
            self.active = False
            self.goal_xy = None
            self.waypoints = []
            return 0.0, 0.0, 0.0

        # Holonomic fine docking within DOCK_ENGAGE_RADIUS when goal_yaw is specified
        if (
            self.goal_yaw is not None
            and dist_to_final <= config.DOCK_ENGAGE_RADIUS
            and len(self.waypoints) <= 1
        ):
            self.dock_elapsed += 0.002
            if (
                self.dock_elapsed > 1.6
                and dist_to_final <= self.pos_tol * 2.5
                and abs(yaw_err) <= self.yaw_tol * 2.0
            ):
                print(f"[Nav] Reached target location ({curr_x:.2f}, {curr_y:.2f})!")
                self.active = False
                self.goal_xy = None
                self.waypoints = []
                return 0.0, 0.0, 0.0

            cos_y = np.cos(-curr_yaw)
            sin_y = np.sin(-curr_yaw)
            dx_w = goal_tuple[0] - curr_x
            dy_w = goal_tuple[1] - curr_y
            gx_local = dx_w * cos_y - dy_w * sin_y
            gy_local = dx_w * sin_y + dy_w * cos_y

            vx_cmd = float(np.clip(2.6 * gx_local, -0.22, 0.22))
            vy_cmd = float(np.clip(2.6 * gy_local, -0.22, 0.22))
            wz_cmd = float(np.clip(2.5 * yaw_err, -config.BASE_ANG_SPEED, config.BASE_ANG_SPEED))

            if avoid_enabled and ranges_2d is not None and len(ranges_2d) == config.LIDAR_NUM_RAYS:
                front_ranges = np.nan_to_num(ranges_2d[self.front_cone_mask], nan=np.inf)
                if np.any(front_ranges < config.OBS_STOP_DIST):
                    front_indices = np.where(self.front_cone_mask)[0]
                    min_idx = front_indices[np.argmin(front_ranges)]
                    obs_x, obs_y = self.cos_angles[min_idx], self.sin_angles[min_idx]
                    closing = vx_cmd * obs_x + vy_cmd * obs_y
                    if closing > 0.0:
                        vx_cmd -= closing * obs_x
                        vy_cmd -= closing * obs_y

            return vx_cmd, vy_cmd, wz_cmd

        # Plan path & track whether a valid path exists
        if dist_to_final <= config.DOCK_ENGAGE_RADIUS and self.goal_yaw is not None:
            self.waypoints = [goal_tuple]
            self.path_found = True
        elif avoid_enabled and grid_map is not None:
            if dist_to_final < 0.80 and grid_map.is_line_clear(curr_x, curr_y, goal_tuple[0], goal_tuple[1]):
                self.waypoints = [goal_tuple]
                self.path_found = True
            elif not self._is_path_still_valid(grid_map):
                now_t = time.perf_counter()
                if self.path_found or (now_t - self._last_failed_plan_t) >= 0.20:
                    self.waypoints, self.path_found = self._plan_astar(
                        (curr_x, curr_y), goal_tuple, grid_map
                    )
                    self._last_failed_plan_t = now_t if not self.path_found else 0.0
        else:
            self.waypoints = [goal_tuple]
            self.path_found = True

        # If A* could NOT find a valid path, rotate in place to scan for an opening!
        if not self.path_found:
            dx_goal = goal_tuple[0] - curr_x
            dy_goal = goal_tuple[1] - curr_y
            goal_angle = np.arctan2(dy_goal, dx_goal)
            err = (goal_angle - curr_yaw + np.pi) % (2 * np.pi) - np.pi
            wz = float(np.sign(err) * 0.55) if abs(err) > 0.15 else 0.55
            return 0.0, 0.0, wz

        # Advance waypoint if within 0.32m OR already passed behind robot
        cos_y = np.cos(-curr_yaw)
        sin_y = np.sin(-curr_yaw)
        while len(self.waypoints) > 1:
            wx, wy = self.waypoints[0]
            dx_w = wx - curr_x
            dy_w = wy - curr_y
            dist_w = np.hypot(dx_w, dy_w)
            local_x = dx_w * cos_y - dy_w * sin_y

            if dist_w <= 0.20 or (dist_w < 0.35 and local_x < 0.04):
                self.waypoints.pop(0)
            else:
                break

        target_wx, target_wy = self.waypoints[0]
        dx_world = target_wx - curr_x
        dy_world = target_wy - curr_y
        dist_to_wp = np.hypot(dx_world, dy_world)

        gx_local = dx_world * cos_y - dy_world * sin_y
        gy_local = dx_world * sin_y + dy_world * cos_y

        speed_scale = min(1.0, dist_to_final / config.GOAL_SLOW_RADIUS)
        desired_speed = max(0.16, config.BASE_LIN_SPEED * speed_scale)
        vx_desired = (gx_local / max(dist_to_wp, 1e-4)) * desired_speed
        vy_desired = (gy_local / max(dist_to_wp, 1e-4)) * desired_speed

        # Side-clearance step-away & front collision guard
        side_push_y = 0.0
        front_blocked = False
        if avoid_enabled and ranges_2d is not None and len(ranges_2d) == config.LIDAR_NUM_RAYS:
            side_safe_dist = 0.20
            left_vals = ranges_2d[self.left_side_mask]
            right_vals = ranges_2d[self.right_side_mask]
            left_finite = left_vals[np.isfinite(left_vals)]
            right_finite = right_vals[np.isfinite(right_vals)]
            left_min = float(np.min(left_finite)) if len(left_finite) > 0 else float("inf")
            right_min = float(np.min(right_finite)) if len(right_finite) > 0 else float("inf")

            if left_min < side_safe_dist and left_min < right_min:
                side_push_y = -0.22 * ((side_safe_dist - left_min) / side_safe_dist)
            elif right_min < side_safe_dist and right_min < left_min:
                side_push_y = 0.22 * ((side_safe_dist - right_min) / side_safe_dist)

            front_ranges = np.nan_to_num(ranges_2d[self.front_cone_mask], nan=np.inf)
            if np.any(front_ranges < config.OBS_STOP_DIST):
                front_blocked = True
                front_indices = np.where(self.front_cone_mask)[0]
                min_idx = front_indices[np.argmin(front_ranges)]
                obs_x, obs_y = self.cos_angles[min_idx], self.sin_angles[min_idx]
                closing = vx_desired * obs_x + vy_desired * obs_y
                if closing > 0.0:
                    vx_desired -= closing * obs_x
                    vy_desired -= closing * obs_y

        travel_speed = np.hypot(vx_desired, vy_desired)
        travel_angle_err = np.arctan2(vy_desired, vx_desired)

        # Only rotate in place if front bumper is blocked OR waypoint is behind (> 50 deg)
        if front_blocked or abs(travel_angle_err) > self.behind_start_tol:
            self.is_rotating_in_place = True
        elif abs(travel_angle_err) <= self.behind_done_tol:
            self.is_rotating_in_place = False

        if self.is_rotating_in_place:
            wz = float(np.clip(2.0 * travel_angle_err, -config.BASE_ANG_SPEED, config.BASE_ANG_SPEED))
            if abs(wz) < 0.30:
                wz = float(np.sign(travel_angle_err) * 0.30)
            return 0.0, float(side_push_y), wz

        # Otherwise: NEVER stop along the path—steer smoothly while driving forward!
        if abs(travel_angle_err) <= self.steer_deadband:
            wz = 0.0
        else:
            wz = float(np.clip(2.0 * travel_angle_err, -config.BASE_ANG_SPEED, config.BASE_ANG_SPEED))

        curve_factor = max(0.35, np.cos(travel_angle_err))
        forward_speed = min(travel_speed, config.BASE_LIN_SPEED) * curve_factor

        return float(forward_speed), float(side_push_y), float(wz)
