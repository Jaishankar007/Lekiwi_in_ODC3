"""Combined Dual-Layer EDT Costmap + A* + Path Smoother + Holonomic DWA + 1cm Precision Docking.

Combines:
- Jaishankar's `nav_planner` (EDT static + live LiDAR dynamic costmap, A*, `_smooth_path`, 1.0s Holonomic DWA)
- Our `AutonomousNavigator` (centerline A* compatibility with FrontierExplorer + PickController, plus
  holonomic precision docking within DOCK_ENGAGE_RADIUS with yaw alignment).
"""

from __future__ import annotations

from collections import deque
import heapq
import math
import time
import numpy as np
from scipy.ndimage import distance_transform_edt

from Objective_4_Combined import config
from Objective_4_Combined.navigation.goal_navigator import AutonomousNavigator

SQRT2 = math.sqrt(2.0)
DIR8 = (
    (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
    (1, 1, SQRT2), (-1, 1, SQRT2), (1, -1, SQRT2), (-1, -1, SQRT2),
)


class CombinedNavigator:
    """Drop-in replacement for AutonomousNavigator supporting `dwa` (Dual-layer EDT + Holonomic DWA) or `astar`."""

    def __init__(
        self,
        planner_mode: str = "dwa",
        robot_radius: float | None = None,
        inflation_radius: float = 0.45,
        inflation_weight: float = 2.2,
        replan_period: float = 0.8,
    ) -> None:
        self.planner_mode = planner_mode  # "dwa" | "astar"
        self._astar_fallback = AutonomousNavigator()

        self.robot_radius = (
            float(robot_radius)
            if robot_radius is not None
            else max(0.15, float(config.MAP_ROBOT_RADIUS_M) - 0.02)
        )
        self.inflation_radius = float(inflation_radius)
        self.inflation_weight = float(inflation_weight)
        self.replan_period = float(replan_period)

        self.goal_xy: np.ndarray | None = None
        self.goal_yaw: float | None = None
        self.pos_tol: float = config.GOAL_POS_TOLERANCE
        self.yaw_tol: float = config.GOAL_YAW_TOLERANCE
        self.dock_elapsed: float = 0.0
        self.active: bool = False
        self.waypoints: list[tuple[float, float]] = []
        self.path_found: bool = True
        self.is_rotating_in_place: bool = False
        self.last_plan_time: float = 0.0
        self.status_msg: str = "idle"

        # Live world obstacle points fed by 2D/3D LiDAR + RGB-D
        self.latest_obs_pts_w: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self.last_vel_local: tuple[float, float] = (0.0, 0.0)
        self._costmap_dirty: bool = True
        self._cached_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._cached_vel_t: float = -1.0
        self._tight_mode: bool = False
        self._vel_period_s: float = 0.045  # ~22 Hz DWA updates instead of 500 Hz redundant rollouts

        # Dual-layer EDT costmap caches
        self._dim: int = 0
        self._res: float = 0.10
        self._origin: float = 0.0
        self.dist_static: np.ndarray | None = None
        self.dist_combined: np.ndarray | None = None
        self.unknown_mask: np.ndarray | None = None
        self.door_zones: list[tuple[float, float, float]] = []
        self.door_omegas: list[float] = []

        # Precompute DWA candidate velocities (vx, vy, wz)
        max_v = float(config.BASE_LIN_SPEED)
        max_w = float(config.BASE_ANG_SPEED)
        vx_vals = np.linspace(-0.30 * max_v, max_v, 11)
        vy_max = min(0.28, 0.40 * max_v)
        vy_vals = np.linspace(-vy_max, vy_max, 5)
        w_vals = np.linspace(-max_w, max_w, 7)
        vx, vy, wz = np.meshgrid(vx_vals, vy_vals, w_vals, indexing="ij")
        cands = np.column_stack([vx.ravel(), vy.ravel(), wz.ravel()])
        self._base_cands = cands[np.hypot(cands[:, 0], cands[:, 1]) <= max_v + 1e-6]
        self._roll_steps = 8
        self._roll_dt = 0.125  # 1.0s horizon

    def sync_door_zones(
        self,
        door_zones: list[tuple[float, float, float]] | None,
        door_omegas: list[float] | None = None,
    ) -> None:
        self.door_zones = list(door_zones) if door_zones else []
        self._astar_fallback.door_zones = self.door_zones
        if door_omegas is not None:
            self.door_omegas = [float(w) for w in door_omegas]
        else:
            self.door_omegas = [0.0] * len(self.door_zones)
        self._costmap_dirty = True

    def update_door_omegas(self, door_omegas: list[float] | None) -> None:
        if door_omegas is not None:
            self.door_omegas = [float(w) for w in door_omegas]

    def update_live_obstacles(self, obs_pts_w: np.ndarray | None) -> None:
        if obs_pts_w is None or len(obs_pts_w) == 0:
            self.latest_obs_pts_w = np.empty((0, 3), dtype=np.float64)
        else:
            self.latest_obs_pts_w = np.asarray(obs_pts_w, dtype=np.float64)
        self._costmap_dirty = True

    def set_goal(
        self,
        x: float,
        y: float,
        yaw: float | None = None,
        grid_map=None,
        pos_tol: float | None = None,
        yaw_tol: float | None = None,
    ) -> None:
        self.goal_xy = np.array([x, y], dtype=float)
        self.goal_yaw = yaw
        self.pos_tol = float(pos_tol) if pos_tol is not None else config.GOAL_POS_TOLERANCE
        self.yaw_tol = float(yaw_tol) if yaw_tol is not None else config.GOAL_YAW_TOLERANCE
        self.dock_elapsed = 0.0
        self.active = True
        self.path_found = True
        self.is_rotating_in_place = False
        self._tight_mode = False
        self.waypoints = []
        self.last_plan_time = 0.0
        self._costmap_dirty = True
        self._cached_vel_t = -1.0
        self.status_msg = "goal set"
        self._astar_fallback.set_goal(x, y, yaw=yaw, grid_map=grid_map, pos_tol=pos_tol, yaw_tol=yaw_tol)

    def cancel_goal(self) -> None:
        if self.active:
            self.active = False
            self.goal_xy = None
            self.goal_yaw = None
            self.waypoints = []
            self.path_found = True
            self.is_rotating_in_place = False
            self.status_msg = "idle"
        self._tight_mode = False
        self._astar_fallback.cancel_goal()

    def _sync_costmap(self, grid_map, curr_x: float, curr_y: float) -> None:
        """Build static EDT + merge live obstacle points inside 14x14m local ROI."""
        dim = grid_map.dim
        res = float(grid_map.res)
        origin = float(grid_map.origin)
        self._dim, self._res, self._origin = dim, res, origin

        static_occ = grid_map.grid == grid_map.OCCUPIED
        self.unknown_mask = grid_map.grid == grid_map.UNKNOWN
        if self.door_zones:
            from Objective_4_Combined.revolving_door_actor import apply_door_costmap_mask
            static_occ = static_occ.copy()
            self.unknown_mask = self.unknown_mask.copy()
            apply_door_costmap_mask(static_occ, self.unknown_mask, grid_map, self.door_zones)

        if np.any(static_occ):
            self.dist_static = distance_transform_edt(~static_occ).astype(np.float32) * res
        else:
            self.dist_static = np.full((dim, dim), 10.0, dtype=np.float32)

        self.dist_combined = self.dist_static.copy()
        pts = self.latest_obs_pts_w
        if self.door_zones and len(pts) > 0:
            keep = np.ones(len(pts), dtype=bool)
            for dcx, dcy, _ in self.door_zones:
                keep &= ((pts[:, 0] - dcx) ** 2 + (pts[:, 1] - dcy) ** 2) > (0.65 ** 2)
            pts = pts[keep]
        if len(pts) == 0:
            return

        rx, ry = grid_map.world_to_grid(curr_x, curr_y)
        half = int(math.ceil(7.0 / res))
        x0, x1 = max(0, rx - half), min(dim, rx + half + 1)
        y0, y1 = max(0, ry - half), min(dim, ry + half + 1)
        if x1 <= x0 or y1 <= y0:
            return

        gx = np.floor((pts[:, 0] - origin) / res).astype(np.int32)
        gy = np.floor((pts[:, 1] - origin) / res).astype(np.int32)
        in_roi = (gx >= x0) & (gx < x1) & (gy >= y0) & (gy < y1)
        if not np.any(in_roi):
            return

        dyn_grid = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        dyn_grid[gy[in_roi] - y0, gx[in_roi] - x0] = True
        dist_dyn = distance_transform_edt(~dyn_grid).astype(np.float32) * res
        np.minimum(self.dist_static[y0:y1, x0:x1], dist_dyn, out=self.dist_combined[y0:y1, x0:x1])

    def _is_cell_free(self, gx: int, gy: int) -> bool:
        if self.dist_combined is None or not (0 <= gx < self._dim and 0 <= gy < self._dim):
            return False
        # Allow planning through UNKNOWN only if goal/start needs BFS? Wait: FrontierExplorer plans onto frontier (FREE).
        return float(self.dist_combined[gy, gx]) > self.robot_radius

    def _nearest_free(self, gx: int, gy: int, max_r: int = 12) -> tuple[int, int] | None:
        if self._is_cell_free(gx, gy):
            return gx, gy
        q = deque([(gx, gy)])
        seen = {(gx, gy)}
        while q:
            cx, cy = q.popleft()
            if self._is_cell_free(cx, cy):
                return cx, cy
            for dx, dy, _ in DIR8:
                nx, ny = cx + dx, cy + dy
                if abs(nx - gx) <= max_r and abs(ny - gy) <= max_r and 0 <= nx < self._dim and 0 <= ny < self._dim:
                    if (nx, ny) not in seen:
                        seen.add((nx, ny))
                        q.append((nx, ny))
        return None

    def _line_clear_edt(self, x0: int, y0: int, x1: int, y1: int) -> bool:
        if self.dist_combined is None:
            return False
        n = max(abs(x1 - x0), abs(y1 - y0)) + 1
        xs = np.rint(np.linspace(x0, x1, n)).astype(np.int32)
        ys = np.rint(np.linspace(y0, y1, n)).astype(np.int32)
        if np.any(self.dist_combined[ys, xs] <= self.robot_radius + 0.03):
            return False
        if self.unknown_mask is not None and np.any(self.unknown_mask[ys, xs]):
            return False
        return True

    def _smooth_path(self, raw_cells: list[tuple[int, int]], grid_map, spacing: float = 0.30) -> list[tuple[float, float]]:
        if len(raw_cells) <= 2:
            return [grid_map.grid_to_world(gx, gy) for gx, gy in raw_cells]
        anchor, keys = 0, [raw_cells[0]]
        while anchor < len(raw_cells) - 1:
            far = len(raw_cells) - 1
            while far > anchor + 1 and not self._line_clear_edt(*raw_cells[anchor], *raw_cells[far]):
                far -= 1
            keys.append(raw_cells[far])
            anchor = far

        world_pts = [grid_map.grid_to_world(gx, gy) for gx, gy in keys]
        out = [world_pts[0]]
        for (ax, ay), (bx, by) in zip(world_pts[:-1], world_pts[1:]):
            steps = max(1, int(math.ceil(math.hypot(bx - ax, by - ay) / spacing)))
            for k in range(1, steps + 1):
                t = k / steps
                out.append((ax + t * (bx - ax), ay + t * (by - ay)))
        return out

    def _plan_astar(self, start_xy: tuple[float, float], goal_xy: tuple[float, float], grid_map) -> tuple[list[tuple[float, float]], bool]:
        """Compatibility interface used by FrontierExplorer + PickController + internal replanner."""
        if self.planner_mode == "astar" or grid_map is None:
            return self._astar_fallback._plan_astar(start_xy, goal_xy, grid_map)

        self._sync_costmap(grid_map, start_xy[0], start_xy[1])
        assert self.dist_combined is not None
        sx, sy = grid_map.world_to_grid(*start_xy)
        gx, gy = grid_map.world_to_grid(*goal_xy)
        start = self._nearest_free(sx, sy, max_r=6)
        goal = self._nearest_free(gx, gy, max_r=8)
        if start is None or goal is None:
            wps, ok = self._astar_fallback._plan_astar(start_xy, goal_xy, grid_map)
            self._tight_mode = bool(ok and self._astar_fallback._used_tight_infl)
            return wps, ok

        if start == goal:
            self._tight_mode = False
            return [grid_map.grid_to_world(*goal)], True

        res = self._res
        r_rob, r_inf, w_inf = self.robot_radius, self.inflation_radius, self.inflation_weight
        dist = self.dist_combined.copy() if self.door_zones else self.dist_combined
        if self.door_zones:
            for (dcx, dcy, dr), omega in zip(self.door_zones, self.door_omegas):
                if abs(omega) <= 0.05 or (start_xy[1] - dcy) * (goal_xy[1] - dcy) >= 0.0:
                    continue
                dir_y = 1.0 if goal_xy[1] > dcy else -1.0
                side = 1.0 if (omega * dir_y) >= 0.0 else -1.0
                gx0, gy0 = grid_map.world_to_grid(dcx - dr, dcy - 0.45)
                gx1, gy1 = grid_map.world_to_grid(dcx + dr, dcy + 0.45)
                gxm, _ = grid_map.world_to_grid(dcx, dcy)
                x0, x1 = max(0, gx0), min(self._dim, gx1 + 1)
                y0, y1 = max(0, gy0), min(self._dim, gy1 + 1)
                if side > 0.0 and x0 < min(self._dim, gxm + 1) and y0 < y1:
                    dist[y0:y1, x0:min(self._dim, gxm + 1)] = 0.0
                elif side < 0.0 and max(0, gxm) < x1 and y0 < y1:
                    dist[y0:y1, max(0, gxm):x1] = 0.0
        blocked = dist <= r_rob
        # Clear 3x3 around robot start so slight jitter doesn't deadlock
        y0s, y1s = max(0, start[1] - 1), min(self._dim, start[1] + 2)
        x0s, x1s = max(0, start[0] - 1), min(self._dim, start[0] + 2)
        blocked_local = blocked.copy()
        blocked_local[y0s:y1s, x0s:x1s] = False

        g_score: dict[tuple[int, int], float] = {start: 0.0}
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        pq: list[tuple[float, tuple[int, int]]] = [(math.hypot(goal[0] - start[0], goal[1] - start[1]) * res, start)]
        found = False

        while pq:
            cur_f, cur = heapq.heappop(pq)
            cur_g = g_score[cur]
            if cur_f - math.hypot(goal[0] - cur[0], goal[1] - cur[1]) * res > cur_g + 1e-9:
                continue
            if cur == goal:
                found = True
                break
            cx, cy = cur
            for dx, dy, step_k in DIR8:
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < self._dim and 0 <= ny < self._dim) or blocked_local[ny, nx]:
                    continue
                d = float(dist[ny, nx])
                pen = 1.0 + (w_inf * math.exp(-5.0 * (d - r_rob)) if d < r_inf else 0.0)
                cand_g = cur_g + step_k * res * pen
                nxt = (nx, ny)
                if cand_g < g_score.get(nxt, 1e18):
                    g_score[nxt] = cand_g
                    came_from[nxt] = cur
                    heapq.heappush(pq, (cand_g + math.hypot(goal[0] - nx, goal[1] - ny) * res, nxt))

        if not found:
            wps, ok = self._astar_fallback._plan_astar(start_xy, goal_xy, grid_map)
            self._tight_mode = bool(ok and self._astar_fallback._used_tight_infl)
            return wps, ok

        self._tight_mode = False
        raw: list[tuple[int, int]] = [goal]
        while raw[-1] in came_from:
            raw.append(came_from[raw[-1]])
        raw.reverse()
        return self._smooth_path(raw, grid_map, spacing=0.30), True

    def _needs_replan(self, curr_x: float, curr_y: float) -> bool:
        if not self.waypoints or not self.path_found:
            return True
        if (time.perf_counter() - self.last_plan_time) >= self.replan_period:
            return True
        if self.dist_combined is None:
            return True
        for wx, wy in self.waypoints:
            if math.hypot(wx - curr_x, wy - curr_y) <= 3.0:
                gx = int(math.floor((wx - self._origin) / self._res))
                gy = int(math.floor((wy - self._origin) / self._res))
                if not self._is_cell_free(gx, gy):
                    return True
        return False

    def _lookahead(self, x: float, y: float, dist_ahead: float = 0.65) -> tuple[float, float]:
        pts = np.asarray(self.waypoints, dtype=np.float64)
        dists = np.hypot(pts[:, 0] - x, pts[:, 1] - y)
        closest = int(np.argmin(dists))
        ahead = dists[closest:] >= dist_ahead
        idx = closest + int(np.argmax(ahead)) if np.any(ahead) else len(self.waypoints) - 1
        return self.waypoints[idx]

    def _fine_dock(self, curr_x: float, curr_y: float, curr_yaw: float, goal_tuple: tuple[float, float], yaw_err: float, ranges_2d: np.ndarray | None, avoid_enabled: bool) -> tuple[float, float, float]:
        """Our exact 1.0cm / 0.025 rad holonomic pick/place docking controller."""
        dist_to_final = math.hypot(goal_tuple[0] - curr_x, goal_tuple[1] - curr_y)
        self.dock_elapsed += 0.002
        if self.dock_elapsed > 1.6 and dist_to_final <= self.pos_tol * 2.5 and abs(yaw_err) <= self.yaw_tol * 2.0:
            self.active = False
            self.goal_xy = None
            self.waypoints = []
            self.status_msg = "docked"
            return 0.0, 0.0, 0.0

        c, s = math.cos(-curr_yaw), math.sin(-curr_yaw)
        dx_w, dy_w = goal_tuple[0] - curr_x, goal_tuple[1] - curr_y
        gx_l = dx_w * c - dy_w * s
        gy_l = dx_w * s + dy_w * c

        vx_cmd = float(np.clip(2.6 * gx_l, -0.22, 0.22))
        vy_cmd = float(np.clip(2.6 * gy_l, -0.22, 0.22))
        wz_cmd = float(np.clip(2.5 * yaw_err, -config.BASE_ANG_SPEED, config.BASE_ANG_SPEED))

        if avoid_enabled and ranges_2d is not None and len(ranges_2d) == config.LIDAR_NUM_RAYS:
            fb = self._astar_fallback
            front_ranges = np.nan_to_num(ranges_2d[fb.front_cone_mask], nan=np.inf)
            if np.any(front_ranges < config.OBS_STOP_DIST):
                f_idx = np.where(fb.front_cone_mask)[0]
                mi = f_idx[np.argmin(front_ranges)]
                ox, oy = fb.cos_angles[mi], fb.sin_angles[mi]
                cl = vx_cmd * ox + vy_cmd * oy
                if cl > 0.0:
                    vx_cmd -= cl * ox
                    vy_cmd -= cl * oy
        return vx_cmd, vy_cmd, wz_cmd

    def compute_velocity(
        self,
        curr_x: float,
        curr_y: float,
        curr_yaw: float,
        ranges_2d: np.ndarray | None,
        avoid_enabled: bool = True,
        grid_map=None,
    ) -> tuple[float, float, float]:
        if self.planner_mode == "astar":
            self._astar_fallback.active = self.active
            vel = self._astar_fallback.compute_velocity(curr_x, curr_y, curr_yaw, ranges_2d, avoid_enabled=avoid_enabled, grid_map=grid_map)
            self.active = self._astar_fallback.active
            self.waypoints = self._astar_fallback.waypoints
            self.path_found = self._astar_fallback.path_found
            self.goal_xy = self._astar_fallback.goal_xy
            self.is_rotating_in_place = self._astar_fallback.is_rotating_in_place
            self.status_msg = "astar" if self.active else "idle"
            return vel

        if not self.active or self.goal_xy is None:
            return 0.0, 0.0, 0.0

        goal_tuple = (float(self.goal_xy[0]), float(self.goal_xy[1]))
        dist_to_final = float(math.hypot(goal_tuple[0] - curr_x, goal_tuple[1] - curr_y))
        yaw_err = float((self.goal_yaw - curr_yaw + math.pi) % (2.0 * math.pi) - math.pi) if self.goal_yaw is not None else 0.0

        if dist_to_final <= self.pos_tol and (self.goal_yaw is None or abs(yaw_err) <= self.yaw_tol):
            self.active = False
            self.goal_xy = None
            self.waypoints = []
            self.status_msg = "goal reached"
            return 0.0, 0.0, 0.0

        # Seamless transition to precision docking near Pick/Place or Depth viewpoints,
        # or crisp proportional settling inside 14cm for yaw-free floor goals (avoids discrete DWA orbit at 5-7cm)
        dock_radius = max(float(config.DOCK_ENGAGE_RADIUS), 0.32)
        if self.goal_yaw is not None and dist_to_final <= dock_radius and len(self.waypoints) <= 3:
            self.status_msg = "precision dock"
            return self._fine_dock(curr_x, curr_y, curr_yaw, goal_tuple, yaw_err, ranges_2d, avoid_enabled)
        if self.goal_yaw is None and dist_to_final <= 0.14 and len(self.waypoints) <= 3:
            c, s = math.cos(-curr_yaw), math.sin(-curr_yaw)
            dx_w, dy_w = goal_tuple[0] - curr_x, goal_tuple[1] - curr_y
            gx_l = dx_w * c - dy_w * s
            gy_l = dx_w * s + dy_w * c
            vx_cmd = float(np.clip(2.4 * gx_l, -0.22, 0.22))
            vy_cmd = float(np.clip(2.4 * gy_l, -0.22, 0.22))
            self.status_msg = "final settle"
            return vx_cmd, vy_cmd, 0.0

        if self._tight_mode:
            self._astar_fallback.active = self.active
            vel = self._astar_fallback.compute_velocity(
                curr_x, curr_y, curr_yaw, ranges_2d, avoid_enabled=avoid_enabled, grid_map=grid_map
            )
            self.active = self._astar_fallback.active
            self.waypoints = self._astar_fallback.waypoints
            self.path_found = self._astar_fallback.path_found
            self.goal_xy = self._astar_fallback.goal_xy
            self.is_rotating_in_place = self._astar_fallback.is_rotating_in_place
            if not self.active:
                self._tight_mode = False
            self.status_msg = "tight-astar" if self.active else "goal reached"
            return vel

        now_t = time.perf_counter()
        if not self._costmap_dirty and (now_t - self._cached_vel_t) < self._vel_period_s and self.waypoints:
            return self._cached_vel

        if avoid_enabled and grid_map is not None:
            if self._needs_replan(curr_x, curr_y):
                self._sync_costmap(grid_map, curr_x, curr_y)
                self.waypoints, self.path_found = self._plan_astar((curr_x, curr_y), goal_tuple, grid_map)
                self.last_plan_time = now_t
                self._costmap_dirty = False
            elif self._costmap_dirty:
                self._sync_costmap(grid_map, curr_x, curr_y)
                self._costmap_dirty = False
        else:
            self.waypoints = [goal_tuple]
            self.path_found = True
            self._costmap_dirty = False

        if not self.path_found or not self.waypoints:
            self.status_msg = "rotating (no path)"
            err = math.atan2(goal_tuple[1] - curr_y, goal_tuple[0] - curr_x) - curr_yaw
            err = (err + math.pi) % (2.0 * math.pi) - math.pi
            return 0.0, 0.0, float(np.sign(err) * 0.55) if abs(err) > 0.15 else 0.55

        lx, ly = self._lookahead(curr_x, curr_y, dist_ahead=min(0.75, max(0.35, dist_to_final)))

        # Dynamic velocity window + vectorized 1.0s forward rollout (Jaishankar DWA)
        vx_c, vy_c = self.last_vel_local
        max_v = float(config.BASE_LIN_SPEED)
        dv = max(0.35, 0.55 * max_v)
        win = (np.abs(self._base_cands[:, 0] - vx_c) <= dv) & (np.abs(self._base_cands[:, 1] - vy_c) <= dv)
        cands = self._base_cands[win] if np.count_nonzero(win) >= 12 else self._base_cands

        dt_r = self._roll_dt
        t_grid = np.arange(1, self._roll_steps + 1, dtype=np.float64)[None, :] * dt_r
        psi = curr_yaw + cands[:, 2:3] * t_grid
        c_psi, s_psi = np.cos(psi), np.sin(psi)
        rx = curr_x + np.cumsum((c_psi * cands[:, 0:1] - s_psi * cands[:, 1:2]) * dt_r, axis=1)
        ry = curr_y + np.cumsum((s_psi * cands[:, 0:1] + c_psi * cands[:, 1:2]) * dt_r, axis=1)

        if self.dist_combined is not None and avoid_enabled:
            gx = np.floor((rx - self._origin) / self._res).astype(np.int32)
            gy = np.floor((ry - self._origin) / self._res).astype(np.int32)
            in_b = (gx >= 0) & (gx < self._dim) & (gy >= 0) & (gy < self._dim)
            clr = np.where(in_b, self.dist_combined[np.clip(gy, 0, self._dim - 1), np.clip(gx, 0, self._dim - 1)], 0.0)
        else:
            clr = np.full(rx.shape, 2.0, dtype=np.float64)

        if avoid_enabled and len(self.latest_obs_pts_w) > 0:
            pts = self.latest_obs_pts_w
            p2 = pts[((pts[:, 0] - curr_x) ** 2 + (pts[:, 1] - curr_y) ** 2) <= 12.25, :2]
            if len(p2) > 120:
                p2 = p2[np.linspace(0, len(p2) - 1, 120, dtype=int)]
            if len(p2) > 0:
                d2 = (rx[:, :, None] - p2[None, None, :, 0]) ** 2 + (ry[:, :, None] - p2[None, None, :, 1]) ** 2
                clr = np.minimum(clr, np.sqrt(np.min(d2, axis=2)))

        min_clr = np.min(clr, axis=1)
        end_dist = np.hypot(rx[:, -1] - lx, ry[:, -1] - ly)
        fwd_speed = np.maximum(cands[:, 0], 0.0)
        lat_speed = np.abs(cands[:, 1])
        target_yaw = math.atan2(ly - curr_y, lx - curr_x)
        yaw_diff = np.abs((psi[:, -1] - target_yaw + math.pi) % (2.0 * math.pi) - math.pi)
        yaw_w = 0.9 if dist_to_final > 0.35 else 0.15

        score = -2.4 * end_dist + 0.9 * np.minimum(min_clr, 1.0) + 0.45 * fwd_speed - 0.8 * lat_speed - yaw_w * yaw_diff
        safe = min_clr > (self.robot_radius if avoid_enabled else -1.0)
        if np.any(safe):
            valid = np.flatnonzero(safe)
            best = int(valid[int(np.argmax(score[valid]))])
            self.status_msg = f"DWA clr={min_clr[best]:.2f}m"
        else:
            best = int(np.argmax(4.0 * clr[:, -1] + 2.0 * min_clr - 0.5 * end_dist))
            self.status_msg = f"DWA recover ({min_clr[best]:.2f}m)"

        vx_cmd, vy_cmd, wz_cmd = float(cands[best, 0]), float(cands[best, 1]), float(cands[best, 2])
        # Decelerate smoothly near final target
        if dist_to_final < config.GOAL_SLOW_RADIUS:
            scale = max(0.30, dist_to_final / config.GOAL_SLOW_RADIUS)
            vx_cmd *= scale
            vy_cmd *= scale

        self.last_vel_local = (vx_cmd, vy_cmd)
        self._cached_vel = (vx_cmd, vy_cmd, wz_cmd)
        self._cached_vel_t = now_t
        return vx_cmd, vy_cmd, wz_cmd
