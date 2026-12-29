"""Autonomous frontier-based 2D exploration planner for OccupancyGridMap."""

from collections import deque
import cv2
import numpy as np

from Objective_4_Combined.map.occupancy_grid import OccupancyGridMap
from Objective_4_Combined.navigation.goal_navigator import AutonomousNavigator


class FrontierExplorer:
    """
    Detects reachable FREE-adjacent-to-UNKNOWN frontier clusters on an
    OccupancyGridMap and drives AutonomousNavigator through them until
    the entire accessible workspace is mapped.
    """

    CROSS_KERNEL = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)

    def __init__(
        self,
        navigator: AutonomousNavigator,
        min_cluster_size: int = 3,
        blacklist_radius: float = 0.65,
        goal_tolerance: float = 0.25,
        stall_timeout_s: float = 4.5,
        goal_timeout_s: float = 30.0,
        cover_depth: bool = False,
        cover_wrist_depth: bool = False,
        min_depth_cluster_size: int = 6,
    ):
        self.navigator = navigator
        self.min_cluster_size = min_cluster_size
        self.blacklist_radius = blacklist_radius
        self.goal_tolerance = goal_tolerance
        self.stall_timeout_s = stall_timeout_s
        self.goal_timeout_s = goal_timeout_s
        self.cover_depth = cover_depth
        self.cover_wrist_depth = cover_wrist_depth
        self.min_depth_cluster_size = min_depth_cluster_size

        self.phase = "LIDAR"
        self.state = "INIT_SCAN"
        self.scan_accum_rad = 0.0
        self.last_yaw: float | None = None
        self.did_final_scan = False
        self.moved_since_scan = False

        self.current_goal_xy: np.ndarray | None = None
        self.current_target_xy: np.ndarray | None = None
        self.current_goal_start_t = 0.0
        self.last_progress_xy: np.ndarray | None = None
        self.last_progress_t = 0.0
        self.path_fail_t = 0.0
        self.last_sim_t = 0.0
        self.last_recheck_t = -1.0

        self.blacklist: list[tuple[float, float]] = []
        self.goals_assigned = 0
        self.goals_reached = 0
        self.goals_failed = 0
        self.last_cluster_count = 0

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return float((angle + np.pi) % (2.0 * np.pi) - np.pi)

    def _is_blacklisted(self, wx: float, wy: float) -> bool:
        for bx, by in self.blacklist:
            if np.hypot(wx - bx, wy - by) < self.blacklist_radius:
                return True
        return False

    def _find_start_cell(
        self, grid_map: OccupancyGridMap, free_safe: np.ndarray, robot_x: float, robot_y: float
    ) -> tuple[int, int] | None:
        rx, ry = grid_map.world_to_grid(robot_x, robot_y)
        if grid_map.in_bounds(rx, ry) and free_safe[ry, rx]:
            return rx, ry

        best_cell = None
        best_dist = float("inf")
        for dy in range(-5, 6):
            for dx in range(-5, 6):
                nx, ny = rx + dx, ry + dy
                if grid_map.in_bounds(nx, ny) and free_safe[ny, nx]:
                    d = dx * dx + dy * dy
                    if d < best_dist:
                        best_dist = d
                        best_cell = (nx, ny)
        return best_cell

    def _compute_reachable_bfs(
        self, grid_map: OccupancyGridMap, robot_x: float, robot_y: float, tight: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Runs 4-connected BFS over known FREE uninflated cells starting near the robot.
        Prevents leaking into UNKNOWN space outside walls or across unmapped obstacles.
        """
        grid = grid_map.grid
        if tight:
            occ_binary = (grid == grid_map.OCCUPIED).astype(np.uint8)
            inflated = cv2.dilate(occ_binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        else:
            inflated = grid_map.get_inflated_grid()
        free_safe = (grid == grid_map.FREE) & (inflated == 0)

        dim = grid_map.dim
        reachable = np.zeros((dim, dim), dtype=bool)
        bfs_dist = np.full((dim, dim), np.inf, dtype=np.float32)

        start = self._find_start_cell(grid_map, free_safe, robot_x, robot_y)
        if start is None:
            return reachable, bfs_dist, inflated

        sx, sy = start
        queue = deque([(sx, sy)])
        reachable[sy, sx] = True
        bfs_dist[sy, sx] = 0.0

        while queue:
            cx, cy = queue.popleft()
            next_d = bfs_dist[cy, cx] + 1.0
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < dim and 0 <= ny < dim:
                    if not reachable[ny, nx] and free_safe[ny, nx]:
                        reachable[ny, nx] = True
                        bfs_dist[ny, nx] = next_d
                        queue.append((nx, ny))

        return reachable, bfs_dist, inflated

    def _collect_frontier_clusters(
        self,
        grid_map: OccupancyGridMap,
        reachable: np.ndarray,
        bfs_dist: np.ndarray,
        inflated: np.ndarray,
        robot_x: float,
        robot_y: float,
        curr_yaw: float,
        include_lidar_only: bool,
    ) -> list[dict]:
        grid_unk = (grid_map.grid == grid_map.UNKNOWN).astype(np.uint8)
        if include_lidar_only:
            lidar_unk = (grid_map.lidar_grid == grid_map.UNKNOWN).astype(np.uint8)
            unknown_adj = (cv2.dilate(grid_unk | lidar_unk, self.CROSS_KERNEL) > 0) | (lidar_unk > 0)
        else:
            unknown_adj = cv2.dilate(grid_unk, self.CROSS_KERNEL) > 0
        frontier_mask = reachable & unknown_adj

        num_labels, labels = cv2.connectedComponents(frontier_mask.astype(np.uint8), connectivity=8)
        dist_cells = cv2.distanceTransform((inflated == 0).astype(np.uint8), cv2.DIST_L2, 5)

        candidates: list[dict] = []
        for cid in range(1, num_labels):
            ys, xs = np.where(labels == cid)
            cluster_size = int(len(xs))
            if cluster_size < self.min_cluster_size:
                continue

            cx = float(np.mean(xs))
            cy = float(np.mean(ys))

            best_pt = None
            best_cell_cost = float("inf")
            for x, y in zip(xs, ys):
                wx, wy = grid_map.grid_to_world(int(x), int(y))
                if self._is_blacklisted(wx, wy):
                    continue
                clearance = min(float(dist_cells[y, x]), 5.0)
                cell_cost = abs(float(x) - cx) + abs(float(y) - cy) - 1.5 * clearance
                if cell_cost < best_cell_cost:
                    best_cell_cost = cell_cost
                    best_pt = (wx, wy, int(x), int(y))

            if best_pt is None:
                continue

            wx, wy, gx, gy = best_pt
            travel_m = float(bfs_dist[gy, gx]) * grid_map.res
            if not np.isfinite(travel_m):
                continue

            bearing = float(np.arctan2(wy - robot_y, wx - robot_x))
            ang_penalty = 0.25 * (1.0 - float(np.cos(bearing - curr_yaw)))
            size_bonus = 0.12 * min(cluster_size, 35)
            score = travel_m - size_bonus + ang_penalty

            candidates.append(
                {
                    "wx": wx,
                    "wy": wy,
                    "size": cluster_size,
                    "travel_m": travel_m,
                    "score": score,
                }
            )

        candidates.sort(key=lambda c: c["score"])
        return candidates

    def _detect_frontier_candidates(
        self,
        grid_map: OccupancyGridMap,
        robot_x: float,
        robot_y: float,
        curr_yaw: float,
    ) -> list[dict]:
        # Pass 1: standard inflation (0.20m) across unmapped open corridors (grid == UNKNOWN)
        reachable, bfs_dist, inflated = self._compute_reachable_bfs(grid_map, robot_x, robot_y, tight=False)
        candidates = (
            self._collect_frontier_clusters(
                grid_map, reachable, bfs_dist, inflated, robot_x, robot_y, curr_yaw, include_lidar_only=False
            )
            if np.any(reachable)
            else []
        )

        # Pass 2: sweep remaining walkable pockets where Depth saw over obstacles but LiDAR stayed UNKNOWN
        if not candidates and np.any(reachable):
            candidates = self._collect_frontier_clusters(
                grid_map, reachable, bfs_dist, inflated, robot_x, robot_y, curr_yaw, include_lidar_only=True
            )

        # Pass 3: tight 1-cell (0.10m) escape/narrow-bay fallback if trapped or tight bays remain
        if not candidates:
            reach_t, dist_t, infl_t = self._compute_reachable_bfs(grid_map, robot_x, robot_y, tight=True)
            if np.any(reach_t):
                candidates = self._collect_frontier_clusters(
                    grid_map, reach_t, dist_t, infl_t, robot_x, robot_y, curr_yaw, include_lidar_only=True
                )

        self.last_cluster_count = len(candidates)
        return candidates

    @staticmethod
    def _is_sight_clear(
        grid_map: OccupancyGridMap, x1: float, y1: float, x2: float, y2: float
    ) -> bool:
        """Checks physical line-of-sight for a camera ray (blocked only by OCCUPIED cells, not inflation)."""
        dist = float(np.hypot(x2 - x1, y2 - y1))
        steps = max(2, int(dist / (grid_map.res * 0.5)))
        xs = np.linspace(x1, x2, steps)
        ys = np.linspace(y1, y2, steps)
        for x, y in zip(xs[:-1], ys[:-1]):
            gx, gy = grid_map.world_to_grid(float(x), float(y))
            if not grid_map.in_bounds(gx, gy) or grid_map.grid[gy, gx] == grid_map.OCCUPIED:
                return False
        return True

    def _find_depth_viewpoint(
        self,
        grid_map: OccupancyGridMap,
        reachable: np.ndarray,
        bfs_dist: np.ndarray,
        dist_cells: np.ndarray,
        target_wx: float,
        target_wy: float,
        target_gx: int,
        target_gy: int,
    ) -> tuple[float, float, float | None, int, int] | None:
        """Finds a reachable stand-off viewpoint (0.55..1.95m away) facing the unscanned depth patch."""
        r_cells = int(round(1.95 / grid_map.res))
        y0 = max(0, target_gy - r_cells)
        y1 = min(grid_map.dim, target_gy + r_cells + 1)
        x0 = max(0, target_gx - r_cells)
        x1 = min(grid_map.dim, target_gx + r_cells + 1)

        ys_sub, xs_sub = np.where(reachable[y0:y1, x0:x1])
        best_view = None
        best_view_cost = float("inf")

        for dy_l, dx_l in zip(ys_sub, xs_sub):
            gx = x0 + int(dx_l)
            gy = y0 + int(dy_l)
            if dist_cells[gy, gx] < 1.0:
                continue
            vx, vy = grid_map.grid_to_world(gx, gy)
            d_target = float(np.hypot(target_wx - vx, target_wy - vy))
            if not (0.45 <= d_target <= 1.95):
                continue
            if not self._is_sight_clear(grid_map, vx, vy, target_wx, target_wy):
                continue
            # Prefer ~1.05m stand-off + short travel distance
            cost = float(bfs_dist[gy, gx]) * grid_map.res + 0.7 * abs(d_target - 1.05)
            if cost < best_view_cost:
                best_view_cost = cost
                yaw = float(np.arctan2(target_wy - vy, target_wx - vx))
                best_view = (vx, vy, yaw, gx, gy)

        if best_view is not None:
            return best_view
        if reachable[target_gy, target_gx]:
            return target_wx, target_wy, None, target_gx, target_gy
        return None

    def _active_depth_grid(self, grid_map: OccupancyGridMap) -> np.ndarray:
        return (
            grid_map.wrist_depth_grid if self.phase == "WRIST_DEPTH" else grid_map.depth_grid
        )

    def _collect_depth_candidates(
        self,
        grid_map: OccupancyGridMap,
        reachable: np.ndarray,
        bfs_dist: np.ndarray,
        inflated: np.ndarray,
        robot_x: float,
        robot_y: float,
        curr_yaw: float,
        depth_layer: np.ndarray,
    ) -> list[dict]:
        depth_unknown = (grid_map.lidar_grid == grid_map.FREE) & (depth_layer == grid_map.UNKNOWN)
        if not np.any(depth_unknown):
            depth_unknown = reachable & (depth_layer == grid_map.UNKNOWN)
        if not np.any(depth_unknown):
            return []

        num_labels, labels = cv2.connectedComponents(depth_unknown.astype(np.uint8), connectivity=8)
        dist_cells = cv2.distanceTransform((inflated == 0).astype(np.uint8), cv2.DIST_L2, 5)

        candidates: list[dict] = []
        for cid in range(1, num_labels):
            ys, xs = np.where(labels == cid)
            cluster_size = int(len(xs))
            if cluster_size < self.min_depth_cluster_size:
                continue

            # Sample 1.0m sub-tiles inside large patches so one occluded centroid cannot hide a whole region
            seen_tiles: set[tuple[int, int]] = set()
            sample_indices: list[int] = []
            cx = float(np.mean(xs))
            cy = float(np.mean(ys))
            sample_indices.append(int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2)))
            for idx_k in range(0, len(xs), max(1, len(xs) // 16)):
                tile = (int(xs[idx_k]) // 10, int(ys[idx_k]) // 10)
                if tile not in seen_tiles:
                    seen_tiles.add(tile)
                    sample_indices.append(idx_k)

            for idx_s in dict.fromkeys(sample_indices):
                tgx, tgy = int(xs[idx_s]), int(ys[idx_s])
                twx, twy = grid_map.grid_to_world(tgx, tgy)
                if self._is_blacklisted(twx, twy):
                    continue
                if not self._depth_target_still_exists(grid_map, twx, twy):
                    continue

                vp = self._find_depth_viewpoint(
                    grid_map, reachable, bfs_dist, dist_cells, twx, twy, tgx, tgy
                )
                if vp is None:
                    continue
                vwx, vwy, vyaw, vgx, vgy = vp
                if self._is_blacklisted(vwx, vwy):
                    continue

                travel_m = float(bfs_dist[vgy, vgx]) * grid_map.res
                if not np.isfinite(travel_m):
                    continue

                bearing = float(np.arctan2(vwy - robot_y, vwx - robot_x))
                ang_penalty = 0.25 * (1.0 - float(np.cos(bearing - curr_yaw)))
                size_bonus = 0.14 * min(cluster_size, 40)
                score = travel_m - size_bonus + ang_penalty

                candidates.append(
                    {
                        "wx": vwx,
                        "wy": vwy,
                        "yaw": vyaw,
                        "target_wx": twx,
                        "target_wy": twy,
                        "size": cluster_size,
                        "travel_m": travel_m,
                        "score": score,
                    }
                )

        candidates.sort(key=lambda c: c["score"])
        return candidates

    def _detect_depth_candidates(
        self,
        grid_map: OccupancyGridMap,
        robot_x: float,
        robot_y: float,
        curr_yaw: float,
    ) -> list[dict]:
        """Finds LiDAR-free/reachable floor patches still UNKNOWN in the active depth layer."""
        depth_layer = self._active_depth_grid(grid_map)
        reachable, bfs_dist, inflated = self._compute_reachable_bfs(grid_map, robot_x, robot_y, tight=False)
        candidates = (
            self._collect_depth_candidates(
                grid_map, reachable, bfs_dist, inflated, robot_x, robot_y, curr_yaw, depth_layer
            )
            if np.any(reachable)
            else []
        )
        if not candidates:
            reach_t, dist_t, infl_t = self._compute_reachable_bfs(grid_map, robot_x, robot_y, tight=True)
            if np.any(reach_t):
                candidates = self._collect_depth_candidates(
                    grid_map, reach_t, dist_t, infl_t, robot_x, robot_y, curr_yaw, depth_layer
                )
        self.last_cluster_count = len(candidates)
        return candidates

    def _depth_target_still_exists(
        self, grid_map: OccupancyGridMap, tx_w: float, ty_w: float
    ) -> bool:
        cx, cy = grid_map.world_to_grid(tx_w, ty_w)
        r = 4
        y0 = max(0, cy - r)
        y1 = min(grid_map.dim, cy + r + 1)
        x0 = max(0, cx - r)
        x1 = min(grid_map.dim, cx + r + 1)
        if y0 >= y1 or x0 >= x1:
            return False
        depth_layer = self._active_depth_grid(grid_map)
        sub_free = (
            (grid_map.grid[y0:y1, x0:x1] == grid_map.FREE)
            | (grid_map.lidar_grid[y0:y1, x0:x1] == grid_map.FREE)
        )
        sub_d_unk = depth_layer[y0:y1, x0:x1] == grid_map.UNKNOWN
        return int(np.sum(sub_free & sub_d_unk)) >= 2

    def _goal_frontier_still_exists(
        self, grid_map: OccupancyGridMap, gx_w: float, gy_w: float
    ) -> bool:
        cx, cy = grid_map.world_to_grid(gx_w, gy_w)
        r = 4
        y0 = max(0, cy - r)
        y1 = min(grid_map.dim, cy + r + 1)
        x0 = max(0, cx - r)
        x1 = min(grid_map.dim, cx + r + 1)
        if y0 >= y1 or x0 >= x1:
            return False

        sub_grid = grid_map.grid[y0:y1, x0:x1]
        sub_lidar = grid_map.lidar_grid[y0:y1, x0:x1]
        unknown_u8 = ((sub_grid == grid_map.UNKNOWN) | (sub_lidar == grid_map.UNKNOWN)).astype(np.uint8)
        if not np.any(unknown_u8):
            return False
        unknown_adj = (cv2.dilate(unknown_u8, self.CROSS_KERNEL) > 0) | (unknown_u8 > 0)
        return bool(np.any((sub_grid == grid_map.FREE) & unknown_adj))

    def _select_next_frontier(
        self,
        grid_map: OccupancyGridMap,
        curr_x: float,
        curr_y: float,
        curr_yaw: float,
        sim_time: float,
    ) -> bool:
        if self.phase in ("DEPTH", "WRIST_DEPTH"):
            candidates = self._detect_depth_candidates(grid_map, curr_x, curr_y, curr_yaw)
        else:
            candidates = self._detect_frontier_candidates(grid_map, curr_x, curr_y, curr_yaw)

        for cand in candidates:
            wx, wy = cand["wx"], cand["wy"]
            yaw_target = cand.get("yaw")
            _, path_ok = self.navigator._plan_astar((curr_x, curr_y), (wx, wy), grid_map)
            if not path_ok:
                self.blacklist.append((wx, wy))
                if "target_wx" in cand:
                    self.blacklist.append((cand["target_wx"], cand["target_wy"]))
                continue

            self.navigator.set_goal(
                wx,
                wy,
                yaw=yaw_target,
                grid_map=grid_map,
                pos_tol=self.goal_tolerance,
                yaw_tol=0.22 if yaw_target is not None else None,
            )
            self.current_goal_xy = np.array([wx, wy], dtype=np.float64)
            self.current_target_xy = (
                np.array([cand["target_wx"], cand["target_wy"]], dtype=np.float64)
                if "target_wx" in cand
                else self.current_goal_xy.copy()
            )
            self.current_goal_start_t = sim_time
            self.last_progress_xy = np.array([curr_x, curr_y], dtype=np.float64)
            self.last_progress_t = sim_time
            self.path_fail_t = 0.0
            self.goals_assigned += 1
            self.state = "NAVIGATING"
            print(
                f"[Explore:{self.phase}] Goal #{self.goals_assigned} -> ({wx:.2f}, {wy:.2f}) | "
                f"cluster={cand['size']} cells | path={cand['travel_m']:.2f}m | "
                f"remaining clusters={len(candidates)}"
            )
            return True

        self.current_goal_xy = None
        self.current_target_xy = None
        self.navigator.cancel_goal()
        return False

    def _enter_scan(self, scan_state: str, curr_yaw: float):
        self.state = scan_state
        self.scan_accum_rad = 0.0
        self.last_yaw = curr_yaw
        self.current_goal_xy = None
        self.current_target_xy = None
        self.navigator.cancel_goal()

    def _blacklist_current_goal(self, reason: str):
        if self.current_goal_xy is not None:
            gx, gy = float(self.current_goal_xy[0]), float(self.current_goal_xy[1])
            self.blacklist.append((gx, gy))
            self.goals_failed += 1
            print(f"[Explore:{self.phase}] Blacklisting ({gx:.2f}, {gy:.2f}): {reason}")
        if self.current_target_xy is not None:
            self.blacklist.append((float(self.current_target_xy[0]), float(self.current_target_xy[1])))
        self.current_goal_xy = None
        self.current_target_xy = None
        self.navigator.cancel_goal()

    def _finish_or_transition_phase(
        self,
        grid_map: OccupancyGridMap,
        curr_x: float,
        curr_y: float,
        curr_yaw: float,
        sim_time: float,
    ):
        if self.phase == "LIDAR" and self.cover_depth:
            self.phase = "DEPTH"
            self.blacklist.clear()
            self.did_final_scan = False
            self.moved_since_scan = False
            print("[Explore] LiDAR frontiers complete! Starting Base Depth Camera pass for remaining grey areas...")
            if self._select_next_frontier(grid_map, curr_x, curr_y, curr_yaw, sim_time):
                return
        if self.phase in ("LIDAR", "DEPTH") and self.cover_wrist_depth:
            self.phase = "WRIST_DEPTH"
            self.blacklist.clear()
            self.did_final_scan = False
            self.moved_since_scan = False
            print("[Explore] Base Depth pass complete! Starting Wrist Depth Camera pass for remaining table/grey areas...")
            if self._select_next_frontier(grid_map, curr_x, curr_y, curr_yaw, sim_time):
                return
        self.state = "DONE"
        print("[Explore] No reachable frontiers remain. LiDAR + Base/Wrist Depth exploration complete!")

    def _advance_to_next_frontier(
        self,
        grid_map: OccupancyGridMap,
        curr_x: float,
        curr_y: float,
        curr_yaw: float,
        sim_time: float,
    ):
        """Selects the next reachable frontier, or triggers a final verification scan."""
        if self._select_next_frontier(grid_map, curr_x, curr_y, curr_yaw, sim_time):
            return
        if self.phase == "LIDAR" and not self.did_final_scan and self.moved_since_scan:
            self.did_final_scan = True
            print("[Explore] Performing final 360-deg verification scan...")
            self._enter_scan("FINAL_SCAN", curr_yaw)
        else:
            self._finish_or_transition_phase(grid_map, curr_x, curr_y, curr_yaw, sim_time)

    def update(
        self,
        grid_map: OccupancyGridMap,
        curr_x: float,
        curr_y: float,
        curr_yaw: float,
        sim_time: float,
    ):
        """Updates exploration state machine using the latest OccupancyGridMap."""
        dt = max(0.0, sim_time - self.last_sim_t)
        self.last_sim_t = sim_time

        if self.state == "DONE":
            return

        if self.state in ("INIT_SCAN", "FINAL_SCAN"):
            if self.last_yaw is None:
                self.last_yaw = curr_yaw
            self.scan_accum_rad += abs(self._wrap_angle(curr_yaw - self.last_yaw))
            self.last_yaw = curr_yaw

            if self.scan_accum_rad >= (2.0 * np.pi + 0.35):
                found = self._select_next_frontier(grid_map, curr_x, curr_y, curr_yaw, sim_time)
                if found:
                    self.moved_since_scan = False
                else:
                    self._finish_or_transition_phase(grid_map, curr_x, curr_y, curr_yaw, sim_time)
            return

        # state == "NAVIGATING"
        if self.last_progress_xy is not None:
            if np.hypot(curr_x - self.last_progress_xy[0], curr_y - self.last_progress_xy[1]) >= 0.12:
                self.last_progress_xy = np.array([curr_x, curr_y], dtype=np.float64)
                self.last_progress_t = sim_time
                self.moved_since_scan = True
                self.did_final_scan = False

        if not self.navigator.active:
            self.goals_reached += 1
            if self.phase in ("DEPTH", "WRIST_DEPTH") and self.current_target_xy is not None:
                # If aiming at the depth patch didn't clear it, blacklist it so we don't retry it
                tx, ty = float(self.current_target_xy[0]), float(self.current_target_xy[1])
                if self._depth_target_still_exists(grid_map, tx, ty):
                    self.blacklist.append((tx, ty))
            elif self.phase == "LIDAR" and self.current_goal_xy is not None:
                gx, gy = float(self.current_goal_xy[0]), float(self.current_goal_xy[1])
                if self._goal_frontier_still_exists(grid_map, gx, gy):
                    self.blacklist.append((gx, gy))
            self._advance_to_next_frontier(grid_map, curr_x, curr_y, curr_yaw, sim_time)
            return

        # Monitor A* failure or physical stall / timeout
        if not self.navigator.path_found:
            self.path_fail_t += dt
        else:
            self.path_fail_t = 0.0

        if self.path_fail_t > 1.5:
            self._blacklist_current_goal("A* path failed")
            self._advance_to_next_frontier(grid_map, curr_x, curr_y, curr_yaw, sim_time)
            return

        if (sim_time - self.last_progress_t) > self.stall_timeout_s:
            self._blacklist_current_goal("robot stalled")
            self._advance_to_next_frontier(grid_map, curr_x, curr_y, curr_yaw, sim_time)
            return

        if (sim_time - self.current_goal_start_t) > self.goal_timeout_s:
            self._blacklist_current_goal("goal timeout")
            self._advance_to_next_frontier(grid_map, curr_x, curr_y, curr_yaw, sim_time)
            return

        # Periodic re-check: skip driving all the way if goal area was already mapped
        if (sim_time - self.last_recheck_t) >= 0.50 and self.current_goal_xy is not None:
            self.last_recheck_t = sim_time
            gx, gy = float(self.current_goal_xy[0]), float(self.current_goal_xy[1])
            cgx, cgy = grid_map.world_to_grid(gx, gy)
            astar_fb = getattr(self.navigator, "_astar_fallback", None)
            using_tight = (
                getattr(self.navigator, "_used_tight_infl", False)
                or getattr(self.navigator, "_tight_mode", False)
                or getattr(astar_fb, "_used_tight_infl", False)
            )
            if using_tight:
                occ_bin = (grid_map.grid == grid_map.OCCUPIED).astype(np.uint8)
                inflated = cv2.dilate(
                    occ_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                )
            else:
                inflated = grid_map.get_inflated_grid()
            goal_blocked = not grid_map.in_bounds(cgx, cgy) or inflated[cgy, cgx] > 0
            if self.phase in ("DEPTH", "WRIST_DEPTH") and self.current_target_xy is not None:
                tx, ty = float(self.current_target_xy[0]), float(self.current_target_xy[1])
                goal_cleared = (sim_time - self.current_goal_start_t) > 0.8 and (
                    not self._depth_target_still_exists(grid_map, tx, ty)
                )
            else:
                goal_cleared = (
                    (sim_time - self.current_goal_start_t) > 1.0
                    and not self._goal_frontier_still_exists(grid_map, gx, gy)
                )
            if goal_blocked:
                self._blacklist_current_goal("goal blocked")
                self._advance_to_next_frontier(grid_map, curr_x, curr_y, curr_yaw, sim_time)
            elif goal_cleared:
                if self.phase in ("DEPTH", "WRIST_DEPTH") and self.current_target_xy is not None:
                    self.blacklist.append(
                        (float(self.current_target_xy[0]), float(self.current_target_xy[1]))
                    )
                self.navigator.cancel_goal()
                self._advance_to_next_frontier(grid_map, curr_x, curr_y, curr_yaw, sim_time)

    def compute_velocity(
        self,
        curr_x: float,
        curr_y: float,
        curr_yaw: float,
        latest_lidar_ranges: np.ndarray | None,
        grid_map: OccupancyGridMap,
    ) -> tuple[float, float, float]:
        if self.state in ("INIT_SCAN", "FINAL_SCAN"):
            return 0.0, 0.0, 1.15
        if self.state == "DONE":
            return 0.0, 0.0, 0.0
        if self.navigator.active:
            return self.navigator.compute_velocity(
                curr_x,
                curr_y,
                curr_yaw,
                latest_lidar_ranges,
                avoid_enabled=True,
                grid_map=grid_map,
            )
        return 0.0, 0.0, 0.0
