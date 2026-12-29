"""Combined Frontier Explorer supporting:
- `--frontier bfs`: Our Multi-Phase Reachable-BFS Explorer (LIDAR -> DEPTH -> WRIST_DEPTH)
- `--frontier naive_aa`: Jaishankar's Quin et al. (ACRA 2014) Naive Active Area (`NaiveAA`)
  incremental bounding-box frontier detector + `robust_dynamic`, plugged cleanly into
  OccupancyGridMap + CombinedNavigator (+ optional depth phase!).
"""

from __future__ import annotations

import math
import numpy as np

from Objective_4_Combined.map.occupancy_grid import OccupancyGridMap
from Objective_4_Combined.navigation.frontier_explorer import FrontierExplorer

DIR4 = ((1, 0), (-1, 0), (0, 1), (0, -1))
DIR8 = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))


def group_frontiers_dfs(frontier_set: set[tuple[int, int]], min_size: int = 3) -> list[list[tuple[int, int]]]:
    """O(|F|) iterative DFS connected-component labelling (equivalent to Kosaraju DFS)."""
    if not frontier_set:
        return []
    unvisited = set(frontier_set)
    clusters: list[list[tuple[int, int]]] = []
    while unvisited:
        seed = unvisited.pop()
        stack = [seed]
        comp = [seed]
        while stack:
            cx, cy = stack.pop()
            for dx, dy in DIR8:
                nxt = (cx + dx, cy + dy)
                if nxt in unvisited:
                    unvisited.remove(nxt)
                    stack.append(nxt)
                    comp.append(nxt)
        if len(comp) >= min_size:
            clusters.append(comp)
    return clusters


class NaiveAAFrontierExplorer(FrontierExplorer):
    """Subclass of FrontierExplorer replacing full-grid LIDAR frontier scan with Quin et al. NaiveAA."""

    def __init__(self, navigator, robust_dynamic: bool = True, **kwargs) -> None:
        super().__init__(navigator, **kwargs)
        self.robust_dynamic = bool(robust_dynamic)
        self._frontier_set: set[tuple[int, int]] = set()
        self._is_front_grid: np.ndarray | None = None
        self._prev_state: np.ndarray | None = None
        self._shape: tuple[int, int] | None = None

    def _detect_frontier_candidates(
        self,
        grid_map: OccupancyGridMap,
        robot_x: float,
        robot_y: float,
        curr_yaw: float,
    ) -> list[dict]:
        """Incremental Naive Active Area (NaiveAA) frontier detector + reachable-BFS validation."""
        grid = grid_map.grid
        h, w = grid.shape
        if self._shape != (h, w) or self._is_front_grid is None:
            self._shape = (h, w)
            self._frontier_set.clear()
            self._is_front_grid = np.zeros((h, w), dtype=bool)
            self._prev_state = None

        # State: 0 = FREE, 1 = UNKNOWN, 2 = OCCUPIED
        state = np.ones((h, w), dtype=np.uint8)
        state[grid == grid_map.FREE] = 0
        state[grid == grid_map.OCCUPIED] = 2

        rx, ry = grid_map.world_to_grid(robot_x, robot_y)
        pad = 2
        if self._prev_state is None:
            ys, xs = np.nonzero(state == 0)
            if len(xs) == 0:
                return []
            x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
            y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
        else:
            ys, xs = np.nonzero(state != self._prev_state)
            if len(xs) > 0:
                x0 = max(0, min(int(xs.min()), rx) - pad)
                y0 = max(0, min(int(ys.min()), ry) - pad)
                x1 = min(w, max(int(xs.max()), rx) + pad + 1)
                y1 = min(h, max(int(ys.max()), ry) + pad + 1)
            else:
                x0 = x1 = y0 = y1 = 0

        if x1 > x0 and y1 > y0:
            is_fg = self._is_front_grid
            fset = self._frontier_set
            for gy in range(y0, y1):
                row = state[gy]
                frow = is_fg[gy]
                for gx in range(x0, x1):
                    if row[gx] == 0:
                        is_fr = any(
                            0 <= gx + dx < w and 0 <= gy + dy < h and state[gy + dy, gx + dx] == 1
                            for dx, dy in DIR4
                        )
                        if is_fr and not frow[gx]:
                            frow[gx] = True
                            fset.add((gx, gy))
                        elif not is_fr and frow[gx]:
                            frow[gx] = False
                            fset.discard((gx, gy))
                    elif self.robust_dynamic and frow[gx]:
                        frow[gx] = False
                        fset.discard((gx, gy))

        self._prev_state = state.copy()

        # Filter clusters via BFS reachability from robot so exterior unknown space isn't picked
        reachable, bfs_dist, _ = self._compute_reachable_bfs(grid_map, robot_x, robot_y)
        clusters = group_frontiers_dfs(self._frontier_set, min_size=self.min_cluster_size)

        candidates: list[dict] = []
        for cl in clusters:
            pts = np.asarray(cl, dtype=np.int32)
            # Keep only reachable cells inside this component
            r_mask = reachable[pts[:, 1], pts[:, 0]]
            if not np.any(r_mask):
                continue
            pts_r = pts[r_mask]
            mean_g = pts_r.mean(axis=0)
            rep = pts_r[int(np.argmin(np.sum((pts_r - mean_g) ** 2, axis=1)))]
            gx, gy = int(rep[0]), int(rep[1])
            wx, wy = grid_map.grid_to_world(gx, gy)
            if self._is_blacklisted(wx, wy):
                continue
            travel_m = float(bfs_dist[gy, gx]) * grid_map.res
            if not np.isfinite(travel_m):
                continue
            bearing = math.atan2(wy - robot_y, wx - robot_x)
            score = travel_m - 0.12 * min(len(cl), 35) + 0.25 * (1.0 - math.cos(bearing - curr_yaw))
            candidates.append({"wx": wx, "wy": wy, "size": len(cl), "travel_m": travel_m, "score": score})

        candidates.sort(key=lambda c: c["score"])
        if not candidates:
            return super()._detect_frontier_candidates(grid_map, robot_x, robot_y, curr_yaw)
        self.last_cluster_count = len(candidates)
        return candidates


def create_combined_explorer(
    frontier_mode: str,
    navigator,
    cover_depth: bool = True,
    cover_wrist_depth: bool = False,
    min_cluster_size: int = 3,
):
    """Factory returning either `bfs` (Reachable-BFS) or `naive_aa` (NaiveAA + Reachable validation)."""
    if frontier_mode == "naive_aa":
        return NaiveAAFrontierExplorer(
            navigator,
            min_cluster_size=min_cluster_size,
            cover_depth=cover_depth,
            cover_wrist_depth=cover_wrist_depth,
        )
    if frontier_mode == "bfs":
        return FrontierExplorer(
            navigator,
            min_cluster_size=min_cluster_size,
            cover_depth=cover_depth,
            cover_wrist_depth=cover_wrist_depth,
        )
    raise ValueError(f"Unknown frontier_mode '{frontier_mode}'. Use 'bfs' or 'naive_aa'.")
