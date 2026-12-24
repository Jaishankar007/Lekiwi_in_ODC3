"""Log-odds 2D Occupancy Grid Mapping + Correlative Scan Matching SLAM (supports 2D/3D-flattened scans)."""

from __future__ import annotations

import math
import os
import numpy as np
from scipy.ndimage import gaussian_filter

from Objective_4_Combined.state_estimator import wrap_angle


def _trace_ray_free(x0: int, y0: int, x1: int, y1: int, free_mask: np.ndarray, width: int, height: int) -> None:
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    x, y = x0, y0
    while True:
        if x == x1 and y == y1:
            break
        if 0 <= x < width and 0 <= y < height:
            free_mask[y, x] = True
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy


class GridSLAM:
    """Probabilistic log-odds 2D SLAM with coarse-to-fine correlative scan matching."""

    def __init__(
        self,
        res: float = 0.08,
        xlim: tuple[float, float] = (-12.0, 12.0),
        ylim: tuple[float, float] = (-12.0, 12.0),
        lidar_range: float = 6.0,
        lidar_offset: tuple[float, float] = (0.0, 0.0),
        l_free: float = -0.35,
        l_occ: float = 0.85,
        log_odds_min: float = -5.0,
        log_odds_max: float = 5.0,
    ) -> None:
        self.res = float(res)
        self.xlim = (float(xlim[0]), float(xlim[1]))
        self.ylim = (float(ylim[0]), float(ylim[1]))
        self.origin = np.array([self.xlim[0], self.ylim[0]], dtype=np.float64)
        self.width = int(round((self.xlim[1] - self.xlim[0]) / self.res))
        self.height = int(round((self.ylim[1] - self.ylim[0]) / self.res))

        self.lidar_range = float(lidar_range)
        self.lidar_offset = (float(lidar_offset[0]), float(lidar_offset[1]))
        self.l_free = float(l_free)
        self.l_occ = float(l_occ)
        self.log_odds_min = float(log_odds_min)
        self.log_odds_max = float(log_odds_max)

        self.log_odds = np.zeros((self.height, self.width), dtype=np.float32)
        self._free_mask = np.zeros((self.height, self.width), dtype=bool)
        self._occ_mask = np.zeros((self.height, self.width), dtype=bool)

        self.occ_thresh_log = 0.4
        self.match_sigma = 1.2
        self.prior_weight = 12.0
        self.R_slam = np.diag([0.04 ** 2, 0.04 ** 2, 0.04 ** 2])

        self._coarse_dx = np.arange(-0.16, 0.161, 0.04, dtype=np.float64)
        self._coarse_dy = np.arange(-0.16, 0.161, 0.04, dtype=np.float64)
        self._coarse_dyaw = np.deg2rad(np.arange(-6.0, 6.5, 1.5))

        self._fine_dx = np.arange(-0.03, 0.031, 0.015, dtype=np.float64)
        self._fine_dy = np.arange(-0.03, 0.031, 0.015, dtype=np.float64)
        self._fine_dyaw = np.deg2rad(np.arange(-1.5, 1.51, 0.5))

        self.scan_count = 0
        self.last_pose = np.zeros(3, dtype=np.float64)
        self.last_correction = np.zeros(3, dtype=np.float64)
        self.last_match_score = 0.0
        self.trajectory: list[tuple[float, float]] = []

    def reset(self) -> None:
        self.log_odds.fill(0.0)
        self.scan_count = 0
        self.last_pose[:] = 0.0
        self.last_correction[:] = 0.0
        self.last_match_score = 0.0
        self.trajectory.clear()

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        return int(math.floor((x - self.origin[0]) / self.res)), int(math.floor((y - self.origin[1]) / self.res))

    def grid_to_world(self, gx: int, gy: int) -> tuple[float, float]:
        return float(self.origin[0] + (gx + 0.5) * self.res), float(self.origin[1] + (gy + 0.5) * self.res)

    def in_bounds(self, gx: int, gy: int) -> bool:
        return 0 <= gx < self.width and 0 <= gy < self.height

    def prob_map(self) -> np.ndarray:
        return (1.0 / (1.0 + np.exp(-self.log_odds))).astype(np.float32)

    def _lidar_world_origin(self, pose: np.ndarray) -> tuple[float, float]:
        c, s = math.cos(float(pose[2])), math.sin(float(pose[2]))
        lx = float(pose[0]) + c * self.lidar_offset[0] - s * self.lidar_offset[1]
        ly = float(pose[1]) + s * self.lidar_offset[0] + c * self.lidar_offset[1]
        return lx, ly

    def _search_window(
        self,
        center_pose: np.ndarray,
        prior_pose: np.ndarray,
        pts_rx: np.ndarray,
        pts_ry: np.ndarray,
        score_map: np.ndarray,
        d_xs: np.ndarray,
        d_ys: np.ndarray,
        d_yaws: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        cx, cy, cyaw = float(center_pose[0]), float(center_pose[1]), float(center_pose[2])
        px0, py0, pyaw0 = float(prior_pose[0]), float(prior_pose[1]), float(prior_pose[2])

        cand_x = cx + d_xs
        cand_y = cy + d_ys
        cand_yaw = cyaw + d_yaws

        cos_y = np.cos(cand_yaw)[:, None]
        sin_y = np.sin(cand_yaw)[:, None]
        rx = cos_y * pts_rx[None, :] - sin_y * pts_ry[None, :]
        ry = sin_y * pts_rx[None, :] + cos_y * pts_ry[None, :]

        gx = np.floor((cand_x[None, :, None] + rx[:, None, :] - self.origin[0]) / self.res).astype(np.int32)
        gy = np.floor((cand_y[None, :, None] + ry[:, None, :] - self.origin[1]) / self.res).astype(np.int32)

        gx_4d = gx[:, None, :, :]
        gy_4d = gy[:, :, None, :]
        in_b = (gx_4d >= 0) & (gx_4d < self.width) & (gy_4d >= 0) & (gy_4d < self.height)

        gx_c = np.clip(gx_4d, 0, self.width - 1)
        gy_c = np.clip(gy_4d, 0, self.height - 1)
        raw_scores = np.where(in_b, score_map[gy_c, gx_c], 0.0).sum(axis=-1)

        off_x = cand_x - px0
        off_y = cand_y - py0
        off_yaw = np.array([wrap_angle(float(y - pyaw0)) for y in cand_yaw], dtype=np.float64)
        penalty = self.prior_weight * (
            off_x[None, None, :] ** 2 + off_y[None, :, None] ** 2 + 2.0 * (off_yaw[:, None, None] ** 2)
        )
        total_scores = raw_scores - penalty
        ia, iy, ix = np.unravel_index(int(np.argmax(total_scores)), total_scores.shape)
        best_pose = np.array([float(cand_x[ix]), float(cand_y[iy]), wrap_angle(float(cand_yaw[ia]))], dtype=np.float64)
        return best_pose, float(raw_scores[ia, iy, ix])

    def match_scan(
        self,
        ekf_pose: np.ndarray,
        angles: np.ndarray,
        ranges: np.ndarray,
        max_range: float | None = None,
        max_rays: int = 120,
    ) -> tuple[np.ndarray, float, bool]:
        x0, y0, yaw0 = float(ekf_pose[0]), float(ekf_pose[1]), float(ekf_pose[2])
        prior = np.array([x0, y0, yaw0], dtype=np.float64)
        if self.scan_count < 1:
            return prior, 0.0, False

        occ_binary = (self.log_odds > self.occ_thresh_log).astype(np.float32)
        if int(occ_binary.sum()) < 15:
            return prior, 0.0, False

        lim = float(max_range) if max_range is not None else self.lidar_range
        valid = np.isfinite(ranges) & (ranges > 0.12) & (ranges < lim - 1e-3)
        valid_idx = np.flatnonzero(valid)
        if len(valid_idx) < 10:
            return prior, 0.0, False

        if len(valid_idx) > max_rays:
            valid_idx = valid_idx[np.linspace(0, len(valid_idx) - 1, max_rays, dtype=int)]

        r_sub = ranges[valid_idx].astype(np.float64)
        a_sub = angles[valid_idx].astype(np.float64)
        pts_rx = self.lidar_offset[0] + r_sub * np.cos(a_sub)
        pts_ry = self.lidar_offset[1] + r_sub * np.sin(a_sub)

        score_map = gaussian_filter(occ_binary, sigma=self.match_sigma)
        coarse_pose, coarse_raw = self._search_window(
            prior, prior, pts_rx, pts_ry, score_map, self._coarse_dx, self._coarse_dy, self._coarse_dyaw
        )
        if coarse_raw < 1.5:
            return prior, coarse_raw, False

        fine_pose, fine_raw = self._search_window(
            coarse_pose, prior, pts_rx, pts_ry, score_map, self._fine_dx, self._fine_dy, self._fine_dyaw
        )
        return fine_pose, fine_raw, True

    def insert_scan(
        self,
        pose: np.ndarray,
        angles: np.ndarray,
        ranges: np.ndarray,
        max_range: float | None = None,
        free_max_range: float = 5.5,
    ) -> None:
        lx, ly = self._lidar_world_origin(pose)
        gx0, gy0 = self.world_to_grid(lx, ly)
        yaw = float(pose[2])

        self._free_mask.fill(False)
        self._occ_mask.fill(False)

        max_hit = (float(max_range) if max_range is not None else self.lidar_range) - 1e-2
        free_cap = min(float(free_max_range), max_hit)

        for a, r in zip(angles, ranges):
            if np.isnan(r):
                continue
            theta = yaw + float(a)
            if np.isfinite(r) and 0.10 < r < max_hit:
                wx = lx + float(r) * math.cos(theta)
                wy = ly + float(r) * math.sin(theta)
                gx1, gy1 = self.world_to_grid(wx, wy)
                _trace_ray_free(gx0, gy0, gx1, gy1, self._free_mask, self.width, self.height)
                if self.in_bounds(gx1, gy1):
                    self._occ_mask[gy1, gx1] = True
            elif np.isinf(r) or r >= max_hit:
                wx = lx + free_cap * math.cos(theta)
                wy = ly + free_cap * math.sin(theta)
                gx1, gy1 = self.world_to_grid(wx, wy)
                _trace_ray_free(gx0, gy0, gx1, gy1, self._free_mask, self.width, self.height)

        self.log_odds[self._free_mask & ~self._occ_mask] += self.l_free
        self.log_odds[self._occ_mask] += self.l_occ
        np.clip(self.log_odds, self.log_odds_min, self.log_odds_max, out=self.log_odds)

    def update(
        self,
        ekf_pose: np.ndarray,
        angles: np.ndarray,
        ranges: np.ndarray,
        max_range: float | None = None,
        estimator=None,
    ) -> np.ndarray:
        pred = np.asarray(ekf_pose[:3], dtype=np.float64)
        matched_pose, score, matched = self.match_scan(pred, angles, ranges, max_range=max_range)
        self.last_match_score = score

        if matched:
            self.last_correction = np.array(
                [matched_pose[0] - pred[0], matched_pose[1] - pred[1], wrap_angle(matched_pose[2] - pred[2])],
                dtype=np.float64,
            )
            if estimator is not None:
                estimator.correct_pose(matched_pose[0], matched_pose[1], matched_pose[2], self.R_slam)
                map_pose = estimator.x[:3].copy()
            else:
                map_pose = matched_pose
        else:
            self.last_correction[:] = 0.0
            map_pose = pred

        self.insert_scan(map_pose, angles, ranges, max_range=max_range)
        self.scan_count += 1
        self.last_pose = map_pose.copy()
        if not self.trajectory or math.hypot(map_pose[0] - self.trajectory[-1][0], map_pose[1] - self.trajectory[-1][1]) > 0.10:
            self.trajectory.append((float(map_pose[0]), float(map_pose[1])))
        return map_pose

    def save_map(self, path: str) -> str:
        out_dir = os.path.dirname(os.path.abspath(path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        np.savez_compressed(
            path,
            log_odds=self.log_odds,
            res=np.float64(self.res),
            origin=self.origin,
            xlim=np.array(self.xlim, dtype=np.float64),
            ylim=np.array(self.ylim, dtype=np.float64),
            lidar_range=np.float64(self.lidar_range),
            lidar_offset=np.array(self.lidar_offset, dtype=np.float64),
            scan_count=np.int64(self.scan_count),
        )
        return os.path.abspath(path)

    @classmethod
    def load_map(cls, path: str) -> "GridSLAM":
        with np.load(path) as data:
            slam = cls(
                res=float(data["res"]),
                xlim=tuple(float(v) for v in data["xlim"]),
                ylim=tuple(float(v) for v in data["ylim"]),
                lidar_range=float(data["lidar_range"]) if "lidar_range" in data else 6.0,
                lidar_offset=tuple(float(v) for v in data["lidar_offset"]) if "lidar_offset" in data else (0.0, 0.0),
            )
            slam.log_odds = data["log_odds"].astype(np.float32, copy=True)
            slam.scan_count = int(data["scan_count"]) if "scan_count" in data else 1
        return slam
