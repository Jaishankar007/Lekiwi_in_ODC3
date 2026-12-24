"""2D Monte Carlo Localization (Particle Filter) with likelihood field scoring and EKF pose fusion."""

from __future__ import annotations

import math
import numpy as np
from scipy.ndimage import distance_transform_edt

from Objective_4_Combined.state_estimator import wrap_angle


def _wrap_array(angles: np.ndarray) -> np.ndarray:
    return (angles + math.pi) % (2.0 * math.pi) - math.pi


class ParticleLocalizer:
    """Vectorized 2D Monte Carlo Localization against a 2D occupancy probability map."""

    def __init__(
        self,
        prob_map: np.ndarray,
        res: float,
        origin: np.ndarray | tuple[float, float],
        lidar_range: float = 6.0,
        lidar_offset: tuple[float, float] = (0.0, 0.0),
        n_particles: int = 300,
        occ_thresh: float = 0.65,
        sigma_hit: float = 0.12,
        z_hit: float = 0.90,
        z_rand: float = 0.10,
        ray_weight: float = 0.20,
        seed: int = 42,
    ) -> None:
        self.prob_map = np.asarray(prob_map, dtype=np.float32)
        self.height, self.width = self.prob_map.shape
        self.res = float(res)
        self.origin = np.asarray(origin, dtype=np.float64)
        self.lidar_range = float(lidar_range)
        self.lidar_offset = (float(lidar_offset[0]), float(lidar_offset[1]))
        self.n_particles = int(n_particles)
        self.occ_thresh = float(occ_thresh)
        self.sigma_hit = float(sigma_hit)
        self.z_hit = float(z_hit)
        self.z_rand = float(z_rand)
        self.ray_weight = float(ray_weight)
        self.rng = np.random.default_rng(seed)

        self.occ_mask = self.prob_map > self.occ_thresh
        if np.any(self.occ_mask):
            self.dist_field = distance_transform_edt(~self.occ_mask).astype(np.float32) * self.res
        else:
            self.dist_field = np.full(self.prob_map.shape, self.lidar_range, dtype=np.float32)

        self.free_cells = np.argwhere(self.prob_map < 0.35)
        self.particles = np.zeros((self.n_particles, 3), dtype=np.float64)
        self.weights = np.full(self.n_particles, 1.0 / self.n_particles, dtype=np.float64)
        self.pose = np.zeros(3, dtype=np.float64)
        self.n_eff = float(self.n_particles)
        self.spread_xy = 0.0
        self.spread_yaw = 0.0
        self.update_count = 0

    @classmethod
    def from_slam(cls, slam, **kwargs) -> "ParticleLocalizer":
        kwargs.setdefault("lidar_range", slam.lidar_range)
        kwargs.setdefault("lidar_offset", slam.lidar_offset)
        return cls(slam.prob_map(), slam.res, slam.origin, **kwargs)

    @staticmethod
    def motion_delta_from_poses(prev_pose: np.ndarray, curr_pose: np.ndarray) -> np.ndarray:
        dx_w = float(curr_pose[0] - prev_pose[0])
        dy_w = float(curr_pose[1] - prev_pose[1])
        dyaw = wrap_angle(float(curr_pose[2] - prev_pose[2]))
        c, s = math.cos(float(prev_pose[2])), math.sin(float(prev_pose[2]))
        return np.array([c * dx_w + s * dy_w, -s * dx_w + c * dy_w, dyaw], dtype=np.float64)

    def _refresh_estimate(self) -> np.ndarray:
        w = self.weights
        x_mean = float(np.sum(w * self.particles[:, 0]))
        y_mean = float(np.sum(w * self.particles[:, 1]))
        yaw_mean = math.atan2(float(np.sum(w * np.sin(self.particles[:, 2]))), float(np.sum(w * np.cos(self.particles[:, 2]))))
        self.pose = np.array([x_mean, y_mean, yaw_mean], dtype=np.float64)

        dx = self.particles[:, 0] - x_mean
        dy = self.particles[:, 1] - y_mean
        dyaw = _wrap_array(self.particles[:, 2] - yaw_mean)
        self.spread_xy = float(math.sqrt(np.sum(w * (dx * dx + dy * dy))))
        self.spread_yaw = float(math.sqrt(np.sum(w * (dyaw * dyaw))))
        return self.pose.copy()

    def reset_around(self, x: float, y: float, yaw: float, std_xy: float = 0.25, std_yaw: float = 0.20) -> np.ndarray:
        self.particles[:, 0] = self.rng.normal(float(x), float(std_xy), size=self.n_particles)
        self.particles[:, 1] = self.rng.normal(float(y), float(std_xy), size=self.n_particles)
        self.particles[:, 2] = _wrap_array(self.rng.normal(float(yaw), float(std_yaw), size=self.n_particles))
        self.weights.fill(1.0 / self.n_particles)
        self.n_eff = float(self.n_particles)
        self.update_count = 0
        return self._refresh_estimate()

    def reset_global(self) -> np.ndarray:
        if len(self.free_cells) == 0:
            cx = self.origin[0] + 0.5 * self.width * self.res
            cy = self.origin[1] + 0.5 * self.height * self.res
            return self.reset_around(cx, cy, 0.0, std_xy=2.0, std_yaw=math.pi)

        picks = self.rng.integers(0, len(self.free_cells), size=self.n_particles)
        cells = self.free_cells[picks]
        jitter = self.rng.uniform(0.0, self.res, size=(self.n_particles, 2))
        self.particles[:, 0] = self.origin[0] + cells[:, 1] * self.res + jitter[:, 0]
        self.particles[:, 1] = self.origin[1] + cells[:, 0] * self.res + jitter[:, 1]
        self.particles[:, 2] = self.rng.uniform(-math.pi, math.pi, size=self.n_particles)
        self.weights.fill(1.0 / self.n_particles)
        self.n_eff = float(self.n_particles)
        self.update_count = 0
        return self._refresh_estimate()

    def predict(self, delta_odom: np.ndarray) -> None:
        dx_loc, dy_loc, dyaw = float(delta_odom[0]), float(delta_odom[1]), float(delta_odom[2])
        trans = math.hypot(dx_loc, dy_loc)
        rot = abs(dyaw)
        sig_xy = 0.005 + 0.08 * trans + 0.02 * rot
        sig_yaw = 0.003 + 0.05 * rot + 0.03 * trans

        noisy_dx = dx_loc + self.rng.normal(0.0, sig_xy, size=self.n_particles)
        noisy_dy = dy_loc + self.rng.normal(0.0, sig_xy, size=self.n_particles)
        noisy_dyaw = dyaw + self.rng.normal(0.0, sig_yaw, size=self.n_particles)

        c, s = np.cos(self.particles[:, 2]), np.sin(self.particles[:, 2])
        self.particles[:, 0] += c * noisy_dx - s * noisy_dy
        self.particles[:, 1] += s * noisy_dx + c * noisy_dy
        self.particles[:, 2] = _wrap_array(self.particles[:, 2] + noisy_dyaw)

    def _systematic_resample(self) -> None:
        n = self.n_particles
        cdf = np.cumsum(self.weights)
        cdf[-1] = 1.0
        step = 1.0 / n
        start = float(self.rng.uniform(0.0, step))
        idx = np.searchsorted(cdf, start + np.arange(n, dtype=np.float64) * step)
        self.particles = self.particles[idx].copy()
        if self.spread_xy < 0.04:
            self.particles[:, 0] += self.rng.normal(0.0, 0.008, size=n)
            self.particles[:, 1] += self.rng.normal(0.0, 0.008, size=n)
            self.particles[:, 2] = _wrap_array(self.particles[:, 2] + self.rng.normal(0.0, 0.006, size=n))
        self.weights.fill(1.0 / n)

    def _score_particles(self, angles: np.ndarray, ranges: np.ndarray, max_range: float | None = None, max_rays: int = 90) -> bool:
        lim = float(max_range) if max_range is not None else self.lidar_range
        valid = np.isfinite(ranges) & (ranges > 0.12) & (ranges < lim - 1e-3)
        valid_idx = np.flatnonzero(valid)
        if len(valid_idx) < 10:
            return False
        if len(valid_idx) > max_rays:
            valid_idx = valid_idx[np.linspace(0, len(valid_idx) - 1, max_rays, dtype=int)]

        r_sub = ranges[valid_idx].astype(np.float64)
        a_sub = angles[valid_idx].astype(np.float64)
        pts_rx = self.lidar_offset[0] + r_sub * np.cos(a_sub)
        pts_ry = self.lidar_offset[1] + r_sub * np.sin(a_sub)

        cy, sy = np.cos(self.particles[:, 2])[:, None], np.sin(self.particles[:, 2])[:, None]
        wx = self.particles[:, 0:1] + cy * pts_rx[None, :] - sy * pts_ry[None, :]
        wy = self.particles[:, 1:2] + sy * pts_rx[None, :] + cy * pts_ry[None, :]

        gx = np.floor((wx - self.origin[0]) / self.res).astype(np.int32)
        gy = np.floor((wy - self.origin[1]) / self.res).astype(np.int32)
        in_b = (gx >= 0) & (gx < self.width) & (gy >= 0) & (gy < self.height)
        dists = np.where(in_b, self.dist_field[np.clip(gy, 0, self.height - 1), np.clip(gx, 0, self.width - 1)], 1.5)

        inv_2var = 1.0 / (2.0 * self.sigma_hit * self.sigma_hit)
        p_ray = self.z_hit * np.exp(-(dists * dists) * inv_2var) + self.z_rand
        ll = self.ray_weight * np.sum(np.log(p_ray), axis=1)

        px_g = np.floor((self.particles[:, 0] - self.origin[0]) / self.res).astype(np.int32)
        py_g = np.floor((self.particles[:, 1] - self.origin[1]) / self.res).astype(np.int32)
        p_in = (px_g >= 0) & (px_g < self.width) & (py_g >= 0) & (py_g < self.height)
        in_wall = (~p_in) | self.occ_mask[np.clip(py_g, 0, self.height - 1), np.clip(px_g, 0, self.width - 1)]
        ll = np.where(in_wall, ll - 8.0, ll)

        log_w = np.log(np.maximum(self.weights, 1e-300)) + ll
        log_w -= np.max(log_w)
        w = np.exp(log_w)
        w_sum = float(np.sum(w))
        if w_sum <= 0.0 or not np.isfinite(w_sum):
            self.weights.fill(1.0 / self.n_particles)
        else:
            self.weights = w / w_sum
        return True

    def pose_covariance(self) -> np.ndarray:
        sx = max(self.spread_xy, 0.04)
        syaw = max(self.spread_yaw, 0.035)
        return np.diag([min(sx * sx, 0.25 ** 2), min(sx * sx, 0.25 ** 2), min(syaw * syaw, 0.20 ** 2)])

    def update(self, delta_odom: np.ndarray, angles: np.ndarray, ranges: np.ndarray, max_range: float | None = None, estimator=None) -> np.ndarray:
        self.predict(delta_odom)
        scored = self._score_particles(angles, ranges, max_range=max_range)
        est = self._refresh_estimate()
        self.n_eff = float(1.0 / np.sum(self.weights * self.weights))
        if scored and self.n_eff < 0.5 * self.n_particles:
            self._systematic_resample()
            est = self._refresh_estimate()
        self.update_count += 1
        if scored and estimator is not None and self.spread_xy < 0.45:
            estimator.correct_pose(est[0], est[1], est[2], self.pose_covariance())
        return est
