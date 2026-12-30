"""Toggleable multi-modal sensor suite for Objective 4 Combined:
- Mode '2d_rgbd': Physical 2D planar LiDAR (Lidar2D) + Base & Wrist RGB-D cameras
- Mode '3d_multiring': 8-ring 360-deg 3D LiDAR fitted inside ODC3 wall height
Supports seamless live toggling via `toggle_mode()` while keeping Wrist RGB-D available for PickController.
"""

from __future__ import annotations

import math
import mujoco
import numpy as np
from mujoco_lidar import scan_gen

from Objective_4_Combined import config
from Objective_4_Combined.sensors.camera_rgbd import CameraRGBD
from Objective_4_Combined.sensors.lidar_2d import Lidar2D


class LidarMultiRing3D:
    """24-ring 360-deg 3D LiDAR using mj_multiRay, producing both 3D world hits and flattened 2D radial scan."""

    def __init__(
        self,
        model: mujoco.MjModel,
        exclude_body_id: int,
        cols: int = 180,
        rows: int = 8,
        phi_range: tuple[float, float] = (-0.20, 0.14),
        max_range: float = 10.0,
        min_z: float = 0.03,
        max_z: float = 0.45,
    ) -> None:
        self.model = model
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, config.LIDAR_SITE_NAME)
        self.exclude_body_id = int(exclude_body_id)
        self.cols = int(cols)
        self.rows = int(rows)
        self.max_range = float(max_range)
        self.min_z = float(min_z)
        self.max_z = float(max_z)

        robot_prefixes = ("base_", "wheel", "Rotation", "Pitch", "Elbow", "Wrist", "Jaw", "gripper", "panda", "gen3")
        self.own_geom = np.array(
            [
                model.geom_bodyid[g] == exclude_body_id
                or any(tag in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or "") for tag in robot_prefixes)
                for g in range(model.ngeom)
            ],
            dtype=bool,
        )

        theta, phi = scan_gen.generate_grid_scan_pattern(
            self.cols, self.rows, theta_range=(-math.pi, math.pi), phi_range=phi_range
        )
        self.angles = theta[: self.cols].astype(np.float64)
        cp = np.cos(phi)
        self.local_dirs = np.column_stack([cp * np.cos(theta), cp * np.sin(theta), np.sin(phi)]).astype(np.float64)
        self.nray = len(theta)
        self.geomid = np.zeros(self.nray, dtype=np.int32)
        self.raw_dist = np.zeros(self.nray, dtype=np.float64)

    def scan(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (ranges_2d_360, local_points_3d, world_points_3d)."""
        pnt = data.site_xpos[self.site_id].astype(np.float64).reshape(3, 1)
        rot = data.site_xmat[self.site_id].reshape(3, 3)
        vec = (self.local_dirs @ rot.T).ravel().astype(np.float64)
        try:
            mujoco.mj_multiRay(
                self.model, data, pnt, vec, None, 1, self.exclude_body_id,
                self.geomid, self.raw_dist, self.nray, self.max_range,
            )
        except TypeError:
            mujoco.mj_multiRay(
                self.model, data, pnt, vec, None, 1, self.exclude_body_id,
                self.geomid, self.raw_dist, None, self.nray, self.max_range,
            )

        hit = (self.raw_dist > config.LIDAR_MIN_RANGE) & (self.raw_dist < (self.max_range - 1e-2))
        own = (self.geomid >= 0) & self.own_geom[np.clip(self.geomid, 0, len(self.own_geom) - 1)]
        # A ray hitting the robot itself before reaching environment geometry is blind/occluded
        self_blocked = (self.raw_dist < (self.max_range - 1e-2)) & own
        pts_w = pnt.ravel() + vec.reshape(-1, 3) * self.raw_dist[:, None]
        # Respect robot height clearance (never false-block on ceilings or high shelves above robot)
        valid = hit & (~own) & (pts_w[:, 2] >= self.min_z) & (pts_w[:, 2] <= self.max_z)

        valid_2d = valid.reshape(self.rows, self.cols)
        has_valid = np.any(valid_2d, axis=0)
        col_occluded = np.any(self_blocked.reshape(self.rows, self.cols), axis=0)
        ranges_2d = np.where(valid_2d, self.raw_dist.reshape(self.rows, self.cols), np.inf).min(axis=0)
        ranges_2d = np.where((~has_valid) & col_occluded, np.nan, ranges_2d)

        world_pts = pts_w[valid]
        local_pts = (world_pts - pnt.ravel()) @ rot if len(world_pts) > 0 else np.empty((0, 3), dtype=np.float64)
        return ranges_2d, local_pts, world_pts


class UnifiedSensorSuite:
    """Unified sensor facade supporting runtime toggling between `2d_rgbd` and `3d_multiring`."""

    MODES = ("2d_rgbd", "3d_multiring")

    def __init__(
        self,
        model: mujoco.MjModel,
        exclude_body_id: int,
        initial_mode: str = "2d_rgbd",
        multiring_max_z: float = 0.45,
    ) -> None:
        if initial_mode not in self.MODES:
            raise ValueError(f"Unknown lidar mode '{initial_mode}'. Valid: {self.MODES}")
        self.mode = initial_mode
        self.lidar_2d = Lidar2D(model, exclude_body_id=exclude_body_id)
        self.lidar_3d = LidarMultiRing3D(
            model,
            exclude_body_id=exclude_body_id,
            min_z=config.ROBOT_MIN_Z_CLEARANCE,
            max_z=multiring_max_z,
        )
        self.cameras = CameraRGBD(model)

    def toggle_mode(self) -> str:
        self.mode = "3d_multiring" if self.mode == "2d_rgbd" else "2d_rgbd"
        print(f"[Sensor] Switched LiDAR/Depth mode -> {self.mode}")
        return self.mode

    def scan_lidar(self, data: mujoco.MjData) -> dict:
        """Scan using active LiDAR mode and return unified dict."""
        if self.mode == "3d_multiring":
            ranges_2d, local_pts, world_pts = self.lidar_3d.scan(data)
            return {
                "mode": "3d_multiring",
                "ranges_2d": ranges_2d,
                "angles": self.lidar_3d.angles,
                "max_range": self.lidar_3d.max_range,
                "local_points_3d": local_pts,
                "world_points_3d": world_pts,
            }

        ranges_2d, local_pts, _ = self.lidar_2d.scan(data)
        site_id = self.lidar_2d.lidar.site_id if hasattr(self.lidar_2d.lidar, "site_id") else mujoco.mj_name2id(self.lidar_2d.model, mujoco.mjtObj.mjOBJ_SITE, config.LIDAR_SITE_NAME)
        if len(local_pts) > 0:
            spos = data.site_xpos[site_id]
            smat = data.site_xmat[site_id].reshape(3, 3)
            world_pts = (local_pts @ smat.T) + spos
        else:
            world_pts = np.empty((0, 3), dtype=np.float64)
        return {
            "mode": "2d_rgbd",
            "ranges_2d": ranges_2d,
            "angles": self.lidar_2d.angles,
            "max_range": config.LIDAR_MAX_RANGE,
            "local_points_3d": local_pts,
            "world_points_3d": world_pts,
        }

    def close(self) -> None:
        self.cameras.close()
