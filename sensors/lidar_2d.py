import mujoco
import numpy as np
from mujoco_lidar import MjLidarWrapper, scan_gen
from Objective_4_Combined import config


class Lidar2D:
    def __init__(self, model: mujoco.MjModel, exclude_body_id: int):
        self.model = model
        self.lidar = MjLidarWrapper(
            model,
            site_name=config.LIDAR_SITE_NAME,
            backend="cpu",
            cutoff_dist=config.LIDAR_MAX_RANGE,
            args={"bodyexclude": exclude_body_id},
        )

        # 2D Planar LiDAR: 1 horizontal ring at 0 deg elevation
        self.theta, self.phi = scan_gen.generate_grid_scan_pattern(
            num_ray_cols=config.LIDAR_NUM_RAYS,
            num_ray_rows=1,
            theta_range=(config.LIDAR_ANGLE_MIN, config.LIDAR_ANGLE_MAX),
            phi_range=(0.0, 0.0),
        )
        self.angles = np.linspace(
            config.LIDAR_ANGLE_MIN, config.LIDAR_ANGLE_MAX, config.LIDAR_NUM_RAYS
        )
        self.side_self_hit_mask = np.abs(self.angles) > np.deg2rad(96.0)

    def scan(self, data: mujoco.MjData):
        """
        Returns (ranges_2d, valid_points_3d, points_2d_xy).
        Rays that hit robot chassis/wheels physically stop (marked np.nan so the
        occupancy map leaves that blind direction UNKNOWN instead of bypassing
        through robot meshes or clearing cells past walls).
        """
        ranges = self.lidar.trace_rays(data, self.theta, self.phi).flatten()
        occluded_mask = (ranges <= config.LIDAR_MIN_RANGE) | (
            self.side_self_hit_mask & (ranges <= 0.125)
        )
        valid_mask = (~occluded_mask) & (ranges < (config.LIDAR_MAX_RANGE - 0.1))

        ranges_2d = np.where(
            valid_mask, ranges, np.where(occluded_mask, np.nan, np.inf)
        )
        local_points = self.lidar.get_hit_points()
        valid_points_3d = local_points[valid_mask]
        points_2d_xy = valid_points_3d[:, :2]

        return ranges_2d, valid_points_3d, points_2d_xy