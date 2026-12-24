import cv2
import mujoco
import numpy as np
from Objective_4_Combined import config


class CameraRGBD:
    def __init__(self, model: mujoco.MjModel):
        self.model = model
        width = min(config.CAMERA_WIDTH, model.vis.global_.offwidth)
        height = min(config.CAMERA_HEIGHT, model.vis.global_.offheight)
        self.renderer = mujoco.Renderer(model, height=height, width=width)
        self.open_windows = set()

    def capture(
        self,
        data: mujoco.MjData,
        active_cameras: list = None,
        rgb_cameras: set[str] | None = None,
        depth_cameras: set[str] | None = None,
    ) -> dict:
        """Captures RGB and/or metric depth (in meters) for requested cameras."""
        if active_cameras is None:
            active_cameras = config.ACTIVE_CAMERAS

        outputs = {}
        for name in active_cameras:
            want_rgb = True if rgb_cameras is None else (name in rgb_cameras)
            want_depth = True if depth_cameras is None else (name in depth_cameras)
            entry = {}
            if want_rgb:
                self.renderer.disable_depth_rendering()
                self.renderer.update_scene(data, camera=name)
                entry["rgb"] = self.renderer.render().copy()
            if want_depth:
                self.renderer.enable_depth_rendering()
                self.renderer.update_scene(data, camera=name)
                entry["depth"] = self.renderer.render().copy()
            if entry:
                outputs[name] = entry

        self.renderer.disable_depth_rendering()
        return outputs

    def _deproject_depth_world(
        self,
        data: mujoco.MjData,
        depth: np.ndarray,
        camera_name: str = "base",
        stride: int | None = None,
        min_range: float | None = None,
        max_range: float = 2.5,
    ) -> np.ndarray:
        """Deprojects depth pixels (min_range .. max_range) into (N, 3) world coordinates."""
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        fovy_rad = np.deg2rad(self.model.cam_fovy[cam_id])
        h, w = depth.shape
        fy = (h / 2.0) / np.tan(fovy_rad / 2.0)
        fx = fy
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0

        step = config.DEPTH_FUSION_STRIDE if stride is None else stride
        d_sub = depth[::step, ::step]
        uu, vv = np.meshgrid(np.arange(0, w, step), np.arange(0, h, step))

        min_r = config.DEPTH_MIN_RANGE if min_range is None else float(min_range)
        valid = (d_sub > min_r) & (d_sub < float(max_range))
        if not np.any(valid):
            return np.empty((0, 3), dtype=float)

        # MuJoCo camera frame: -Z forward, +X right, +Y up
        z_dist = d_sub[valid]
        x_cam = (uu[valid] - cx) * z_dist / fx
        y_cam = -(vv[valid] - cy) * z_dist / fy
        z_cam = -z_dist
        pts_cam = np.column_stack((x_cam, y_cam, z_cam))

        cam_pos = data.cam_xpos[cam_id]
        cam_mat = data.cam_xmat[cam_id].reshape(3, 3)
        return (pts_cam @ cam_mat.T) + cam_pos

    def depth_to_obstacle_points(
        self,
        data: mujoco.MjData,
        depth: np.ndarray,
        camera_name: str = "base",
    ) -> np.ndarray:
        """
        Deprojects Base RGB-D depth pixels into exact world (x, y) coordinates
        for obstacles within TidyBot's vertical height envelope.
        """
        pts_world = self._deproject_depth_world(data, depth, camera_name=camera_name)
        if len(pts_world) == 0:
            return np.empty((0, 2), dtype=float)

        height_mask = (pts_world[:, 2] > config.ROBOT_MIN_Z_CLEARANCE) & (
            pts_world[:, 2] < config.ROBOT_MAX_Z_CLEARANCE
        )
        return pts_world[height_mask, :2]

    def depth_to_obstacle_and_free_points(
        self,
        data: mujoco.MjData,
        depth: np.ndarray,
        camera_name: str = "base",
        stride: int = 4,
        min_range: float | None = None,
        max_range: float = 2.5,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns (obs_xy, free_floor_xy) from one RGB-D depth frame so the depth
        camera layer tracks both obstacles and directly observed clear floor area.
        """
        pts_world = self._deproject_depth_world(
            data, depth, camera_name=camera_name, stride=stride,
            min_range=min_range, max_range=max_range,
        )
        if len(pts_world) == 0:
            empty = np.empty((0, 2), dtype=float)
            return empty, empty

        obs_mask = (pts_world[:, 2] > config.ROBOT_MIN_Z_CLEARANCE) & (
            pts_world[:, 2] < config.ROBOT_MAX_Z_CLEARANCE
        )
        free_mask = (pts_world[:, 2] >= -0.02) & (pts_world[:, 2] <= config.ROBOT_MIN_Z_CLEARANCE)
        return pts_world[obs_mask, :2], pts_world[free_mask, :2]

    def show_windows(self, outputs: dict):
        """Shows active RGB-D windows and safely closes toggled-off windows."""
        active_titles = set()
        for name, data_dict in outputs.items():
            title = f"TidyBot RGB-D [{name}]"
            active_titles.add(title)

            bgr = cv2.cvtColor(data_dict["rgb"], cv2.COLOR_RGB2BGR)
            if "depth" in data_dict:
                depth_clipped = np.clip(
                    data_dict["depth"], config.DEPTH_MIN_RANGE, config.DEPTH_MAX_RANGE
                )
                depth_norm = (
                    (depth_clipped - config.DEPTH_MIN_RANGE)
                    / (config.DEPTH_MAX_RANGE - config.DEPTH_MIN_RANGE)
                    * 255.0
                ).astype(np.uint8)
                depth_color = cv2.applyColorMap(depth_norm, cv2.COLORMAP_TURBO)
                frame = np.hstack((bgr, depth_color))
            else:
                frame = bgr

            cv2.imshow(title, frame)
            self.open_windows.add(title)

        closed_any = False
        for title in list(self.open_windows - active_titles):
            try:
                if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 0:
                    cv2.destroyWindow(title)
                    closed_any = True
            except cv2.error:
                pass
            self.open_windows.remove(title)

        if self.open_windows or closed_any:
            cv2.waitKey(1)

    def close(self):
        self.renderer.close()
        cv2.destroyAllWindows()
