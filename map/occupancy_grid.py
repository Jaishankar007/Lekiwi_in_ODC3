import os
import cv2
import numpy as np
from Objective_4_Combined import config


class OccupancyGridMap:
    UNKNOWN = -1
    FREE = 0
    OCCUPIED = 100

    def __init__(self):
        self.res = config.MAP_RESOLUTION_M
        self.size_m = config.MAP_SIZE_M
        self.dim = int(round(self.size_m / self.res))
        self.origin = -self.size_m / 2.0  # World (0, 0) sits at the center of the grid

        # Layer 1: 2D LiDAR grid (ray-cleared dynamically for moving floor obstacles)
        self.lidar_grid = np.full((self.dim, self.dim), self.UNKNOWN, dtype=np.int8)

        # Layer 2: Persistent Base RGB-D Tabletop/Overhang grid (never erased by low LiDAR rays)
        self.depth_grid = np.full((self.dim, self.dim), self.UNKNOWN, dtype=np.int8)

        # Layer 3: Persistent Wrist RGB-D Tabletop/Floor Coverage grid
        self.wrist_depth_grid = np.full((self.dim, self.dim), self.UNKNOWN, dtype=np.int8)

        # Combined fused map used by A* and visualization
        self.grid = np.full((self.dim, self.dim), self.UNKNOWN, dtype=np.int8)

        self.angles = np.linspace(
            config.LIDAR_ANGLE_MIN, config.LIDAR_ANGLE_MAX, config.LIDAR_NUM_RAYS
        )
        self.window_title = "TidyBot 2D Warehouse Map"
        self.window_open = False
        self.lidar_window_title = "LiDAR Scanned Area"
        self.depth_window_title = "Base Depth Camera Scanned Area"
        self.wrist_depth_window_title = "Wrist Depth Camera Scanned Area"
        self.sensor_windows_open = False

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        gx = int(np.floor((x - self.origin) / self.res))
        gy = int(np.floor((y - self.origin) / self.res))
        return gx, gy

    def grid_to_world(self, gx: int, gy: int) -> tuple[float, float]:
        wx = self.origin + (gx + 0.5) * self.res
        wy = self.origin + (gy + 0.5) * self.res
        return wx, wy

    def in_bounds(self, gx: int, gy: int) -> bool:
        return 0 <= gx < self.dim and 0 <= gy < self.dim

    def _update_depth_layer(
        self,
        target_grid: np.ndarray,
        free_xy: np.ndarray | None,
        occ_xy: np.ndarray | None,
    ):
        """Updates one persistent RGB-D depth camera occupancy layer."""
        if free_xy is not None and len(free_xy) > 0:
            fx = np.floor((free_xy[:, 0] - self.origin) / self.res).astype(int)
            fy = np.floor((free_xy[:, 1] - self.origin) / self.res).astype(int)
            valid_f = (fx >= 0) & (fx < self.dim) & (fy >= 0) & (fy < self.dim)
            fx, fy = fx[valid_f], fy[valid_f]
            not_occ = target_grid[fy, fx] != self.OCCUPIED
            target_grid[fy[not_occ], fx[not_occ]] = self.FREE

        if occ_xy is not None and len(occ_xy) > 0:
            hx = np.floor((occ_xy[:, 0] - self.origin) / self.res).astype(int)
            hy = np.floor((occ_xy[:, 1] - self.origin) / self.res).astype(int)
            valid = (hx >= 0) & (hx < self.dim) & (hy >= 0) & (hy < self.dim)
            target_grid[hy[valid], hx[valid]] = self.OCCUPIED

    def update(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        lidar_ranges: np.ndarray | None,
        depth_points_xy: np.ndarray | None,
        lidar_origin_xy: tuple[float, float] | None = None,
        depth_free_xy: np.ndarray | None = None,
        wrist_depth_points_xy: np.ndarray | None = None,
        wrist_depth_free_xy: np.ndarray | None = None,
    ):
        rx, ry = self.world_to_grid(robot_x, robot_y)
        if not self.in_bounds(rx, ry):
            return

        # Mark the robot's own physical footprint (within ~0.24m of base center) as FREE
        # so offset front-mounted sensors (e.g. TidyBot lidar_site at +0.26m) do not leave
        # an UNKNOWN donut hole inside the robot's footprint after a 360-deg spin.
        r_cells = 2
        y0, y1 = max(0, ry - r_cells), min(self.dim, ry + r_cells + 1)
        x0, x1 = max(0, rx - r_cells), min(self.dim, rx + r_cells + 1)
        if y1 > y0 and x1 > x0:
            yy, xx = np.ogrid[y0 - ry : y1 - ry, x0 - rx : x1 - rx]
            disk = (xx * xx + yy * yy) <= 5
            for layer in (self.lidar_grid, self.depth_grid, self.wrist_depth_grid):
                patch = layer[y0:y1, x0:x1]
                patch[disk & (patch != self.OCCUPIED)] = self.FREE

        ox, oy = lidar_origin_xy if lidar_origin_xy is not None else (robot_x, robot_y)

        # 1. Update 2D LiDAR Layer
        if lidar_ranges is not None and len(lidar_ranges) == config.LIDAR_NUM_RAYS:
            for idx, r in enumerate(lidar_ranges):
                if np.isnan(r):
                    continue
                ang = robot_yaw + self.angles[idx]
                cos_a, sin_a = np.cos(ang), np.sin(ang)

                is_hit = np.isfinite(r) and (r < config.LIDAR_MAX_RANGE - 0.1)
                max_ray_dist = r if is_hit else (config.LIDAR_MAX_RANGE - 0.15)

                num_steps = int(max_ray_dist / (self.res * 0.5))
                if num_steps > 1:
                    dists = np.linspace(self.res * 0.5, max_ray_dist - self.res * 0.5, num_steps)
                    xs = np.floor((ox + dists * cos_a - self.origin) / self.res).astype(int)
                    ys = np.floor((oy + dists * sin_a - self.origin) / self.res).astype(int)

                    valid = (xs >= 0) & (xs < self.dim) & (ys >= 0) & (ys < self.dim)
                    self.lidar_grid[ys[valid], xs[valid]] = self.FREE

                if is_hit:
                    hx, hy = self.world_to_grid(ox + r * cos_a, oy + r * sin_a)
                    if self.in_bounds(hx, hy):
                        self.lidar_grid[hy, hx] = self.OCCUPIED

        # 2. Update Persistent Base & Wrist RGB-D Layers independently
        self._update_depth_layer(self.depth_grid, depth_free_xy, depth_points_xy)
        self._update_depth_layer(self.wrist_depth_grid, wrist_depth_free_xy, wrist_depth_points_xy)

        # 3. Fuse all sensor layers
        self.grid[:] = self.UNKNOWN
        free_mask = (
            (self.lidar_grid == self.FREE)
            | (self.depth_grid == self.FREE)
            | (self.wrist_depth_grid == self.FREE)
        )
        occ_mask = (
            (self.lidar_grid == self.OCCUPIED)
            | (self.depth_grid == self.OCCUPIED)
            | (self.wrist_depth_grid == self.OCCUPIED)
        )
        self.grid[free_mask] = self.FREE
        self.grid[occ_mask] = self.OCCUPIED
    
    def get_inflated_grid(self) -> np.ndarray:
        """Returns binary obstacle mask (1 = blocked, 0 = traversable) inflated by robot radius."""
        occ_binary = (self.grid == self.OCCUPIED).astype(np.uint8)
        radius_cells = max(1, int(np.round(config.MAP_ROBOT_RADIUS_M / self.res)))
        kernel_size = 2 * radius_cells + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        return cv2.dilate(occ_binary, kernel)

    def is_line_clear(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        """Checks if straight line between (x1, y1) and (x2, y2) is free of inflated obstacles."""
        inflated = self.get_inflated_grid()
        dist = np.hypot(x2 - x1, y2 - y1)
        steps = max(2, int(dist / (self.res * 0.5)))
        xs = np.linspace(x1, x2, steps)
        ys = np.linspace(y1, y2, steps)

        for x, y in zip(xs, ys):
            gx, gy = self.world_to_grid(x, y)
            if not self.in_bounds(gx, gy) or inflated[gy, gx] > 0:
                return False
        return True

    def save_to_disk(self, filepath: str | None = None):
        """Saves the fused occupancy grid and individual layers into the map/ folder."""
        if filepath is None:
            filepath = config.MAP_SAVE_PATH
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        np.savez_compressed(
            filepath,
            grid=self.grid,
            lidar_grid=self.lidar_grid,
            depth_grid=self.depth_grid,
            wrist_depth_grid=self.wrist_depth_grid,
            resolution=self.res,
            origin=self.origin,
        )
        print(f"[Map] Saved 2D occupancy grid to '{filepath}'")

    def _draw_overlays_and_resize(
        self,
        img: np.ndarray,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        path_world: list[tuple[float, float]] | None = None,
        goal_xy: np.ndarray | None = None,
        header_text: str | None = None,
    ) -> np.ndarray:
        # Draw planned A* path in blue
        if path_world and len(path_world) > 1:
            pts = [self.world_to_grid(wx, wy) for wx, wy in path_world]
            for p1, p2 in zip(pts[:-1], pts[1:]):
                if self.in_bounds(*p1) and self.in_bounds(*p2):
                    cv2.line(img, p1, p2, (255, 100, 0), 1)

        # Draw red goal marker
        if goal_xy is not None:
            gx, gy = self.world_to_grid(goal_xy[0], goal_xy[1])
            if self.in_bounds(gx, gy):
                cv2.circle(img, (gx, gy), 3, (0, 0, 255), -1)

        # Draw robot position & heading arrow in green
        rx, ry = self.world_to_grid(robot_x, robot_y)
        if self.in_bounds(rx, ry):
            cv2.circle(img, (rx, ry), 4, (0, 200, 0), -1)
            hx = int(round(rx + 6 * np.cos(robot_yaw)))
            hy = int(round(ry + 6 * np.sin(robot_yaw)))
            cv2.line(img, (rx, ry), (hx, hy), (0, 140, 0), 1)

        img_flipped = cv2.flip(img, 0)
        display = cv2.resize(img_flipped, (500, 500), interpolation=cv2.INTER_NEAREST)
        if header_text:
            cv2.rectangle(display, (0, 0), (500, 28), (30, 30, 30), -1)
            cv2.putText(
                display,
                header_text,
                (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        return display

    def _render_depth_layer_image(
        self,
        layer_grid: np.ndarray,
        label: str,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        path_world: list[tuple[float, float]] | None = None,
        goal_xy: np.ndarray | None = None,
        free_color: tuple[int, int, int] = (235, 248, 255),
        occ_color: tuple[int, int, int] = (140, 20, 140),
    ) -> np.ndarray:
        """Renders one depth camera occupancy layer with pose/path overlays."""
        img = np.full((self.dim, self.dim, 3), 140, dtype=np.uint8)
        img[layer_grid == self.FREE] = free_color
        img[layer_grid == self.OCCUPIED] = occ_color
        free_cnt = int(np.sum(layer_grid == self.FREE))
        occ_cnt = int(np.sum(layer_grid == self.OCCUPIED))
        return self._draw_overlays_and_resize(
            img,
            robot_x,
            robot_y,
            robot_yaw,
            path_world=path_world,
            goal_xy=goal_xy,
            header_text=f"{label} | Free: {free_cnt} | Obstacles: {occ_cnt}",
        )

    def render_all_sensor_images(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        path_world: list[tuple[float, float]] | None = None,
        goal_xy: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Renders separate 2D visualization images for LiDAR, Base Depth, and Wrist Depth."""
        lidar_disp = self._render_depth_layer_image(
            self.lidar_grid,
            "LiDAR Area",
            robot_x,
            robot_y,
            robot_yaw,
            path_world=path_world,
            goal_xy=goal_xy,
            free_color=(245, 245, 245),
            occ_color=(20, 20, 20),
        )
        base_disp = self._render_depth_layer_image(
            self.depth_grid,
            "Base Depth Area",
            robot_x,
            robot_y,
            robot_yaw,
            path_world=path_world,
            goal_xy=goal_xy,
        )
        wrist_disp = self._render_depth_layer_image(
            self.wrist_depth_grid,
            "Wrist Depth Area",
            robot_x,
            robot_y,
            robot_yaw,
            path_world=path_world,
            goal_xy=goal_xy,
            free_color=(235, 255, 242),
            occ_color=(160, 60, 20),
        )
        return lidar_disp, base_disp, wrist_disp

    def render_sensor_images(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        path_world: list[tuple[float, float]] | None = None,
        goal_xy: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Renders separate 2D visualization images for LiDAR and Base Depth Camera layers."""
        lidar_disp, base_disp, _ = self.render_all_sensor_images(
            robot_x, robot_y, robot_yaw, path_world=path_world, goal_xy=goal_xy
        )
        return lidar_disp, base_disp

    def show_window(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        path_world: list[tuple[float, float]] | None = None,
        goal_xy: np.ndarray | None = None,
        visible: bool = True,
    ):
        """Renders a live top-down 2D map window in OpenCV."""
        if not visible:
            if self.window_open:
                try:
                    cv2.destroyWindow(self.window_title)
                except cv2.error:
                    pass
                self.window_open = False
            return

        # Grey = Unknown, White = Free, Black = LiDAR Obstacle, Dark Red/Purple = RGB-D Tabletop
        img = np.full((self.dim, self.dim, 3), 140, dtype=np.uint8)
        img[self.grid == self.FREE] = (245, 245, 245)
        img[self.lidar_grid == self.OCCUPIED] = (20, 20, 20)
        img[self.depth_grid == self.OCCUPIED] = (140, 20, 140)  # Purple marks RGB-D tabletops!

        display = self._draw_overlays_and_resize(
            img, robot_x, robot_y, robot_yaw, path_world=path_world, goal_xy=goal_xy
        )
        cv2.imshow(self.window_title, display)
        self.window_open = True
        cv2.waitKey(1)

    def show_sensor_windows(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        path_world: list[tuple[float, float]] | None = None,
        goal_xy: np.ndarray | None = None,
        visible: bool = True,
        show_wrist_depth: bool = False,
    ):
        """Renders separate OpenCV windows for LiDAR, Base Depth Camera, and Wrist Depth Camera."""
        if not visible:
            if self.sensor_windows_open:
                for title in (
                    self.lidar_window_title,
                    self.depth_window_title,
                    self.wrist_depth_window_title,
                ):
                    try:
                        cv2.destroyWindow(title)
                    except cv2.error:
                        pass
                self.sensor_windows_open = False
            return

        lidar_disp, base_disp, wrist_disp = self.render_all_sensor_images(
            robot_x, robot_y, robot_yaw, path_world=path_world, goal_xy=goal_xy
        )
        first_open = not self.sensor_windows_open
        cv2.imshow(self.lidar_window_title, lidar_disp)
        cv2.imshow(self.depth_window_title, base_disp)
        if show_wrist_depth:
            cv2.imshow(self.wrist_depth_window_title, wrist_disp)
        if first_open:
            cv2.moveWindow(self.lidar_window_title, 40, 60)
            cv2.moveWindow(self.depth_window_title, 560, 60)
            if show_wrist_depth:
                cv2.moveWindow(self.wrist_depth_window_title, 1080, 60)
        self.sensor_windows_open = True
        cv2.waitKey(1)

    def close(self):
        if self.window_open:
            try:
                cv2.destroyWindow(self.window_title)
            except cv2.error:
                pass
            self.window_open = False
        if self.sensor_windows_open:
            for title in (
                self.lidar_window_title,
                self.depth_window_title,
                self.wrist_depth_window_title,
            ):
                try:
                    cv2.destroyWindow(title)
                except cv2.error:
                    pass
            self.sensor_windows_open = False
