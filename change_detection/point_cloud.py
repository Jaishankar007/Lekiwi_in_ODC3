"""3D colored point cloud accumulation, voxel downsampling, PLY I/O, and 3D viewing."""

import os
import mujoco
import numpy as np


class PointCloudAccumulator:
    """
    Accumulates world-frame 3D colored point clouds (XYZ + RGB) from an RGB-D
    camera inside MuJoCo while filtering out the robot itself and far depth noise,
    and incrementally merges points into a uniform 3D voxel hash grid.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        camera_name: str = "base",
        voxel_size: float = 0.02,
        min_depth: float = 0.28,
        max_depth: float = 3.50,
        pixel_stride: int = 2,
        max_z: float = 1.65,
    ):
        self.model = model
        self.camera_name = camera_name
        self.cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if self.cam_id < 0:
            raise ValueError(f"Camera '{camera_name}' not found in MuJoCo model")

        self.voxel_size = float(voxel_size)
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)
        self.pixel_stride = int(pixel_stride)
        self.max_z = float(max_z)

        self._chunks_pts: list[np.ndarray] = []
        self._chunks_cols: list[np.ndarray] = []
        self._cam_positions: list[np.ndarray] = []
        self._cam_forwards: list[np.ndarray] = []
        self.approx_points = 0

    def reset(self):
        self._chunks_pts.clear()
        self._chunks_cols.clear()
        self._cam_positions.clear()
        self._cam_forwards.clear()
        self.approx_points = 0

    def add_frame(
        self,
        data: mujoco.MjData,
        rgb: np.ndarray,
        depth: np.ndarray,
        robot_xy: tuple[float, float] | None = None,
        robot_clear_radius: float = 0.28,
        camera_name: str | None = None,
        min_depth: float | None = None,
        max_depth: float | None = None,
        max_z: float | None = None,
    ) -> int:
        """Deprojects one RGB-D frame to world XYZ+RGB and stores voxel-averaged points."""
        cam_name = camera_name or self.camera_name
        cam_id = (
            self.cam_id
            if cam_name == self.camera_name
            else mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        )
        if cam_id < 0:
            return 0

        min_d = self.min_depth if min_depth is None else float(min_depth)
        max_d = self.max_depth if max_depth is None else float(max_depth)
        top_z = self.max_z if max_z is None else float(max_z)

        h, w = depth.shape
        fovy_rad = np.deg2rad(self.model.cam_fovy[cam_id])
        fy = (h / 2.0) / np.tan(fovy_rad / 2.0)
        fx = fy
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0

        s = self.pixel_stride
        d_sub = depth[::s, ::s]
        rgb_sub = rgb[::s, ::s]
        uu, vv = np.meshgrid(np.arange(0, w, s), np.arange(0, h, s))

        valid = np.isfinite(d_sub) & (d_sub >= min_d) & (d_sub <= max_d)
        if not np.any(valid):
            return 0

        z_dist = d_sub[valid]
        x_cam = (uu[valid] - cx) * z_dist / fx
        y_cam = -(vv[valid] - cy) * z_dist / fy
        z_cam = -z_dist
        pts_cam = np.column_stack((x_cam, y_cam, z_cam))
        cols = rgb_sub[valid].astype(np.float32)

        cam_pos = data.cam_xpos[cam_id].copy()
        cam_mat = data.cam_xmat[cam_id].reshape(3, 3)
        self._cam_positions.append(cam_pos.astype(np.float32))
        self._cam_forwards.append((-cam_mat[:, 2]).astype(np.float32))
        pts_world = (pts_cam @ cam_mat.T) + cam_pos

        keep = (pts_world[:, 2] >= -0.02) & (pts_world[:, 2] <= top_z)
        if robot_xy is not None:
            dx = pts_world[:, 0] - robot_xy[0]
            dy = pts_world[:, 1] - robot_xy[1]
            keep &= ((dx * dx + dy * dy) >= (robot_clear_radius ** 2)) | (pts_world[:, 2] < 0.02)

        pts_world = pts_world[keep]
        cols = cols[keep]
        if len(pts_world) == 0:
            return 0

        v_idx = np.floor(pts_world / self.voxel_size).astype(np.int32)
        _, inv, counts = np.unique(v_idx, axis=0, return_inverse=True, return_counts=True)
        n_uniq = len(counts)
        sum_pts = np.zeros((n_uniq, 3), dtype=np.float32)
        sum_col = np.zeros((n_uniq, 3), dtype=np.float32)
        np.add.at(sum_pts, inv, pts_world.astype(np.float32))
        np.add.at(sum_col, inv, cols)
        c_div = counts[:, None].astype(np.float32)

        self._chunks_pts.append(sum_pts / c_div)
        self._chunks_cols.append(np.clip(np.round(sum_col / c_div), 0, 255).astype(np.uint8))
        self.approx_points += n_uniq
        return n_uniq

    def get_point_cloud(self) -> tuple[np.ndarray, np.ndarray]:
        """Merges all accumulated frames into a uniform voxel grid (XYZ float32, RGB uint8)."""
        if not self._chunks_pts:
            return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)
        all_pts = np.vstack(self._chunks_pts)
        all_cols = np.vstack(self._chunks_cols).astype(np.float32)

        v_idx = np.floor(all_pts / self.voxel_size).astype(np.int32)
        _, inv, counts = np.unique(v_idx, axis=0, return_inverse=True, return_counts=True)
        n_uniq = len(counts)
        sum_pts = np.zeros((n_uniq, 3), dtype=np.float64)
        sum_col = np.zeros((n_uniq, 3), dtype=np.float64)
        np.add.at(sum_pts, inv, all_pts)
        np.add.at(sum_col, inv, all_cols)
        c_div = counts[:, None].astype(np.float64)

        pts = (sum_pts / c_div).astype(np.float32)
        cols = np.clip(np.round(sum_col / c_div), 0, 255).astype(np.uint8)
        return pts, cols

    def get_camera_poses(self) -> tuple[np.ndarray, np.ndarray]:
        if not self._cam_positions:
            return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32)
        return np.vstack(self._cam_positions), np.vstack(self._cam_forwards)


def save_point_cloud(
    points: np.ndarray,
    colors: np.ndarray,
    ply_path: str,
    npz_path: str | None = None,
    cam_positions: np.ndarray | None = None,
    cam_forwards: np.ndarray | None = None,
):
    """Saves colored 3D point cloud to standard ASCII .ply and optionally .npz."""
    out_dir = os.path.dirname(ply_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    n = len(points)
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    with open(ply_path, "w", encoding="utf-8") as f:
        f.write(header)
        if n > 0:
            data = np.column_stack((points, colors.astype(np.float32)))
            np.savetxt(f, data, fmt="%.4f %.4f %.4f %d %d %d")
    print(f"[PointCloud] Saved {n} 3D points to '{ply_path}'")

    if npz_path is not None:
        npz_dir = os.path.dirname(npz_path)
        if npz_dir:
            os.makedirs(npz_dir, exist_ok=True)
        payload = {
            "points": points.astype(np.float32),
            "colors": colors.astype(np.uint8),
        }
        if cam_positions is not None and cam_forwards is not None:
            payload["cam_positions"] = cam_positions.astype(np.float32)
            payload["cam_forwards"] = cam_forwards.astype(np.float32)
        np.savez_compressed(npz_path, **payload)
        print(f"[PointCloud] Saved compressed cloud to '{npz_path}'")


def load_point_cloud(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Loads colored 3D point cloud from .npz or ASCII .ply."""
    if path.lower().endswith(".npz"):
        d = np.load(path)
        return d["points"].astype(np.float32), d["colors"].astype(np.uint8)

    with open(path, "r", encoding="utf-8") as f:
        line = f.readline()
        while line and line.strip() != "end_header":
            line = f.readline()
        arr = np.loadtxt(f, dtype=np.float32)
    if arr.size == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr[:, :3].astype(np.float32), arr[:, 3:6].astype(np.uint8)


def load_scan_data(path: str) -> dict:
    """Loads points, colors, and optional camera poses from .npz or .ply."""
    if path.lower().endswith(".npz"):
        d = np.load(path)
        return {
            "points": d["points"].astype(np.float32),
            "colors": d["colors"].astype(np.uint8),
            "cam_positions": d["cam_positions"].astype(np.float32) if "cam_positions" in d else None,
            "cam_forwards": d["cam_forwards"].astype(np.float32) if "cam_forwards" in d else None,
        }
    pts, cols = load_point_cloud(path)
    return {"points": pts, "colors": cols, "cam_positions": None, "cam_forwards": None}


def _set_equal_3d_axes(ax, points: np.ndarray):
    if len(points) == 0:
        return
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    center = 0.5 * (mins + maxs)
    radius = max(0.5, 0.55 * float(np.max(maxs - mins)))
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(max(-0.2, center[2] - radius * 0.6), center[2] + radius * 0.6)


def visualize_point_cloud(
    points: np.ndarray,
    colors: np.ndarray,
    title: str = "Scanned 3D Room Point Cloud",
    max_display_pts: int = 60000,
    save_img_path: str | None = None,
    show_window: bool = True,
):
    """Displays an interactive 3D point cloud window (orbit/zoom) and optionally saves PNG."""
    import tempfile
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl_cache"))
    import matplotlib
    if not show_window:
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    if len(points) > max_display_pts:
        idx = np.linspace(0, len(points) - 1, max_display_pts, dtype=int)
        pts_d = points[idx]
        cols_d = colors[idx] / 255.0
    else:
        pts_d = points
        cols_d = colors / 255.0

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    if len(pts_d) > 0:
        ax.scatter(pts_d[:, 0], pts_d[:, 1], pts_d[:, 2], c=cols_d, s=2.0, depthshade=False)
    _set_equal_3d_axes(ax, pts_d)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(f"{title} ({len(points)} voxels) - Close window to continue")

    if save_img_path:
        out_dir = os.path.dirname(save_img_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        fig.savefig(save_img_path, dpi=150, bbox_inches="tight")
        print(f"[PointCloud] Saved 3D preview image to '{save_img_path}'")

    if show_window:
        plt.show()
    else:
        plt.close(fig)


def visualize_changes_3d(
    points_after: np.ndarray,
    colors_after: np.ndarray,
    report: dict,
    save_img_path: str | None = None,
    show_window: bool = True,
    max_context_pts: int = 25000,
):
    """
    Visualizes Scan 2 point cloud with Red markers for old object locations,
    Green markers for new object locations, and arrows showing object movement.
    """
    import tempfile
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl_cache"))
    import matplotlib
    if not show_window:
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    if len(points_after) > max_context_pts:
        idx = np.linspace(0, len(points_after) - 1, max_context_pts, dtype=int)
        pts_bg = points_after[idx]
        cols_bg = (colors_after[idx] / 255.0) * 0.75 + 0.15
    else:
        pts_bg = points_after
        cols_bg = (colors_after / 255.0) * 0.75 + 0.15

    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")
    if len(pts_bg) > 0:
        ax.scatter(
            pts_bg[:, 0], pts_bg[:, 1], pts_bg[:, 2],
            c=cols_bg, s=1.5, alpha=0.45, depthshade=False,
        )

    for i, item in enumerate(report.get("moved", []), start=1):
        p1 = np.array(item["from_xyz"], dtype=float)
        p2 = np.array(item["to_xyz"], dtype=float)
        ax.scatter([p1[0]], [p1[1]], [p1[2]], c="red", s=110, marker="o", label="Old Pos" if i == 1 else None)
        ax.scatter([p2[0]], [p2[1]], [p2[2]], c="lime", edgecolors="black", s=120, marker="^", label="New Pos" if i == 1 else None)
        ax.quiver(
            p1[0], p1[1], p1[2],
            p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2],
            color="blue", linewidth=2.2, arrow_length_ratio=0.15,
        )
        ax.text(p2[0], p2[1], p2[2] + 0.12, f"Moved #{i} ({item['distance_m']:.2f}m)", color="blue", fontsize=9)

    for i, item in enumerate(report.get("removed", []), start=1):
        p1 = np.array(item["center_xyz"], dtype=float)
        ax.scatter([p1[0]], [p1[1]], [p1[2]], c="red", s=95, marker="x", label="Removed" if i == 1 else None)
        ax.text(p1[0], p1[1], p1[2] + 0.10, f"Removed #{i}", color="red", fontsize=9)

    for i, item in enumerate(report.get("added", []), start=1):
        p2 = np.array(item["center_xyz"], dtype=float)
        ax.scatter([p2[0]], [p2[1]], [p2[2]], c="orange", s=95, marker="s", label="Appeared" if i == 1 else None)
        ax.text(p2[0], p2[1], p2[2] + 0.10, f"New #{i}", color="darkorange", fontsize=9)

    _set_equal_3d_axes(ax, pts_bg)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    moved_n = len(report.get("moved", []))
    rem_n = len(report.get("removed", []))
    add_n = len(report.get("added", []))
    status = "OBJECTS MOVED" if (moved_n or rem_n or add_n) else "NO OBJECT MOVED"
    ax.set_title(f"3D Change Detection: {status} (moved={moved_n}, removed={rem_n}, new={add_n})")
    if moved_n or rem_n or add_n:
        ax.legend(loc="upper right")

    if save_img_path:
        out_dir = os.path.dirname(save_img_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        fig.savefig(save_img_path, dpi=150, bbox_inches="tight")
        print(f"[PointCloud] Saved 3D change visualization to '{save_img_path}'")

    if show_window:
        plt.show()
    else:
        plt.close(fig)
