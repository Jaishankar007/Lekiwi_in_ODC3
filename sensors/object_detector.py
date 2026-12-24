from dataclasses import dataclass
import cv2
import mujoco
import numpy as np
from Objective_4_Combined import config


@dataclass
class DetectedObject:
    center_w: np.ndarray        # Camera-estimated 3D grasp center (x, y, z)
    size_xyz: np.ndarray        # Observed bounding box extents (dx, dy, dz)
    bbox_px: tuple[int, int, int, int]  # (x, y, w, h) in camera image
    centroid_px: tuple[int, int]
    plane_z: float
    confidence: float


class CameraObjectDetector:
    """
    Real-world RGB-D object segmentation & 3D pose estimator using the wrist camera.
    Identifies graspable objects strictly from RGB + metric depth point clouds
    (never reads simulator body positions or raycast oracles).
    """

    def __init__(self, model: mujoco.MjModel):
        self.model = model

    @staticmethod
    def deproject_depth(
        data: mujoco.MjData,
        depth: np.ndarray,
        model: mujoco.MjModel,
        camera_name: str = "wrist",
    ) -> np.ndarray:
        """Deprojects full HxW metric depth image into world 3D coordinates (H, W, 3)."""
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        fovy_rad = np.deg2rad(float(model.cam_fovy[cam_id]))
        h, w = depth.shape
        fy = (h / 2.0) / np.tan(fovy_rad / 2.0)
        fx = fy
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0

        uu, vv = np.meshgrid(
            np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
        )
        z_dist = depth.astype(np.float32)
        x_cam = (uu - cx) * z_dist / fx
        y_cam = -(vv - cy) * z_dist / fy
        z_cam = -z_dist
        pts_cam = np.stack((x_cam, y_cam, z_cam), axis=-1)

        cam_pos = data.cam_xpos[cam_id].astype(np.float32)
        cam_mat = data.cam_xmat[cam_id].reshape(3, 3).astype(np.float32)
        return pts_cam @ cam_mat.T + cam_pos

    def detect_objects(
        self,
        data: mujoco.MjData,
        rgb: np.ndarray,
        depth: np.ndarray,
        camera_name: str = "wrist",
        hint_pos_w: np.ndarray | None = None,
        ee_pos_w: np.ndarray | None = None,
        search_radius: float = 0.28,
    ) -> list[DetectedObject]:
        """
        Detects compact graspable objects resting on a local support surface
        (shelf, table, tote bottom, or floor) near `hint_pos_w`.
        """
        h, w = depth.shape
        pts_w = self.deproject_depth(data, depth, self.model, camera_name=camera_name)

        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        cam_pos = data.cam_xpos[cam_id].copy()

        # 1. Valid depth & ROI mask (exclude close self-jaws and distant walls)
        valid = (depth > 0.085) & (depth < 1.15)
        if ee_pos_w is not None:
            dist_ee = np.linalg.norm(pts_w - ee_pos_w.reshape(1, 1, 3), axis=-1)
            valid &= dist_ee > 0.055

        if hint_pos_w is not None:
            dist_hint_xy = np.hypot(
                pts_w[:, :, 0] - hint_pos_w[0], pts_w[:, :, 1] - hint_pos_w[1]
            )
            roi = valid & (dist_hint_xy <= search_radius)
            roi &= np.abs(pts_w[:, :, 2] - hint_pos_w[2]) <= 0.14
        else:
            roi = valid & (pts_w[:, :, 2] <= 0.60)

        if int(np.sum(roi)) < 40:
            return []

        roi_pts = pts_w[roi]

        # 2. Estimate local support plane height (shelf, table, or floor) via Z histogram
        # Only consider points at or below hint_z + 0.015 so the object top doesn't dominate
        z_vals = roi_pts[:, 2]
        if hint_pos_w is not None:
            plane_candidates = z_vals[z_vals <= hint_pos_w[2] + 0.015]
            if len(plane_candidates) < 25:
                plane_candidates = z_vals
        else:
            plane_candidates = z_vals

        z_min = float(np.percentile(plane_candidates, 2))
        z_max_cand = float(np.percentile(plane_candidates, 98))
        if z_max_cand - z_min < 0.012:
            plane_z = float(np.median(plane_candidates))
        else:
            bins = np.arange(z_min - 0.003, z_max_cand + 0.009, 0.006)
            if len(bins) >= 2:
                hist, edges = np.histogram(plane_candidates, bins=bins)
                peak_idx = int(np.argmax(hist))
                plane_z = float(0.5 * (edges[peak_idx] + edges[peak_idx + 1]))
            else:
                plane_z = float(np.percentile(plane_candidates, 25))

        # Clamp floor planes near z=0 cleanly
        if -0.015 <= plane_z <= 0.015:
            plane_z = 0.0

        # 3. Foreground mask: pixels protruding 1.0 cm .. 7.5 cm above support plane
        z_rel = pts_w[:, :, 2] - plane_z
        fg_mask = roi & (z_rel >= 0.010) & (z_rel <= 0.075)

        # Tighten lateral ROI for clustering so adjacent rack uprights don't merge
        if hint_pos_w is not None:
            dist_hint_xy = np.hypot(
                pts_w[:, :, 0] - hint_pos_w[0], pts_w[:, :, 1] - hint_pos_w[1]
            )
            fg_mask &= dist_hint_xy <= min(search_radius, 0.22)

        fg_u8 = (fg_mask.astype(np.uint8)) * 255
        kernel = np.ones((3, 3), dtype=np.uint8)
        fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, kernel)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(fg_u8)
        detections: list[DetectedObject] = []

        for cid in range(1, num_labels):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < 25 or area > 18000:
                continue

            comp_mask = labels == cid
            c_pts = pts_w[comp_mask]
            c_dep = depth[comp_mask]

            # Trim outer depth outliers (edges blending into background/wall)
            d_lo, d_hi = np.percentile(c_dep, [8, 88])
            core_pts = c_pts[(c_dep >= d_lo) & (c_dep <= d_hi)]
            if len(core_pts) < 15:
                core_pts = c_pts

            mins = np.percentile(core_pts, 5, axis=0)
            maxs = np.percentile(core_pts, 95, axis=0)
            size_xyz = np.maximum(maxs - mins, 0.01)

            # Reject large structural pieces (walls, full crates, uprights)
            if max(size_xyz[0], size_xyz[1]) > 0.12 or size_xyz[2] > 0.08:
                continue

            # Reject continuous vertical structures (rack uprights, walls) extending above the object band
            xy_pad = 0.012
            col_mask = (
                valid
                & (pts_w[:, :, 0] >= mins[0] - xy_pad)
                & (pts_w[:, :, 0] <= maxs[0] + xy_pad)
                & (pts_w[:, :, 1] >= mins[1] - xy_pad)
                & (pts_w[:, :, 1] <= maxs[1] + xy_pad)
            )
            col_z = pts_w[col_mask, 2]
            tall_pts = int(np.sum((col_z > plane_z + 0.085) & (col_z <= plane_z + 0.22)))
            if tall_pts >= 25:
                continue

            # Front-face -> body-center compensation along camera viewing ray in XY
            front_xy = np.median(core_pts[:, :2], axis=0)
            view_xy = front_xy - cam_pos[:2]
            vnorm = float(np.linalg.norm(view_xy))
            if vnorm > 1e-4:
                view_dir = view_xy / vnorm
                radial_proj = (core_pts[:, :2] - front_xy) @ view_dir
                visible_half = float(np.percentile(radial_proj, 90) - np.percentile(radial_proj, 10)) * 0.5
                depth_offset = float(np.clip(max(0.012, visible_half), 0.010, 0.018))
                center_xy = front_xy + depth_offset * view_dir
            else:
                center_xy = front_xy

            # Vertical grasp center halfway between support plane and top of object
            obj_top_z = float(np.percentile(core_pts[:, 2], 95))
            obj_height = max(0.020, obj_top_z - plane_z)
            center_z = plane_z + 0.5 * obj_height

            bx = int(stats[cid, cv2.CC_STAT_LEFT])
            by = int(stats[cid, cv2.CC_STAT_TOP])
            bw = int(stats[cid, cv2.CC_STAT_WIDTH])
            bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
            cu = int(round(centroids[cid][0]))
            cv_px = int(round(centroids[cid][1]))

            detections.append(
                DetectedObject(
                    center_w=np.array([center_xy[0], center_xy[1], center_z], dtype=float),
                    size_xyz=size_xyz.astype(float),
                    bbox_px=(bx, by, bw, bh),
                    centroid_px=(cu, cv_px),
                    plane_z=plane_z,
                    confidence=min(1.0, area / 200.0),
                )
            )

        if hint_pos_w is not None:
            detections.sort(key=lambda d: float(np.linalg.norm(d.center_w - hint_pos_w)))

        return detections

    @staticmethod
    def draw_detections(
        rgb: np.ndarray,
        detections: list[DetectedObject],
        target_det: DetectedObject | None = None,
    ) -> np.ndarray:
        """Draws detected bounding boxes and target crosshair on a copy of the RGB frame."""
        annotated = rgb.copy()
        for det in detections:
            x, y, w, h = det.bbox_px
            is_target = target_det is not None and det is target_det
            color = (0, 255, 120) if is_target else (255, 210, 0)
            thickness = 2 if is_target else 1
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, thickness)
            if is_target:
                cu, cv_px = det.centroid_px
                cv2.drawMarker(
                    annotated, (cu, cv_px), (255, 60, 60), cv2.MARKER_CROSS, 12, 2
                )
                label = (
                    f"CAM ({det.center_w[0]:.2f},{det.center_w[1]:.2f},{det.center_w[2]:.2f})"
                )
                cv2.putText(
                    annotated,
                    label,
                    (max(4, x), max(14, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.40,
                    color,
                    1,
                    cv2.LINE_AA,
                )
        return annotated
