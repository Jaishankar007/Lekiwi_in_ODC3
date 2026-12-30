"""Pure 3D point cloud change detection and moved-object localization."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def _filter_by_camera_visibility(
    pts: np.ndarray,
    obs_pts: np.ndarray | None,
    tree_ref_obs: cKDTree | None,
    cam_positions: np.ndarray | None,
    cam_forwards: np.ndarray | None,
    min_dist: float = 0.30,
    max_dist_base: float = 2.20,
    max_dist_wrist: float = 2.60,
    occlusion_radius: float = 0.028,
    aspect: float = 1.5,
) -> np.ndarray:
    """
    Returns boolean mask of points that lay inside the other scan's rectangular RGB-D
    camera frustums AND were not occluded by non-supporting obstacles along the line of sight.
    """
    if cam_positions is None or cam_forwards is None or len(cam_positions) == 0 or len(pts) == 0:
        return np.ones(len(pts), dtype=bool)

    up_world = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    rights = np.cross(cam_forwards, up_world[None, :])
    r_norms = np.linalg.norm(rights, axis=1, keepdims=True)
    rights = np.where(r_norms > 1e-6, rights / np.maximum(r_norms, 1e-6), np.array([[1.0, 0.0, 0.0]]))
    ups = np.cross(rights, cam_forwards)

    tan_v_wrist = float(np.tan(np.deg2rad(35.0)))
    tan_h_wrist = aspect * float(np.tan(np.deg2rad(37.5)))
    tan_v_base_dn = float(np.tan(np.deg2rad(33.5)))
    tan_v_base_up = float(np.tan(np.deg2rad(25.0)))
    tan_h_base = aspect * tan_v_base_dn

    is_wrist = cam_positions[:, 2] >= 0.75
    max_d_per_cam = np.where(is_wrist, max_dist_wrist, max_dist_base)

    observed = np.zeros(len(pts), dtype=bool)
    cands_per_pt: list[tuple[np.ndarray, np.ndarray] | None] = [None] * len(pts)

    for start in range(0, len(pts), 512):
        chunk = pts[start : start + 512]
        vec = chunk[:, None, :] - cam_positions[None, :, :]
        zc = np.einsum("mcj,cj->mc", vec, cam_forwards)
        dist = np.linalg.norm(vec, axis=2)
        xc = np.abs(np.einsum("mcj,cj->mc", vec, rights))
        yc = np.einsum("mcj,cj->mc", vec, ups)

        tan_v = np.where(is_wrist[None, :], tan_v_wrist, np.where(yc > 0.0, tan_v_base_up, tan_v_base_dn))
        tan_h = np.where(is_wrist[None, :], tan_h_wrist, tan_h_base)

        valid = (
            (zc > min_dist)
            & (dist <= max_d_per_cam[None, :])
            & (xc <= zc * tan_h)
            & (np.abs(yc) <= zc * tan_v)
        )
        # A low downward-pitched camera cannot observe flat horizontal surfaces higher than itself
        valid &= ~((cam_positions[None, :, 2] < chunk[:, None, 2] - 0.15) & (cam_forwards[None, :, 2] < -0.15))
        cos = zc / np.maximum(dist, 1e-6)

        for k in range(len(chunk)):
            cand = np.where(valid[k])[0]
            if len(cand) == 0:
                continue
            if tree_ref_obs is None or obs_pts is None:
                observed[start + k] = True
                continue
            score = (
                cos[k, cand]
                - 0.05 * dist[k, cand]
                + np.where(is_wrist[cand] & (chunk[k, 2] > 0.5), 0.15, 0.0)
            )
            order = cand[np.argsort(-score)]
            cands_per_pt[start + k] = (order, dist[k, order])

    if tree_ref_obs is None or obs_pts is None:
        return observed

    step_fracs = np.linspace(0.0, 1.0, 36, dtype=np.float32)

    def _run_ray_wave(indices: list[int], select_fn) -> None:
        ray_pts = []
        ray_meta: list[tuple[int, int]] = []
        for pi in indices:
            if observed[pi] or cands_per_pt[pi] is None:
                continue
            order, darr = cands_per_pt[pi]
            sel = select_fn(order, darr)
            if not sel:
                continue
            p = pts[pi]
            for ci, dc in sel:
                cpos = cam_positions[ci]
                d_cam = float(dc)
                end_d = max(0.26, d_cam - 0.045)
                ray_dir = (p - cpos) / max(d_cam, 1e-6)
                dists_along = 0.25 + step_fracs * (end_d - 0.25)
                ray_pts.append(cpos[None, :] + dists_along[:, None] * ray_dir[None, :])
                ray_meta.append((pi, len(dists_along)))

        if not ray_pts:
            return
        all_samples = np.vstack(ray_pts)
        ray_dists, ray_idx = tree_ref_obs.query(all_samples, k=1, workers=-1)
        hit_mask = ray_dists <= occlusion_radius

        offset = 0
        for pi, n_s in ray_meta:
            if not observed[pi]:
                sub_hm = hit_mask[offset : offset + n_s]
                if np.any(sub_hm):
                    hit_pts = obs_pts[ray_idx[offset : offset + n_s][sub_hm]]
                    p = pts[pi]
                    is_support = (np.hypot(hit_pts[:, 0] - p[0], hit_pts[:, 1] - p[1]) <= 0.16) & (
                        hit_pts[:, 2] < p[2] - 0.018
                    )
                    if not np.any(~is_support):
                        observed[pi] = True
                else:
                    observed[pi] = True
            offset += n_s

    active = [i for i, val in enumerate(cands_per_pt) if val is not None]
    _run_ray_wave(active, lambda o, d: list(zip(o[:2], d[:2])))
    remaining = [i for i in active if not observed[i]]

    def _wave2_select(o: np.ndarray, d: np.ndarray) -> list[tuple[int, float]]:
        rest_o, rest_d = o[2:], d[2:]
        if len(rest_o) == 0:
            return []
        stride = max(1, len(rest_o) // 18)
        return list(zip(rest_o[::stride][:18], rest_d[::stride][:18]))

    _run_ray_wave(remaining, _wave2_select)
    return observed


def _extract_changed_clusters(
    pts_src: np.ndarray,
    rgb_src: np.ndarray,
    pts_ref: np.ndarray,
    ref_cam_positions: np.ndarray | None,
    ref_cam_forwards: np.ndarray | None,
    geo_thresh: float,
    visibility_xy_radius: float,
    cluster_radius: float,
    min_cluster_pts: int,
    min_peak_dist: float,
    min_object_z: float,
) -> list[dict]:
    """
    Finds clusters of object points present in `pts_src` that are absent in `pts_ref`
    within regions clearly observed by `pts_ref` sensors.
    """
    if len(pts_src) == 0 or len(pts_ref) == 0:
        return []

    tree_ref_3d = cKDTree(pts_ref)
    dist_3d, _ = tree_ref_3d.query(pts_src, k=1, workers=-1)

    tree_ref_xy = cKDTree(pts_ref[:, :2])
    dist_xy, _ = tree_ref_xy.query(pts_src[:, :2], k=1, workers=-1)

    changed_mask = (
        (dist_3d > geo_thresh)
        & (dist_xy <= visibility_xy_radius)
        & (pts_src[:, 2] >= min_object_z)
    )
    if not np.any(changed_mask):
        return []

    c_pts = pts_src[changed_mask]
    c_rgb = rgb_src[changed_mask]
    c_dists = dist_3d[changed_mask]

    obs_pts = pts_ref[pts_ref[:, 2] >= 0.030]
    tree_ref_obs = cKDTree(obs_pts) if len(obs_pts) > 0 else None
    vis_mask = _filter_by_camera_visibility(
        c_pts, obs_pts, tree_ref_obs, ref_cam_positions, ref_cam_forwards
    )
    if not np.any(vis_mask):
        return []

    c_pts = c_pts[vis_mask]
    c_rgb = c_rgb[vis_mask]
    c_dists = c_dists[vis_mask]

    n_c = len(c_pts)
    if n_c < min_cluster_pts:
        return []

    c_tree = cKDTree(c_pts)
    pairs = c_tree.query_pairs(r=cluster_radius, output_type="ndarray")
    if len(pairs) > 0:
        rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
        cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
        graph = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_c, n_c))
        n_comp, labels = connected_components(graph, directed=False)
    else:
        n_comp = n_c
        labels = np.arange(n_c, dtype=int)

    clusters: list[dict] = []
    for cid in range(n_comp):
        idx = np.where(labels == cid)[0]
        if len(idx) < min_cluster_pts:
            continue

        pts_i = c_pts[idx]
        rgb_i = c_rgb[idx]
        dists_i = c_dists[idx]

        if float(np.max(dists_i)) < min_peak_dist:
            continue

        bbox_min = np.min(pts_i, axis=0)
        bbox_max = np.max(pts_i, axis=0)
        extents = bbox_max - bbox_min
        # Skip huge continuous wall segments, razor-thin wide wall slivers, or 1-plane flat grazing slivers
        if float(np.max(extents)) > 1.00 or float(extents[2]) < 0.003:
            continue
        if float(min(extents[0], extents[1])) < 0.008 and float(max(extents[0], extents[1])) > 0.22:
            continue

        center = np.mean(pts_i, axis=0)
        mean_rgb = np.mean(rgb_i, axis=0)

        # Reject edge/grazing gaps on persistent structures (chairs, partitions, walls) that
        # have reference points immediately adjacent to the cluster's 3D bounding box
        in_pad_same_h = (
            (pts_ref[:, 0] >= bbox_min[0] - 0.065)
            & (pts_ref[:, 0] <= bbox_max[0] + 0.065)
            & (pts_ref[:, 1] >= bbox_min[1] - 0.065)
            & (pts_ref[:, 1] <= bbox_max[1] + 0.065)
            & (pts_ref[:, 2] >= bbox_min[2] - 0.015)
            & (pts_ref[:, 2] <= bbox_max[2] + 0.035)
        )
        if int(np.sum(in_pad_same_h)) >= 12:
            continue

        # Reject static structure fragments occluded beneath upper geometry present in reference
        rxy_ref = np.hypot(pts_ref[:, 0] - center[0], pts_ref[:, 1] - center[1])
        above_ref = np.sum((rxy_ref <= 0.14) & (pts_ref[:, 2] > bbox_max[2] + 0.02))
        if int(above_ref) >= 3:
            continue

        clusters.append(
            {
                "center_xyz": [round(float(center[0]), 4), round(float(center[1]), 4), round(float(center[2]), 4)],
                "mean_rgb": [int(round(mean_rgb[0])), int(round(mean_rgb[1])), int(round(mean_rgb[2]))],
                "bbox_min": [round(float(v), 4) for v in bbox_min],
                "bbox_max": [round(float(v), 4) for v in bbox_max],
                "num_points": int(len(idx)),
                "peak_diff_m": round(float(np.max(dists_i)), 4),
            }
        )

    clusters.sort(key=lambda c: c["num_points"], reverse=True)
    return clusters


def detect_object_changes(
    pts_before: np.ndarray,
    rgb_before: np.ndarray,
    pts_after: np.ndarray,
    rgb_after: np.ndarray,
    cam_pos_before: np.ndarray | None = None,
    cam_fwd_before: np.ndarray | None = None,
    cam_pos_after: np.ndarray | None = None,
    cam_fwd_after: np.ndarray | None = None,
    geo_thresh: float = 0.033,
    visibility_xy_radius: float = 0.18,
    cluster_radius: float = 0.055,
    min_cluster_pts: int = 6,
    min_peak_dist: float = 0.037,
    min_object_z: float = 0.018,
    min_move_dist: float = 0.06,
    max_color_dist: float = 0.38,
) -> dict:
    """
    Compares two world-aligned 3D colored point clouds and reports whether objects
    moved, plus exact old -> new 3D positions.
    """
    old_clusters = _extract_changed_clusters(
        pts_before,
        rgb_before,
        pts_after,
        cam_pos_after,
        cam_fwd_after,
        geo_thresh=geo_thresh,
        visibility_xy_radius=visibility_xy_radius,
        cluster_radius=cluster_radius,
        min_cluster_pts=min_cluster_pts,
        min_peak_dist=min_peak_dist,
        min_object_z=min_object_z,
    )
    new_clusters = _extract_changed_clusters(
        pts_after,
        rgb_after,
        pts_before,
        cam_pos_before,
        cam_fwd_before,
        geo_thresh=geo_thresh,
        visibility_xy_radius=visibility_xy_radius,
        cluster_radius=cluster_radius,
        min_cluster_pts=min_cluster_pts,
        min_peak_dist=min_peak_dist,
        min_object_z=min_object_z,
    )

    moved: list[dict] = []
    matched_old: set[int] = set()
    matched_new: set[int] = set()

    if old_clusters and new_clusters:
        n_old = len(old_clusters)
        n_new = len(new_clusters)
        BIG_COST = 1e6
        cost_mat = np.full((n_old, n_new), BIG_COST, dtype=np.float64)

        for i, co in enumerate(old_clusters):
            p1 = np.array(co["center_xyz"], dtype=float)
            c1 = np.array(co["mean_rgb"], dtype=float)
            n1 = co["num_points"]
            for j, cn in enumerate(new_clusters):
                p2 = np.array(cn["center_xyz"], dtype=float)
                c2 = np.array(cn["mean_rgb"], dtype=float)
                n2 = cn["num_points"]

                d_xyz = float(np.linalg.norm(p2 - p1))
                if d_xyz < min_move_dist:
                    continue
                color_dist = float(np.linalg.norm(c2 - c1)) / 255.0
                if color_dist > max_color_dist:
                    continue
                size_ratio = max(n1, n2) / max(1, min(n1, n2))
                if size_ratio > 8.5:
                    continue

                size_pen = abs(np.log1p(n1) - np.log1p(n2))
                cost_mat[i, j] = color_dist + 0.15 * size_pen + 0.015 * d_xyz

        row_ind, col_ind = linear_sum_assignment(cost_mat)
        for i, j in zip(row_ind, col_ind):
            if cost_mat[i, j] >= BIG_COST * 0.5:
                continue
            matched_old.add(int(i))
            matched_new.add(int(j))
            p1 = np.array(old_clusters[i]["center_xyz"], dtype=float)
            p2 = np.array(new_clusters[j]["center_xyz"], dtype=float)
            delta = p2 - p1
            moved.append(
                {
                    "from_xyz": old_clusters[i]["center_xyz"],
                    "to_xyz": new_clusters[j]["center_xyz"],
                    "delta_xyz": [round(float(delta[0]), 4), round(float(delta[1]), 4), round(float(delta[2]), 4)],
                    "distance_m": round(float(np.linalg.norm(delta)), 4),
                    "mean_rgb": new_clusters[j]["mean_rgb"],
                    "old_points": old_clusters[i]["num_points"],
                    "new_points": new_clusters[j]["num_points"],
                }
            )

    removed = [old_clusters[i] for i in range(len(old_clusters)) if i not in matched_old]
    added = [new_clusters[j] for j in range(len(new_clusters)) if j not in matched_new]

    any_change = bool(moved or removed or added)
    return {
        "any_object_moved": any_change,
        "moved": moved,
        "removed": removed,
        "added": added,
        "stats": {
            "scan1_points": int(len(pts_before)),
            "scan2_points": int(len(pts_after)),
            "old_clusters": int(len(old_clusters)),
            "new_clusters": int(len(new_clusters)),
        },
    }


def format_change_report(report: dict) -> str:
    lines = ["\n========== 3D OBJECT MOVEMENT REPORT =========="]
    if not report["any_object_moved"]:
        lines.append("Status: NO OBJECT MOVED (room matches Scan 1).")
        lines.append("===============================================")
        return "\n".join(lines)

    lines.append(
        f"Status: OBJECT MOVEMENT DETECTED! "
        f"(moved={len(report['moved'])}, removed={len(report['removed'])}, appeared={len(report['added'])})"
    )
    for idx, m in enumerate(report["moved"], start=1):
        fx, fy, fz = m["from_xyz"]
        tx, ty, tz = m["to_xyz"]
        dx, dy, dz = m["delta_xyz"]
        lines.append(
            f"  [MOVED #{idx}] RGB={m['mean_rgb']} | "
            f"From ({fx:+.3f}, {fy:+.3f}, {fz:+.3f}) -> To ({tx:+.3f}, {ty:+.3f}, {tz:+.3f}) | "
            f"Dist={m['distance_m']:.3f}m (dX={dx:+.3f}, dY={dy:+.3f}, dZ={dz:+.3f})"
        )
    for idx, r in enumerate(report["removed"], start=1):
        cx, cy, cz = r["center_xyz"]
        lines.append(
            f"  [REMOVED #{idx}] Missing from ({cx:+.3f}, {cy:+.3f}, {cz:+.3f}) "
            f"(RGB={r['mean_rgb']}, pts={r['num_points']})"
        )
    for idx, a in enumerate(report["added"], start=1):
        cx, cy, cz = a["center_xyz"]
        lines.append(
            f"  [NEW #{idx}] Appeared at ({cx:+.3f}, {cy:+.3f}, {cz:+.3f}) "
            f"(RGB={a['mean_rgb']}, pts={a['num_points']})"
        )
    lines.append("===============================================")
    return "\n".join(lines)
