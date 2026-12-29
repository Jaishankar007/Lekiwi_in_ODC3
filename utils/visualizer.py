import time
import mujoco
import numpy as np
from Objective_4_Combined import config


class ViewerManager:
    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.site_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, config.LIDAR_SITE_NAME
        )
        self.lidar_enabled = config.DEFAULT_LIDAR_ENABLED
        self.show_dots = config.DEFAULT_SHOW_LIDAR_DOTS
        self.show_base_cam = config.DEFAULT_SHOW_BASE_CAMERA
        self.show_wrist_cam = config.DEFAULT_SHOW_WRIST_CAMERA
        self.obs_avoid_enabled = config.DEFAULT_OBS_AVOID
        self.show_map = config.DEFAULT_SHOW_MAP
        self.last_lookat = None
        self._pending_jump: tuple[float, np.ndarray] | None = None
        self._last_handled_dbl_t: float = 0.0
        self._env_geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        self._ray_gid = np.zeros(1, dtype=np.int32)

    def key_callback(self, keycode: int):
        key = chr(keycode).upper() if 0 <= keycode < 256 else ""
        if key == "L":
            self.lidar_enabled = not self.lidar_enabled
            print(f"[Toggle] 2D LiDAR enabled: {self.lidar_enabled}")
        elif key == "V":
            self.show_dots = not self.show_dots
            print(f"[Toggle] LiDAR dots visible: {self.show_dots}")
        elif key == "8":
            self.show_base_cam = not self.show_base_cam
            print(f"[Toggle] Base RGB-D Camera: {'ON' if self.show_base_cam else 'OFF'}")
        elif key == "9":
            self.show_wrist_cam = not self.show_wrist_cam
            print(f"[Toggle] Wrist RGB-D Camera: {'ON' if self.show_wrist_cam else 'OFF'}")
        elif key == "K":
            self.obs_avoid_enabled = not self.obs_avoid_enabled
            print(f"[Toggle] Dynamic Obstacle Avoidance: {'ON' if self.obs_avoid_enabled else 'OFF'}")
        elif key == "P":
            self.show_map = not self.show_map
            print(f"[Toggle] 2D Warehouse Map Window: {'ON' if self.show_map else 'OFF'}")

    def _has_nearby_small_object(self, data: mujoco.MjData, px: float, py: float) -> bool:
        """Pure geometric height-bump probe (no body IDs/names) for near-object floor clicks."""
        down = np.array([0.0, 0.0, -1.0], dtype=float)
        zs: list[float] = []
        offsets = (-0.125, -0.10, -0.075, -0.05, -0.025, 0.0, 0.025, 0.05, 0.075, 0.10, 0.125)
        for dx in offsets:
            for dy in offsets:
                origin = np.array([px + dx, py + dy, 0.28], dtype=float)
                dist = float(
                    mujoco.mj_ray(
                        self.model,
                        data,
                        origin,
                        down,
                        self._env_geomgroup,
                        1,
                        -1,
                        self._ray_gid,
                    )
                )
                if dist >= 0.0:
                    zs.append(float(origin[2] - dist))
        if not zs:
            return False
        z_arr = np.asarray(zs, dtype=float)
        # Compact graspable bump sits 1.2cm..14cm above floor without adjacent tall walls/tables or wide pads
        if np.any(z_arr > 0.15):
            return False
        bump_cnt = int(np.sum((z_arr >= 0.012) & (z_arr <= 0.14)))
        return 1 <= bump_cnt <= 36

    def check_double_click_action(
        self, viewer, data: mujoco.MjData, is_holding: bool = False, kb_handler=None
    ) -> tuple[str, object] | None:
        """
        Detects when the user double-clicks in the MuJoCo viewer (MuJoCo Right double-click
        snaps cam.lookat, while ignoring scroll zoom and right-click pan drags):
        - If holding an object and the floor (Z < 0.012m) or a reachable surface (Z >= 0.045m)
          is double-clicked, returns ("place", np.array([x, y, z])).
        - If empty-handed and clicked near/on a compact object, returns ("pick_hint", ...) or ("pick", ...).
        - If empty-handed on empty floor, returns ("move", (x, y)).
        """
        curr_lookat = np.array(viewer.cam.lookat, dtype=float)
        if self.last_lookat is None:
            self.last_lookat = curr_lookat
            return None

        now = time.monotonic()
        jump_dist = float(np.linalg.norm(curr_lookat - self.last_lookat))
        self.last_lookat = curr_lookat

        if kb_handler is not None:
            if jump_dist > 0.015:
                self._pending_jump = (now, curr_lookat.copy())

            if self._pending_jump is not None and (now - self._pending_jump[0]) > 0.35:
                self._pending_jump = None

            dbl_time = kb_handler.get_double_click_time()
            if (
                self._pending_jump is not None
                and dbl_time > 0.0
                and (now - dbl_time) <= 0.35
                and abs(self._pending_jump[0] - dbl_time) <= 0.30
            ):
                target_lookat = self._pending_jump[1]
                self._pending_jump = None
                self._last_handled_dbl_t = dbl_time
                kb_handler.consume_double_click()
            elif (
                dbl_time > 0.0
                and dbl_time != self._last_handled_dbl_t
                and (now - dbl_time) <= 0.25
                and jump_dist <= 0.015
            ):
                target_lookat = curr_lookat.copy()
                self._last_handled_dbl_t = dbl_time
                kb_handler.consume_double_click()
            else:
                return None
        else:
            if jump_dist <= 0.05:
                return None
            target_lookat = curr_lookat

        if target_lookat[2] < 0.012:
            if is_holding:
                return ("place", target_lookat.copy())
            if self._has_nearby_small_object(
                data, float(target_lookat[0]), float(target_lookat[1])
            ):
                return ("pick_hint", target_lookat.copy())
            return ("move", (float(target_lookat[0]), float(target_lookat[1])))

        if not is_holding:
            return ("pick", target_lookat.copy())

        if target_lookat[2] >= 0.045:
            return ("place", target_lookat.copy())

        return None

    def check_double_click_goal(self, viewer) -> tuple[float, float] | None:
        """
        Detects when the user double-clicks a spot on the warehouse floor
        (which snaps viewer.cam.lookat to that 3D point).
        Returns (x, y) if a floor point was double-clicked, else None.
        """
        curr_lookat = np.array(viewer.cam.lookat, dtype=float)
        if self.last_lookat is None:
            self.last_lookat = curr_lookat
            return None

        jump_dist = np.linalg.norm(curr_lookat - self.last_lookat)
        self.last_lookat = curr_lookat

        # Trigger goal only if lookat jumped > 5 cm and clicked surface is near floor height (Z < 0.25m)
        if jump_dist > 0.05 and curr_lookat[2] < 0.25:
            return float(curr_lookat[0]), float(curr_lookat[1])
        return None

    def render_overlays(
        self,
        viewer,
        data: mujoco.MjData,
        local_points: np.ndarray | None,
        goal_xy: np.ndarray | None,
        max_draw: int = config.LIDAR_MAX_DRAW,
        pick_target_pos: np.ndarray | None = None,
        place_target_pos: np.ndarray | None = None,
    ):
        """Renders 2D LiDAR green scan points and red autonomous goal pad in user_scn."""
        viewer.user_scn.ngeom = 0

        # 1. Draw green 2D LiDAR hit dots
        if (
            self.lidar_enabled
            and self.show_dots
            and local_points is not None
            and len(local_points) > 0
        ):
            site_pos = data.site_xpos[self.site_id]
            site_mat = data.site_xmat[self.site_id].reshape(3, 3)

            world_points = (local_points @ site_mat.T) + site_pos
            step = max(1, len(world_points) // max_draw)
            sampled = world_points[::step]

            for pt in sampled:
                if viewer.user_scn.ngeom >= viewer.user_scn.maxgeom - 1:
                    break
                mujoco.mjv_initGeom(
                    viewer.user_scn.geoms[viewer.user_scn.ngeom],
                    type=mujoco.mjtGeom.mjGEOM_SPHERE,
                    size=[0.015, 0, 0],
                    pos=pt,
                    mat=np.eye(3).flatten(),
                    rgba=[0.0, 1.0, 0.2, 0.8],
                )
                viewer.user_scn.ngeom += 1

        # 2. Draw red target disc on the warehouse floor when autonomous goal is active
        if goal_xy is not None and viewer.user_scn.ngeom < viewer.user_scn.maxgeom:
            mujoco.mjv_initGeom(
                viewer.user_scn.geoms[viewer.user_scn.ngeom],
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[0.18, 0.01, 0],
                pos=[goal_xy[0], goal_xy[1], 0.01],
                mat=np.eye(3).flatten(),
                rgba=[1.0, 0.15, 0.15, 0.85],
            )
            viewer.user_scn.ngeom += 1

        # 3. Draw cyan indicator above targeted pick object
        if pick_target_pos is not None and viewer.user_scn.ngeom < viewer.user_scn.maxgeom:
            mujoco.mjv_initGeom(
                viewer.user_scn.geoms[viewer.user_scn.ngeom],
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=[0.032, 0, 0],
                pos=[pick_target_pos[0], pick_target_pos[1], pick_target_pos[2] + 0.11],
                mat=np.eye(3).flatten(),
                rgba=[0.0, 0.90, 1.0, 0.90],
            )
            viewer.user_scn.ngeom += 1

        # 4. Draw amber target disc on elevated surface when placing
        if place_target_pos is not None and viewer.user_scn.ngeom < viewer.user_scn.maxgeom:
            mujoco.mjv_initGeom(
                viewer.user_scn.geoms[viewer.user_scn.ngeom],
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[0.06, 0.006, 0],
                pos=[place_target_pos[0], place_target_pos[1], place_target_pos[2]],
                mat=np.eye(3).flatten(),
                rgba=[1.0, 0.75, 0.0, 0.90],
            )
            viewer.user_scn.ngeom += 1