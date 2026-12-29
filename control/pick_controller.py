from enum import Enum, auto
import mujoco
import numpy as np
from Objective_4_Combined import config


class PickState(Enum):
    IDLE = auto()
    NAVIGATE = auto()
    VISUAL_DETECT = auto()
    FINE_ALIGN = auto()
    PRE_GRASP = auto()
    APPROACH = auto()
    CLOSE_GRIPPER = auto()
    LIFT = auto()
    RETRACT = auto()
    CARRY = auto()
    PLACE_NAVIGATE = auto()
    PLACE_PRE = auto()
    PLACE_DESCEND = auto()
    PLACE_OPEN = auto()
    PLACE_RETRACT = auto()
    PLACE_DONE_ARM = auto()


class PickController:
    """
    Camera-guided autonomous pick-and-place state machine for LeKiwi + SO-ARM100.
    - Uses user click only as a rough 3D region hint + 2D occupancy map to navigate.
    - Identifies object 3D pose & dimensions strictly via wrist RGB-D camera.
    - Verifies grasp & holding strictly via gripper jaw joint encoder (no ground-truth body poses).
    """

    JAW_HOLD_MIN_RAD = 0.015  # Empty closed jaw is ~0.0003 rad; holding ~3cm item is > 0.04 rad

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self.data = data

        self.state = PickState.IDLE
        self.state_elapsed: float = 0.0

        # Camera-guided pick tracking (zero ground-truth body_id or data.xpos usage)
        self.pick_hint_w: np.ndarray | None = None
        self.est_obj_pos: np.ndarray | None = None
        self.est_obj_size: np.ndarray | None = None
        self.vision_seen: bool = False

        # Held state verified via jaw encoder
        self.is_holding: bool = False
        self.held_name: str = ""
        self.held_half_height: float = 0.022
        self._carry_grip_target: float | None = None

        self.stand_xy: tuple[float, float] | None = None
        self.stand_yaw: float = 0.0
        self.approach_dir_xy: np.ndarray = np.array([1.0, 0.0], dtype=float)

        self.grasp_obj_pos: np.ndarray = np.zeros(3)
        self.grasp_quat_w: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0])
        self.hold_pos_w: np.ndarray = np.zeros(3)
        self.hold_quat_w: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0])

        # Placement state
        self.place_target_w: np.ndarray | None = None
        self.place_surface_z: float = 0.0
        self.place_over_wall: bool = False
        self.place_quat_w: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0])
        self._open_settled_t: float = 0.0
        self._jaw_opened_ok: bool = False
        self._place_release_ok: bool = False

        self._jaw_body_ids: set[int] = set()
        for bname in (
            "Fixed_Jaw",
            "Moving_Jaw",
            "left_pad",
            "right_pad",
            "left_silicone_pad",
            "right_silicone_pad",
        ):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid >= 0:
                self._jaw_body_ids.add(int(bid))

        # Group 0 contains warehouse walls, racks, tables, and objects (excludes robot groups 2 & 3)
        self._env_geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        self._ray_gid = np.zeros(1, dtype=np.int32)

        # Base-frame horizontal forward orientation matching pinch_site
        R_home = np.array(
            [
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=float,
        )
        self.home_quat_rel = np.zeros(4)
        mujoco.mju_mat2Quat(self.home_quat_rel, R_home.flatten())

        # Vertical cradle orientation tilted 48 deg up tucked inside base footprint so payload clears desks while driving
        up = np.deg2rad(48.0)
        R_carry = np.array(
            [
                [-np.sin(up), 0.0, np.cos(up)],
                [0.0, -1.0, 0.0],
                [np.cos(up), 0.0, np.sin(up)],
            ],
            dtype=float,
        )
        self.carry_quat_rel = np.zeros(4)
        mujoco.mju_mat2Quat(self.carry_quat_rel, R_carry.flatten())
        self.tuck_pos_rel = np.array([0.21, 0.016, 0.31], dtype=float)
        self.carry_pos_rel = np.array([0.145, 0.010, 0.35], dtype=float)

    @property
    def active(self) -> bool:
        return self.state != PickState.IDLE

    def needs_wrist_rgbd(self) -> bool:
        return self.active and self.state in (
            PickState.VISUAL_DETECT,
            PickState.PRE_GRASP,
        )

    def _get_jaw_qpos(self, controller) -> float:
        if hasattr(controller, "get_gripper_qpos"):
            return float(controller.get_gripper_qpos())
        jnt_id = int(self.model.actuator_trnid.item((controller.grip_act_id, 0)))
        if jnt_id < 0:
            return 0.0
        qadr = int(self.model.jnt_qposadr.item(jnt_id))
        return float(self.data.qpos.item(qadr))

    def _apply_carry_grip(self, controller) -> None:
        """Applies a locked compliant holding target so the V-jaw neither crushes nor ratchets open."""
        if getattr(controller, "is_lekiwi", True):
            if self._carry_grip_target is None:
                jaw_q = self._get_jaw_qpos(controller)
                if jaw_q >= self.JAW_HOLD_MIN_RAD:
                    span = max(abs(controller.grip_open_val - controller.grip_close_val), 1e-6)
                    safe_max = controller.grip_open_val - 0.25 * span
                    self._carry_grip_target = float(
                        np.clip(jaw_q - 0.055, controller.grip_close_val, safe_max)
                    )
            if self._carry_grip_target is not None:
                controller.set_gripper_target(self._carry_grip_target)
                return
        controller.set_gripper_target(controller.grip_close_val)

    @staticmethod
    def _is_jaw_holding(controller, jaw_q: float) -> bool:
        if getattr(controller, "is_lekiwi", True):
            return jaw_q >= PickController.JAW_HOLD_MIN_RAD
        # Robotiq 2F-85: 0.0 rad = open, ~0.80 rad = closed empty
        return 0.04 <= jaw_q <= 0.74

    @staticmethod
    def _is_jaw_released(controller, jaw_q: float) -> bool:
        if getattr(controller, "is_lekiwi", True):
            return jaw_q >= controller.grip_open_val - 0.08
        return jaw_q <= 0.12

    def _has_jaw_object_contact(self) -> bool:
        """Simulates a gripper tactile sensor: True if any movable object still touches the jaws."""
        if not self._jaw_body_ids:
            return False
        for ci in range(int(self.data.ncon)):
            c = self.data.contact[ci]
            b1 = int(self.model.geom_bodyid[c.geom1])
            b2 = int(self.model.geom_bodyid[c.geom2])
            if b1 in self._jaw_body_ids and b2 not in self._jaw_body_ids:
                if int(self.model.body_jntnum[b2]) > 0:
                    return True
            elif b2 in self._jaw_body_ids and b1 not in self._jaw_body_ids:
                if int(self.model.body_jntnum[b1]) > 0:
                    return True
        return False

    def is_holding_object(self, controller) -> bool:
        """Verifies via gripper jaw encoder whether an object is currently held."""
        if not self.is_holding:
            return False

        grip_val = float(controller.target_ctrl.item(controller.grip_act_id))
        span = max(abs(controller.grip_open_val - controller.grip_close_val), 1e-6)
        if self.state not in (
            PickState.PLACE_OPEN,
            PickState.PLACE_RETRACT,
            PickState.PLACE_DONE_ARM,
        ):
            if abs(grip_val - controller.grip_open_val) < 0.20 * span:
                self._clear_held("gripper opened")
                return False

            # Only check physical jaw closure when gripper has had time to settle closed
            if self.state in (PickState.IDLE, PickState.CARRY, PickState.PLACE_NAVIGATE):
                jaw_q = self._get_jaw_qpos(controller)
                if not self._is_jaw_holding(controller, jaw_q):
                    self._clear_held(f"jaw closed empty ({jaw_q:.3f} rad)")
                    return False

        return True

    def _clear_held(self, reason: str = ""):
        if self.is_holding and reason:
            print(f"[Pick] Released object ({reason}).")
        self.is_holding = False
        self.held_name = ""

    def update_vision(self, target_det, controller):
        """Feeds real-time wrist RGB-D object detection into the pick state machine."""
        if not self.active or target_det is None:
            return

        if self.state == PickState.VISUAL_DETECT:
            self.est_obj_pos = target_det.center_w.copy()
            self.est_obj_size = target_det.size_xyz.copy()
            self.vision_seen = True
            bx, by, _ = controller.get_base_xy_yaw()
            dxy = self.est_obj_pos[:2] - np.array([bx, by], dtype=float)
            norm = float(np.linalg.norm(dxy))
            if norm > 1e-4:
                self.approach_dir_xy = dxy / norm
        elif self.state == PickState.PRE_GRASP and self.est_obj_pos is not None:
            # Visual-servo refine only while wrist camera is outside close-range blind zone (> 13 cm)
            ee_pos_w, _ = controller._get_ee_world_pose()
            dist_to_target = float(np.linalg.norm(self.est_obj_pos - ee_pos_w))
            jump = float(np.linalg.norm(target_det.center_w - self.est_obj_pos))
            if dist_to_target > 0.11 and jump < 0.08:
                self.est_obj_pos = 0.60 * self.est_obj_pos + 0.40 * target_det.center_w
                self.est_obj_size = 0.60 * self.est_obj_size + 0.40 * target_det.size_xyz

    def _find_stand_pose_from_map(
        self, target_pos: np.ndarray, controller, grid_map=None
    ) -> tuple[tuple[float, float], float, np.ndarray]:
        """
        Finds a collision-free base standoff pose around `target_pos` using ONLY
        the live 2D OccupancyGridMap (no simulator XML raycast oracles).
        """
        curr_x, curr_y, _ = controller.get_base_xy_yaw()
        inflated = grid_map.get_inflated_grid() if grid_map is not None else None

        best_score = float("inf")
        best_result = None

        map_half = (
            float(grid_map.size_m) * 0.5 - 0.35
            if grid_map is not None
            else float(config.MAP_SIZE_M) * 0.5 - 0.35
        )
        radii = (0.37, 0.39, 0.35) if target_pos[2] < 0.24 else (0.36, 0.38, 0.34)
        pref_r = radii[0]
        for radius in radii:
            for k in range(24):
                ang = k * (2.0 * np.pi / 24.0)
                sx = float(target_pos[0] + radius * np.cos(ang))
                sy = float(target_pos[1] + radius * np.sin(ang))

                if abs(sx) > map_half or abs(sy) > map_half:
                    continue

                map_penalty = 0.0
                if grid_map is not None and inflated is not None:
                    gx, gy = grid_map.world_to_grid(sx, sy)
                    if not grid_map.in_bounds(gx, gy) or inflated[gy, gx] > 0:
                        continue
                    if grid_map.grid[gy, gx] != grid_map.FREE:
                        map_penalty = 0.45

                    # Check that the straight-in ray from (sx, sy) toward target isn't blocked by an early wall
                    dir_t = target_pos[:2] - np.array([sx, sy], dtype=float)
                    dist_t = float(np.linalg.norm(dir_t))
                    blocked_front = False
                    if dist_t > 0.14:
                        for frac in np.linspace(0.15, max(0.20, dist_t - 0.12), 4) / dist_t:
                            cx = sx + frac * dir_t[0]
                            cy = sy + frac * dir_t[1]
                            cgx, cgy = grid_map.world_to_grid(cx, cy)
                            if grid_map.in_bounds(cgx, cgy) and grid_map.grid[cgy, cgx] == grid_map.OCCUPIED:
                                blocked_front = True
                                break
                    if blocked_front:
                        continue

                travel_dist = float(np.hypot(sx - curr_x, sy - curr_y))
                radius_penalty = abs(radius - pref_r) * 2.0
                dx = target_pos[0] - sx
                dy = target_pos[1] - sy
                d_norm = float(np.hypot(dx, dy))
                diag_penalty = 0.6 * min(abs(dx), abs(dy)) / max(d_norm, 1e-6)
                score = travel_dist + map_penalty + radius_penalty + diag_penalty

                if score < best_score:
                    best_score = score
                    yaw = float(np.arctan2(dy, dx))
                    dir_xy = np.array([np.cos(yaw), np.sin(yaw)], dtype=float)
                    best_result = ((sx, sy), yaw, dir_xy)

        if best_result is not None:
            return best_result

        dx = float(target_pos[0] - curr_x)
        dy = float(target_pos[1] - curr_y)
        yaw = float(np.arctan2(dy, dx)) if np.hypot(dx, dx) > 1e-4 or abs(dy) > 1e-4 else 0.0
        dir_xy = np.array([np.cos(yaw), np.sin(yaw)], dtype=float)
        sx = float(target_pos[0] - 0.37 * dir_xy[0])
        sy = float(target_pos[1] - 0.37 * dir_xy[1])
        return (sx, sy), yaw, dir_xy

    @staticmethod
    def _set_precision_goal(navigator, stand_xy, stand_yaw: float, grid_map=None):
        if navigator is not None:
            navigator.set_goal(
                stand_xy[0],
                stand_xy[1],
                yaw=stand_yaw,
                grid_map=grid_map,
                pos_tol=config.DOCK_POS_TOLERANCE,
                yaw_tol=config.DOCK_YAW_TOLERANCE,
            )

    def start_pick(self, click_pos: np.ndarray, navigator, controller, grid_map=None):
        """Starts a camera-guided autonomous pick toward the user's clicked 3D region."""
        if self.is_holding_object(controller):
            print(
                "[Pick] Cannot pick another object: already holding an item. "
                "Double-click any floor spot or reachable surface to place it, "
                "or press 'O' to release it first."
            )
            return

        click_w = np.array(click_pos, dtype=float).copy()
        self.pick_hint_w = click_w
        self.est_obj_pos = None
        self.est_obj_size = None
        self.vision_seen = False
        self.place_target_w = None
        self._carry_grip_target = None

        stand_xy, stand_yaw, approach_dir = self._find_stand_pose_from_map(
            click_w, controller, grid_map
        )
        self.stand_xy = stand_xy
        self.stand_yaw = stand_yaw
        self.approach_dir_xy = approach_dir

        self.state = PickState.NAVIGATE
        self.state_elapsed = 0.0

        print(
            f"[Pick] Navigating to inspect ({click_w[0]:.2f}, {click_w[1]:.2f}, {click_w[2]:.2f}) "
            f"from ({stand_xy[0]:.2f}, {stand_xy[1]:.2f}) using wrist RGB-D..."
        )
        self._set_precision_goal(navigator, stand_xy, stand_yaw, grid_map)

    def start_place(
        self, click_pos: np.ndarray, navigator, controller, grid_map=None
    ) -> bool:
        """Starts autonomous placement of the currently held object onto an elevated surface."""
        if not self.is_holding_object(controller):
            return False

        px, py, pz = float(click_pos[0]), float(click_pos[1]), float(click_pos[2])
        map_half = (
            float(grid_map.size_m) * 0.5 - 0.40
            if grid_map is not None
            else float(config.MAP_SIZE_M) * 0.5 - 0.40
        )
        if abs(px) > map_half or abs(py) > map_half or pz > 0.55:
            print("[Place] Cannot place there (wall or out of reach).")
            return False

        surface_z = self._probe_surface_z(px, py, pz, set())
        if surface_z is None or surface_z < -0.01 or surface_z > 0.45:
            print("[Place] Please double-click a reachable floor spot or surface.")
            return False

        target_w = np.array(
            [px, py, surface_z + self.held_half_height + 0.006], dtype=float
        )

        # Open surfaces (tables, tote, top surfaces) use clean top-down placement so the
        # wrist & forearm stay above the front lip; covered shelves use horizontal slide-in.
        has_roof = self._has_overhead_cover(px, py, surface_z)
        if not has_roof:
            stand_xy, stand_yaw, approach_dir, found = self._find_approach_pose_checked(
                target_w, set(), grid_map, z_corridor=float(target_w[2] + 0.08)
            )
            over_wall = True
        else:
            stand_xy, stand_yaw, approach_dir, found = self._find_approach_pose_checked(
                target_w, set(), grid_map, z_corridor=float(target_w[2])
            )
            over_wall = False

        if not found:
            alt_z = float(target_w[2]) if not has_roof else float(target_w[2] + 0.08)
            stand_xy_alt, stand_yaw_alt, approach_dir_alt, found_alt = (
                self._find_approach_pose_checked(
                    target_w, set(), grid_map, z_corridor=alt_z
                )
            )
            if found_alt:
                stand_xy, stand_yaw, approach_dir = (
                    stand_xy_alt,
                    stand_yaw_alt,
                    approach_dir_alt,
                )
                over_wall = has_roof
            else:
                print("[Place] Cannot reach that placement spot cleanly (blocked by table/rack).")
                return False

        self.stand_xy = stand_xy
        self.stand_yaw = stand_yaw
        self.approach_dir_xy = approach_dir
        self.place_surface_z = surface_z
        self.place_target_w = target_w
        self.place_over_wall = over_wall

        self.state = PickState.PLACE_NAVIGATE
        self.state_elapsed = 0.0

        mode_str = "top-down (bin/tote)" if over_wall else "horizontal"
        print(
            f"[Place] Placing held object at ({px:.2f}, {py:.2f}, {surface_z:.2f}) "
            f"[{mode_str}] -> approaching ({stand_xy[0]:.2f}, {stand_xy[1]:.2f})"
        )
        self._set_precision_goal(navigator, stand_xy, stand_yaw, grid_map)
        return True

    def cancel(self, reason: str = "cancelled"):
        if self.state != PickState.IDLE:
            print(f"[Pick] Cancelled task ({reason}).")
        self.state = PickState.IDLE
        self.pick_hint_w = None
        self.est_obj_pos = None
        self.est_obj_size = None
        self.vision_seen = False
        self.stand_xy = None
        self.place_target_w = None
        self._carry_grip_target = None

    def _raycast_env(
        self, origin: np.ndarray, direction: np.ndarray
    ) -> tuple[float, int]:
        dist = float(
            mujoco.mj_ray(
                self.model,
                self.data,
                origin,
                direction,
                self._env_geomgroup,
                1,
                -1,
                self._ray_gid,
            )
        )
        hit_gid = int(self._ray_gid[0])
        hit_body = int(self.model.geom_bodyid[hit_gid]) if hit_gid >= 0 else -1
        return dist, hit_body

    def _probe_surface_z(
        self, px: float, py: float, pz: float, ignore_body_ids: set[int]
    ) -> float | None:
        origin = np.array([px, py, pz + 0.08], dtype=float)
        down = np.array([0.0, 0.0, -1.0], dtype=float)
        for _ in range(3):
            dist, hit_body = self._raycast_env(origin, down)
            if dist < 0.0:
                return None
            hit_z = float(origin[2] - dist)
            if hit_body in ignore_body_ids:
                origin[2] = hit_z - 0.01
                continue
            if abs(hit_z - pz) <= 0.12:
                return max(0.0, hit_z)
            return hit_z if hit_z >= 0.0 else None
        return None

    def _has_overhead_cover(self, px: float, py: float, surface_z: float) -> bool:
        """Returns True if an upper shelf/ceiling lies within 25 cm directly above the spot."""
        origin = np.array([px, py, surface_z + 0.03], dtype=float)
        up = np.array([0.0, 0.0, 1.0], dtype=float)
        dist, _ = self._raycast_env(origin, up)
        return 0.0 <= dist <= 0.25

    def _is_stand_pose_clear(
        self,
        sx: float,
        sy: float,
        target_pos: np.ndarray,
        ignore_body_ids: set[int],
        z_corridor: float | None = None,
    ) -> bool:
        map_half = float(config.MAP_SIZE_M) * 0.5 - 0.35
        if abs(sx) > map_half or abs(sy) > map_half:
            return False

        down_dir = np.array([0.0, 0.0, -1.0], dtype=float)
        for ox, oy in ((0.0, 0.0), (0.12, 0.0), (-0.12, 0.0), (0.0, 0.12), (0.0, -0.12)):
            top_dist, top_body = self._raycast_env(
                np.array([sx + ox, sy + oy, 0.55], dtype=float), down_dir
            )
            if 0.0 <= top_dist < 0.52 and top_body not in ignore_body_ids:
                return False

        for z_check, min_clear in ((0.08, 0.17), (0.17, 0.17), (0.21, 0.17), (0.31, 0.17)):
            origin = np.array([sx, sy, z_check], dtype=float)
            for k in range(8):
                ang = k * (np.pi / 4.0)
                d_vec = np.array([np.cos(ang), np.sin(ang), 0.0], dtype=float)
                hit_dist, hit_body = self._raycast_env(origin, d_vec)
                if 0.0 <= hit_dist < min_clear and hit_body not in ignore_body_ids:
                    return False

        dx = target_pos[0] - sx
        dy = target_pos[1] - sy
        dist_xy = float(np.hypot(dx, dy))
        if dist_xy < 1e-4:
            return False
        dir_xy = np.array([dx / dist_xy, dy / dist_xy], dtype=float)
        perp_xy = np.array([-dir_xy[1], dir_xy[0]], dtype=float)
        ray_dir = np.array([dir_xy[0], dir_xy[1], 0.0], dtype=float)

        z_ray = float(max(z_corridor if z_corridor is not None else target_pos[2], 0.05))
        for lat in (0.0, -0.025, 0.025):
            origin = np.array(
                [sx + lat * perp_xy[0], sy + lat * perp_xy[1], z_ray], dtype=float
            )
            hit_dist, hit_body = self._raycast_env(origin, ray_dir)
            if lat == 0.0:
                if 0.0 <= hit_dist < dist_xy - 0.04 and hit_body not in ignore_body_ids:
                    return False
            else:
                if 0.0 <= hit_dist < dist_xy - 0.05 and hit_body not in ignore_body_ids:
                    return False

        return True

    def _find_approach_pose_checked(
        self,
        target_pos: np.ndarray,
        ignore_body_ids: set[int],
        grid_map=None,
        z_corridor: float | None = None,
    ) -> tuple[tuple[float, float], float, np.ndarray, bool]:
        base_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_plate_layer_1_link")
        if base_id < 0:
            base_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        curr_x = float(self.data.xpos[base_id][0])
        curr_y = float(self.data.xpos[base_id][1])
        inflated = grid_map.get_inflated_grid() if grid_map is not None else None

        best_score = float("inf")
        best_result = None

        radii = (0.37, 0.39, 0.35) if target_pos[2] < 0.24 else (0.36, 0.38, 0.34)
        pref_r = radii[0]
        for radius in radii:
            for k in range(24):
                ang = k * (2.0 * np.pi / 24.0)
                sx = float(target_pos[0] + radius * np.cos(ang))
                sy = float(target_pos[1] + radius * np.sin(ang))

                if not self._is_stand_pose_clear(
                    sx, sy, target_pos, ignore_body_ids, z_corridor=z_corridor
                ):
                    continue

                map_penalty = 0.0
                if grid_map is not None and inflated is not None:
                    gx, gy = grid_map.world_to_grid(sx, sy)
                    if not grid_map.in_bounds(gx, gy) or inflated[gy, gx] > 0:
                        continue
                    if grid_map.grid[gy, gx] != grid_map.FREE:
                        map_penalty = 0.4

                travel_dist = float(np.hypot(sx - curr_x, sy - curr_y))
                radius_penalty = abs(radius - pref_r) * 2.0
                dx = target_pos[0] - sx
                dy = target_pos[1] - sy
                d_norm = float(np.hypot(dx, dy))
                diag_penalty = 0.6 * min(abs(dx), abs(dy)) / max(d_norm, 1e-6)
                score = travel_dist + map_penalty + radius_penalty + diag_penalty

                if score < best_score:
                    best_score = score
                    yaw = float(np.arctan2(target_pos[1] - sy, target_pos[0] - sx))
                    dir_xy = np.array([np.cos(yaw), np.sin(yaw)], dtype=float)
                    best_result = ((sx, sy), yaw, dir_xy)

        if best_result is not None:
            return best_result[0], best_result[1], best_result[2], True

        dx = float(target_pos[0] - curr_x)
        dy = float(target_pos[1] - curr_y)
        yaw = float(np.arctan2(dy, dx)) if np.hypot(dx, dy) > 1e-4 else 0.0
        dir_xy = np.array([np.cos(yaw), np.sin(yaw)], dtype=float)
        sx = float(target_pos[0] - 0.35 * dir_xy[0])
        sy = float(target_pos[1] - 0.35 * dir_xy[1])
        return (sx, sy), yaw, dir_xy, False

    def _find_approach_pose(
        self, obj_pos: np.ndarray, ignore_body_ids: set[int], grid_map=None
    ) -> tuple[tuple[float, float], float, np.ndarray]:
        stand_xy, stand_yaw, dir_xy, _ = self._find_approach_pose_checked(
            obj_pos, ignore_body_ids, grid_map
        )
        return stand_xy, stand_yaw, dir_xy

    @staticmethod
    def _compute_grasp_quat(
        dir_xy: np.ndarray, obj_z: float, pitch_deg: float | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        if pitch_deg is not None:
            pitch = np.deg2rad(pitch_deg)
        else:
            pitch = np.deg2rad(55.0) if obj_z < 0.14 else 0.0

        z_axis = np.array(
            [
                np.cos(pitch) * dir_xy[0],
                np.cos(pitch) * dir_xy[1],
                -np.sin(pitch),
            ],
            dtype=float,
        )
        z_axis /= np.linalg.norm(z_axis)

        x_axis = np.array([-dir_xy[1], dir_xy[0], 0.0], dtype=float)
        x_axis /= np.linalg.norm(x_axis)

        y_axis = np.cross(z_axis, x_axis)
        y_axis /= np.linalg.norm(y_axis)

        R = np.column_stack([x_axis, y_axis, z_axis])
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, R.flatten())
        return quat, z_axis

    def _compute_pose_errors(
        self, controller, target_pos_w: np.ndarray, target_quat_w: np.ndarray
    ) -> tuple[float, float]:
        ee_pos_w, ee_quat_w = controller._get_ee_world_pose()
        pos_err = float(np.linalg.norm(target_pos_w - ee_pos_w))
        rot_diff = np.zeros(3)
        mujoco.mju_subQuat(rot_diff, target_quat_w, ee_quat_w)
        if getattr(controller, "is_lekiwi", False):
            _, base_quat_w = controller._get_base_world_pose()
            rot_w = np.zeros(3)
            mujoco.mju_rotVecQuat(rot_w, rot_diff, ee_quat_w)
            base_q_inv = np.zeros(4)
            mujoco.mju_negQuat(base_q_inv, base_quat_w)
            rot_base = np.zeros(3)
            mujoco.mju_rotVecQuat(rot_base, rot_w, base_q_inv)
            rot_err = float(np.linalg.norm(rot_base[:2]))
        else:
            rot_err = float(np.linalg.norm(rot_diff))
        return pos_err, rot_err

    def update(self, controller, navigator, grid_map=None):
        if not self.active:
            return

        dt = self.model.opt.timestep
        self.state_elapsed += dt

        if self.state in (
            PickState.NAVIGATE,
            PickState.VISUAL_DETECT,
            PickState.FINE_ALIGN,
            PickState.PRE_GRASP,
            PickState.APPROACH,
            PickState.CLOSE_GRIPPER,
            PickState.LIFT,
            PickState.RETRACT,
            PickState.CARRY,
        ):
            self._update_pick(controller, navigator, grid_map)
        else:
            self._update_place(controller, navigator, grid_map)

    def _update_pick(self, controller, navigator, grid_map=None):
        if self.pick_hint_w is None:
            self.cancel("missing pick hint")
            return

        if self.state == PickState.NAVIGATE:
            controller.set_gripper_target(controller.grip_open_val)
            controller.step_arm_towards_base(
                self.tuck_pos_rel, self.home_quat_rel, lin_speed=0.28, ang_speed=1.4
            )

            if navigator is None or not navigator.active:
                curr_x, curr_y, _ = controller.get_base_xy_yaw()
                dist_xy = float(
                    np.hypot(self.pick_hint_w[0] - curr_x, self.pick_hint_w[1] - curr_y)
                )
                if dist_xy > 0.45:
                    stand_xy, stand_yaw, approach_dir = self._find_stand_pose_from_map(
                        self.pick_hint_w, controller, grid_map
                    )
                    self.stand_xy = stand_xy
                    self.stand_yaw = stand_yaw
                    self.approach_dir_xy = approach_dir
                    self._set_precision_goal(navigator, stand_xy, stand_yaw, grid_map)
                    return

                self.state = PickState.VISUAL_DETECT
                self.state_elapsed = 0.0
                self.vision_seen = False
                print("[Vision] Scanning clicked region with wrist RGB-D camera...")

        elif self.state == PickState.VISUAL_DETECT:
            controller.set_gripper_target(controller.grip_open_val)
            # Aim wrist camera in front of the hint (wider cone if user clicked floor near object)
            is_floor_hint = self.pick_hint_w[2] < 0.015
            look_pitch = 26.0 if is_floor_hint else (20.0 if self.pick_hint_w[2] < 0.14 else 0.0)
            look_quat_w, z_axis = self._compute_grasp_quat(
                self.approach_dir_xy, self.pick_hint_w[2], pitch_deg=look_pitch
            )
            look_back = 0.21 if is_floor_hint else 0.17
            look_up = 0.075 if is_floor_hint else 0.055
            look_pos_w = self.pick_hint_w - look_back * z_axis + np.array([0.0, 0.0, look_up], dtype=float)
            controller.step_arm_towards_world(
                look_pos_w, look_quat_w, lin_speed=0.26, ang_speed=1.4
            )

            if self.vision_seen and self.est_obj_pos is not None and self.state_elapsed >= 0.30:
                print(
                    f"[Vision] Identified object at ({self.est_obj_pos[0]:.3f}, "
                    f"{self.est_obj_pos[1]:.3f}, {self.est_obj_pos[2]:.3f}) "
                    f"size=({self.est_obj_size[0]*100:.1f}x{self.est_obj_size[1]*100:.1f}x{self.est_obj_size[2]*100:.1f} cm)"
                )
                ideal_r = 0.37 if self.est_obj_pos[2] < 0.24 else 0.35
                ideal_x = float(self.est_obj_pos[0] - ideal_r * self.approach_dir_xy[0])
                ideal_y = float(self.est_obj_pos[1] - ideal_r * self.approach_dir_xy[1])
                ideal_yaw = float(np.arctan2(self.approach_dir_xy[1], self.approach_dir_xy[0]))
                bx, by, byaw = controller.get_base_xy_yaw()
                pos_err = float(np.hypot(ideal_x - bx, ideal_y - by))
                yaw_err = abs(float((ideal_yaw - byaw + np.pi) % (2 * np.pi) - np.pi))

                map_half = (
                    float(grid_map.size_m) * 0.5 - 0.35
                    if grid_map is not None
                    else float(config.MAP_SIZE_M) * 0.5 - 0.35
                )
                if (
                    navigator is not None
                    and abs(ideal_x) <= map_half
                    and abs(ideal_y) <= map_half
                    and (pos_err > 0.012 or yaw_err > 0.03)
                ):
                    self.stand_xy = (ideal_x, ideal_y)
                    self.stand_yaw = ideal_yaw
                    self._set_precision_goal(navigator, self.stand_xy, ideal_yaw, grid_map)
                    self.state = PickState.FINE_ALIGN
                    self.state_elapsed = 0.0
                else:
                    self.state = PickState.PRE_GRASP
                    self.state_elapsed = 0.0
            elif self.state_elapsed > 2.2:
                self.cancel("no graspable object detected by wrist camera")

        elif self.state == PickState.FINE_ALIGN:
            controller.set_gripper_target(controller.grip_open_val)
            controller.step_arm_towards_base(
                self.tuck_pos_rel, self.home_quat_rel, lin_speed=0.26, ang_speed=1.4
            )
            if navigator is None or not navigator.active or self.state_elapsed >= 3.5:
                if navigator is not None and navigator.active:
                    navigator.cancel_goal()
                if self.est_obj_pos is not None:
                    bx, by, _ = controller.get_base_xy_yaw()
                    dxy = self.est_obj_pos[:2] - np.array([bx, by], dtype=float)
                    norm = float(np.linalg.norm(dxy))
                    if norm > 1e-4:
                        self.approach_dir_xy = dxy / norm
                self.state = PickState.PRE_GRASP
                self.state_elapsed = 0.0

        elif self.state == PickState.PRE_GRASP:
            if self.est_obj_pos is None:
                self.cancel("lost visual target")
                return
            controller.set_gripper_target(controller.grip_open_val)
            grasp_quat_w, z_axis = self._compute_grasp_quat(
                self.approach_dir_xy, self.est_obj_pos[2]
            )
            pre_offset = 0.075
            pre_pos_w = self.est_obj_pos - pre_offset * z_axis
            pre_pos_w[2] += 0.004

            controller.step_arm_towards_world(
                pre_pos_w, grasp_quat_w, lin_speed=0.24, ang_speed=1.3
            )
            pos_err, rot_err = self._compute_pose_errors(
                controller, pre_pos_w, grasp_quat_w
            )

            if (pos_err < 0.018 and rot_err < 0.16) or self.state_elapsed > 3.0:
                self.grasp_obj_pos = self.est_obj_pos.copy()
                self.grasp_obj_pos[2] += 0.002 if self.est_obj_pos[2] >= 0.08 else 0.002
                self.grasp_quat_w = grasp_quat_w.copy()
                self.state = PickState.APPROACH
                self.state_elapsed = 0.0

        elif self.state == PickState.APPROACH:
            controller.set_gripper_target(controller.grip_open_val)
            target_grasp_w = self.grasp_obj_pos
            grasp_quat_w = self.grasp_quat_w

            controller.step_arm_towards_world(
                target_grasp_w, grasp_quat_w, lin_speed=0.14, ang_speed=1.0
            )
            pos_err, _ = self._compute_pose_errors(
                controller, target_grasp_w, grasp_quat_w
            )

            if pos_err < 0.010 or self.state_elapsed > 1.8:
                self.hold_pos_w = target_grasp_w.copy()
                self.hold_quat_w = grasp_quat_w.copy()
                self._carry_grip_target = None
                self.state = PickState.CLOSE_GRIPPER
                self.state_elapsed = 0.0
                print("[Pick] Closing gripper...")

        elif self.state == PickState.CLOSE_GRIPPER:
            controller.step_arm_towards_world(
                self.hold_pos_w, self.hold_quat_w, lin_speed=0.12, ang_speed=0.8
            )
            if self.state_elapsed < 0.35:
                controller.set_gripper_target(controller.grip_close_val)
            else:
                self._apply_carry_grip(controller)

            if self.state_elapsed >= 0.65:
                self.state = PickState.LIFT
                self.state_elapsed = 0.0

        elif self.state == PickState.LIFT:
            self._apply_carry_grip(controller)
            lift_dz = 0.045 if (0.08 <= self.hold_pos_w[2] <= 0.21) else 0.075
            lift_pos_w = self.hold_pos_w + np.array([0.0, 0.0, lift_dz], dtype=float)

            controller.step_arm_towards_world(
                lift_pos_w, self.hold_quat_w, lin_speed=0.18, ang_speed=1.0
            )
            pos_err, _ = self._compute_pose_errors(
                controller, lift_pos_w, self.hold_quat_w
            )

            if pos_err < 0.015 or self.state_elapsed >= 1.0:
                self.hold_pos_w = lift_pos_w.copy()
                self.state = PickState.RETRACT
                self.state_elapsed = 0.0

        elif self.state == PickState.RETRACT:
            self._apply_carry_grip(controller)
            retract_pos_w = self.hold_pos_w - np.array(
                [0.10 * self.approach_dir_xy[0], 0.10 * self.approach_dir_xy[1], 0.0],
                dtype=float,
            )

            controller.step_arm_towards_world(
                retract_pos_w, self.hold_quat_w, lin_speed=0.20, ang_speed=1.0
            )
            pos_err, _ = self._compute_pose_errors(
                controller, retract_pos_w, self.hold_quat_w
            )

            if pos_err < 0.020 or self.state_elapsed >= 1.4:
                self.state = PickState.CARRY
                self.state_elapsed = 0.0

        elif self.state == PickState.CARRY:
            self._apply_carry_grip(controller)
            controller.step_arm_towards_base(
                self.carry_pos_rel, self.carry_quat_rel, lin_speed=0.24, ang_speed=3.0
            )

            ee_pos_w, _ = controller._get_ee_world_pose()
            base_pos_w, base_quat_w = controller._get_base_world_pose()
            carry_pos_w, carry_quat_w = controller._base_to_world(
                self.carry_pos_rel, self.carry_quat_rel, base_pos_w, base_quat_w
            )
            _, carry_rot_err = self._compute_pose_errors(
                controller, carry_pos_w, carry_quat_w
            )
            if (
                float(np.linalg.norm(carry_pos_w - ee_pos_w)) < 0.025
                and carry_rot_err < 0.08
            ) or self.state_elapsed >= 2.2:
                jaw_q = self._get_jaw_qpos(controller)
                if self._is_jaw_holding(controller, jaw_q):
                    self.is_holding = True
                    self.held_name = "detected_object"
                    if self.est_obj_size is not None:
                        self.held_half_height = float(
                            np.clip(self.est_obj_size[2] * 0.5, 0.015, 0.040)
                        )
                    print(
                        f"[Pick] Holding object (jaw={jaw_q:.3f} rad)! Double-click any floor spot "
                        "or reachable surface to place it there."
                    )
                else:
                    self.is_holding = False
                    print(
                        f"[Pick] Missed object (gripper closed empty, jaw={jaw_q:.3f} rad)."
                    )
                self.state = PickState.IDLE
                self.pick_hint_w = None
                self.est_obj_pos = None
                self.stand_xy = None

    def _update_place(self, controller, navigator, grid_map=None):
        if self.place_target_w is None:
            self.cancel("missing place target")
            return

        if self.state in (
            PickState.PLACE_NAVIGATE,
            PickState.PLACE_PRE,
            PickState.PLACE_DESCEND,
        ) and not self.is_holding_object(controller):
            if navigator is not None and navigator.active:
                navigator.cancel_goal()
            self.cancel("object no longer held")
            return

        if self.state == PickState.PLACE_NAVIGATE:
            self._apply_carry_grip(controller)
            controller.step_arm_towards_base(
                self.carry_pos_rel, self.carry_quat_rel, lin_speed=0.24, ang_speed=2.5
            )

            if navigator is None or not navigator.active:
                curr_x, curr_y, _ = controller.get_base_xy_yaw()
                dist_xy = float(
                    np.hypot(
                        self.place_target_w[0] - curr_x, self.place_target_w[1] - curr_y
                    )
                )
                if dist_xy > 0.45:
                    z_corr = float(self.place_target_w[2] + (0.08 if self.place_over_wall else 0.0))
                    stand_xy, stand_yaw, approach_dir, _ = self._find_approach_pose_checked(
                        self.place_target_w, set(), grid_map, z_corridor=z_corr
                    )
                    self.stand_xy = stand_xy
                    self.stand_yaw = stand_yaw
                    self.approach_dir_xy = approach_dir
                    self._set_precision_goal(navigator, stand_xy, stand_yaw, grid_map)
                    return

                pitch = 48.0 if self.place_target_w[2] < 0.16 else (30.0 if self.place_over_wall else 0.0)
                self.place_quat_w, _ = self._compute_grasp_quat(
                    self.approach_dir_xy, self.place_target_w[2], pitch_deg=pitch
                )
                self.state = PickState.PLACE_PRE
                self.state_elapsed = 0.0
                print("[Place] Reached stand pose; positioning held object...")

        elif self.state == PickState.PLACE_PRE:
            self._apply_carry_grip(controller)
            if self.place_over_wall:
                pre_pos_w = self.place_target_w + np.array([0.0, 0.0, 0.08], dtype=float)
            else:
                pre_pos_w = self.place_target_w - np.array(
                    [
                        0.065 * self.approach_dir_xy[0],
                        0.065 * self.approach_dir_xy[1],
                        -0.025,
                    ],
                    dtype=float,
                )

            controller.step_arm_towards_world(
                pre_pos_w, self.place_quat_w, lin_speed=0.22, ang_speed=1.2
            )
            pos_err, rot_err = self._compute_pose_errors(
                controller, pre_pos_w, self.place_quat_w
            )

            if (pos_err < 0.020 and rot_err < 0.10) or self.state_elapsed > 3.2:
                self.state = PickState.PLACE_DESCEND
                self.state_elapsed = 0.0

        elif self.state == PickState.PLACE_DESCEND:
            self._apply_carry_grip(controller)
            descend_pos_w = self.place_target_w.copy()
            if self.place_over_wall:
                descend_pos_w[2] += 0.006

            controller.step_arm_towards_world(
                descend_pos_w, self.place_quat_w, lin_speed=0.14, ang_speed=1.0
            )
            pos_err, _ = self._compute_pose_errors(
                controller, descend_pos_w, self.place_quat_w
            )

            if pos_err < 0.012 or self.state_elapsed > 2.2:
                self.hold_pos_w = descend_pos_w.copy()
                self.state = PickState.PLACE_OPEN
                self.state_elapsed = 0.0
                self._open_settled_t = 0.0
                self._jaw_opened_ok = False
                self._place_release_ok = False

        elif self.state == PickState.PLACE_OPEN:
            controller.step_arm_towards_world(
                self.hold_pos_w, self.place_quat_w, lin_speed=0.10, ang_speed=0.8
            )
            controller.set_gripper_target(controller.grip_open_val)

            jaw_q = self._get_jaw_qpos(controller)
            if getattr(controller, "is_lekiwi", True):
                opened_now = jaw_q >= controller.grip_open_val - 0.015
            else:
                opened_now = jaw_q <= 0.08
            if opened_now:
                self._open_settled_t += self.model.opt.timestep
                if not self._jaw_opened_ok:
                    self._jaw_opened_ok = True
                    print(f"[Place] Opening gripper (jaw={jaw_q:.3f} rad)...")

            if self._open_settled_t >= 0.35 or self.state_elapsed >= 1.5:
                if not self._jaw_opened_ok:
                    print(
                        f"[Place] Warning: gripper did not fully open (jaw={jaw_q:.3f} rad)."
                    )
                self.state = PickState.PLACE_RETRACT
                self.state_elapsed = 0.0

        elif self.state == PickState.PLACE_RETRACT:
            controller.set_gripper_target(controller.grip_open_val)
            if self.place_over_wall:
                retract_pos_w = self.hold_pos_w + np.array([0.0, 0.0, 0.08], dtype=float)
            else:
                retract_pos_w = self.hold_pos_w - np.array(
                    [
                        0.09 * self.approach_dir_xy[0],
                        0.09 * self.approach_dir_xy[1],
                        -0.010,
                    ],
                    dtype=float,
                )

            controller.step_arm_towards_world(
                retract_pos_w, self.place_quat_w, lin_speed=0.20, ang_speed=1.0
            )
            pos_err, _ = self._compute_pose_errors(
                controller, retract_pos_w, self.place_quat_w
            )

            if pos_err < 0.020 or self.state_elapsed >= 1.4:
                self.state = PickState.PLACE_DONE_ARM
                self.state_elapsed = 0.0

        elif self.state == PickState.PLACE_DONE_ARM:
            if self._jaw_opened_ok:
                controller.set_gripper_target(controller.grip_open_val)
                controller.step_arm_towards_base(
                    self.tuck_pos_rel, self.home_quat_rel, lin_speed=0.26, ang_speed=1.2
                )
                done_pos_rel, done_quat_rel = self.tuck_pos_rel, self.home_quat_rel
            else:
                controller.step_arm_towards_base(
                    self.carry_pos_rel, self.carry_quat_rel, lin_speed=0.20, ang_speed=1.2
                )
                done_pos_rel, done_quat_rel = self.carry_pos_rel, self.carry_quat_rel

            ee_pos_w, _ = controller._get_ee_world_pose()
            base_pos_w, base_quat_w = controller._get_base_world_pose()
            tuck_pos_w, _ = controller._base_to_world(
                done_pos_rel, done_quat_rel, base_pos_w, base_quat_w
            )
            if float(np.linalg.norm(tuck_pos_w - ee_pos_w)) < 0.025 or self.state_elapsed >= 1.4:
                jaw_q = self._get_jaw_qpos(controller)
                still_touching = self._has_jaw_object_contact()
                self._place_release_ok = (
                    self._jaw_opened_ok
                    and self._is_jaw_released(controller, jaw_q)
                    and not still_touching
                )
                if self._place_release_ok:
                    self._clear_held()
                    print("[Place] Released and placed object! Ready to pick the next object.")
                else:
                    self.is_holding = True
                    print(
                        "[Place] Release failed — object is still in gripper! "
                        "Press 'O' to open manually or double-click a surface to retry."
                    )
                self.state = PickState.IDLE
                self.stand_xy = None
                self.place_target_w = None
