"""4-Wing Revolving Door actor & synchronized transit controller for Objective 4 Combined.

Ported and adapted from Jaishankar's `Revolving_door` + `door_pass_cmd` workflow to fit ODC3 cleanly:
- Attaches a scaled 4-wing glass revolving door (`r_outer = 0.72m`, `r_ride = 0.43m`) into the
  ODC3 North-East gateway `(6.94, 2.00)` with glass wing-walls sealing out to `border_right` and
  `center_pod_5` so autonomous navigation must pass directly through the revolving door.
- Provides `RevolvingDoorController` which drives the constant-velocity door actuator and computes
  phase-synchronized staging, circular quadrant riding (with tangential feedforward velocity),
  and clean exit commands whenever a navigation goal lies across the door.
"""

from __future__ import annotations

import math
import os
import mujoco
import numpy as np

COMB_DIR = os.path.dirname(os.path.abspath(__file__))
REVOLVING_DOOR_XML = os.path.join(COMB_DIR, "revolving_door.xml")

# ODC3 gateway center (aligned cleanly with North corridor mouth while keeping >= 0.71m
# diagonal clearance from row4_u_6 corner (6.05, 2.55) and sealing East Bay against center_pod_5)
ODC3_DOOR_XY = (7.00, 1.65)
DOOR_OUTER_RADIUS = 0.69
DOOR_RIDE_RADIUS = 0.39
DOOR_DEFAULT_SPEED = 0.45  # rad/s (CCW positive)

WEST_PARTITION_SEGS = (
    ((6.31, 1.65), (6.31, 1.30)),
    ((6.31, 1.30), (6.40, 1.24)),
    ((6.40, 1.24), (6.40, 0.46)),
)


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def inject_revolving_door(
    spec: mujoco.MjSpec,
    door_xy: tuple[float, float] = ODC3_DOOR_XY,
    prefix: str = "revdoor_",
    add_partition_walls: bool = True,
) -> None:
    """Attach the 4-wing revolving door and optional ODC3 glass partition wing-walls to `spec`."""
    if not os.path.isfile(REVOLVING_DOOR_XML):
        raise FileNotFoundError(f"Missing revolving door XML: {REVOLVING_DOOR_XML}")

    dx, dy = float(door_xy[0]), float(door_xy[1])
    d_spec = mujoco.MjSpec.from_file(REVOLVING_DOOR_XML)
    mount = spec.worldbody.add_body(name=f"{prefix}mount", pos=[dx, dy, 0.0])
    spec.attach(d_spec, frame=mount.add_frame(), prefix=prefix)

    if add_partition_walls:
        # Seal East side to ODC3 border_right (x=7.705) and West side down to center_pod_5 desk (x=6.38, y=0.46)
        part_body = spec.worldbody.add_body(name=f"{prefix}partitions", pos=[0.0, 0.0, 0.0])
        glass_mat = "wall_glass" if spec.material("wall_glass") is not None else None
        post_mat = "wall_frame" if spec.material("wall_frame") is not None else None

        # East seal: from drum outer edge (7.00 + 0.685 = 7.685) to border_right (7.71)
        part_body.add_geom(
            name=f"{prefix}east_seal",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[7.692, dy, 0.74],
            size=[0.022, 0.012, 0.74],
            material=glass_mat,
            condim=3,
        )
        # West glass partition connecting drum outer edge (6.31, 1.65) -> (6.31, 1.30) -> (6.40, 1.24) -> (6.40, 0.46)
        # Always stays outside r >= 0.72m from (7.00, 1.65) and clears center_pod_5_back_right_chair!
        segs = (
            ("west_outer_wall", WEST_PARTITION_SEGS[0][0], WEST_PARTITION_SEGS[0][1]),
            ("west_cross_wall", WEST_PARTITION_SEGS[1][0], WEST_PARTITION_SEGS[1][1]),
            ("west_south_wall", WEST_PARTITION_SEGS[2][0], WEST_PARTITION_SEGS[2][1]),
        )
        for sname, (x0, y0), (x1, y1) in segs:
            seg_len = math.hypot(x1 - x0, y1 - y0)
            seg_ang = math.atan2(y1 - y0, x1 - x0)
            part_body.add_geom(
                name=f"{prefix}{sname}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[(x0 + x1) * 0.5, (y0 + y1) * 0.5, 0.74],
                euler=[0.0, 0.0, seg_ang],
                size=[seg_len * 0.5 + 0.008, 0.010, 0.74],
                material=glass_mat,
                condim=3,
            )
        for pname, px, py in (
            ("east_seal_post", 7.70, dy),
            ("west_drum_post", 6.31, dy),
            ("west_outer_post", 6.31, 1.30),
            ("west_corner_post", 6.40, 1.24),
            ("west_desk_post", 6.40, 0.46),
        ):
            part_body.add_geom(
                name=f"{prefix}{pname}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[px, py, 0.74],
                size=[0.018, 0.74, 0.0],
                material=post_mat,
                condim=3,
            )


def apply_door_costmap_mask(
    static_occ: np.ndarray,
    unknown_mask: np.ndarray | None,
    grid_map,
    door_zones: list[tuple[float, float, float]],
) -> None:
    """Clear moving-wing clutter inside portals while stamping static drum flanks & partition walls."""
    dim = int(grid_map.dim)
    res = float(grid_map.res)
    origin = float(grid_map.origin)
    for dcx, dcy, _ in door_zones:
        wing_r, spindle_r = 0.64, 0.08
        hx_lim, hy_lim = 0.48, 0.84
        gx0, gy0 = grid_map.world_to_grid(dcx - 0.82, dcy - hy_lim)
        gx1, gy1 = grid_map.world_to_grid(dcx + 0.82, dcy + hy_lim)
        x0, x1 = max(0, gx0), min(dim, gx1 + 1)
        y0, y1 = max(0, gy0), min(dim, gy1 + 1)
        if x0 < x1 and y0 < y1:
            xs = origin + (np.arange(x0, x1) + 0.5) * res
            ys = origin + (np.arange(y0, y1) + 0.5) * res
            gx_w, gy_w = np.meshgrid(xs, ys)
            r2 = (gx_w - dcx) ** 2 + (gy_w - dcy) ** 2
            in_portal = (np.abs(gx_w - dcx) <= hx_lim) & (np.abs(gy_w - dcy) <= hy_lim)
            in_sweep = (r2 <= (wing_r ** 2)) | in_portal
            in_spindle = r2 <= (spindle_r ** 2)
            in_drum_flank = (r2 >= (0.64 ** 2)) & (r2 <= (0.76 ** 2)) & (np.abs(gy_w - dcy) <= 0.32)
            in_east_seal = (gx_w >= dcx + 0.64) & (gx_w <= dcx + 0.78) & (np.abs(gy_w - dcy) <= 0.08)
            static_occ[y0:y1, x0:x1][in_sweep] = False
            static_occ[y0:y1, x0:x1][in_spindle | in_drum_flank | in_east_seal] = True
            if unknown_mask is not None:
                unknown_mask[y0:y1, x0:x1][in_sweep | in_drum_flank | in_east_seal] = False

        for (ax, ay), (bx, by) in WEST_PARTITION_SEGS:
            for t in np.linspace(0.0, 1.0, 16):
                wx_g, wy_g = grid_map.world_to_grid(ax + t * (bx - ax), ay + t * (by - ay))
                if 0 <= wx_g < dim and 0 <= wy_g < dim:
                    static_occ[wy_g, wx_g] = True
                    if unknown_mask is not None:
                        unknown_mask[wy_g, wx_g] = False


class RevolvingDoorController:
    """Drives revolving door velocity actuator and guides LeKiwi/TidyBot through open quadrants."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        door_xy: tuple[float, float] = ODC3_DOOR_XY,
        speed: float = DOOR_DEFAULT_SPEED,
        prefix: str = "revdoor_",
        max_lin_speed: float = 0.55,
        max_ang_speed: float = 1.4,
    ) -> None:
        self.model = model
        self.data = data
        self.speed = float(speed)
        self.max_lin_speed = float(max_lin_speed)
        self.max_ang_speed = float(max_ang_speed)
        self.doors: list[dict] = []

        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}door_hinge")
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{prefix}door_vel")
        if jid >= 0 and aid >= 0:
            self.doors.append(
                {
                    "prefix": prefix,
                    "xy": (float(door_xy[0]), float(door_xy[1])),
                    "outer_r": DOOR_OUTER_RADIUS,
                    "ride_r": DOOR_RIDE_RADIUS,
                    "qpos_adr": int(model.jnt_qposadr[jid]),
                    "dof_adr": int(model.jnt_dofadr[jid]),
                    "act_id": int(aid),
                    "speed": float(speed),
                    "slot": None,  # None=outside/waiting, 0..3=riding quadrant, -1=exiting
                    "dir_y": 1.0,
                    "side": 1.0,
                }
            )
        self.enabled = len(self.doors) > 0
        self.status_msg = "inactive" if not self.enabled else f"spinning ({self.speed:+.2f} rad/s)"
        self._zero_was_down = False

    def reset(self) -> None:
        for d in self.doors:
            d["slot"] = None
            d["dir_y"] = 1.0
            d["side"] = 1.0

    def get_door_zones(self) -> list[tuple[float, float, float]]:
        return [(d["xy"][0], d["xy"][1], d["outer_r"] + 0.08) for d in self.doors]

    def get_door_omegas(self) -> list[float]:
        return [float(self.data.qvel[d["dof_adr"]]) for d in self.doors]

    def is_passing(self) -> bool:
        return any(d["slot"] is not None for d in self.doors)

    def step_actuators(self, pressed_keys: set | None = None, controller_target_ctrl=None) -> None:
        if not self.enabled:
            return
        if pressed_keys is not None:
            k0 = "0" in pressed_keys
            if k0 and not self._zero_was_down:
                for d in self.doors:
                    d["speed"] = 0.0 if abs(d["speed"]) > 1e-3 else self.speed
                print(f"[RevolvingDoor] Speed -> {self.doors[0]['speed']:+.2f} rad/s")
            self._zero_was_down = k0

        for d in self.doors:
            spd = d["speed"]
            if controller_target_ctrl is not None:
                controller_target_ctrl[d["act_id"]] = spd
            self.data.ctrl[d["act_id"]] = spd

    def _world_to_body_cmd(
        self,
        rx: float,
        ry: float,
        ryaw: float,
        tx: float,
        ty: float,
        target_yaw: float,
        vx_ff: float = 0.0,
        vy_ff: float = 0.0,
    ) -> tuple[float, float, float]:
        vx_w = 2.2 * (tx - rx) + vx_ff
        vy_w = 2.2 * (ty - ry) + vy_ff
        sp = math.hypot(vx_w, vy_w)
        if sp > self.max_lin_speed:
            scale = self.max_lin_speed / sp
            vx_w *= scale
            vy_w *= scale
        c, s = math.cos(ryaw), math.sin(ryaw)
        vx_b = c * vx_w + s * vy_w
        vy_b = -s * vx_w + c * vy_w
        yaw_err = _wrap_angle(target_yaw - ryaw)
        wz = max(-self.max_ang_speed, min(self.max_ang_speed, 2.2 * yaw_err))
        return float(vx_b), float(vy_b), float(wz)

    def compute_pass_command(
        self,
        rx: float,
        ry: float,
        ryaw: float,
        goal_xy: tuple[float, float] | None,
        waypoints: list[tuple[float, float]] | None = None,
    ) -> tuple[float, float, float] | None:
        """Return body-frame (vx, vy, wz) override when transiting a revolving door, else None."""
        if not self.enabled or goal_xy is None:
            self.reset()
            return None

        gx, gy = float(goal_xy[0]), float(goal_xy[1])
        for d in sorted(self.doors, key=lambda item: math.hypot(rx - item["xy"][0], ry - item["xy"][1])):
            cx, cy = d["xy"]
            outer_r = d["outer_r"]
            ride_r = d["ride_r"]
            dist_c = math.hypot(rx - cx, ry - cy)

            # Determine whether current path/goal actually intends to cross this door
            target_y = gy
            if d["slot"] is None:
                if abs(rx - cx) > 1.25 or abs(ry - cy) > 1.65:
                    continue
                if waypoints and len(waypoints) >= 2:
                    # Only activate when planned waypoints cross `y = cy` through the door aperture
                    robot_side = 1.0 if ry >= cy else -1.0
                    crossed_y = None
                    saw_door = False
                    for wx, wy in waypoints:
                        if math.hypot(wx - cx, wy - cy) <= outer_r + 0.40:
                            saw_door = True
                        if saw_door and (wy - cy) * robot_side < -0.25:
                            crossed_y = float(wy)
                            break
                    if crossed_y is None:
                        continue
                    target_y = crossed_y
                else:
                    same_side = (ry - cy) * (gy - cy) >= 0.0
                    if same_side and dist_c > outer_r + 0.10:
                        continue

            theta = float(self.data.qpos[d["qpos_adr"]])
            omega = float(self.data.qvel[d["dof_adr"]])

            if abs(omega) < 0.05:
                self.status_msg = "waiting for door rotation"
                return (0.0, 0.0, 0.0)

            if d["slot"] is None:
                dir_y = 1.0 if target_y > cy else -1.0
                # Choose entrance half where blades sweep in travel direction `dir_y`
                side = 1.0 if (omega * dir_y) >= 0.0 else -1.0
                d["dir_y"] = dir_y
                d["side"] = side
            else:
                dir_y = float(d["dir_y"])
                side = float(d["side"])
            face_yaw = math.pi * 0.5 if dir_y > 0 else -math.pi * 0.5

            # Phase 0: Stage outside entrance and wait for an aligned open quadrant
            if d["slot"] is None:
                wait_x = cx + side * ride_r
                wait_y = cy - dir_y * (outer_r + 0.22)
                if math.hypot(rx - wait_x, ry - wait_y) > 0.18 or abs(_wrap_angle(face_yaw - ryaw)) > 0.25:
                    self.status_msg = "staging at door entrance"
                    return self._world_to_body_cmd(rx, ry, ryaw, wait_x, wait_y, face_yaw)

                entry_ang = (0.0 if side > 0.0 else math.pi) - math.copysign(0.68, omega)
                for k in range(4):
                    ang = theta + k * (math.pi * 0.5) + (math.pi * 0.25)
                    if abs(_wrap_angle(ang - entry_ang)) < 0.22:
                        d["slot"] = k
                        self.status_msg = f"entering quadrant #{k}"
                        break
                if d["slot"] is None:
                    self.status_msg = "waiting for open quadrant"
                return (0.0, 0.0, 0.0)

            # Phase 2: Drive clear past exit portal before resuming normal planner
            exit_x = cx + side * 0.20
            exit_y = cy + dir_y * (outer_r + 0.16)
            exit_yaw = math.atan2(gy - ry, gx - rx) if math.hypot(gx - rx, gy - ry) > 0.25 else face_yaw
            if d["slot"] == -1:
                if dir_y * (ry - cy) >= (outer_r + 0.14):
                    d["slot"] = None
                    self.status_msg = "exited door"
                    continue
                self.status_msg = "exiting door"
                return self._world_to_body_cmd(rx, ry, ryaw, exit_x, exit_y, exit_yaw)

            # Phase 1: Ride smoothly along arc inside chosen quadrant until exit side
            ang = theta + int(d["slot"]) * (math.pi * 0.5) + (math.pi * 0.25)
            if dir_y * math.sin(ang) >= 0.72:
                d["slot"] = -1
                self.status_msg = "exiting door"
                return self._world_to_body_cmd(rx, ry, ryaw, exit_x, exit_y, exit_yaw)

            tx = cx + ride_r * math.cos(ang)
            ty = cy + ride_r * math.sin(ang)
            vx_ff = -ride_r * omega * math.sin(ang)
            vy_ff = ride_r * omega * math.cos(ang)
            self.status_msg = f"riding quadrant #{d['slot']}"
            return self._world_to_body_cmd(rx, ry, ryaw, tx, ty, face_yaw, vx_ff=vx_ff, vy_ff=vy_ff)

        return None
