"""Scene composition helpers for Objective 4 Combined:
- Dual robot support (1: LeKiwi, 2: Stanford TidyBot) without importing objective_2
- IMU sensor injection for EKF odometry/SLAM
- Makes ALL 48 existing ODC3 chairs dynamically selectable & movable (no extra chair spawned on ODC3);
  keeps Ergochair fallback when running in `warehouse`
- Optional ODC3 floor Pick & Place props + drop pads, or ODC3 change-detection props
"""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
import mujoco
import numpy as np

COMB_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(COMB_DIR)
CHAIR_XML = os.path.join(COMB_DIR, "ergochair.xml")

ROBOT_ALIASES = {
    "1": "lekiwi",
    "lekiwi": "lekiwi",
    "2": "tidybot",
    "tidybot": "tidybot",
    "stanford": "tidybot",
    "standford": "tidybot",
}

ROBOT_PROFILES = {
    "lekiwi": {
        "label": "LeKiwi Robot",
        "xml_file": "lekiwi_robot.xml",
        "map_robot_radius": 0.20,
        "max_z_clearance": 0.48,
        "lidar_max_z": 0.55,
        "arm_qpos": None,
        "has_wrist_camera": True,
    },
    "tidybot": {
        "label": "Stanford TidyBot",
        "xml_file": "tidybot.xml",
        "map_robot_radius": 0.28,
        "max_z_clearance": 1.10,
        "lidar_max_z": 1.25,
        "arm_qpos": [0.0, 0.25, 0.0, 1.35, 0.0, 0.70, 1.57],
        "has_wrist_camera": True,
    },
}

ODC3_DEMO_PROPS = [
    ("floor_red_box", "box", (6.75, -1.10, 0.06), (0.065, 0.065, 0.06), "0.92 0.16 0.16 1"),
    ("floor_blue_cyl", "cylinder", (6.75, 1.10, 0.065), (0.058, 0.065), "0.14 0.45 0.92 1"),
    ("floor_green_box", "box", (5.20, -1.70, 0.06), (0.065, 0.065, 0.06), "0.16 0.80 0.28 1"),
    ("floor_orange_box", "box", (3.10, -2.30, 0.06), (0.065, 0.065, 0.06), "0.95 0.50 0.12 1"),
    ("floor_yellow_box", "box", (4.80, 1.70, 0.06), (0.065, 0.065, 0.06), "0.95 0.82 0.14 1"),
    ("floor_purple_box", "box", (1.90, 2.30, 0.06), (0.065, 0.065, 0.06), "0.70 0.22 0.86 1"),
]

# Compact jaw-sized graspable objects on the ODC3 floor + low drop pads for Pick & Place demos
ODC3_PICK_PROPS = [
    ("pick_red_cube", "box", (6.50, -0.35, 0.022), (0.016, 0.016, 0.022), "0.94 0.16 0.16 1"),
    ("pick_green_cube", "box", (6.50, 0.35, 0.022), (0.016, 0.016, 0.022), "0.16 0.82 0.28 1"),
    ("pick_blue_cyl", "cylinder", (6.15, -1.65, 0.024), (0.015, 0.024), "0.14 0.45 0.95 1"),
    ("pick_yellow_cube", "box", (6.15, 1.65, 0.022), (0.016, 0.016, 0.022), "0.96 0.82 0.12 1"),
]

ODC3_DROP_PADS = [
    ("floor_drop_pad_green", (6.50, 0.85, 0.035), (0.18, 0.18, 0.035), "0.18 0.72 0.34 1"),
    ("floor_drop_pad_amber", (6.10, -2.05, 0.035), (0.18, 0.18, 0.035), "0.92 0.62 0.14 1"),
]


def resolve_robot_choice(raw_robot: str | None, env_name: str, headless: bool) -> str:
    """Resolve CLI `--robot` or default cleanly."""
    if raw_robot is not None:
        key = raw_robot.strip().lower()
        if key not in ROBOT_ALIASES:
            raise ValueError(f"Invalid --robot '{raw_robot}'. Use 1/lekiwi or 2/tidybot.")
        return ROBOT_ALIASES[key]
    return "lekiwi" if headless else "lekiwi"


def _apply_base_spawn(model: mujoco.MjModel, data: mujoco.MjData, pose_xyyaw: tuple[float, float, float]) -> None:
    """Place robot at requested (x, y, yaw) across joint_x/joint_y/joint_th."""
    x, y, yaw = float(pose_xyyaw[0]), float(pose_xyyaw[1]), float(pose_xyyaw[2])
    for jname, val in (("joint_x", x), ("joint_y", y), ("joint_th", yaw)):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            data.qpos[int(model.jnt_qposadr[jid])] = val
    for aname, val in (("joint_x", x), ("joint_y", y), ("joint_th", yaw)):
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
        if aid >= 0:
            data.ctrl[aid] = val
    mujoco.mj_forward(model, data)


def load_combined_model(
    scene_xml_path: str,
    robot_type: str = "lekiwi",
    add_dynamic_chair: bool = False,
    chair_xy: tuple[float, float] | None = None,
    inject_odc3_props: bool = False,
    add_pick_props: bool = False,
    add_imu: bool = True,
) -> tuple[mujoco.MjModel, tuple[float, float, float] | None]:
    """Build combined MuJoCo model with selectable robot, IMU sensors, and optional dynamic chair."""
    is_odc3 = "odc3" in os.path.basename(scene_xml_path).lower()

    tree = ET.parse(scene_xml_path)
    root = tree.getroot()
    spawn_override: tuple[float, float, float] | None = None

    if robot_type != "lekiwi":
        target_xml = ROBOT_PROFILES[robot_type]["xml_file"]
        for inc in root.findall("include"):
            if inc.get("file") in ("lekiwi_robot.xml", "lekiwi.xml"):
                inc.set("file", target_xml)
        for kf in list(root.findall("keyframe")):
            root.remove(kf)
        if is_odc3:
            spawn_override = (6.95, -2.00, float(np.pi))

    if is_odc3 and (inject_odc3_props or add_pick_props):
        wb = root.find("worldbody")
        if wb is not None:
            if inject_odc3_props:
                for name, gtype, pos, size, rgba in ODC3_DEMO_PROPS:
                    body = ET.SubElement(wb, "body", {"name": name, "pos": f"{pos[0]} {pos[1]} {pos[2]}"})
                    ET.SubElement(body, "freejoint")
                    ET.SubElement(
                        body,
                        "geom",
                        {
                            "type": gtype,
                            "size": " ".join(str(s) for s in size),
                            "mass": "0.08",
                            "rgba": rgba,
                            "friction": "1.2 0.01 0.001",
                        },
                    )
            if add_pick_props:
                for name, gtype, pos, size, rgba in ODC3_PICK_PROPS:
                    body = ET.SubElement(wb, "body", {"name": name, "pos": f"{pos[0]} {pos[1]} {pos[2]}"})
                    ET.SubElement(body, "freejoint")
                    ET.SubElement(
                        body,
                        "geom",
                        {
                            "type": gtype,
                            "size": " ".join(str(s) for s in size),
                            "mass": "0.025",
                            "rgba": rgba,
                            "friction": "1.4 0.01 0.001",
                            "condim": "4",
                        },
                    )
                for name, pos, size, rgba in ODC3_DROP_PADS:
                    body = ET.SubElement(wb, "body", {"name": name, "pos": f"{pos[0]} {pos[1]} {pos[2]}"})
                    ET.SubElement(
                        body,
                        "geom",
                        {
                            "type": "box",
                            "size": " ".join(str(s) for s in size),
                            "rgba": rgba,
                            "friction": "1.2 0.01 0.001",
                        },
                    )

    tmp_xml = os.path.join(REPO_ROOT, f"_tmp_obj4_{robot_type}.xml")
    tree.write(tmp_xml, encoding="unicode")
    try:
        spec = mujoco.MjSpec.from_file(tmp_xml)

        # Attach IMU sensors to base body (works for both LeKiwi & TidyBot)
        if add_imu:
            base_body = None
            for bname in ("base_plate_layer_1_link", "base_link"):
                b = spec.body(bname)
                if b is not None:
                    base_body = b
                    break
            if base_body is not None:
                base_body.add_site(
                    name="imu_site",
                    pos=[0.0, 0.0, 0.08],
                    size=[0.012, 0.012, 0.012],
                    rgba=[0.2, 0.7, 1.0, 0.8],
                )
                spec.add_sensor(
                    name="imu_quat",
                    type=mujoco.mjtSensor.mjSENS_FRAMEQUAT,
                    objtype=mujoco.mjtObj.mjOBJ_SITE,
                    objname="imu_site",
                )
                spec.add_sensor(
                    name="imu_gyro",
                    type=mujoco.mjtSensor.mjSENS_GYRO,
                    objtype=mujoco.mjtObj.mjOBJ_SITE,
                    objname="imu_site",
                )
                spec.add_sensor(
                    name="imu_acc",
                    type=mujoco.mjtSensor.mjSENS_ACCELEROMETER,
                    objtype=mujoco.mjtObj.mjOBJ_SITE,
                    objname="imu_site",
                )

        # Make ALL existing ODC3 *_chair bodies movable on floor (no extra chair spawned on ODC3);
        # in Warehouse (which has no chairs), spawn Ergochair as the dynamic test chair.
        if add_dynamic_chair:
            existing_chairs = [b for b in spec.bodies if b.name.endswith("_chair")]
            if existing_chairs:
                for cb in existing_chairs:
                    pname = cb.name
                    cb.add_joint(name=f"{pname}_jx", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], damping=20.0)
                    cb.add_joint(name=f"{pname}_jy", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0], damping=20.0)
                    cb.add_joint(name=f"{pname}_jyaw", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], damping=8.0)
                    for ax, jn, kv in (
                        ("vx", f"{pname}_jx", 2500.0),
                        ("vy", f"{pname}_jy", 2500.0),
                        ("vyaw", f"{pname}_jyaw", 600.0),
                    ):
                        gain = np.zeros(10, dtype=np.float64)
                        bias = np.zeros(10, dtype=np.float64)
                        gain[0], bias[2] = kv, -kv
                        spec.add_actuator(
                            name=f"{pname}_{ax}",
                            target=jn,
                            trntype=mujoco.mjtTrn.mjTRN_JOINT,
                            gaintype=mujoco.mjtGain.mjGAIN_FIXED,
                            gainprm=gain,
                            biastype=mujoco.mjtBias.mjBIAS_AFFINE,
                            biasprm=bias,
                        )
            elif os.path.isfile(CHAIR_XML):
                c_spec = mujoco.MjSpec.from_file(CHAIR_XML)
                cx, cy = chair_xy if chair_xy is not None else (1.35, 0.35)
                chair_car = spec.worldbody.add_body(name="dyn_chair_carrier", pos=[cx, cy, 0.0])
                chair_car.add_joint(name="dyn_chair_x", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], damping=2.0)
                chair_car.add_joint(name="dyn_chair_y", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0], damping=2.0)
                chair_car.add_joint(name="dyn_chair_yaw", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], damping=2.0)
                spec.attach(c_spec, frame=chair_car.add_frame(), prefix="dynchair_")
                for aname, jname, kv in (
                    ("dyn_chair_vx", "dyn_chair_x", 2500.0),
                    ("dyn_chair_vy", "dyn_chair_y", 2500.0),
                    ("dyn_chair_vyaw", "dyn_chair_yaw", 1200.0),
                ):
                    gain = np.zeros(10, dtype=np.float64)
                    bias = np.zeros(10, dtype=np.float64)
                    gain[0], bias[2] = kv, -kv
                    spec.add_actuator(
                        name=aname,
                        target=jname,
                        trntype=mujoco.mjtTrn.mjTRN_JOINT,
                        gaintype=mujoco.mjtGain.mjGAIN_FIXED,
                        gainprm=gain,
                        biastype=mujoco.mjtBias.mjBIAS_AFFINE,
                        biasprm=bias,
                    )

        model = spec.compile()
        # Compensate gravity on dynamic chair carrier subtree if present
        for b in range(model.nbody):
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if bname.startswith("dynchair_"):
                model.body_gravcomp[b] = 1.0
    finally:
        if os.path.exists(tmp_xml):
            os.remove(tmp_xml)

    return model, spawn_override


class DynamicChairController:
    """Allows selecting ANY ODC3 `*_chair` body (or fallback `dyn_chair_carrier`) and moving/patrolling it."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        auto_patrol: bool = False,
        patrol_speed: float = 0.25,
        patrol_span_y: float = 0.40,
        initial_chair_name: str | None = None,
    ) -> None:
        self.model = model
        self.data = data

        # Collect all controllable chairs (`*_chair` in ODC3, or `dyn_chair_carrier` in Warehouse)
        self.chairs: list[dict] = []
        for b in range(model.nbody):
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if bname.endswith("_chair"):
                avx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{bname}_vx")
                avy = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{bname}_vy")
                avw = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{bname}_vyaw")
                if avx >= 0 and avy >= 0 and avw >= 0:
                    self.chairs.append({"name": bname, "body_id": b, "vx": avx, "vy": avy, "vw": avw})

        if not self.chairs:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "dyn_chair_carrier")
            avx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "dyn_chair_vx")
            avy = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "dyn_chair_vy")
            avw = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "dyn_chair_vyaw")
            if bid >= 0 and avx >= 0 and avy >= 0 and avw >= 0:
                self.chairs.append({"name": "dyn_chair_carrier", "body_id": bid, "vx": avx, "vy": avy, "vw": avw})

        self.enabled = len(self.chairs) > 0
        self.selected_idx = 0
        if self.enabled:
            if initial_chair_name:
                self.select_by_name(initial_chair_name)
            else:
                # Default to an aisle-adjacent east-side chair (`center_pod_5_front_left_chair`) if present
                if not self.select_by_name("center_pod_5_front_left_chair", quiet=True):
                    self.select_nearest_to(5.0, -1.5, quiet=True)

        self.auto_patrol = bool(auto_patrol)
        self.patrol_speed = float(patrol_speed)
        self.patrol_span_y = float(patrol_span_y)
        self._patrol_t = 0.0
        self._i_was_down = False
        self._k7_was_down = False

    def active_chair(self) -> dict | None:
        return self.chairs[self.selected_idx] if self.enabled else None

    def get_xy(self) -> tuple[float, float] | None:
        ch = self.active_chair()
        if ch is None:
            return None
        pos = self.data.xpos[ch["body_id"]]
        return float(pos[0]), float(pos[1])

    def get_xyz(self) -> np.ndarray | None:
        ch = self.active_chair()
        if ch is None:
            return None
        return self.data.xpos[ch["body_id"]].copy()

    def _zero_all_chairs(self, controller_target_ctrl: np.ndarray | None = None) -> None:
        for ch in self.chairs:
            for aid in (ch["vx"], ch["vy"], ch["vw"]):
                if controller_target_ctrl is not None:
                    controller_target_ctrl[aid] = 0.0
                self.data.ctrl[aid] = 0.0

    def select_by_name(self, query: str, quiet: bool = False) -> bool:
        q = query.strip().lower()
        for idx, ch in enumerate(self.chairs):
            if q in ch["name"].lower():
                self.selected_idx = idx
                self._patrol_t = 0.0
                if not quiet:
                    x, y = self.get_xy() or (0.0, 0.0)
                    print(f"[Chair] Selected '{ch['name']}' at ({x:+.2f}, {y:+.2f})")
                return True
        return False

    def select_nearest_to(self, wx: float, wy: float, max_dist: float = 999.0, quiet: bool = False) -> bool:
        if not self.enabled:
            return False
        best_i, best_d = -1, float("inf")
        for idx, ch in enumerate(self.chairs):
            p = self.data.xpos[ch["body_id"]]
            d = float(math.hypot(float(p[0]) - wx, float(p[1]) - wy))
            if d < best_d:
                best_d, best_i = d, idx
        if best_i >= 0 and best_d <= max_dist:
            self.selected_idx = best_i
            self._patrol_t = 0.0
            if not quiet:
                ch = self.chairs[best_i]
                p = self.data.xpos[ch["body_id"]]
                print(
                    f"[Chair] Selected ({best_i + 1}/{len(self.chairs)}) '{ch['name']}' "
                    f"at ({p[0]:+.2f}, {p[1]:+.2f})"
                )
            return True
        return False

    def cycle_nearest(self, robot_x: float, robot_y: float) -> None:
        if not self.enabled:
            return
        ordered = sorted(
            range(len(self.chairs)),
            key=lambda i: math.hypot(
                float(self.data.xpos[self.chairs[i]["body_id"]][0]) - robot_x,
                float(self.data.xpos[self.chairs[i]["body_id"]][1]) - robot_y,
            ),
        )
        # Pick the next chair near the robot after the current selection if already in top 6, else closest
        top_n = ordered[: min(8, len(ordered))]
        if self.selected_idx in top_n:
            pos = top_n.index(self.selected_idx)
            self.selected_idx = top_n[(pos + 1) % len(top_n)]
        else:
            self.selected_idx = top_n[0]
        self._patrol_t = 0.0
        ch = self.chairs[self.selected_idx]
        p = self.data.xpos[ch["body_id"]]
        print(
            f"[Chair] Cycled to '{ch['name']}' at ({p[0]:+.2f}, {p[1]:+.2f}) "
            f"[dist={math.hypot(p[0]-robot_x, p[1]-robot_y):.2f}m]"
        )

    def update(
        self,
        pressed_keys: set,
        controller_target_ctrl: np.ndarray | None = None,
        robot_xy: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        if not self.enabled:
            return

        k7 = "7" in pressed_keys
        if k7 and not self._k7_was_down:
            self.cycle_nearest(robot_xy[0], robot_xy[1])
        self._k7_was_down = k7

        i_down = "i" in pressed_keys
        if i_down and not self._i_was_down:
            self.auto_patrol = not self.auto_patrol
            self._patrol_t = 0.0
            print(f"[Chair] Auto-patrol ({self.chairs[self.selected_idx]['name']}): {'ON' if self.auto_patrol else 'OFF'}")
        self._i_was_down = i_down

        vx_w, vy_w, vw = 0.0, 0.0, 0.0
        manual = any(k in pressed_keys for k in ("y", "h", "u", "j", ",", "."))
        if manual:
            self.auto_patrol = False
            if "y" in pressed_keys:
                vx_w += self.patrol_speed
            if "h" in pressed_keys:
                vx_w -= self.patrol_speed
            if "u" in pressed_keys:
                vy_w += self.patrol_speed
            if "j" in pressed_keys:
                vy_w -= self.patrol_speed
            if "," in pressed_keys:
                vw += 0.70
            if "." in pressed_keys:
                vw -= 0.70
        elif self.auto_patrol:
            dt = float(self.model.opt.timestep)
            self._patrol_t += dt
            # Gently pull out into open aisle during first 2.0s, then weave slowly along +/-Y
            if self._patrol_t < 2.0:
                vy_w = -self.patrol_speed if (self.get_xy() or (0, 0))[1] < 0 else self.patrol_speed
            else:
                omega = max(0.25, self.patrol_speed / max(self.patrol_span_y, 0.25))
                vy_w = self.patrol_span_y * omega * math.cos(omega * (self._patrol_t - 2.0))
                vw = 0.15 * math.sin(0.5 * omega * self._patrol_t)

        self._zero_all_chairs(controller_target_ctrl)
        ch = self.chairs[self.selected_idx]
        # Convert world (vx_w, vy_w) into the chair body's own local slide frame
        R = self.data.xmat[ch["body_id"]].reshape(3, 3)
        v_loc = R.T @ np.array([vx_w, vy_w, 0.0], dtype=np.float64)
        for aid, val in ((ch["vx"], float(v_loc[0])), (ch["vy"], float(v_loc[1])), (ch["vw"], float(vw))):
            if controller_target_ctrl is not None:
                controller_target_ctrl[aid] = val
            self.data.ctrl[aid] = val
