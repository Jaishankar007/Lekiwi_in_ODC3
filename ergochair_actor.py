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
import cv2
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
        "lidar_max_z": 0.45,
        "arm_qpos": None,
        "has_wrist_camera": True,
    },
    "tidybot": {
        "label": "Stanford TidyBot",
        "xml_file": "tidybot.xml",
        "map_robot_radius": 0.30,
        "max_z_clearance": 1.10,
        "lidar_max_z": 0.75,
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

# Compact jaw-sized graspable objects on the ODC3 floor for Pick & Place demos
ODC3_PICK_PROPS = [
    ("pick_red_cube", "box", (6.50, -0.35, 0.022), (0.016, 0.016, 0.022), "0.94 0.16 0.16 1"),
    ("pick_green_cube", "box", (6.50, 0.35, 0.022), (0.016, 0.016, 0.022), "0.16 0.82 0.28 1"),
    ("pick_blue_cyl", "cylinder", (6.15, -1.65, 0.024), (0.015, 0.024), "0.14 0.45 0.95 1"),
    ("pick_yellow_cube", "box", (6.15, 1.65, 0.022), (0.016, 0.016, 0.022), "0.96 0.82 0.12 1"),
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


def randomize_odc3_chairs_in_spec(
    spec: mujoco.MjSpec,
    seed: int | None = None,
    extra_keepout: list[tuple[float, float, float]] | None = None,
) -> int:
    """Randomizes all ODC3 `*_chair` body XY + yaw poses into collision-free open spots."""
    chair_specs = [b for b in spec.bodies if b.name.endswith("_chair")]
    if not chair_specs:
        return 0

    m0 = spec.compile()
    d0 = mujoco.MjData(m0)
    mujoco.mj_forward(m0, d0)

    ignore_roots: set[int] = set()
    for b in range(m0.nbody):
        bname = mujoco.mj_id2name(m0, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if bname.endswith("_chair") or bname in ("base_plate_layer_1_link", "base_link"):
            ignore_roots.add(b)
    for j in range(m0.njnt):
        if m0.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            ignore_roots.add(int(m0.jnt_bodyid[j]))

    ignore_bodies: set[int] = set()
    keepout_xys: list[tuple[float, float, float]] = [
        (7.07, 0.0, 0.90),   # LeKiwi spawn clearance
        (6.95, -2.0, 0.90),  # TidyBot spawn clearance
    ]
    if extra_keepout:
        keepout_xys.extend(extra_keepout)
    for b in range(m0.nbody):
        cur = b
        while cur > 0:
            if cur in ignore_roots:
                ignore_bodies.add(b)
                break
            cur = int(m0.body_parentid[cur])
    for j in range(m0.njnt):
        if m0.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            bid = int(m0.jnt_bodyid[j])
            keepout_xys.append((float(d0.xpos[bid][0]), float(d0.xpos[bid][1]), 0.45))

    res = 0.10
    xs = np.arange(-10.5, 8.0, res)
    ys = np.arange(-4.2, 4.2, res)
    occ = np.zeros((len(ys), len(xs)), dtype=np.uint8)
    gid = np.zeros(1, dtype=np.int32)
    down = np.array([0.0, 0.0, -1.0], dtype=float)
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            dist = float(mujoco.mj_ray(m0, d0, np.array([x, y, 1.6]), down, None, 1, -1, gid))
            if dist >= 0.0:
                hz = 1.6 - dist
                g = int(gid[0])
                bid = int(m0.geom_bodyid[g]) if g >= 0 else -1
                if hz > 0.02 and bid not in ignore_bodies:
                    occ[iy, ix] = 1

    clr = cv2.distanceTransform((occ == 0).astype(np.uint8), cv2.DIST_L2, 5) * res
    rng = np.random.default_rng(seed)

    placed_xys: list[tuple[float, float]] = []
    n_needed = len(chair_specs)
    for pass_desk, pass_chair in ((0.35, 0.62), (0.30, 0.56), (0.26, 0.48), (0.20, 0.40)):
        idx = np.argwhere(clr >= pass_desk)
        rng.shuffle(idx)
        for iy, ix in idx:
            wx, wy = float(xs[ix]), float(ys[iy])
            if not (-9.8 <= wx <= 7.1 and -3.5 <= wy <= 3.5):
                continue
            if any(math.hypot(wx - kx, wy - ky) < kr for kx, ky, kr in keepout_xys):
                continue
            if all(math.hypot(wx - px, wy - py) >= pass_chair for px, py in placed_xys):
                placed_xys.append((wx, wy))
                if len(placed_xys) == n_needed:
                    break
        if len(placed_xys) == n_needed:
            break

    order = list(range(len(chair_specs)))
    rng.shuffle(order)
    moved = 0
    for slot_i, spec_i in enumerate(order):
        if slot_i >= len(placed_xys):
            break
        cb = chair_specs[spec_i]
        cid = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, cb.name)
        if cid < 0:
            continue
        p_bid = int(m0.body_parentid[cid])
        p_pos = d0.xpos[p_bid]
        R_p = d0.xmat[p_bid].reshape(3, 3)

        wx, wy = placed_xys[slot_i]
        wz = float(d0.xpos[cid][2])
        local_pos = R_p.T @ (np.array([wx, wy, wz], dtype=float) - p_pos)

        yaw = float(rng.uniform(-math.pi, math.pi))
        cy, sy = math.cos(yaw), math.sin(yaw)
        R_w = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=float)
        R_loc = R_p.T @ R_w
        local_quat = np.zeros(4, dtype=float)
        mujoco.mju_mat2Quat(local_quat, R_loc.flatten())

        cb.pos = [float(local_pos[0]), float(local_pos[1]), float(local_pos[2])]
        cb.quat = [float(local_quat[0]), float(local_quat[1]), float(local_quat[2]), float(local_quat[3])]
        moved += 1

    print(f"[ODC3] Randomized {moved}/{len(chair_specs)} chair positions cleanly (seed={seed}).")
    return moved


def load_combined_model(
    scene_xml_path: str,
    robot_type: str = "lekiwi",
    add_dynamic_chair: bool = False,
    chair_xy: tuple[float, float] | None = None,
    inject_odc3_props: bool = False,
    add_pick_props: bool = False,
    add_imu: bool = True,
    random_chairs: bool = False,
    chair_seed: int | None = None,
    add_revolving_door: bool = False,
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

        # Inject optional 4-wing revolving door + ODC3 corridor glass partitions before chair randomization
        door_keepout = None
        if add_revolving_door and is_odc3:
            from Objective_4_Combined.revolving_door_actor import ODC3_DOOR_XY, inject_revolving_door
            inject_revolving_door(spec, door_xy=ODC3_DOOR_XY, add_partition_walls=True)
            door_keepout = [(ODC3_DOOR_XY[0], ODC3_DOOR_XY[1], 1.50)]

        # Randomize chair positions when requested (`--env odc3_random` / `--random-chairs`)
        if random_chairs and is_odc3:
            randomize_odc3_chairs_in_spec(spec, seed=chair_seed, extra_keepout=door_keepout)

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
