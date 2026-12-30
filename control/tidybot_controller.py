import mujoco
import numpy as np
from pynput import keyboard
from Objective_4_Combined import config


class TidyBotController:
    """
    Unified mobile manipulator controller (configured for LeKiwi 3-wheel omni-drive
    + SO-ARM100 5-DoF arm + Jaw gripper, with fallback support for planar bases).
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self.data = data

        if model.nkey > 0:
            mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)

        # Detect LeKiwi 3-wheel omni-drive vs planar slide/hinge base
        self.act_wheel_l = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, "base_left_wheel"
        )
        self.act_wheel_r = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, "base_right_wheel"
        )
        self.act_wheel_b = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, "base_back_wheel"
        )
        self.is_lekiwi = (
            self.act_wheel_l >= 0 and self.act_wheel_r >= 0 and self.act_wheel_b >= 0
        )

        self.act_x = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "joint_x")
        self.act_y = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "joint_y")
        self.act_th = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "joint_th")

        if self.is_lekiwi:
            self.base_body_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, "base_plate_layer_1_link"
            )
            r = config.LEKIWI_WHEEL_RADIUS
            L = config.LEKIWI_BASE_RADIUS
            F = r * np.array(
                [
                    [np.sqrt(3) / 2.0, -np.sqrt(3) / 2.0, 0.0],
                    [-0.5, -0.5, 1.0],
                    [-1.0 / (3.0 * L), -1.0 / (3.0 * L), -1.0 / (3.0 * L)],
                ],
                dtype=float,
            )
            self.wheel_ik_mat = np.linalg.inv(F)
            self.wheel_ctrl_max = float(
                model.actuator_ctrlrange.item((self.act_wheel_l, 1))
            )

            arm_names = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"]
            grip_name = "Jaw"
        else:
            th_jnt_id = model.actuator_trnid.item((self.act_th, 0))
            self.base_body_id = model.jnt_bodyid.item(th_jnt_id)
            arm_names = [
                "joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "joint_7"
            ]
            grip_name = "fingers_actuator"

        self.arm_act_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in arm_names
        ]
        self.grip_act_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, grip_name
        )
        if model.actuator_trntype.item(self.grip_act_id) == mujoco.mjtTrn.mjTRN_TENDON:
            self.grip_jnt_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_JOINT, "right_driver_joint"
            )
            if self.grip_jnt_id < 0:
                self.grip_jnt_id = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_JOINT, "left_driver_joint"
                )
        else:
            self.grip_jnt_id = int(model.actuator_trnid.item((self.grip_act_id, 0)))
        self.grip_qpos_adr = (
            int(model.jnt_qposadr.item(self.grip_jnt_id))
            if self.grip_jnt_id >= 0
            else 0
        )

        # End-effector site ("pinch" or "pinch_site")
        self.pinch_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pinch")
        if self.pinch_site_id < 0:
            self.pinch_site_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_SITE, "pinch_site"
            )
        self.use_site = self.pinch_site_id >= 0

        last_arm_jnt_id = model.actuator_trnid.item((self.arm_act_ids[-1], 0))
        self.ee_body_id = model.jnt_bodyid.item(last_arm_jnt_id)

        print(
            f"Robot: {'LeKiwi (3-wheel + SO-ARM100)' if self.is_lekiwi else 'TidyBot'} | "
            f"Base: '{model.body(self.base_body_id).name}' | "
            f"EE Target: {'site:pinch_site' if self.use_site else model.body(self.ee_body_id).name}"
        )

        self.arm_dof_ids = [
            model.jnt_dofadr.item(model.actuator_trnid.item((a, 0)))
            for a in self.arm_act_ids
        ]

        # Gripper limits & open/close polarity
        self.grip_low = float(model.actuator_ctrlrange.item((self.grip_act_id, 0)))
        self.grip_high = float(model.actuator_ctrlrange.item((self.grip_act_id, 1)))
        if self.is_lekiwi:
            # SO-ARM100 Jaw: 0.0 is closed, 0.6 is open
            self.grip_close_val = self.grip_low
            self.grip_open_val = self.grip_high
        else:
            # Robotiq 2F-85: 0 is open, 255 is closed
            self.grip_open_val = self.grip_low
            self.grip_close_val = self.grip_high
        self.grip_step = (self.grip_high - self.grip_low) * 0.01

        # Initialize control targets
        self.target_ctrl = data.ctrl.copy()
        self._sync_ctrl_to_qpos()

        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))

        self.target_pos_rel, self.target_quat_rel = self._settle_and_capture_target()

    def _sync_ctrl_to_qpos(self):
        if self.is_lekiwi:
            for w_act in (self.act_wheel_l, self.act_wheel_r, self.act_wheel_b):
                self.target_ctrl.put(w_act, 0.0)
            for a in (self.act_x, self.act_y, self.act_th, *self.arm_act_ids, self.grip_act_id):
                jnt_id = self.model.actuator_trnid.item((a, 0))
                if jnt_id >= 0:
                    self.target_ctrl.put(
                        a, self.data.qpos.item(self.model.jnt_qposadr.item(jnt_id))
                    )
        else:
            for i in range(self.model.nu):
                if self.model.actuator_trntype.item(i) == mujoco.mjtTrn.mjTRN_JOINT:
                    jnt_id = self.model.actuator_trnid.item((i, 0))
                    if jnt_id >= 0:
                        self.target_ctrl.put(
                            i, self.data.qpos.item(self.model.jnt_qposadr.item(jnt_id))
                        )
                elif i == self.grip_act_id and self.grip_jnt_id >= 0:
                    self.target_ctrl.put(i, self.grip_open_val)

    def get_gripper_qpos(self) -> float:
        """Returns the real gripper joint encoder angle (radians)."""
        return float(self.data.qpos.item(self.grip_qpos_adr))

    def get_base_xy_yaw(self) -> tuple[float, float, float]:
        pos = self.data.xpos[self.base_body_id]
        qw, qx, qy, qz = self.data.xquat[self.base_body_id]
        yaw = float(
            np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        )
        return float(pos[0]), float(pos[1]), yaw

    def _get_ee_world_pose(self):
        if self.use_site:
            pos = self.data.site_xpos.reshape((-1, 3))[self.pinch_site_id].copy()
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(
                quat, self.data.site_xmat.reshape((-1, 9))[self.pinch_site_id]
            )
            return pos, quat
        return (
            self.data.xpos.reshape((-1, 3))[self.ee_body_id].copy(),
            self.data.xquat.reshape((-1, 4))[self.ee_body_id].copy(),
        )

    def _get_base_world_pose(self):
        return (
            self.data.xpos.reshape((-1, 3))[self.base_body_id].copy(),
            self.data.xquat.reshape((-1, 4))[self.base_body_id].copy(),
        )

    @staticmethod
    def _world_to_base(p_world, q_world, base_pos, base_quat):
        q_inv = np.zeros(4)
        mujoco.mju_negQuat(q_inv, base_quat)
        p_rel = np.zeros(3)
        mujoco.mju_rotVecQuat(p_rel, p_world - base_pos, q_inv)
        q_rel = np.zeros(4)
        mujoco.mju_mulQuat(q_rel, q_inv, q_world)
        return p_rel, q_rel

    @staticmethod
    def _base_to_world(p_rel, q_rel, base_pos, base_quat):
        p_rot = np.zeros(3)
        mujoco.mju_rotVecQuat(p_rot, p_rel, base_quat)
        q_world = np.zeros(4)
        mujoco.mju_mulQuat(q_world, base_quat, q_rel)
        return base_pos + p_rot, q_world

    def _settle_and_capture_target(self):
        self.data.ctrl[:] = self.target_ctrl
        for _ in range(150):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        ee_p, ee_q = self._get_ee_world_pose()
        base_p, base_q = self._get_base_world_pose()
        return self._world_to_base(ee_p, ee_q, base_p, base_q)

    def set_gripper_target(self, val: float):
        self.target_ctrl.put(
            self.grip_act_id, float(np.clip(val, self.grip_low, self.grip_high))
        )

    def step_arm_towards_base(
        self,
        goal_pos_rel: np.ndarray,
        goal_quat_rel: np.ndarray,
        lin_speed: float = 0.24,
        ang_speed: float = 1.2,
    ):
        dt = self.model.opt.timestep
        diff = goal_pos_rel - self.target_pos_rel
        dist = float(np.linalg.norm(diff))
        max_step = lin_speed * dt
        if dist > max_step and dist > 1e-6:
            self.target_pos_rel += diff * (max_step / dist)
        else:
            self.target_pos_rel = goal_pos_rel.copy()

        rot_diff = np.zeros(3)
        mujoco.mju_subQuat(rot_diff, goal_quat_rel, self.target_quat_rel)
        ang = float(np.linalg.norm(rot_diff))
        max_ang = ang_speed * dt
        if ang > max_ang and ang > 1e-6:
            dq = np.zeros(4)
            mujoco.mju_axisAngle2Quat(dq, rot_diff / ang, max_ang)
            mujoco.mju_mulQuat(self.target_quat_rel, self.target_quat_rel, dq)
            mujoco.mju_normalize4(self.target_quat_rel)
        else:
            self.target_quat_rel = goal_quat_rel.copy()

    def step_arm_towards_world(
        self,
        goal_pos_w: np.ndarray,
        goal_quat_w: np.ndarray,
        lin_speed: float = 0.24,
        ang_speed: float = 1.2,
    ):
        base_pos_w, base_quat_w = self._get_base_world_pose()
        goal_pos_rel, goal_quat_rel = self._world_to_base(
            goal_pos_w, goal_quat_w, base_pos_w, base_quat_w
        )
        self.step_arm_towards_base(goal_pos_rel, goal_quat_rel, lin_speed, ang_speed)

    def step_base_velocity(self, vx_local: float, vy_local: float, wz: float):
        """Advances base position targets and LeKiwi 3-wheel velocities by one timestep."""
        dt = self.model.opt.timestep
        yaw = self.target_ctrl.item(self.act_th)
        vx_world = vx_local * np.cos(yaw) - vy_local * np.sin(yaw)
        vy_world = vx_local * np.sin(yaw) + vy_local * np.cos(yaw)
        self.target_ctrl.put(self.act_x, self.target_ctrl.item(self.act_x) + vx_world * dt)
        self.target_ctrl.put(self.act_y, self.target_ctrl.item(self.act_y) + vy_world * dt)
        self.target_ctrl.put(self.act_th, yaw + wz * dt)

        if self.is_lekiwi:
            # Spin LeKiwi's 3 omniwheels according to inverse kinematics
            wheel_vels = self.wheel_ik_mat @ np.array([vx_local, vy_local, wz], dtype=float)
            max_abs = float(np.max(np.abs(wheel_vels)))
            if max_abs > self.wheel_ctrl_max and max_abs > 1e-6:
                wheel_vels *= self.wheel_ctrl_max / max_abs
            self.target_ctrl.put(self.act_wheel_l, float(wheel_vels[0]))
            self.target_ctrl.put(self.act_wheel_r, float(wheel_vels[1]))
            self.target_ctrl.put(self.act_wheel_b, float(wheel_vels[2]))

    def update(
        self,
        pressed_keys: set,
        navigator=None,
        latest_ranges_2d: np.ndarray | None = None,
        avoid_enabled: bool = True,
        grid_map=None,
        pick_controller=None,
        base_vel_override: tuple[float, float, float] | None = None,
    ):
        dt = self.model.opt.timestep

        manual_base_keys = {
            keyboard.Key.up,
            keyboard.Key.down,
            keyboard.Key.left,
            keyboard.Key.right,
            "n",
            "m",
        }
        manual_arm_keys = {
            "w", "s", "a", "d", "r", "f",
            "q", "e", "t", "g", "z", "x",
            "o", "c",
        }
        if any(k in pressed_keys for k in manual_base_keys):
            if pick_controller is not None and pick_controller.active:
                pick_controller.cancel("manual base override")
            if navigator is not None and navigator.active:
                navigator.cancel_goal()
        if any(k in pressed_keys for k in manual_arm_keys):
            if pick_controller is not None and pick_controller.active:
                pick_controller.cancel("manual arm override")

        if pick_controller is not None and pick_controller.active:
            pick_controller.update(self, navigator, grid_map)

        # A. Omnidirectional Base Driving (Door Override / Autonomous Goal-Seeking / Manual Teleop)
        if base_vel_override is not None and not any(k in pressed_keys for k in manual_base_keys):
            vx_local, vy_local, wz = base_vel_override
        elif navigator is not None and navigator.active:
            curr_x, curr_y, curr_yaw = self.get_base_xy_yaw()
            vx_local, vy_local, wz = navigator.compute_velocity(
                curr_x,
                curr_y,
                curr_yaw,
                latest_ranges_2d,
                avoid_enabled=avoid_enabled,
                grid_map=grid_map,
            )
        else:
            vx_local, vy_local, wz = 0.0, 0.0, 0.0
            if keyboard.Key.up in pressed_keys:
                vx_local += config.BASE_LIN_SPEED
            if keyboard.Key.down in pressed_keys:
                vx_local -= config.BASE_LIN_SPEED
            if "n" in pressed_keys:
                vy_local += config.BASE_LIN_SPEED
            if "m" in pressed_keys:
                vy_local -= config.BASE_LIN_SPEED
            if keyboard.Key.left in pressed_keys:
                wz += config.BASE_ANG_SPEED
            if keyboard.Key.right in pressed_keys:
                wz -= config.BASE_ANG_SPEED

        self.step_base_velocity(vx_local, vy_local, wz)

        # B. Body-Relative Arm Position + Tool-Frame Gripper Orientation
        v_lin = np.zeros(3)
        v_ang = np.zeros(3)
        if "w" in pressed_keys: v_lin.put(0, config.ARM_LIN_SPEED)
        if "s" in pressed_keys: v_lin.put(0, -config.ARM_LIN_SPEED)
        if "a" in pressed_keys: v_lin.put(1, config.ARM_LIN_SPEED)
        if "d" in pressed_keys: v_lin.put(1, -config.ARM_LIN_SPEED)
        if "r" in pressed_keys: v_lin.put(2, config.ARM_LIN_SPEED)
        if "f" in pressed_keys: v_lin.put(2, -config.ARM_LIN_SPEED)

        if "q" in pressed_keys: v_ang.put(2, config.ARM_ANG_SPEED)
        if "e" in pressed_keys: v_ang.put(2, -config.ARM_ANG_SPEED)
        if "t" in pressed_keys: v_ang.put(1, config.ARM_ANG_SPEED)
        if "g" in pressed_keys: v_ang.put(1, -config.ARM_ANG_SPEED)
        if "z" in pressed_keys: v_ang.put(0, config.ARM_ANG_SPEED)
        if "x" in pressed_keys: v_ang.put(0, -config.ARM_ANG_SPEED)

        # Reset Pose on Backspace
        if keyboard.Key.backspace in pressed_keys:
            if pick_controller is not None and pick_controller.active:
                pick_controller.cancel("reset pose")
            if navigator is not None:
                navigator.cancel_goal()
            if self.model.nkey > 0:
                mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
            else:
                mujoco.mj_resetData(self.model, self.data)
            mujoco.mj_forward(self.model, self.data)
            self._sync_ctrl_to_qpos()
            self.target_pos_rel, self.target_quat_rel = self._settle_and_capture_target()

        ee_pos_w, ee_quat_w = self._get_ee_world_pose()
        base_pos_w, base_quat_w = self._get_base_world_pose()
        curr_pos_rel, curr_quat_rel = self._world_to_base(
            ee_pos_w, ee_quat_w, base_pos_w, base_quat_w
        )

        self.target_pos_rel += v_lin * dt

        if np.linalg.norm(v_ang) > 0:
            dq = np.zeros(4)
            mujoco.mju_axisAngle2Quat(
                dq, v_ang / np.linalg.norm(v_ang), np.linalg.norm(v_ang) * dt
            )
            mujoco.mju_mulQuat(self.target_quat_rel, self.target_quat_rel, dq)
            mujoco.mju_normalize4(self.target_quat_rel)

        # Anti-windup leash
        lead_vec = self.target_pos_rel - curr_pos_rel
        lead_dist = float(np.linalg.norm(lead_vec))
        if lead_dist > config.MAX_LEAD_DIST:
            self.target_pos_rel = curr_pos_rel + lead_vec * (config.MAX_LEAD_DIST / lead_dist)

        lead_rot = np.zeros(3)
        mujoco.mju_subQuat(lead_rot, self.target_quat_rel, curr_quat_rel)
        lead_ang = float(np.linalg.norm(lead_rot))
        if lead_ang > config.MAX_LEAD_ANG:
            dq_clamp = np.zeros(4)
            mujoco.mju_axisAngle2Quat(dq_clamp, lead_rot / lead_ang, config.MAX_LEAD_ANG)
            mujoco.mju_mulQuat(self.target_quat_rel, curr_quat_rel, dq_clamp)

        target_pos_w, target_quat_w = self._base_to_world(
            self.target_pos_rel, self.target_quat_rel, base_pos_w, base_quat_w
        )

        pos_err = target_pos_w - ee_pos_w
        rot_err_local = np.zeros(3)
        mujoco.mju_subQuat(rot_err_local, target_quat_w, ee_quat_w)

        rot_err = np.zeros(3)
        mujoco.mju_rotVecQuat(rot_err, rot_err_local, ee_quat_w)

        rot_err_base = None
        if self.is_lekiwi:
            # 5-DoF SO-ARM100 couples base-Z yaw with shoulder pan; drop base-Z yaw from IK
            base_q_inv = np.zeros(4)
            mujoco.mju_negQuat(base_q_inv, base_quat_w)
            rot_err_base = np.zeros(3)
            mujoco.mju_rotVecQuat(rot_err_base, rot_err, base_q_inv)
            if np.linalg.norm(rot_err_base[:2]) < 1e-3:
                rot_err_base[:2] = 0.0

        if np.linalg.norm(pos_err) < 5e-4:
            pos_err[:] = 0.0
        if np.linalg.norm(rot_err) < 1e-3:
            rot_err[:] = 0.0

        active_rot_err = rot_err_base[:2] if self.is_lekiwi else rot_err
        if np.linalg.norm(pos_err) > 0.0 or np.linalg.norm(active_rot_err) > 0.0:
            if self.use_site:
                mujoco.mj_jacSite(
                    self.model, self.data, self.jacp, self.jacr, self.pinch_site_id
                )
            else:
                mujoco.mj_jacBody(
                    self.model, self.data, self.jacp, self.jacr, self.ee_body_id
                )

            if self.is_lekiwi:
                R_base = self.data.xmat[self.base_body_id].reshape(3, 3)
                jacr_base = R_base.T @ self.jacr
                pos_err_base = R_base.T @ pos_err
                q_cur = np.array([self.target_ctrl.item(a) for a in self.arm_act_ids], dtype=float)
                retracting_from_ext = (
                    q_cur[2] <= -0.85
                    and float(np.dot(pos_err_base[:2], curr_pos_rel[:2])) < -0.005
                )
                rot_gain = 0.4 if retracting_from_ext else 2.0
                err_vec = np.concatenate([pos_err * 6.0, rot_err_base[:2] * rot_gain])
                J_arm = np.vstack([self.jacp, jacr_base[:2, :]])[:, self.arm_dof_ids]
                JJT = J_arm @ J_arm.T + (config.DAMPING ** 2) * np.eye(5)
                dq_arm = J_arm.T @ np.linalg.solve(JJT, err_vec)

                # Weighted DLS joint-limit & elbow-up branch guard (prevents Elbow < -1.05 inverted trap)
                lows = np.array(
                    [float(self.model.actuator_ctrlrange.item((a, 0))) for a in self.arm_act_ids],
                    dtype=float,
                )
                highs = np.array(
                    [float(self.model.actuator_ctrlrange.item((a, 1))) for a in self.arm_act_ids],
                    dtype=float,
                )
                lows[2] = max(lows[2], -1.05)  # Peak horizontal reach is Elbow ~ -0.95 rad; keep elbow-up branch
                w_diag = np.ones(5, dtype=float)
                for idx in range(5):
                    if (q_cur[idx] <= lows[idx] + 0.08 and dq_arm[idx] < 0.0) or (
                        q_cur[idx] >= highs[idx] - 0.08 and dq_arm[idx] > 0.0
                    ):
                        w_diag[idx] = 0.02
                if np.any(w_diag < 1.0):
                    JW = J_arm * w_diag[None, :]
                    JJT_w = JW @ J_arm.T + (config.DAMPING ** 2) * np.eye(5)
                    dq_arm = (w_diag[:, None] * J_arm.T) @ np.linalg.solve(JJT_w, err_vec)

                # If somehow pushed beyond straight-arm singularity, nudge smoothly back onto elbow-up branch
                if retracting_from_ext and dq_arm[2] < 0.15:
                    dq_arm[2] = max(dq_arm[2], 0.8)
                    dq_arm[1] = min(dq_arm[1], -0.4)
            else:
                err_vec = np.concatenate([pos_err * 3.5, rot_err * 2.5])
                J_arm = np.vstack([self.jacp, self.jacr])[:, self.arm_dof_ids]
                JJT = J_arm @ J_arm.T + (config.DAMPING ** 2) * np.eye(6)
                dq_arm = J_arm.T @ np.linalg.solve(JJT, err_vec)

            dq_arm = np.clip(dq_arm, -config.MAX_JNT_VEL, config.MAX_JNT_VEL)

            for idx, a in enumerate(self.arm_act_ids):
                new_val = self.target_ctrl.item(a) + dq_arm.item(idx) * dt
                if self.model.actuator_ctrllimited.item(a):
                    low = float(self.model.actuator_ctrlrange.item((a, 0)))
                    high = float(self.model.actuator_ctrlrange.item((a, 1)))
                    if self.is_lekiwi and idx == 2:
                        low = max(low, -1.05)
                    new_val = np.clip(new_val, low, high)
                self.target_ctrl.put(a, new_val)

        # C. Gripper Control (Open on 'O', Close on 'C')
        grip_dir = 1.0 if self.grip_open_val > self.grip_close_val else -1.0
        if "o" in pressed_keys:
            val = self.target_ctrl.item(self.grip_act_id) + grip_dir * self.grip_step
            self.set_gripper_target(val)
        if "c" in pressed_keys:
            val = self.target_ctrl.item(self.grip_act_id) - grip_dir * self.grip_step
            self.set_gripper_target(val)

        self.data.ctrl[:] = self.target_ctrl
