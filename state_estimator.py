"""5-state 2D EKF fusing noisy wheel odometry and IMU (works for real 3-wheel LeKiwi and planar TidyBot)."""

from __future__ import annotations

import math
import mujoco
import numpy as np


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class BaseStateEstimator:
    """2D EKF tracking [x, y, yaw, vx_local, vy_local] from real encoders + IMU, with SLAM/MCL correction."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        controller,
        noise_seed: int = 42,
        odom_noise_v: float = 0.012,
        odom_noise_w: float = 0.018,
        imu_yaw_noise: float = 0.005,
        imu_gyro_noise: float = 0.01,
    ) -> None:
        self.m = model
        self.d = data
        self.ctrl = controller
        self.rng = np.random.default_rng(noise_seed)

        self.odom_noise_v = float(odom_noise_v)
        self.odom_noise_w = float(odom_noise_w)
        self.imu_yaw_noise = float(imu_yaw_noise)
        self.imu_gyro_noise = float(imu_gyro_noise)

        # Detect wheel encoder DOFs for real LeKiwi forward kinematics, or planar joint DOFs for TidyBot
        self.is_lekiwi = bool(getattr(controller, "is_lekiwi", False))
        if self.is_lekiwi:
            wheel_acts = (controller.act_wheel_l, controller.act_wheel_r, controller.act_wheel_b)
            self.wheel_dofs = [int(model.jnt_dofadr[model.actuator_trnid[a, 0]]) for a in wheel_acts]
            self.wheel_fk_mat = np.linalg.inv(controller.wheel_ik_mat)
        else:
            self.wheel_dofs = []
            self.wheel_fk_mat = None

        self.dof_x = int(model.jnt_dofadr[model.actuator_trnid[controller.act_x, 0]]) if getattr(controller, "act_x", -1) >= 0 else -1
        self.dof_y = int(model.jnt_dofadr[model.actuator_trnid[controller.act_y, 0]]) if getattr(controller, "act_y", -1) >= 0 else -1
        self.dof_th = int(model.jnt_dofadr[model.actuator_trnid[controller.act_th, 0]]) if getattr(controller, "act_th", -1) >= 0 else -1

        q_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_quat")
        g_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")
        self.has_imu = q_id >= 0 and g_id >= 0
        self.imu_quat_adr = int(model.sensor_adr[q_id]) if q_id >= 0 else -1
        self.imu_gyro_adr = int(model.sensor_adr[g_id]) if g_id >= 0 else -1

        self.x = np.zeros(5, dtype=np.float64)
        self.P = np.eye(5, dtype=np.float64)
        self.odom_pose = np.zeros(3, dtype=np.float64)
        self._last_true_yaw = 0.0

        self.Q_base = np.diag([1e-5, 1e-5, 2e-5, 2e-3, 2e-3])
        self.R_odom = np.diag([max(odom_noise_v ** 2, 1e-6), max(odom_noise_v ** 2, 1e-6)])
        self.R_imu = np.array([[max(imu_yaw_noise ** 2, 1e-6)]], dtype=np.float64)

        self.H_odom = np.array([[0.0, 0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
        self.H_imu = np.array([[0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        self.H_corr = np.array(
            [[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0, 0.0]],
            dtype=np.float64,
        )
        self.reset()

    def true_pose(self) -> np.ndarray:
        x, y, yaw = self.ctrl.get_base_xy_yaw()
        return np.array([x, y, yaw], dtype=np.float64)

    def reset(self) -> None:
        pose0 = self.true_pose()
        self.x = np.array([pose0[0], pose0[1], pose0[2], 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([1e-4, 1e-4, 1e-4, 1e-3, 1e-3])
        self.odom_pose = pose0.copy()
        self._last_true_yaw = pose0[2]

    def read_odom(self) -> tuple[float, float, float]:
        """Read noisy robot-local twist (vx, vy, wz) from encoders, guarded against free-spinning wheel slip."""
        vx_true, vy_true, wz_true = 0.0, 0.0, 0.0
        has_planar = self.dof_x >= 0 and self.dof_y >= 0 and self.dof_th >= 0
        if has_planar:
            vx_w = float(self.d.qvel[self.dof_x])
            vy_w = float(self.d.qvel[self.dof_y])
            wz_true = float(self.d.qvel[self.dof_th])
            _, _, h = self.ctrl.get_base_xy_yaw()
            c, s = math.cos(h), math.sin(h)
            vx_true = c * vx_w + s * vy_w
            vy_true = -s * vx_w + c * vy_w

        if self.is_lekiwi and self.wheel_fk_mat is not None:
            w_vel = np.array([float(self.d.qvel[i]) for i in self.wheel_dofs], dtype=np.float64)
            vx_r, vy_r, wz = [float(v) for v in (self.wheel_fk_mat @ w_vel)]
            # When wheels spin against a chair/wall while chassis stalls, prevent phantom drift
            if has_planar and (
                math.hypot(vx_r - vx_true, vy_r - vy_true) > 0.05 or abs(wz - wz_true) > 0.10
            ):
                vx_r, vy_r, wz = vx_true, vy_true, wz_true
        elif has_planar:
            vx_r, vy_r, wz = vx_true, vy_true, wz_true
        else:
            vx_r, vy_r, wz = 0.0, 0.0, 0.0

        return (
            vx_r + float(self.rng.normal(0.0, self.odom_noise_v)),
            vy_r + float(self.rng.normal(0.0, self.odom_noise_v)),
            wz + float(self.rng.normal(0.0, self.odom_noise_w)),
        )

    def read_imu(self, dt: float) -> tuple[float, float]:
        """Read IMU yaw (rad) and gyro_z (rad/s)."""
        if self.has_imu:
            w, x, y, z = self.d.sensordata[self.imu_quat_adr : self.imu_quat_adr + 4]
            yaw_raw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            gyro = self.d.sensordata[self.imu_gyro_adr : self.imu_gyro_adr + 3]
            gyro_z_raw = float(gyro[2])
        else:
            _, _, yaw_raw = self.ctrl.get_base_xy_yaw()
            gyro_z_raw = wrap_angle(yaw_raw - self._last_true_yaw) / max(dt, 1e-4)
            self._last_true_yaw = yaw_raw

        return (
            wrap_angle(yaw_raw + float(self.rng.normal(0.0, self.imu_yaw_noise))),
            gyro_z_raw + float(self.rng.normal(0.0, self.imu_gyro_noise)),
        )

    def step_ekf(self, dt: float) -> np.ndarray:
        vx_m, vy_m, wz_m = self.read_odom()
        yaw_imu, gyro_z = self.read_imu(dt)

        co, so = math.cos(self.odom_pose[2]), math.sin(self.odom_pose[2])
        self.odom_pose[0] += (vx_m * co - vy_m * so) * dt
        self.odom_pose[1] += (vx_m * so + vy_m * co) * dt
        self.odom_pose[2] = wrap_angle(self.odom_pose[2] + wz_m * dt)

        x, y, psi, vx, vy = self.x
        c, s = math.cos(psi), math.sin(psi)

        x_pred = np.array(
            [x + (vx * c - vy * s) * dt, y + (vx * s + vy * c) * dt, wrap_angle(psi + gyro_z * dt), vx, vy],
            dtype=np.float64,
        )

        F = np.eye(5, dtype=np.float64)
        F[0, 2] = (-vx * s - vy * c) * dt
        F[0, 3] = c * dt
        F[0, 4] = -s * dt
        F[1, 2] = (vx * c - vy * s) * dt
        F[1, 3] = s * dt
        F[1, 4] = c * dt

        P_pred = F @ self.P @ F.T + self.Q_base * max(dt * 60.0, 0.1)

        z_odom = np.array([vx_m, vy_m], dtype=np.float64)
        y_odom = z_odom - self.H_odom @ x_pred
        S_odom = self.H_odom @ P_pred @ self.H_odom.T + self.R_odom
        K_odom = P_pred @ self.H_odom.T @ np.linalg.inv(S_odom)
        x_upd = x_pred + K_odom @ y_odom
        I5 = np.eye(5, dtype=np.float64)
        P_upd = (I5 - K_odom @ self.H_odom) @ P_pred

        y_imu = np.array([wrap_angle(yaw_imu - x_upd[2])], dtype=np.float64)
        S_imu = self.H_imu @ P_upd @ self.H_imu.T + self.R_imu
        K_imu = P_upd @ self.H_imu.T @ np.linalg.inv(S_imu)
        self.x = x_upd + (K_imu @ y_imu).ravel()
        self.x[2] = wrap_angle(self.x[2])
        self.P = (I5 - K_imu @ self.H_imu) @ P_upd
        return self.x.copy()

    def correct_pose(self, x: float, y: float, yaw: float, R: np.ndarray) -> None:
        z = np.array([x, y, yaw], dtype=np.float64)
        innov = z - self.H_corr @ self.x
        innov[2] = wrap_angle(innov[2])
        S = self.H_corr @ self.P @ self.H_corr.T + R
        K = self.P @ self.H_corr.T @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        self.x[2] = wrap_angle(self.x[2])
        self.P = (np.eye(5, dtype=np.float64) - K @ self.H_corr) @ self.P
