"""Robot profiles and base spawn helper for Objective 4 3D room scanning."""

from __future__ import annotations

import mujoco
import numpy as np

from Objective_4_Combined.control.tidybot_controller import TidyBotController

SCAN_ROBOT_PROFILES = {
    "lekiwi": {
        "label": "LeKiwi Robot",
        "xml_file": "lekiwi_robot.xml",
        "keyframe_idx": 0,
        "arm_qpos": None,
        "use_wrist_cam": True,
        "base_min_depth": 0.25,
        "wrist_min_depth": 0.38,
        "obs_clear_radius": 0.28,
        "floor_clear_radius": 0.22,
        "map_robot_radius": 0.20,
        "max_z_clearance": 0.48,
    },
    "tidybot": {
        "label": "Stanford TidyBot",
        "xml_file": "tidybot.xml",
        "keyframe_idx": 0,
        "arm_qpos": {
            "joint_1": 0.0,
            "joint_2": -0.05,
            "joint_3": 3.1416,
            "joint_4": -0.80,
            "joint_5": 0.0,
            "joint_6": -1.25,
            "joint_7": 1.5708,
        },
        "use_wrist_cam": True,
        "base_min_depth": 0.35,
        "wrist_min_depth": 0.44,
        "obs_clear_radius": 0.36,
        "floor_clear_radius": 0.32,
        "map_robot_radius": 0.28,
        "max_z_clearance": 1.10,
    },
}


def apply_base_spawn(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    controller: TidyBotController,
    pose: tuple[float, float, float],
) -> None:
    """Places planar joints (`joint_x`, `joint_y`, `joint_th`) cleanly at `pose`."""
    for jname, val in zip(("joint_x", "joint_y", "joint_th"), pose):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jname)
        if jid >= 0:
            data.qpos[int(model.jnt_qposadr[jid])] = float(val)
        if aid >= 0:
            controller.target_ctrl.put(aid, float(val))
            data.ctrl[aid] = float(val)
    mujoco.mj_forward(model, data)
