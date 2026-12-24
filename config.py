import os
import numpy as np

# Scene & Robot Identifiers
SCENE_XML_PATH = "warehouse.xml"
LIDAR_SITE_NAME = "lidar_site"

ENV_PROFILES = {
    "warehouse": {
        "scene": "warehouse.xml",
        "map_size_m": 20.0,
        "map_save_path": os.path.join(os.path.dirname(os.path.abspath(__file__)), "maps", "warehouse_map.npz"),
    },
    "odc3": {
        "scene": "odc3_workspace.xml",
        "map_size_m": 24.0,
        "map_save_path": os.path.join(os.path.dirname(os.path.abspath(__file__)), "maps", "odc3_map.npz"),
    },
    "odc3_no_chairs": {
        "scene": "odc3_workspace_no_chairs.xml",
        "map_size_m": 24.0,
        "map_save_path": os.path.join(os.path.dirname(os.path.abspath(__file__)), "maps", "odc3_no_chairs_map.npz"),
    },
}


def configure_environment(env_name: str = "warehouse"):
    """Configures scene path and map bounds for the selected workspace."""
    global SCENE_XML_PATH, MAP_SIZE_M, MAP_SAVE_PATH
    if env_name not in ENV_PROFILES:
        raise ValueError(f"Unknown environment '{env_name}'. Valid: {list(ENV_PROFILES)}")
    prof = ENV_PROFILES[env_name]
    SCENE_XML_PATH = prof["scene"]
    MAP_SIZE_M = prof["map_size_m"]
    MAP_SAVE_PATH = prof["map_save_path"]

# Base & Arm Speeds / IK Parameters (LeKiwi 3-wheel omni-drive + SO-ARM100)
BASE_LIN_SPEED = 0.62    # m/s
BASE_ANG_SPEED = 1.4     # rad/s
ARM_LIN_SPEED  = 0.23    # m/s
ARM_ANG_SPEED  = 1.0     # rad/s
DAMPING        = 0.06
MAX_JNT_VEL    = 2.5
MAX_LEAD_DIST  = 0.09    # meters anti-windup leash
MAX_LEAD_ANG   = 0.35    # radians anti-windup leash

# LeKiwi Mobile Base Geometry (meters)
LEKIWI_WHEEL_RADIUS = 0.05
LEKIWI_BASE_RADIUS  = 0.125

# 2D Planar LiDAR Settings
LIDAR_NUM_RAYS     = 270
LIDAR_ANGLE_MIN    = -3 * np.pi / 4   # -135 deg
LIDAR_ANGLE_MAX    =  3 * np.pi / 4   # +135 deg
LIDAR_MAX_RANGE    = 6.0              # 6.0m max detection range
LIDAR_MIN_RANGE    = 0.05
LIDAR_UPDATE_STEPS = 25               # ~20 Hz for 0.002s timestep
LIDAR_MAX_DRAW     = 270

# Camera Configuration (480x320 for fast rendering)
CAMERA_WIDTH        = 480
CAMERA_HEIGHT       = 320
ACTIVE_CAMERAS      = ["base", "wrist"]
CAMERA_UPDATE_STEPS = 50              # ~10 Hz for 0.002s timestep
DEPTH_MIN_RANGE     = 0.10            # meters
DEPTH_MAX_RANGE     = 5.00            # meters

# Robot Vertical Clearance Envelope (for Base RGB-D Tabletop & Overhang Detection)
ROBOT_MIN_Z_CLEARANCE = 0.03          # meters: ignore floor points below 3 cm
ROBOT_MAX_Z_CLEARANCE = 0.48          # meters: detect tabletops/shelves up to LeKiwi height
DEPTH_FUSION_STRIDE   = 8             # subsample every 8th pixel for fast fusion

# 2D Occupancy Grid Map Settings (stored in map/ folder)
MAP_RESOLUTION_M    = 0.10            # 10 cm per grid cell
MAP_SIZE_M          = 20.0            # 20m x 20m warehouse coverage (-10m to +10m)
MAP_ROBOT_RADIUS_M  = 0.20            # obstacle inflation radius protecting LeKiwi + carried object
MAP_SAVE_PATH       = os.path.join(os.path.dirname(os.path.abspath(__file__)), "maps", "warehouse_map.npz")

# Autonomous Navigation & Reactive Safety
GOAL_POS_TOLERANCE   = 0.045          # meters: general floor navigation tolerance
GOAL_YAW_TOLERANCE   = 0.08           # radians (~4.5 deg)
DOCK_POS_TOLERANCE   = 0.010          # meters: precision pick/place base alignment (1.0 cm)
DOCK_YAW_TOLERANCE   = 0.025          # radians (~1.4 deg) precision yaw alignment
DOCK_ENGAGE_RADIUS   = 0.18           # meters: engage omnidirectional fine docking within 18 cm
GOAL_SLOW_RADIUS     = 0.50           # meters: smooth deceleration near goal
WAYPOINT_TOLERANCE   = 0.14           # meters: advance to next A* waypoint

OBS_INFLUENCE_DIST   = 0.32           # Gentle centering inside narrow aisles
OBS_STOP_DIST        = 0.10           # Emergency stop when front bumper lidar is within 10 cm
OBS_REPULSION_GAIN   = 0.25           # Prevents side walls from pushing robot backward out of gaps
OBS_TANGENT_GAIN     = 0.45

# Runtime Toggle Defaults
DEFAULT_LIDAR_ENABLED      = True
DEFAULT_SHOW_LIDAR_DOTS    = True
DEFAULT_SHOW_BASE_CAMERA   = True     # Toggle window with '8'
DEFAULT_SHOW_WRIST_CAMERA  = True     # Toggle window with '9'
DEFAULT_OBS_AVOID          = True     # Toggle obstacle avoidance with 'K'
DEFAULT_SHOW_MAP           = True     # Toggle 2D Map window with 'M' (in MuJoCo window)
