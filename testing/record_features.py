"""Live-display OS-driven feature test runner and MP4 recorder for Objective 4 Combined.

Usage:
  .\.venv\Scripts\python.exe -u Objective_4_Combined\testing\record_features.py --features 1 2 5 6 7
  .\.venv\Scripts\python.exe -u Objective_4_Combined\testing\record_features.py --features 3
  .\.venv\Scripts\python.exe -u Objective_4_Combined\testing\record_features.py --features 4
"""

from __future__ import annotations

import argparse
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time

COMB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(COMB_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from Objective_4_Combined.testing.win_io_recorder import (
    ScreenRecorder,
    close_window,
    find_windows_by_title,
    focus_window,
    get_client_rect_screen,
    hold_key,
    hotkey,
    left_click,
    left_drag,
    mouse_wheel,
    move_window,
    press_key,
    project_world_to_screen,
    right_double_click,
    wait_for_window,
)

VIDEOS_DIR = os.path.join(COMB_DIR, "Videos")
ZOOM_K = math.log(5.993962394644392 / 2.0) / 20.0
DIST_AFTER_42 = 17.66  # Calibrated distance in MuJoCo passive viewer after +42 notches


class MonitoredProcess:
    """Runs run_combined.py on display while capturing live stdout lines asynchronously."""

    def __init__(self, cli_args: list[str]):
        cmd = [sys.executable, "-u", os.path.join(COMB_DIR, "run_combined.py"), *cli_args]
        self.proc = subprocess.Popen(
            cmd,
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self.lines: list[str] = []
        self._q: queue.Queue[str] = queue.Queue()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        assert self.proc.stdout is not None
        for ln in self.proc.stdout:
            s = ln.rstrip("\r\n")
            self.lines.append(s)
            self._q.put(s)
            print("  [sim]", s, flush=True)

    def wait_for_log(self, substr: str, timeout_s: float = 30.0) -> bool:
        t0 = time.monotonic()
        for existing in list(self.lines):
            if substr in existing:
                return True
        while (time.monotonic() - t0) < timeout_s:
            if self.proc.poll() is not None:
                return any(substr in l for l in self.lines)
            try:
                ln = self._q.get(timeout=0.2)
                if substr in ln:
                    return True
            except queue.Empty:
                pass
        return False

    def close_and_wait(self, hwnd: int | None = None, timeout_s: float = 20.0) -> int:
        if hwnd is not None:
            close_window(hwnd)
        try:
            return self.proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            return self.proc.wait(timeout=5)


def _setup_mujoco_window(
    x: int = 10,
    y: int = 10,
    w: int = 1220,
    h: int = 820,
    zoom_notches: int = 42,
    topdown: bool = True,
) -> tuple[int, tuple[int, int, int, int]]:
    win = wait_for_window("MuJoCo :", timeout_s=35.0)
    if win is None:
        raise RuntimeError("MuJoCo window did not appear.")
    hwnd = win[0]
    move_window(hwnd, x, y, w, h)
    focus_window(hwnd)
    time.sleep(0.5)
    rect = get_client_rect_screen(hwnd)
    cx = rect[0] + rect[2] // 2
    cy = rect[1] + rect[3] // 2
    left_click(cx, cy)
    time.sleep(0.15)
    press_key("tab")
    time.sleep(0.12)
    hotkey("shift", "tab")
    time.sleep(0.25)
    if zoom_notches:
        mouse_wheel(cx, cy, zoom_notches)
        time.sleep(0.35)
    if topdown:
        left_drag(cx, cy, cx, cy + 200)
        time.sleep(0.35)
    return hwnd, rect


def _arrange_window(title_substr: str, x: int, y: int, w: int, h: int, timeout_s: float = 4.0) -> int | None:
    win = wait_for_window(title_substr, timeout_s=timeout_s)
    if win is None:
        return None
    hwnd = win[0]
    move_window(hwnd, x, y, w, h)
    return hwnd


def record_01_navigation_and_avoidance() -> None:
    print("\n=== Feature 1: Autonomous Navigation & Obstacle Avoidance ===")
    rec = ScreenRecorder(os.path.join(VIDEOS_DIR, "01_autonomous_navigation_and_obstacle_avoidance.mp4"), fps=12.0)
    mp = MonitoredProcess(
        ["--robot", "1", "--lidar-mode", "2d_rgbd", "--mode", "demo_dynamic", "--planner", "dwa", "--use-ekf", "--use-slam", "--speed", "2.0"]
    )
    rec.start()
    try:
        hwnd, rect = _setup_mujoco_window(10, 10, 1220, 820, zoom_notches=42, topdown=True)
        _arrange_window("TidyBot 2D Warehouse Map", 1250, 20, 560, 560, timeout_s=4.0)
        focus_window(hwnd)

        # Right-double-click floor goal in South aisle past dynamic ODC3 chair
        p1 = project_world_to_screen(2.0, -2.0, 0.0, (0.0, 0.0, 0.0), DIST_AFTER_42, 90.0, -89.0, 45.0, rect)
        if p1:
            right_double_click(*p1)
        mp.wait_for_log("Autonomous goal set", timeout_s=5.0)
        time.sleep(16.0)

        # Second floor goal in North aisle
        p2 = project_world_to_screen(4.5, 1.90, 0.0, (0.0, 0.0, 0.0), DIST_AFTER_42, 90.0, -89.0, 45.0, rect)
        if p2:
            right_double_click(*p2)
        time.sleep(14.0)
        mp.close_and_wait(hwnd)
    finally:
        frames = rec.stop()
        print(f"Saved 01 video ({frames} frames)")


def record_02_pick_and_place() -> None:
    print("\n=== Feature 2: Autonomous Vision-Guided Pick and Place ===")
    rec = ScreenRecorder(os.path.join(VIDEOS_DIR, "02_vision_guided_pick_and_place.mp4"), fps=12.0)
    mp = MonitoredProcess(["--robot", "1", "--lidar-mode", "2d_rgbd", "--speed", "1.5"])
    rec.start()
    try:
        hwnd, rect = _setup_mujoco_window(10, 10, 1220, 820, zoom_notches=42, topdown=True)
        _arrange_window("TidyBot 2D Warehouse Map", 1250, 440, 460, 460, timeout_s=4.0)
        focus_window(hwnd)

        # Open Wrist RGB-D Camera window via key '9'
        press_key("9")
        _arrange_window("Wrist RGB-D", 1250, 10, 520, 390, timeout_s=4.0)
        focus_window(hwnd)

        # Step 1: Snap lookat to East open corridor floor (6.80, 0.0, 0.0) & read exact snapped X, Y
        p_center = project_world_to_screen(6.80, 0.0, 0.0, (0.0, 0.0, 0.0), DIST_AFTER_42, 90.0, -89.0, 45.0, rect)
        if p_center:
            right_double_click(*p_center)
        mp.wait_for_log("[Nav] Autonomous goal set ->", timeout_s=5.0)
        snap_x, snap_y = 6.80, 0.0
        for ln in reversed(mp.lines):
            m_nav = re.search(r"X:\s*([-+]?\d+\.\d+)\s*m,\s*Y:\s*([-+]?\d+\.\d+)\s*m", ln)
            if m_nav and "[Nav] Autonomous goal set" in ln:
                snap_x, snap_y = float(m_nav.group(1)), float(m_nav.group(2))
                break
        print(f"Snapped camera lookat -> ({snap_x:.2f}, {snap_y:.2f})")
        time.sleep(0.6)
        cx = rect[0] + rect[2] // 2
        cy = rect[1] + rect[3] // 2
        mouse_wheel(cx, cy, -26)
        time.sleep(0.5)
        dist_zoom = DIST_AFTER_42 * math.exp(-26 * ZOOM_K)

        # Step 2: Right-double-click pick_red_cube (6.50, -0.35, 0.022)
        p_cube = project_world_to_screen(6.50, -0.35, 0.022, (snap_x, snap_y, 0.0), dist_zoom, 90.0, -89.0, 45.0, rect)
        print("Clicking red cube at", p_cube)
        if p_cube:
            right_double_click(*p_cube)
        held = mp.wait_for_log("Holding object", timeout_s=45.0)
        print("Pick status held=", held)
        # Double-clicking the cube snapped viewer.cam.lookat to the picked object's position!
        pick_x, pick_y, pick_z = 6.50, -0.35, 0.022
        for ln in reversed(mp.lines):
            m_pk = re.search(r"Navigating to inspect \(([-+]?\d+\.\d+),\s*([-+]?\d+\.\d+),\s*([-+]?\d+\.\d+)\)", ln)
            if m_pk:
                pick_x, pick_y, pick_z = float(m_pk.group(1)), float(m_pk.group(2)), float(m_pk.group(3))
                break
        time.sleep(1.5)

        # Step 3: Right-double-click floor_drop_pad_green (6.50, 0.85, 0.070) relative to updated lookat
        p_pad = project_world_to_screen(6.50, 0.85, 0.070, (pick_x, pick_y, pick_z), dist_zoom, 90.0, -89.0, 45.0, rect)
        print(f"Clicking green drop pad from lookat=({pick_x:.2f},{pick_y:.2f},{pick_z:.2f}) at", p_pad)
        if p_pad:
            right_double_click(*p_pad)
        placed = mp.wait_for_log("Released and placed object!", timeout_s=90.0)
        print("Place status placed=", placed)
        time.sleep(3.0)
        mp.close_and_wait(hwnd)
    finally:
        frames = rec.stop()
        print(f"Saved 02 video ({frames} frames)")


def record_03_frontier_exploration() -> None:
    print("\n=== Feature 3: Autonomous Full Frontier Exploration (100% ODC3) ===")
    rec = ScreenRecorder(os.path.join(VIDEOS_DIR, "03_full_frontier_exploration.mp4"), fps=10.0)
    mp = MonitoredProcess(
        ["--robot", "1", "--lidar-mode", "2d_rgbd", "--mode", "explore", "--frontier", "bfs", "--speed", "2.0"]
    )
    rec.start()
    try:
        hwnd, _ = _setup_mujoco_window(10, 10, 1180, 820, zoom_notches=42, topdown=True)
        # Wait briefly and arrange the separate LiDAR & Base Depth sensor windows side-by-side
        _arrange_window("LiDAR Scanned Area", 1200, 10, 480, 460, timeout_s=8.0)
        _arrange_window("Base Depth Camera Scanned Area", 1200, 480, 480, 460, timeout_s=8.0)
        focus_window(hwnd)

        # Run until exploration completes naturally (100% ODC3)
        rc = mp.proc.wait(timeout=1800)
        print("Explore exited with code:", rc)
        time.sleep(2.5)
    finally:
        frames = rec.stop()
        print(f"Saved 03 video ({frames} frames)")


def record_04_change_detection() -> None:
    print("\n=== Feature 4: 3D Room Scanning & Object Change Detection (100% ODC3) ===")
    rec = ScreenRecorder(os.path.join(VIDEOS_DIR, "04_3d_scanning_and_change_detection.mp4"), fps=10.0)
    mp = MonitoredProcess(
        ["--robot", "1", "--lidar-mode", "2d_rgbd", "--mode", "change_detect", "--speed", "3.0"]
    )
    rec.start()
    try:
        hwnd, _ = _setup_mujoco_window(10, 10, 1180, 820, zoom_notches=42, topdown=True)
        _arrange_window("LiDAR Scanned Area", 1200, 10, 480, 460, timeout_s=8.0)
        _arrange_window("Base Depth Camera Scanned Area", 1200, 480, 480, 460, timeout_s=8.0)
        focus_window(hwnd)

        # Wait for Scan 1 completion & Scan 1 3D Matplotlib window
        mp.wait_for_log("Saved 3D preview image", timeout_s=1500.0)
        fig1 = wait_for_window("Figure", timeout_s=20.0)
        if fig1:
            move_window(fig1[0], 180, 60, 1020, 760)
            focus_window(fig1[0])
            time.sleep(4.5)
            close_window(fig1[0])

        # Wait for reset + random object movement + Scan 2 sensor windows
        mp.wait_for_log("Starting autonomous 3D point cloud scan", timeout_s=30.0)
        time.sleep(1.5)
        _arrange_window("LiDAR Scanned Area", 1200, 10, 480, 460, timeout_s=8.0)
        _arrange_window("Base Depth Camera Scanned Area", 1200, 480, 480, 460, timeout_s=8.0)
        focus_window(hwnd)

        # Wait for Scan 2 + 3D Change Detection Matplotlib window
        mp.wait_for_log("Saved 3D change visualization", timeout_s=1500.0)
        fig2 = wait_for_window("Figure", timeout_s=20.0)
        if fig2:
            move_window(fig2[0], 180, 60, 1080, 780)
            focus_window(fig2[0])
            time.sleep(6.0)
            close_window(fig2[0])

        time.sleep(2.5)
        mp.close_and_wait(hwnd)
    finally:
        frames = rec.stop()
        print(f"Saved 04 video ({frames} frames)")


def record_05_realtime_dual_sensor_mapping() -> None:
    print("\n=== Feature 5: Real-Time Dual-Sensor Mapping ===")
    rec = ScreenRecorder(os.path.join(VIDEOS_DIR, "05_realtime_dual_sensor_mapping.mp4"), fps=12.0)
    mp = MonitoredProcess(["--robot", "1", "--lidar-mode", "2d_rgbd", "--use-ekf", "--use-slam", "--speed", "1.5"])
    rec.start()
    try:
        hwnd, rect = _setup_mujoco_window(10, 10, 1180, 820, zoom_notches=42, topdown=True)
        _arrange_window("TidyBot 2D Warehouse Map", 1210, 420, 480, 480, timeout_s=4.0)
        focus_window(hwnd)
        press_key("8")
        _arrange_window("Base RGB-D", 1210, 10, 340, 260, timeout_s=4.0)
        focus_window(hwnd)
        press_key("9")
        _arrange_window("Wrist RGB-D", 1560, 10, 340, 260, timeout_s=4.0)
        focus_window(hwnd)

        # Navigate in 2d_rgbd mode
        focus_window(hwnd)
        time.sleep(0.4)
        p1 = project_world_to_screen(4.6, -1.9, 0.0, (0.0, 0.0, 0.0), DIST_AFTER_42, 90.0, -89.0, 45.0, rect)
        if p1:
            right_double_click(*p1)
        mp.wait_for_log("Autonomous goal set", timeout_s=5.0)
        time.sleep(12.0)

        # Live toggle '6' -> 3d_multiring
        focus_window(hwnd)
        press_key("6")
        mp.wait_for_log("3d_multiring", timeout_s=5.0)
        p2 = project_world_to_screen(6.9, 1.2, 0.0, (0.0, 0.0, 0.0), DIST_AFTER_42, 90.0, -89.0, 45.0, rect)
        if p2:
            right_double_click(*p2)
        time.sleep(12.0)

        # Toggle '6' back -> 2d_rgbd
        press_key("6")
        time.sleep(3.0)
        mp.close_and_wait(hwnd)
    finally:
        frames = rec.stop()
        print(f"Saved 05 video ({frames} frames)")


def record_06_multi_robot_support() -> None:
    print("\n=== Feature 6: Multi-Robot Support (Robot 1 LeKiwi + Robot 2 TidyBot) ===")
    rec = ScreenRecorder(os.path.join(VIDEOS_DIR, "06_multi_robot_support.mp4"), fps=12.0)
    rec.start()
    try:
        # Part A: Robot 1 (LeKiwi)
        mp1 = MonitoredProcess(["--robot", "1", "--lidar-mode", "2d_rgbd", "--speed", "1.5"])
        hwnd1, rect1 = _setup_mujoco_window(10, 10, 1220, 820, zoom_notches=42, topdown=True)
        _arrange_window("TidyBot 2D Warehouse Map", 1250, 20, 520, 520, timeout_s=4.0)
        focus_window(hwnd1)
        p1 = project_world_to_screen(4.8, -1.9, 0.0, (0.0, 0.0, 0.0), DIST_AFTER_42, 90.0, -89.0, 45.0, rect1)
        if p1:
            right_double_click(*p1)
        time.sleep(11.0)
        hold_key("w", 0.8)
        hold_key("r", 0.8)
        time.sleep(2.0)
        mp1.close_and_wait(hwnd1)
        time.sleep(1.0)

        # Part B: Robot 2 (Stanford TidyBot)
        mp2 = MonitoredProcess(["--robot", "2", "--lidar-mode", "2d_rgbd", "--speed", "1.5"])
        hwnd2, rect2 = _setup_mujoco_window(10, 10, 1220, 820, zoom_notches=42, topdown=True)
        _arrange_window("TidyBot 2D Warehouse Map", 1250, 20, 520, 520, timeout_s=4.0)
        focus_window(hwnd2)
        press_key("8")
        _arrange_window("Base RGB-D", 1250, 550, 360, 280, timeout_s=4.0)
        focus_window(hwnd2)
        p2 = project_world_to_screen(4.0, -1.95, 0.0, (0.0, 0.0, 0.0), DIST_AFTER_42, 90.0, -89.0, 45.0, rect2)
        if p2:
            right_double_click(*p2)
        time.sleep(12.0)
        hold_key("w", 0.9)
        hold_key("r", 0.9)
        hold_key("o", 0.4)
        hold_key("c", 0.4)
        time.sleep(2.0)
        mp2.close_and_wait(hwnd2)
    finally:
        frames = rec.stop()
        print(f"Saved 06 video ({frames} frames)")


def record_07_teleop_and_workspaces() -> None:
    print("\n=== Feature 7: Interactive Teleoperation & Simulation Workspaces ===")
    rec = ScreenRecorder(os.path.join(VIDEOS_DIR, "07_interactive_teleoperation_and_workspaces.mp4"), fps=12.0)
    rec.start()
    try:
        # 1. ODC3 workspace: base drive, strafe, arm, gripper, chair select/move, sensor toggles
        mp1 = MonitoredProcess(["--env", "odc3", "--robot", "1", "--lidar-mode", "2d_rgbd", "--speed", "1.5"])
        hwnd1, _ = _setup_mujoco_window(10, 10, 1220, 820, zoom_notches=42, topdown=True)
        _arrange_window("TidyBot 2D Warehouse Map", 1250, 20, 520, 520, timeout_s=4.0)
        focus_window(hwnd1)
        hold_key("up", 1.2)
        hold_key("left", 0.8)
        hold_key("n", 0.6)
        hold_key("w", 0.7)
        hold_key("r", 0.7)
        hold_key("o", 0.3)
        hold_key("c", 0.3)
        press_key("7")
        time.sleep(0.3)
        hold_key("j", 1.2)
        hold_key(",", 0.7)
        press_key("v")
        time.sleep(0.5)
        press_key("v")
        time.sleep(1.0)
        mp1.close_and_wait(hwnd1)
        time.sleep(1.0)

        # 2. ODC3 No Chairs workspace
        mp2 = MonitoredProcess(["--env", "odc3_no_chairs", "--robot", "1", "--lidar-mode", "2d_rgbd", "--speed", "1.5"])
        hwnd2, _ = _setup_mujoco_window(10, 10, 1220, 820, zoom_notches=42, topdown=True)
        _arrange_window("TidyBot 2D Warehouse Map", 1250, 20, 520, 520, timeout_s=4.0)
        focus_window(hwnd2)
        hold_key("up", 1.5)
        hold_key("right", 0.8)
        hold_key("w", 0.6)
        time.sleep(1.0)
        mp2.close_and_wait(hwnd2)
        time.sleep(1.0)

        # 3. Warehouse workspace with dynamic Ergochair
        mp3 = MonitoredProcess(["--env", "warehouse", "--robot", "1", "--lidar-mode", "2d_rgbd", "--dynamic-chair", "--speed", "1.5"])
        hwnd3, _ = _setup_mujoco_window(10, 10, 1220, 820, zoom_notches=42, topdown=True)
        _arrange_window("TidyBot 2D Warehouse Map", 1250, 20, 520, 520, timeout_s=4.0)
        focus_window(hwnd3)
        hold_key("up", 1.2)
        hold_key("u", 1.0)
        hold_key("y", 1.0)
        time.sleep(1.0)
        mp3.close_and_wait(hwnd3)
    finally:
        frames = rec.stop()
        print(f"Saved 07 video ({frames} frames)")


RUNNERS = {
    1: record_01_navigation_and_avoidance,
    2: record_02_pick_and_place,
    3: record_03_frontier_exploration,
    4: record_04_change_detection,
    5: record_05_realtime_dual_sensor_mapping,
    6: record_06_multi_robot_support,
    7: record_07_teleop_and_workspaces,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6, 7])
    args = parser.parse_args()
    os.makedirs(VIDEOS_DIR, exist_ok=True)
    for fid in args.features:
        RUNNERS[fid]()


if __name__ == "__main__":
    main()
