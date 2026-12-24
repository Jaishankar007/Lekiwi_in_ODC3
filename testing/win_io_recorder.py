"""Win32 OS-level keyboard/mouse input simulation & full-desktop MP4 screen recorder."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import math
import os
import threading
import time
import cv2
import numpy as np
from PIL import ImageGrab

# Make process DPI-aware so GetWindowRect / SetCursorPos match physical 1920x1080 pixels 1:1
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

user32 = ctypes.windll.user32

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_ABSOLUTE = 0x8000

WM_CLOSE = 0x0010

ULONG_PTR = wintypes.WPARAM


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("union", _INPUT_UNION)]


VK_MAP: dict[str, int] = {
    "backspace": 0x08,
    "tab": 0x09,
    "enter": 0x0D,
    "shift": 0x10,
    "ctrl": 0x11,
    "alt": 0x12,
    "esc": 0x1B,
    "space": 0x20,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    ",": 0xBC,
    ".": 0xBE,
    "f4": 0x73,
}
EXTENDED_VKS = {0x25, 0x26, 0x27, 0x28}


def _vk_for_key(key: str) -> int:
    k = key.lower()
    if k in VK_MAP:
        return VK_MAP[k]
    if len(k) == 1 and ("a" <= k <= "z" or "0" <= k <= "9"):
        return ord(k.upper())
    raise ValueError(f"Unsupported key: {key!r}")


def _send_key_event(vk: int, key_up: bool = False) -> None:
    scan = user32.MapVirtualKeyW(vk, 0)
    flags = KEYEVENTF_EXTENDEDKEY if vk in EXTENDED_VKS else 0
    if key_up:
        flags |= KEYEVENTF_KEYUP
    inp = INPUT(
        type=INPUT_KEYBOARD,
        union=_INPUT_UNION(ki=KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0)),
    )
    user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))


def key_down(key: str) -> None:
    _send_key_event(_vk_for_key(key), key_up=False)


def key_up(key: str) -> None:
    _send_key_event(_vk_for_key(key), key_up=True)


def press_key(key: str, hold_s: float = 0.08) -> None:
    key_down(key)
    time.sleep(hold_s)
    key_up(key)


def hotkey(*keys: str, hold_s: float = 0.08) -> None:
    for k in keys:
        key_down(k)
        time.sleep(0.02)
    time.sleep(hold_s)
    for k in reversed(keys):
        key_up(k)
        time.sleep(0.02)


def _send_mouse_abs(x: int, y: int, flags: int, mouse_data: int = 0) -> None:
    sw = max(1, user32.GetSystemMetrics(0) - 1)
    sh = max(1, user32.GetSystemMetrics(1) - 1)
    ax = int(round(x * 65535.0 / sw))
    ay = int(round(y * 65535.0 / sh))
    inp = INPUT(
        type=INPUT_MOUSE,
        union=_INPUT_UNION(
            mi=MOUSEINPUT(
                dx=ax,
                dy=ay,
                mouseData=wintypes.DWORD(mouse_data & 0xFFFFFFFF),
                dwFlags=flags | MOUSEEVENTF_ABSOLUTE,
                time=0,
                dwExtraInfo=0,
            )
        ),
    )
    user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))


def move_mouse(x: int, y: int) -> None:
    user32.SetCursorPos(int(x), int(y))
    _send_mouse_abs(int(x), int(y), MOUSEEVENTF_MOVE)


def left_click(x: int, y: int) -> None:
    move_mouse(x, y)
    time.sleep(0.03)
    _send_mouse_abs(x, y, MOUSEEVENTF_LEFTDOWN)
    time.sleep(0.03)
    _send_mouse_abs(x, y, MOUSEEVENTF_LEFTUP)


def mouse_wheel(x: int, y: int, notches: int) -> None:
    """Scroll wheel at (x, y); positive zooms in, negative zooms out."""
    move_mouse(x, y)
    time.sleep(0.04)
    step_sign = 1 if notches >= 0 else -1
    for _ in range(abs(notches)):
        _send_mouse_abs(x, y, MOUSEEVENTF_WHEEL, mouse_data=step_sign * 120)
        time.sleep(0.04)


def right_double_click(x: int, y: int, ctrl: bool = False, shift: bool = False) -> None:
    """Send real OS right double-click at screen coordinates (x, y)."""
    if ctrl:
        key_down("ctrl")
    if shift:
        key_down("shift")
    time.sleep(0.03)
    move_mouse(x, y)
    time.sleep(0.05)
    for _ in range(2):
        _send_mouse_abs(x, y, MOUSEEVENTF_RIGHTDOWN)
        time.sleep(0.035)
        _send_mouse_abs(x, y, MOUSEEVENTF_RIGHTUP)
        time.sleep(0.075)
    time.sleep(0.05)
    if shift:
        key_up("shift")
    if ctrl:
        key_up("ctrl")


def left_drag(x1: int, y1: int, x2: int, y2: int, steps: int = 12) -> None:
    move_mouse(x1, y1)
    time.sleep(0.04)
    _send_mouse_abs(x1, y1, MOUSEEVENTF_LEFTDOWN)
    time.sleep(0.04)
    for i in range(1, steps + 1):
        t = i / steps
        move_mouse(int(round(x1 + (x2 - x1) * t)), int(round(y1 + (y2 - y1) * t)))
        time.sleep(0.02)
    _send_mouse_abs(x2, y2, MOUSEEVENTF_LEFTUP)


def hold_key(key: str, duration_s: float) -> None:
    key_down(key)
    time.sleep(duration_s)
    key_up(key)


def right_drag(x1: int, y1: int, x2: int, y2: int, steps: int = 12) -> None:
    move_mouse(x1, y1)
    time.sleep(0.04)
    _send_mouse_abs(x1, y1, MOUSEEVENTF_RIGHTDOWN)
    time.sleep(0.04)
    for i in range(1, steps + 1):
        t = i / steps
        move_mouse(int(round(x1 + (x2 - x1) * t)), int(round(y1 + (y2 - y1) * t)))
        time.sleep(0.02)
    _send_mouse_abs(x2, y2, MOUSEEVENTF_RIGHTUP)


def find_windows_by_title(substr: str) -> list[tuple[int, str]]:
    matches: list[tuple[int, str]] = []
    sub_low = substr.lower()

    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _cb(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value
        if sub_low in title.lower():
            matches.append((int(hwnd), title))
        return True

    user32.EnumWindows(WNDENUMPROC(_cb), 0)
    return matches


def wait_for_window(substr: str, timeout_s: float = 25.0) -> tuple[int, str] | None:
    t0 = time.monotonic()
    while (time.monotonic() - t0) < timeout_s:
        wins = find_windows_by_title(substr)
        if wins:
            return wins[0]
        time.sleep(0.25)
    return None


def focus_window(hwnd: int) -> None:
    user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    # AttachThreadInput workaround so SetForegroundWindow succeeds reliably
    fg = user32.GetForegroundWindow()
    fg_tid = user32.GetWindowThreadProcessId(fg, None)
    cur_tid = ctypes.windll.kernel32.GetCurrentThreadId()
    if fg_tid and fg_tid != cur_tid:
        user32.AttachThreadInput(cur_tid, fg_tid, True)
    user32.BringWindowToTop(hwnd)
    user32.SetForegroundWindow(hwnd)
    if fg_tid and fg_tid != cur_tid:
        user32.AttachThreadInput(cur_tid, fg_tid, False)
    time.sleep(0.15)


def close_window(hwnd: int) -> None:
    user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)


def get_client_rect_screen(hwnd: int) -> tuple[int, int, int, int]:
    """Return client area (left, top, width, height) in physical screen pixels."""
    rc = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(rc))
    pt = wintypes.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    return int(pt.x), int(pt.y), int(rc.right - rc.left), int(rc.bottom - rc.top)


def move_window(hwnd: int, x: int, y: int, w: int, h: int) -> None:
    user32.MoveWindow(hwnd, int(x), int(y), int(w), int(h), True)


def project_world_to_screen(
    wx: float,
    wy: float,
    wz: float,
    lookat: tuple[float, float, float],
    distance: float,
    azimuth_deg: float,
    elevation_deg: float,
    fovy_deg: float,
    client_rect: tuple[int, int, int, int],
) -> tuple[int, int] | None:
    """Project 3D world coordinate to screen pixel inside a MuJoCo free-camera client area."""
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    # In MuJoCo mjv_updateCamera, forward vector from camera to lookat:
    fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=float)
    cam_pos = np.array(lookat, dtype=float) - float(distance) * fwd
    up_world = np.array([0.0, 0.0, 1.0], dtype=float)
    right = np.cross(fwd, up_world)
    rn = float(np.linalg.norm(right))
    right = right / rn if rn > 1e-8 else np.array([1.0, 0.0, 0.0])
    up = np.cross(right, fwd)

    rel = np.array([wx, wy, wz], dtype=float) - cam_pos
    zc = float(np.dot(rel, fwd))
    if zc <= 0.05:
        return None
    xc = float(np.dot(rel, right))
    yc = float(np.dot(rel, up))

    left, top, width, height = client_rect
    tan_half_y = math.tan(math.radians(fovy_deg) * 0.5)
    aspect = width / max(1.0, float(height))
    ndc_x = xc / (zc * tan_half_y * aspect)
    ndc_y = yc / (zc * tan_half_y)

    sx = int(round(left + (0.5 + 0.5 * ndc_x) * width))
    sy = int(round(top + (0.5 - 0.5 * ndc_y) * height))
    return sx, sy


class ScreenRecorder:
    """Non-blocking full-desktop MP4 screen recorder."""

    def __init__(self, output_mp4: str, fps: float = 12.0, out_size: tuple[int, int] = (1280, 720)):
        self.output_mp4 = output_mp4
        self.fps = float(fps)
        self.out_size = tuple(out_size)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.frame_count = 0

    def start(self) -> None:
        os.makedirs(os.path.dirname(self.output_mp4), exist_ok=True)
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> int:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=8.0)
        return self.frame_count

    def _run(self) -> None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(self.output_mp4, fourcc, self.fps, self.out_size)
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter for {self.output_mp4}")
        period = 1.0 / self.fps
        try:
            while not self._stop.is_set():
                t0 = time.perf_counter()
                img = ImageGrab.grab(all_screens=False)
                bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                if (bgr.shape[1], bgr.shape[0]) != self.out_size:
                    bgr = cv2.resize(bgr, self.out_size, interpolation=cv2.INTER_AREA)
                writer.write(bgr)
                self.frame_count += 1
                dt = time.perf_counter() - t0
                if dt < period:
                    time.sleep(period - dt)
        finally:
            writer.release()
