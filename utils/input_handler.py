import time
from pynput import keyboard, mouse


class KeyboardHandler:
    def __init__(self):
        self.pressed_keys = set()
        self.listener = keyboard.Listener(
            on_press=self._on_press, on_release=self._on_release
        )
        self._last_press_time = 0.0
        self._last_press_xy = (0, 0)
        self._last_press_btn = None
        self._double_click_time = 0.0
        self.mouse_listener = mouse.Listener(on_click=self._on_click)

    def start(self):
        self.listener.start()
        self.mouse_listener.start()
        self.print_controls()

    def stop(self):
        self.listener.stop()
        self.mouse_listener.stop()

    def _on_click(self, x, y, button, pressed):
        # MuJoCo uses Right double-click to snap cam.lookat (and ignore scroll / hold-drags)
        if not pressed or button not in (mouse.Button.right, mouse.Button.left):
            return
        now = time.monotonic()
        dx = x - self._last_press_xy[0]
        dy = y - self._last_press_xy[1]
        if (
            button == self._last_press_btn
            and (now - self._last_press_time) <= 0.50
            and (dx * dx + dy * dy) <= 256
        ):
            self._double_click_time = now
            self._last_press_time = 0.0
        else:
            self._last_press_time = now
            self._last_press_xy = (x, y)
            self._last_press_btn = button

    def get_double_click_time(self) -> float:
        return self._double_click_time

    def consume_double_click(self):
        self._double_click_time = 0.0

    def _on_press(self, key):
        try:
            self.pressed_keys.add(key.char.lower())
        except AttributeError:
            self.pressed_keys.add(key)

    def _on_release(self, key):
        try:
            self.pressed_keys.discard(key.char.lower())
        except AttributeError:
            self.pressed_keys.discard(key)

    @staticmethod
    def print_controls():
        print("\n--- Stanford TidyBot Controls ---")
        print("Autonomous Go-To Goal     : Double-Click any spot on warehouse floor")
        print("Drive Forward / Back      : Up / Down Arrows (overrides autonomous goal)")
        print("Rotate Base Left / Right  : Left / Right Arrows")
        print("Strafe Base Left / Right  : N / M")
        print("Arm X (Fwd / Back)        : W / S")
        print("Arm Y (Left / Right)      : A / D")
        print("Arm Z (Up / Down)         : R / F")
        print("Gripper Yaw / Pitch / Roll: Q / E, T / G, Z / X")
        print("Open / Close Gripper      : O / C")
        print("Reset Pose                : Backspace")
        print("Toggle 2D LiDAR On/Off    : L (in MuJoCo window)")
        print("Toggle LiDAR Dots On/Off  : V (in MuJoCo window)")
        print("Toggle Obstacle Avoidance : K (in MuJoCo window)")
        print("Toggle Base RGB-D Camera  : 8 (in MuJoCo window)")
        print("Toggle Wrist RGB-D Camera : 9 (in MuJoCo window)\n")
