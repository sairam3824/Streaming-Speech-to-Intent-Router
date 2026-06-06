from __future__ import annotations

import threading
from dataclasses import dataclass


@dataclass
class HotKeyActivation:
    hotkey: str = "fn+space"
    hold_to_talk: bool = True

    def __post_init__(self) -> None:
        self.active = threading.Event()
        self._pressed: set[str] = set()
        self._listener = None
        self._required = {part.strip().lower() for part in self.hotkey.split("+")}

    def start(self) -> threading.Event:
        from pynput import keyboard

        def normalize(key) -> str:
            if key == keyboard.Key.space:
                return "space"
            if getattr(keyboard.Key, "fn", None) is not None and key == keyboard.Key.fn:
                return "fn"
            if key in {keyboard.Key.ctrl, keyboard.Key.ctrl_l, keyboard.Key.ctrl_r}:
                return "ctrl"
            if key in {keyboard.Key.alt, keyboard.Key.alt_l, keyboard.Key.alt_r}:
                return "alt"
            if key in {keyboard.Key.cmd, keyboard.Key.cmd_l, keyboard.Key.cmd_r}:
                return "cmd"
            if key in {keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r}:
                return "shift"
            return getattr(key, "char", str(key)).lower()

        def on_press(key):
            self._pressed.add(normalize(key))
            if self._required.issubset(self._pressed):
                if self.hold_to_talk:
                    self.active.set()
                else:
                    if self.active.is_set():
                        self.active.clear()
                    else:
                        self.active.set()

        def on_release(key):
            self._pressed.discard(normalize(key))
            if self.hold_to_talk and not self._required.issubset(self._pressed):
                self.active.clear()

        self._listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self._listener.start()
        return self.active

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
        self.active.clear()
