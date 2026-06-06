from __future__ import annotations

import subprocess

from speech_to_intent.actions.base import ActionContext
from speech_to_intent.types import ActionResult


def handle(context: ActionContext) -> ActionResult:
    text = context.transcript.lower()
    if "dark mode" in text:
        script = 'tell application "System Events" to tell appearance preferences to set dark mode to not dark mode'
        completed = subprocess.run(["osascript", "-e", script], check=False, capture_output=True, text=True)
        if completed.returncode != 0:
            return ActionResult(False, completed.stderr.strip() or "Could not toggle dark mode.")
        return ActionResult(True, "Toggled dark mode.")
    if "mute" in text:
        subprocess.run(["osascript", "-e", "set volume output muted true"], check=False)
        return ActionResult(True, "Muted output.")
    if "bluetooth" in text:
        subprocess.run(["open", "x-apple.systempreferences:com.apple.BluetoothSettings"], check=False)
        return ActionResult(True, "Opened Bluetooth settings.")
    subprocess.run(["open", "x-apple.systempreferences:"], check=False)
    return ActionResult(True, "Opened System Settings.")
