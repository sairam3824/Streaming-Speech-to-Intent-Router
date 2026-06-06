from __future__ import annotations

import re
import subprocess

from speech_to_intent.actions.applescript import quote
from speech_to_intent.actions.base import ActionContext
from speech_to_intent.types import ActionResult


def handle(context: ActionContext) -> ActionResult:
    text = context.transcript.lower()
    if "pause" in text:
        command = "pause"
    elif "skip" in text or "next" in text:
        command = "next track"
    elif "play" in text:
        query = re.sub(r"^play\s+", "", context.transcript, flags=re.I).strip()
        command = f"play playlist {quote(query)}" if query else "play"
    else:
        command = "playpause"
    completed = subprocess.run(
        ["osascript", "-e", f'tell application "Music" to {command}'],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return ActionResult(False, completed.stderr.strip() or "Music command failed.")
    return ActionResult(True, "Music command sent.")
