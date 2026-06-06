from __future__ import annotations

import re
import subprocess

from speech_to_intent.actions.applescript import quote
from speech_to_intent.actions.base import ActionContext
from speech_to_intent.types import ActionResult


def _parse_message(text: str) -> tuple[str, str]:
    patterns = [
        r"(?:send (?:a |an )?(?:imessage|message)(?:\s+to)?|text)\s+(?P<to>.+?)\s+(?:that|saying)\s+(?P<body>.+)",
        r"imessage\s+(?P<to>.+?)\s+(?P<body>.+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.I)
        if match:
            return match.group("to").strip(), match.group("body").strip()
    return "", ""


def handle(context: ActionContext) -> ActionResult:
    recipient, body = _parse_message(context.transcript)
    if not recipient or not body:
        return ActionResult(False, "Could not parse recipient and message.")

    script = f'''
    tell application "Messages"
      set targetBuddy to first buddy whose name contains {quote(recipient)}
      send {quote(body)} to targetBuddy
    end tell
    '''
    completed = subprocess.run(["osascript", "-e", script], check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        return ActionResult(False, completed.stderr.strip() or "Messages automation failed.")
    return ActionResult(True, f"Sent message to {recipient}.")
