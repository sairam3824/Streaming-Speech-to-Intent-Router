from __future__ import annotations

import subprocess
import time
from pathlib import Path

from speech_to_intent.actions.base import ActionContext
from speech_to_intent.types import ActionResult


def handle(context: ActionContext) -> ActionResult:
    target = Path("~/Desktop").expanduser() / f"s2i-screenshot-{time.strftime('%Y%m%d-%H%M%S')}.png"
    completed = subprocess.run(["screencapture", str(target)], check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        return ActionResult(False, completed.stderr.strip() or "Screenshot failed.")
    return ActionResult(True, f"Saved screenshot to {target}.")
