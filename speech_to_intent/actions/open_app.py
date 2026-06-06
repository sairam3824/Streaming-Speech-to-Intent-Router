from __future__ import annotations

import re
import subprocess

from speech_to_intent.actions.base import ActionContext
from speech_to_intent.types import ActionResult


def _extract_app_name(text: str) -> str:
    cleaned = re.sub(r"^(please\s+)?(open|launch|start)\s+", "", text.strip(), flags=re.I)
    return cleaned.strip(" .") or text.strip()


def handle(context: ActionContext) -> ActionResult:
    app_name = _extract_app_name(context.transcript)
    if not app_name:
        return ActionResult(False, "No application name found.")
    completed = subprocess.run(["open", "-a", app_name], check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        return ActionResult(False, completed.stderr.strip() or f"Could not open {app_name}.")
    return ActionResult(True, f"Opened {app_name}.")
