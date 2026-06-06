from __future__ import annotations

import subprocess
import sys

import pyperclip

from speech_to_intent.actions.base import ActionContext
from speech_to_intent.types import ActionResult


def handle(context: ActionContext) -> ActionResult:
    text = pyperclip.paste()
    if not text.strip():
        return ActionResult(False, "Clipboard is empty.")
    prompt = f"Summarize this in 3 bullets:\n\n{text[:6000]}"
    completed = subprocess.run(
        [sys.executable, "-m", "mlx_lm.generate", "--prompt", prompt],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return ActionResult(False, completed.stderr.strip() or "Local summarization failed.")
    print(completed.stdout.strip())
    return ActionResult(True, completed.stdout.strip())
