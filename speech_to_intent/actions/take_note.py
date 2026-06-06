from __future__ import annotations

import re
import time
from pathlib import Path

from speech_to_intent.actions.base import ActionContext
from speech_to_intent.types import ActionResult


def handle(context: ActionContext) -> ActionResult:
    target = Path(context.config.get("notes_file", "~/notes.md")).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    note = re.sub(r"^(take a note|note that|write this down|remember that)\s+", "", context.transcript, flags=re.I)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(f"\n- {time.strftime('%Y-%m-%d %H:%M')}: {note.strip()}\n")
    return ActionResult(True, f"Added note to {target}.")
