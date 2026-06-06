from __future__ import annotations

from speech_to_intent.actions.base import ActionContext
from speech_to_intent.types import ActionResult


def handle(context: ActionContext) -> ActionResult:
    return ActionResult(True, "Exit requested.", {"exit": True})
