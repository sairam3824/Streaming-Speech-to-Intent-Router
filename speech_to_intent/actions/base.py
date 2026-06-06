from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from speech_to_intent.types import ActionResult, IntentResult


@dataclass(frozen=True)
class ActionContext:
    transcript: str
    intent: IntentResult
    config: dict


class ActionHandler(Protocol):
    def __call__(self, context: ActionContext) -> ActionResult:
        ...
