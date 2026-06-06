from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RouterStatus(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    TRANSCRIBING = "transcribing"
    EXECUTING = "executing"


@dataclass(frozen=True)
class IntentResult:
    name: str
    confidence: float
    scores: dict[str, float] = field(default_factory=dict)
    fallback_used: bool = False


@dataclass(frozen=True)
class ActionResult:
    ok: bool
    message: str = ""
    data: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TranscriptEvent:
    text: str
    is_final: bool
    started_at_ns: int
    emitted_at_ns: int
