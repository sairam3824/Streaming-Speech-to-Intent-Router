from __future__ import annotations

from pathlib import Path

from speech_to_intent.actions import HANDLER_MODULES
from speech_to_intent.config import load_config, load_intents


ROOT = Path(__file__).resolve().parents[1]


def test_intents_have_handlers() -> None:
    intents = load_intents(ROOT / "intents.yaml")
    assert len(intents) == 12
    assert set(intents) == set(HANDLER_MODULES)


def test_default_config_loads() -> None:
    config = load_config(ROOT / "config.example.yaml")
    assert config.audio.sample_rate == 16000
    assert config.audio.chunk_ms == 100
    assert config.intent.threshold == 0.60
