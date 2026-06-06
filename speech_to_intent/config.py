from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class VadConfig:
    engine: str = "webrtcvad"
    aggressiveness: int = 2
    speech_start_ms: int = 200
    speech_end_ms: int = 600


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 16000
    channels: int = 1
    chunk_ms: int = 100
    vad: VadConfig = field(default_factory=VadConfig)


@dataclass(frozen=True)
class ActivationConfig:
    hotkey: str = "fn+space"
    hold_to_talk: bool = True


@dataclass(frozen=True)
class TranscriptionConfig:
    model: str = "models/ggml-base.en-q5_1.bin"
    partial_interval_ms: int = 250
    language: str = "en"
    threads: int = 4


@dataclass(frozen=True)
class IntentConfig:
    intents_file: str = "intents.yaml"
    classifier_path: str = "models/intent_logreg.joblib"
    labels_path: str = "models/intent_labels.json"
    threshold: float = 0.60
    fallback_intent: str = "ask_llm"


@dataclass(frozen=True)
class LatencyConfig:
    log_file: str = "data/latency.jsonl"


@dataclass(frozen=True)
class AppConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    activation: ActivationConfig = field(default_factory=ActivationConfig)
    transcription: TranscriptionConfig = field(default_factory=TranscriptionConfig)
    intent: IntentConfig = field(default_factory=IntentConfig)
    actions: dict[str, Any] = field(default_factory=dict)
    latency: LatencyConfig = field(default_factory=LatencyConfig)


def _merge_dict(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dict(merged[key], value)
        else:
            merged[key] = value
    return merged


def _defaults() -> dict[str, Any]:
    return {
        "audio": {
            "sample_rate": 16000,
            "channels": 1,
            "chunk_ms": 100,
            "vad": {
                "engine": "webrtcvad",
                "aggressiveness": 2,
                "speech_start_ms": 200,
                "speech_end_ms": 600,
            },
        },
        "activation": {"hotkey": "fn+space", "hold_to_talk": True},
        "transcription": {
            "model": "models/ggml-base.en-q5_1.bin",
            "partial_interval_ms": 250,
            "language": "en",
            "threads": 4,
        },
        "intent": {
            "intents_file": "intents.yaml",
            "classifier_path": "models/intent_logreg.joblib",
            "labels_path": "models/intent_labels.json",
            "threshold": 0.60,
            "fallback_intent": "ask_llm",
        },
        "actions": {
            "notes_file": "~/notes.md",
            "llm": {"provider": "local", "model": "mlx-community/Phi-3-mini-4k-instruct-4bit"},
            "privacy": {"allow_network": False},
        },
        "latency": {"log_file": "data/latency.jsonl"},
    }


def load_config(path: str | Path | None = None) -> AppConfig:
    raw = _defaults()
    if path:
        config_path = Path(path).expanduser()
        if config_path.exists():
            with config_path.open("r", encoding="utf-8") as handle:
                loaded = yaml.safe_load(handle) or {}
            raw = _merge_dict(raw, loaded)

    audio = raw["audio"]
    transcription = raw["transcription"]
    intent = raw["intent"]
    return AppConfig(
        audio=AudioConfig(
            sample_rate=int(audio["sample_rate"]),
            channels=int(audio["channels"]),
            chunk_ms=int(audio["chunk_ms"]),
            vad=VadConfig(**audio["vad"]),
        ),
        activation=ActivationConfig(**raw["activation"]),
        transcription=TranscriptionConfig(**transcription),
        intent=IntentConfig(**intent),
        actions=raw["actions"],
        latency=LatencyConfig(**raw["latency"]),
    )


def load_intents(path: str | Path) -> dict[str, dict[str, Any]]:
    with Path(path).expanduser().open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    intents = raw.get("intents", {})
    if not isinstance(intents, dict) or not intents:
        raise ValueError(f"No intents found in {path}")
    return intents
