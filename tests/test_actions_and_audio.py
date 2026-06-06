from __future__ import annotations

import numpy as np

from speech_to_intent.actions.send_imessage import _parse_message
from speech_to_intent.actions.set_timer import _parse_minutes
from speech_to_intent.actions.web_search import handle as web_search_handle
from speech_to_intent.actions.base import ActionContext
from speech_to_intent.audio import AudioFrame, WebRtcVadSegmenter
from speech_to_intent.config import AudioConfig, VadConfig
from speech_to_intent.types import IntentResult


def test_send_imessage_parser_ignores_optional_to() -> None:
    assert _parse_message("send a message to Alex saying see you soon") == (
        "Alex",
        "see you soon",
    )
    assert _parse_message("text Priya that I am running late") == (
        "Priya",
        "I am running late",
    )


def test_timer_parser_supports_hours_and_minutes() -> None:
    assert _parse_minutes("remind me in one hour to check the oven") == 60
    assert _parse_minutes("start a 25 minute focus timer") == 25
    assert _parse_minutes("set a timer") == 5


def test_web_search_rejects_empty_query(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: calls.append((args, kwargs)))
    result = web_search_handle(
        ActionContext(
            transcript="search for",
            intent=IntentResult("web_search", 1.0),
            config={"privacy": {"allow_network": True}},
        )
    )
    assert not result.ok
    assert calls == []


def test_vad_segmenter_keeps_initial_speech_frames() -> None:
    config = AudioConfig(
        chunk_ms=100,
        vad=VadConfig(speech_start_ms=200, speech_end_ms=200),
    )
    segmenter = object.__new__(WebRtcVadSegmenter)
    segmenter.config = config
    segmenter.start_frames = 2
    segmenter.end_frames = 2

    flags = iter([True, True, True, False, False])
    segmenter._is_speech = lambda frame: next(flags)  # type: ignore[method-assign]
    frames = [
        AudioFrame(bytes([index]), np.array([index], dtype=np.float32), index)
        for index in range(5)
    ]

    utterance = next(segmenter.utterances(iter(frames)))

    assert utterance.started_at_ns == 0
    assert utterance.pcm16 == b"\x00\x01\x02\x03\x04"
    assert utterance.samples.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
