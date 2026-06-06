from __future__ import annotations

import signal
import threading
import time
from collections.abc import Callable, Iterable

from speech_to_intent.actions import execute_intent
from speech_to_intent.actions.base import ActionContext
from speech_to_intent.audio import SoundDeviceStreamer, WebRtcVadSegmenter
from speech_to_intent.classifier import IntentClassifier
from speech_to_intent.config import AppConfig
from speech_to_intent.latency import LatencyLogger
from speech_to_intent.transcriber import WhisperCppTranscriber
from speech_to_intent.types import ActionResult, RouterStatus, TranscriptEvent

StatusCallback = Callable[[RouterStatus], None]
TranscriptCallback = Callable[[TranscriptEvent], None]
ResultCallback = Callable[[str, ActionResult], None]


class SpeechIntentRouter:
    def __init__(
        self,
        config: AppConfig,
        *,
        status_callback: StatusCallback | None = None,
        transcript_callback: TranscriptCallback | None = None,
        result_callback: ResultCallback | None = None,
    ):
        self.config = config
        self.classifier = IntentClassifier(config.intent)
        self.transcriber = WhisperCppTranscriber(config.transcription)
        self.latency = LatencyLogger(config.latency.log_file)
        self.status_callback = status_callback
        self.transcript_callback = transcript_callback
        self.result_callback = result_callback
        self._stop = threading.Event()
        self.status = RouterStatus.IDLE

    def stop(self) -> None:
        self._stop.set()

    def set_status(self, status: RouterStatus) -> None:
        self.status = status
        if self.status_callback:
            self.status_callback(status)

    def listen_forever(self, activation: threading.Event | None = None) -> None:
        self._install_signal_handlers()
        segmenter = WebRtcVadSegmenter(self.config.audio)
        try:
            with SoundDeviceStreamer(self.config.audio) as streamer:
                self.set_status(RouterStatus.LISTENING)
                frames = self._activated_frames(streamer.frames(), activation)
                for utterance in segmenter.utterances(frames):
                    if self._stop.is_set():
                        break
                    self.handle_utterance(utterance.samples, utterance.started_at_ns)
        finally:
            self.set_status(RouterStatus.IDLE)
            self.latency.print_summary()

    def handle_utterance(self, samples, started_at_ns: int) -> ActionResult:
        self.set_status(RouterStatus.TRANSCRIBING)

        def on_partial(event: TranscriptEvent) -> None:
            if self.transcript_callback:
                self.transcript_callback(event)

        transcript = self.transcriber.transcribe_utterance(samples, started_at_ns, on_partial)
        self.latency.record_ns("mic_to_transcript", started_at_ns, transcript.emitted_at_ns)
        if self.transcript_callback:
            self.transcript_callback(transcript)

        classify_started = time.monotonic_ns()
        intent = self.classifier.classify(transcript.text)
        self.latency.record_ns(
            "transcript_to_intent",
            classify_started,
            intent=intent.name,
            confidence=intent.confidence,
            fallback_used=intent.fallback_used,
        )

        self.set_status(RouterStatus.EXECUTING)
        action_started = time.monotonic_ns()
        result = execute_intent(
            ActionContext(
                transcript=transcript.text,
                intent=intent,
                config=self.config.actions,
            )
        )
        self.latency.record_ns("transcript_to_action", transcript.emitted_at_ns, intent=intent.name)
        self.latency.record_ns("action_runtime", action_started, intent=intent.name, ok=result.ok)
        if self.result_callback:
            self.result_callback(intent.name, result)
        if result.data.get("exit"):
            self.stop()
        self.set_status(RouterStatus.LISTENING)
        return result

    def _activated_frames(self, frames: Iterable, activation: threading.Event | None):
        if activation is None:
            yield from frames
            return
        for frame in frames:
            if self._stop.is_set():
                return
            if activation.is_set():
                yield frame

    def _install_signal_handlers(self) -> None:
        def handler(signum, frame):
            self.stop()

        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, handler)
            signal.signal(signal.SIGTERM, handler)
