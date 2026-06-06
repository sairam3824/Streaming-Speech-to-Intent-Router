from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np

from speech_to_intent.config import TranscriptionConfig
from speech_to_intent.types import TranscriptEvent

PartialCallback = Callable[[TranscriptEvent], None]


class WhisperCppTranscriber:
    """Thin wrapper around pywhispercpp with partial updates for buffered audio."""

    def __init__(self, config: TranscriptionConfig):
        self.config = config
        self.model_path = Path(config.model).expanduser()
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Whisper model not found at {self.model_path}. Download base.en quantized first."
            )
        try:
            from pywhispercpp.model import Model
        except ImportError as exc:
            raise RuntimeError("Install pywhispercpp to use local Whisper transcription") from exc
        self._model = Model(str(self.model_path), n_threads=self.config.threads)

    def transcribe_array(self, samples: np.ndarray) -> str:
        self.load()
        assert self._model is not None
        segments = self._model.transcribe(
            samples.astype(np.float32),
            language=self.config.language,
            print_progress=False,
            print_realtime=False,
        )
        return " ".join(getattr(segment, "text", str(segment)).strip() for segment in segments).strip()

    def transcribe_utterance(
        self,
        samples: np.ndarray,
        started_at_ns: int,
        partial_callback: PartialCallback | None = None,
    ) -> TranscriptEvent:
        interval_ns = self.config.partial_interval_ms * 1_000_000
        last_partial_ns = 0
        if partial_callback:
            # The final utterance is already buffered by VAD. Emit one or more lightweight
            # partials by asking Whisper for increasingly larger prefixes.
            stride_samples = max(1, int(16000 * self.config.partial_interval_ms / 1000))
            for end in range(stride_samples, len(samples), stride_samples):
                now = time.monotonic_ns()
                if now - last_partial_ns < interval_ns:
                    continue
                text = self.transcribe_array(samples[:end])
                partial_callback(
                    TranscriptEvent(
                        text=text,
                        is_final=False,
                        started_at_ns=started_at_ns,
                        emitted_at_ns=time.monotonic_ns(),
                    )
                )
                last_partial_ns = now

        final_text = self.transcribe_array(samples)
        return TranscriptEvent(
            text=final_text,
            is_final=True,
            started_at_ns=started_at_ns,
            emitted_at_ns=time.monotonic_ns(),
        )
