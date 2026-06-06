from __future__ import annotations

import queue
import time
from collections.abc import Iterator
from dataclasses import dataclass
from math import ceil

import numpy as np

from speech_to_intent.config import AudioConfig


@dataclass(frozen=True)
class AudioFrame:
    pcm16: bytes
    samples: np.ndarray
    captured_at_ns: int


@dataclass(frozen=True)
class Utterance:
    pcm16: bytes
    samples: np.ndarray
    started_at_ns: int
    ended_at_ns: int


class SoundDeviceStreamer:
    """Streams 16 kHz mono microphone audio as fixed-duration PCM16 frames."""

    def __init__(self, config: AudioConfig):
        self.config = config
        self._frames: queue.Queue[AudioFrame] = queue.Queue()
        self._stream = None

    @property
    def frame_samples(self) -> int:
        return int(self.config.sample_rate * self.config.chunk_ms / 1000)

    def __enter__(self) -> "SoundDeviceStreamer":
        import sounddevice as sd

        def callback(indata, frames, time_info, status):
            if status:
                # Keep realtime callback minimal; status is surfaced by dropped/late frames.
                pass
            mono = np.asarray(indata[:, 0], dtype=np.float32)
            mono = np.clip(mono, -1.0, 1.0)
            pcm = (mono * 32767).astype(np.int16)
            self._frames.put(
                AudioFrame(
                    pcm16=pcm.tobytes(),
                    samples=mono.copy(),
                    captured_at_ns=time.monotonic_ns(),
                )
            )

        self._stream = sd.InputStream(
            samplerate=self.config.sample_rate,
            channels=self.config.channels,
            dtype="float32",
            blocksize=self.frame_samples,
            callback=callback,
        )
        self._stream.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def frames(self, timeout: float = 0.5) -> Iterator[AudioFrame]:
        while True:
            try:
                yield self._frames.get(timeout=timeout)
            except queue.Empty:
                continue


class WebRtcVadSegmenter:
    """Turns fixed 10/20/30/100 ms-ish frames into speech utterances."""

    def __init__(self, config: AudioConfig):
        if config.sample_rate != 16000:
            raise ValueError("webrtcvad supports 16 kHz in this app configuration")
        try:
            import webrtcvad
        except ImportError as exc:
            raise RuntimeError("Install webrtcvad-wheels to use VAD") from exc
        self.config = config
        self.vad = webrtcvad.Vad(config.vad.aggressiveness)
        self.start_frames = max(1, ceil(config.vad.speech_start_ms / config.chunk_ms))
        self.end_frames = max(1, ceil(config.vad.speech_end_ms / config.chunk_ms))

    def _is_speech(self, frame: AudioFrame) -> bool:
        # WebRTC VAD accepts 10, 20, or 30 ms frames. Split our 100 ms chunks into
        # 20 ms windows and vote so the public audio contract can remain 100 ms.
        window_ms = 20
        bytes_per_window = int(self.config.sample_rate * window_ms / 1000) * 2
        votes = 0
        total = 0
        for offset in range(0, len(frame.pcm16), bytes_per_window):
            chunk = frame.pcm16[offset : offset + bytes_per_window]
            if len(chunk) != bytes_per_window:
                continue
            total += 1
            votes += int(self.vad.is_speech(chunk, self.config.sample_rate))
        return total > 0 and votes / total >= 0.4

    def utterances(self, frames: Iterator[AudioFrame]) -> Iterator[Utterance]:
        speaking = False
        speech_run = 0
        silence_run = 0
        buffered_pcm: list[bytes] = []
        buffered_samples: list[np.ndarray] = []
        pending_speech: list[AudioFrame] = []
        started_at_ns = 0

        for frame in frames:
            is_speech = self._is_speech(frame)
            if not speaking:
                if is_speech:
                    speech_run += 1
                    pending_speech.append(frame)
                else:
                    speech_run = 0
                    pending_speech = []
                if speech_run >= self.start_frames:
                    speaking = True
                    started_at_ns = pending_speech[0].captured_at_ns
                    buffered_pcm = [item.pcm16 for item in pending_speech]
                    buffered_samples = [item.samples for item in pending_speech]
                    pending_speech = []
                    silence_run = 0
                continue

            buffered_pcm.append(frame.pcm16)
            buffered_samples.append(frame.samples)
            if is_speech:
                silence_run = 0
            else:
                silence_run += 1

            if silence_run >= self.end_frames:
                samples = np.concatenate(buffered_samples) if buffered_samples else np.array([])
                yield Utterance(
                    pcm16=b"".join(buffered_pcm),
                    samples=samples,
                    started_at_ns=started_at_ns,
                    ended_at_ns=frame.captured_at_ns,
                )
                speaking = False
                speech_run = 0
                silence_run = 0
                buffered_pcm = []
                buffered_samples = []
                pending_speech = []
