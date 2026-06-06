from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from speech_to_intent.config import IntentConfig, load_intents
from speech_to_intent.types import IntentResult


@dataclass(frozen=True)
class ClassifierArtifacts:
    classifier_path: Path
    labels_path: Path


class IntentClassifier:
    def __init__(self, config: IntentConfig):
        self.config = config
        self.artifacts = ClassifierArtifacts(
            classifier_path=Path(config.classifier_path).expanduser(),
            labels_path=Path(config.labels_path).expanduser(),
        )
        self._model = None
        self._labels: list[str] = []
        self._embedder = None
        self._intents = load_intents(config.intents_file)

    def load(self) -> None:
        if self._model is not None:
            return
        if self.artifacts.classifier_path.exists() and self.artifacts.labels_path.exists():
            self._model = joblib.load(self.artifacts.classifier_path)
            self._labels = json.loads(self.artifacts.labels_path.read_text(encoding="utf-8"))
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")

    def classify(self, text: str) -> IntentResult:
        clean_text = text.strip()
        if not clean_text:
            return IntentResult(
                name=self.config.fallback_intent,
                confidence=0.0,
                fallback_used=True,
            )

        self.load()
        if self._model is None:
            return self._keyword_fallback(clean_text)

        assert self._embedder is not None
        embedding = self._embedder.encode([clean_text], normalize_embeddings=True)
        probabilities = np.asarray(self._model.predict_proba(embedding)[0], dtype=float)
        scores = dict(zip(self._labels, probabilities.tolist(), strict=True))
        best_index = int(np.argmax(probabilities))
        best_label = self._labels[best_index]
        best_score = float(probabilities[best_index])
        if best_score < self.config.threshold:
            return IntentResult(
                name=self.config.fallback_intent,
                confidence=best_score,
                scores=scores,
                fallback_used=True,
            )
        return IntentResult(name=best_label, confidence=best_score, scores=scores)

    def _keyword_fallback(self, text: str) -> IntentResult:
        lowered = text.lower()
        rules: list[tuple[str, str]] = [
            ("exit", r"\b(stop listening|quit|exit|shut down)\b"),
            ("screenshot", r"\b(screenshot|capture the screen|screen shot)\b"),
            ("open_app", r"\b(open|launch|start)\b"),
            ("send_imessage", r"\b(text|message|imessage|send .* saying)\b"),
            ("query_calendar", r"\b(calendar|meeting|schedule|event)\b"),
            ("web_search", r"\b(search|google|look up|web)\b"),
            ("set_timer", r"\b(timer|remind me|alarm)\b"),
            ("play_music", r"\b(play|pause|skip|music|song)\b"),
            ("take_note", r"\b(note|write this down|remember that)\b"),
            ("summarize_clipboard", r"\b(clipboard|copied|summarize)\b"),
            ("system_setting", r"\b(settings|bluetooth|wifi|wi-fi|dark mode|mute)\b"),
        ]
        for intent, pattern in rules:
            if re.search(pattern, lowered):
                return IntentResult(name=intent, confidence=0.61, scores={intent: 0.61})
        return IntentResult(
            name=self.config.fallback_intent,
            confidence=0.0,
            scores={intent: 0.0 for intent in self._intents},
            fallback_used=True,
        )
