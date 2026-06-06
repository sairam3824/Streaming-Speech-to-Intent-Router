from __future__ import annotations

import threading
from pathlib import Path

from speech_to_intent.config import load_config
from speech_to_intent.hotkey import HotKeyActivation
from speech_to_intent.router import SpeechIntentRouter
from speech_to_intent.types import RouterStatus, TranscriptEvent


class MenuBarApp:
    def __init__(self, config_path: str | Path | None = None):
        import rumps

        self.rumps = rumps
        self.config = load_config(config_path)
        self.app = rumps.App("S2I", title="S2I")
        self.status_item = rumps.MenuItem("Status: idle", callback=None)
        self.transcript_item = rumps.MenuItem("Last transcript: ", callback=None)
        self.app.menu = [
            self.status_item,
            self.transcript_item,
            None,
            rumps.MenuItem("Start", callback=self.start),
            rumps.MenuItem("Stop", callback=self.stop),
        ]
        self.router: SpeechIntentRouter | None = None
        self.thread: threading.Thread | None = None
        self.hotkey = HotKeyActivation(self.config.activation.hotkey, self.config.activation.hold_to_talk)

    def start(self, _sender=None) -> None:
        if self.thread and self.thread.is_alive():
            return
        activation = self.hotkey.start()
        self.router = SpeechIntentRouter(
            self.config,
            status_callback=self.on_status,
            transcript_callback=self.on_transcript,
            result_callback=self.on_result,
        )
        self.thread = threading.Thread(
            target=self.router.listen_forever,
            kwargs={"activation": activation},
            daemon=True,
        )
        self.thread.start()

    def stop(self, _sender=None) -> None:
        if self.router:
            self.router.stop()
        self.hotkey.stop()
        self.on_status(RouterStatus.IDLE)

    def on_status(self, status: RouterStatus) -> None:
        self.status_item.title = f"Status: {status.value}"
        self.app.title = {
            RouterStatus.IDLE: "S2I",
            RouterStatus.LISTENING: "S2I rec",
            RouterStatus.TRANSCRIBING: "S2I ...",
            RouterStatus.EXECUTING: "S2I run",
        }[status]

    def on_transcript(self, event: TranscriptEvent) -> None:
        if event.text:
            self.transcript_item.title = f"Last transcript: {event.text[:64]}"

    def on_result(self, intent: str, result) -> None:
        self.rumps.notification("Speech-to-Intent", intent, result.message)

    def run(self) -> None:
        self.app.run()


def main() -> None:
    MenuBarApp().run()


if __name__ == "__main__":
    main()
