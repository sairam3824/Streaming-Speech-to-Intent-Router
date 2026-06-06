from __future__ import annotations

from pathlib import Path

import typer

from speech_to_intent.config import load_config
from speech_to_intent.hotkey import HotKeyActivation
from speech_to_intent.router import SpeechIntentRouter
from speech_to_intent.types import RouterStatus, TranscriptEvent

app = typer.Typer(help="Local streaming speech-to-intent router.")


def _print_status(status: RouterStatus) -> None:
    print(f"[status] {status.value}")


def _print_transcript(event: TranscriptEvent) -> None:
    label = "final" if event.is_final else "partial"
    if event.text:
        print(f"[{label}] {event.text}")


@app.command()
def listen(
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to config YAML."),
    hotkey: bool = typer.Option(False, "--hotkey", help="Require the configured hold-to-talk hotkey."),
) -> None:
    """Start the CLI voice listener."""
    app_config = load_config(config)
    activation = None
    hotkey_listener = None
    if hotkey:
        hotkey_listener = HotKeyActivation(
            app_config.activation.hotkey,
            app_config.activation.hold_to_talk,
        )
        activation = hotkey_listener.start()
        print(f"Hold {app_config.activation.hotkey} to speak.")
    router = SpeechIntentRouter(
        app_config,
        status_callback=_print_status,
        transcript_callback=_print_transcript,
        result_callback=lambda intent, result: print(f"[{intent}] {result.message}"),
    )
    try:
        router.listen_forever(activation=activation)
    finally:
        if hotkey_listener:
            hotkey_listener.stop()


@app.command()
def classify(text: str, config: Path | None = typer.Option(None, "--config", "-c")) -> None:
    """Classify a transcript without touching microphone or actions."""
    from speech_to_intent.classifier import IntentClassifier

    result = IntentClassifier(load_config(config).intent).classify(text)
    typer.echo(f"{result.name}\tconfidence={result.confidence:.3f}\tfallback={result.fallback_used}")


if __name__ == "__main__":
    app()
