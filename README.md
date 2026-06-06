# Streaming Speech-to-Intent Router

A local, low-latency macOS voice command router that turns microphone audio into structured intents and runs Python action handlers. It is designed as a privacy-first "personal Siri" style pipeline for Apple Silicon: audio stays local, Whisper.cpp handles transcription, a lightweight classifier chooses the intent, and action modules execute the command.

## Highlights

- Captures 16 kHz mono microphone audio with `sounddevice`.
- Uses WebRTC VAD to detect speech start and end.
- Transcribes utterances with `pywhispercpp` and a local whisper.cpp model.
- Emits partial transcript callbacks while processing.
- Classifies commands into 12 built-in intents from `intents.yaml`.
- Supports local embedding + sklearn `LogisticRegression` intent routing.
- Includes optional training data generation with Anthropic.
- Provides both a CLI listener and a macOS menu bar app.
- Logs latency metrics to `data/latency.jsonl`.
- Keeps network access disabled by default through config.

## Project Structure

```text
speech_to_intent/          Core package
speech_to_intent/actions/  Intent action handlers
scripts/                   Training data and classifier scripts
tests/                     Config, intent, action, and audio regression tests
models/                    Local Whisper and classifier model files
data/                      Generated training and latency data
config.example.yaml        Example runtime configuration
intents.yaml               Intent definitions and seed examples
torun.txt                  Quick command checklist
```

## Requirements

- macOS, preferably Apple Silicon.
- Python 3.10 or newer.
- A working microphone.
- A local whisper.cpp model file, for example `models/ggml-base.en-q5_1.bin`.
- macOS permissions for microphone and, depending on actions, Accessibility, Automation, and Screen Recording.

## Quick Start

Clone or enter the project directory, then create and activate a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install the package with the common optional extras:

```bash
pip install -e ".[mlx,export,dev]"
```

For the smallest CLI-only install, use:

```bash
pip install -e .
```

Create your local config:

```bash
cp config.example.yaml config.yaml
```

Create the model directory and place your whisper.cpp model there:

```bash
mkdir -p models
```

The default config expects this file:

```text
models/ggml-base.en-q5_1.bin
```

If your model has a different name or location, update `transcription.model` in `config.yaml`.

## macOS Permissions

Open System Settings -> Privacy & Security and grant permissions to Terminal, your IDE terminal, or the packaged menu bar app:

- Microphone: required for audio capture.
- Accessibility: required for global hot-key monitoring.
- Automation: required for Messages, Calendar, Music, Reminders, System Events, and other AppleScript actions.
- Screen Recording: required only for screenshot actions on newer macOS versions.

macOS usually prompts the first time an action needs access. If an action fails, check these permissions first.

## Train The Intent Classifier

Training is optional for a first smoke test because the router has a keyword fallback. For better accuracy, generate examples and train the local classifier.

Generate paraphrased training data once using Anthropic:

```bash
export ANTHROPIC_API_KEY="your_api_key_here"
python scripts/generate_training.py --count 50
```

Train the default local classifier:

```bash
python scripts/train_intent.py --export-onnx
```

Optional DistilBERT benchmark:

```bash
python scripts/train_intent.py --try-distilbert
```

Runtime classification uses:

- `models/intent_logreg.joblib`
- `models/intent_labels.json`

If confidence is below the configured threshold, currently `0.60`, the router falls back to the `ask_llm` intent.

## Run

Always-listening CLI mode:

```bash
s2i listen --config config.yaml
```

Hold-to-talk CLI mode using the configured hot-key:

```bash
s2i listen --config config.yaml --hotkey
```

Menu bar app:

```bash
s2i-menubar
```

Classify text without using the microphone or running actions:

```bash
s2i classify "open Safari" --config config.yaml
```

For a shorter checklist, see `torun.txt`.

## Built-In Intents

- `open_app`
- `send_imessage`
- `query_calendar`
- `web_search`
- `set_timer`
- `play_music`
- `take_note`
- `summarize_clipboard`
- `ask_llm`
- `screenshot`
- `system_setting`
- `exit`

## Add A New Intent

1. Add the intent definition and seed examples to `intents.yaml`.
2. Add an action module at `speech_to_intent/actions/<intent_name>.py`.
3. Implement a `handle(context)` function in the action module.
4. Register the handler in `speech_to_intent/actions/__init__.py`.
5. Regenerate training data with `python scripts/generate_training.py`.
6. Retrain with `python scripts/train_intent.py --export-onnx`.
7. Test with `s2i classify "your command here" --config config.yaml`.

## Privacy

The default pipeline is local-first:

- Microphone audio stays on the machine.
- Transcription runs through local whisper.cpp bindings.
- Intent classification runs locally.
- `ask_llm` defaults to a local MLX model.
- Network actions are blocked unless `actions.privacy.allow_network` is set to `true`.

The built-in `web_search` action is the main network-oriented path and should only be enabled when you are comfortable with that behavior.

## Latency Logging

Each utterance can record timing data in `data/latency.jsonl`. On shutdown, the router prints summary statistics for:

- `mic_to_transcript`
- `transcript_to_intent`
- `transcript_to_action`
- `action_runtime`

Latency depends on the Whisper model, CPU load, microphone quality, and whether local LLM components are already warm.

## Testing

Run the basic test suite with:

```bash
pytest
```

Run linting if `ruff` is installed:

```bash
ruff check .
```

## Repository Hygiene

The root `.gitignore` excludes local config, virtual environments, Python caches, generated latency/training data, and local model artifacts. Keep these files local:

- `config.yaml`
- `data/`
- `models/`
- `.venv/`
- `__pycache__/`

Commit source files, tests, `config.example.yaml`, `intents.yaml`, `pyproject.toml`, `README.md`, `LICENSE`, and useful scripts.

## Troubleshooting

- If the hot-key does not trigger, try changing `activation.hotkey` in `config.yaml` from `fn+space` to something like `ctrl+space`.
- If the microphone fails, confirm macOS Microphone permission for the terminal or app you launched from.
- If actions fail silently or open permission dialogs, check Automation and Accessibility permissions.
- If transcription fails, confirm the file in `transcription.model` exists.
- If classification fails, confirm `models/intent_logreg.joblib` and `models/intent_labels.json` have been created by the training script.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for the full text.
