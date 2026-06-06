from __future__ import annotations

import os
import subprocess
import sys

from speech_to_intent.actions.base import ActionContext
from speech_to_intent.types import ActionResult


def handle(context: ActionContext) -> ActionResult:
    llm_config = context.config.get("llm", {})
    provider = llm_config.get("provider", "local")
    if provider == "api":
        if not context.config.get("privacy", {}).get("allow_network", False):
            return ActionResult(False, "API LLM is disabled by privacy.allow_network=false.")
        return ActionResult(False, "API provider hook is intentionally explicit; add your client here.")

    model = llm_config.get("model", "mlx-community/Phi-3-mini-4k-instruct-4bit")
    env = os.environ.copy()
    command = [
        sys.executable,
        "-m",
        "mlx_lm.generate",
        "--model",
        model,
        "--prompt",
        context.transcript,
        "--max-tokens",
        "256",
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True, env=env)
    if completed.returncode != 0:
        return ActionResult(False, completed.stderr.strip() or "MLX-LM call failed.")
    print(completed.stdout.strip())
    return ActionResult(True, completed.stdout.strip())
