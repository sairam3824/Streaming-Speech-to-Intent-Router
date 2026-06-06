from __future__ import annotations

import re
import subprocess
from urllib.parse import quote_plus

from speech_to_intent.actions.base import ActionContext
from speech_to_intent.types import ActionResult


def handle(context: ActionContext) -> ActionResult:
    privacy = context.config.get("privacy", {})
    if not privacy.get("allow_network", False):
        return ActionResult(False, "Network actions are disabled by privacy.allow_network=false.")
    query = re.sub(r"^(search the web for|search for|google|look up)\b\s*", "", context.transcript, flags=re.I)
    query = query.strip()
    if not query:
        return ActionResult(False, "No search query found.")
    url = f"https://www.google.com/search?q={quote_plus(query)}"
    subprocess.run(["open", url], check=False)
    return ActionResult(True, f"Searched for {query}.")
