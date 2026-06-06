from __future__ import annotations

import re
import subprocess

from speech_to_intent.actions.base import ActionContext
from speech_to_intent.types import ActionResult

NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "fifteen": 15,
    "twenty": 20,
    "twenty five": 25,
    "thirty": 30,
}


def _parse_minutes(text: str) -> int:
    match = re.search(
        r"(?P<amount>\d+|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty five|twenty|thirty)\s+"
        r"(?P<unit>minute|minutes|min|mins|hour|hours)",
        text,
        re.I,
    )
    if not match:
        return 5
    raw_amount = match.group("amount").lower()
    amount = int(raw_amount) if raw_amount.isdigit() else NUMBER_WORDS[raw_amount]
    unit = match.group("unit").lower()
    return amount * 60 if unit.startswith("hour") else amount


def handle(context: ActionContext) -> ActionResult:
    minutes = _parse_minutes(context.transcript)
    script = f'''
    tell application "Reminders"
      make new reminder with properties {{name:"Voice timer", remind me date:(current date) + ({minutes} * minutes)}}
    end tell
    '''
    completed = subprocess.run(["osascript", "-e", script], check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        return ActionResult(False, completed.stderr.strip() or "Could not create reminder timer.")
    return ActionResult(True, f"Set a {minutes} minute timer reminder.")
