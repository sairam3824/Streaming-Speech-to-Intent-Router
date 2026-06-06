from __future__ import annotations

import subprocess

from speech_to_intent.actions.base import ActionContext
from speech_to_intent.types import ActionResult


def handle(context: ActionContext) -> ActionResult:
    script = r'''
    set nowDate to current date
    set endDate to nowDate + (24 * hours)
    tell application "Calendar"
      set output to ""
      repeat with cal in calendars
        set eventList to (every event of cal whose start date is greater than or equal to nowDate and start date is less than endDate)
        repeat with ev in eventList
          set output to output & summary of ev & " at " & (start date of ev as string) & linefeed
        end repeat
      end repeat
      return output
    end tell
    '''
    completed = subprocess.run(["osascript", "-e", script], check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        return ActionResult(False, completed.stderr.strip() or "Calendar automation failed.")
    message = completed.stdout.strip() or "No events in the next 24 hours."
    print(message)
    return ActionResult(True, message)
