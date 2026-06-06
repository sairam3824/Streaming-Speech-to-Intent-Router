from __future__ import annotations


def quote(value: str) -> str:
    """Return a safe AppleScript string literal for user-provided text."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'
