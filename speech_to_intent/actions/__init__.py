from __future__ import annotations

from importlib import import_module

from speech_to_intent.actions.base import ActionContext, ActionHandler
from speech_to_intent.types import ActionResult

HANDLER_MODULES = {
    "open_app": "speech_to_intent.actions.open_app",
    "send_imessage": "speech_to_intent.actions.send_imessage",
    "query_calendar": "speech_to_intent.actions.query_calendar",
    "web_search": "speech_to_intent.actions.web_search",
    "set_timer": "speech_to_intent.actions.set_timer",
    "play_music": "speech_to_intent.actions.play_music",
    "take_note": "speech_to_intent.actions.take_note",
    "summarize_clipboard": "speech_to_intent.actions.summarize_clipboard",
    "ask_llm": "speech_to_intent.actions.ask_llm",
    "screenshot": "speech_to_intent.actions.screenshot",
    "system_setting": "speech_to_intent.actions.system_setting",
    "exit": "speech_to_intent.actions.exit",
}


def get_handler(intent: str) -> ActionHandler:
    module_name = HANDLER_MODULES[intent]
    return import_module(module_name).handle


def execute_intent(context: ActionContext) -> ActionResult:
    if context.intent.name not in HANDLER_MODULES:
        return ActionResult(False, f"No handler registered for {context.intent.name}.")
    return get_handler(context.intent.name)(context)
