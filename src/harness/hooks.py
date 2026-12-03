"""Lifecycle hooks: user code that observes, rewrites or blocks at fixed points of the loop."""

from typing import Callable

from harness.client import ToolCall
from harness.conversation import Conversation


class Hooks:
    def __init__(self):
        self.pre_tool_use: list[Callable[[ToolCall, Conversation], str | None]] = []
        self.post_tool_use: list[Callable[[ToolCall, str], str]] = []
        self.on_stop: list[Callable[[object], None]] = []

    def before_tool(self, call: ToolCall, conversation: Conversation) -> str | None:
        """The first hook that returns a message blocks the call with that message."""
        for hook in self.pre_tool_use:
            message = hook(call, conversation)
            if message is not None:
                return message
        return None

    def after_tool(self, call: ToolCall, result: str) -> str:
        for hook in self.post_tool_use:
            result = hook(call, result)
        return result

    def stop(self, result) -> None:
        for hook in self.on_stop:
            hook(result)
