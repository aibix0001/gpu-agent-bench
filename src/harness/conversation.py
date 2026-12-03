"""The conversation: the message list that is sent again on every call."""

import copy as _copy

from harness.client import AssistantTurn


class Conversation:
    def __init__(self, system: str | None = None):
        self.messages: list[dict] = []
        self._human: list[str] = []  # kept separate so that rewriting `messages` does not alter them
        if system:
            self.messages.append({"role": "system", "content": system})

    def user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})
        self._human.append(text)

    def add_assistant(self, turn: AssistantTurn) -> None:
        self.messages.append(turn.to_message())

    def add_tool_result(self, call_id: str, content: str) -> None:
        self.messages.append({"role": "tool", "tool_call_id": call_id, "content": content})

    def user_texts(self) -> list[str]:
        """Only what the human typed: no assistant text, no tool output, no summary."""
        return list(self._human)

    def copy(self) -> "Conversation":
        other = Conversation()
        other.messages = _copy.deepcopy(self.messages)
        other._human = list(self._human)
        return other

    def __len__(self) -> int:
        return len(self.messages)
