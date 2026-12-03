"""The agent loop: call the model, run requested tools, repeat until an answer."""

import json
from dataclasses import dataclass, field
from typing import Callable, Literal

from harness.client import ToolCall, chat, stream_chat
from harness.conversation import Conversation
from harness.tools import ToolRegistry


@dataclass
class AgentResult:
    text: str
    turns: int
    stop_reason: Literal["done", "length", "max_turns"]
    usage: dict = field(default_factory=dict)


def run_agent(
    conversation: Conversation,
    registry: ToolRegistry,
    *,
    max_turns: int = 20,
    stream: bool = False,
    before_model: Callable[[Conversation], None] | None = None,
    before_tool: Callable[[ToolCall, Conversation], str | None] | None = None,
    after_tool: Callable[[ToolCall, str], str] | None = None,
    on_event: Callable[[str, object], None] | None = None,
    client=None,
    settings=None,
    **params,
) -> AgentResult:
    emit = on_event or (lambda kind, data: None)
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    tools = registry.schemas() or None
    turn = None

    for turn_number in range(1, max_turns + 1):
        if before_model:
            before_model(conversation)
        if stream:
            turn = stream_chat(conversation.messages, tools=tools, client=client, settings=settings,
                               on_text=lambda text: emit("text", text),
                               on_reasoning=lambda text: emit("reasoning", text), **params)
        else:
            turn = chat(conversation.messages, tools=tools, client=client, settings=settings, **params)
            if turn.reasoning:
                emit("reasoning", turn.reasoning)
            if turn.content:
                emit("text", turn.content)
        for usage_field in usage:
            usage[usage_field] += turn.usage.get(usage_field) or 0
        conversation.add_assistant(turn)
        emit("turn_end", turn)

        if not turn.tool_calls:
            reason = "length" if turn.finish_reason == "length" else "done"
            return AgentResult(turn.content, turn_number, reason, usage)

        for call in turn.tool_calls:
            emit("tool_call", call)
            result = before_tool(call, conversation) if before_tool else None
            if result is None:
                result = registry.execute(call)
            if after_tool:
                result = after_tool(call, result)
            conversation.add_tool_result(call.id, result)
            emit("tool_result", (call, result))

    return AgentResult(turn.content if turn else "", max_turns, "max_turns", usage)


def print_event(kind: str, data) -> None:
    """A plain text log of a run, for notebooks."""
    if kind == "tool_call":
        print(f"⏺ {data.name}({data.arguments})")
    elif kind == "tool_result":
        _, result = data
        short = result if len(result) < 200 else result[:200] + " …"
        print("  ⎿ " + short.replace("\n", "\n    "))
    elif kind == "text" and data.strip():
        print("💬 " + data.strip())
    elif kind == "reasoning":
        print(f"🧠 ({len(data)} chars of reasoning)")
