"""Thin wrapper around the OpenAI-compatible chat API: one conversation step in, one AssistantTurn out."""

from dataclasses import dataclass, field
from typing import Callable

from openai import OpenAI

from harness.config import Settings, load_settings, thinking_params


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON string, exactly as the model produced it


@dataclass
class AssistantTurn:
    content: str
    reasoning: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = ""
    usage: dict = field(default_factory=dict)

    def to_message(self) -> dict:
        """The assistant message for the history. Thinking is deliberately left out."""
        message = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            message["tool_calls"] = [
                {"id": tool_call.id, "type": "function", "function": {"name": tool_call.name, "arguments": tool_call.arguments}}
                for tool_call in self.tool_calls
            ]
        return message


def make_client(settings: Settings | None = None) -> OpenAI:
    settings = settings or load_settings()
    return OpenAI(base_url=settings.base_url, api_key=settings.api_key)


def _request(messages, tools, thinking, settings, params) -> dict:
    enable = settings.thinking if thinking is None else thinking
    request = {"model": settings.model, "messages": messages, **params}
    if extra := thinking_params(settings.thinking_control, enable):
        request["extra_body"] = extra  # fields the SDK does not know pass into the body unchanged
    if tools:
        request["tools"] = tools
    return request


def _reasoning(source) -> str:
    # Depending on engine and version the field is called reasoning_content or reasoning
    return getattr(source, "reasoning_content", None) or getattr(source, "reasoning", None) or ""


class ThinkSplitter:
    """Splits a leading <think>…</think> off the answer text if the engine does not do so itself."""

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self):
        self.buffer, self.inside, self.done = "", False, False

    def feed(self, text: str) -> list[tuple[str, str]]:
        """Accepts a piece of text and returns finished pieces as ("reasoning" | "text", piece)."""
        self.buffer += text
        pieces = []
        while self.buffer:
            if self.done:  # the block is over (or there was none): everything else is answer text
                pieces.append(("text", self.buffer))
                self.buffer = ""
            elif not self.inside:
                stripped = self.buffer.lstrip()
                if stripped.startswith(self.OPEN):
                    self.buffer, self.inside = stripped[len(self.OPEN):], True
                elif self.OPEN.startswith(stripped):
                    break  # still undecided: the tag could be split across two pieces
                else:
                    self.done = True
            elif (position := self.buffer.find(self.CLOSE)) >= 0:
                if position:
                    pieces.append(("reasoning", self.buffer[:position]))
                self.buffer, self.inside, self.done = self.buffer[position + len(self.CLOSE):], False, True
            else:
                # a possible start of </think> at the end is held back
                held = max((size for size in range(1, len(self.CLOSE)) if self.buffer.endswith(self.CLOSE[:size])), default=0)
                if len(self.buffer) > held:
                    pieces.append(("reasoning", self.buffer[:len(self.buffer) - held]))
                self.buffer = self.buffer[len(self.buffer) - held:]
                break
        return pieces

    def flush(self) -> list[tuple[str, str]]:
        """At the end of the stream: the held-back remainder."""
        rest, self.buffer = self.buffer, ""
        return [("reasoning" if self.inside else "text", rest)] if rest else []


def _split(content: str) -> tuple[str, str]:
    """(thinking, answer) for a complete answer text."""
    splitter = ThinkSplitter()
    pieces = splitter.feed(content) + splitter.flush()
    return ("".join(piece for kind, piece in pieces if kind == "reasoning"),
            "".join(piece for kind, piece in pieces if kind == "text"))


def chat(messages, *, tools=None, thinking=None, client=None, settings=None, **params) -> AssistantTurn:
    """A model call without streaming."""
    settings = settings or load_settings()
    client = client or make_client(settings)
    response = client.chat.completions.create(**_request(messages, tools, thinking, settings, params))
    choice = response.choices[0]
    message = choice.message
    reasoning, content = _split(message.content or "")
    return AssistantTurn(
        content=content,
        reasoning=_reasoning(message) or reasoning,
        tool_calls=[ToolCall(tool_call.id, tool_call.function.name, tool_call.function.arguments) for tool_call in message.tool_calls or []],
        finish_reason=choice.finish_reason or "",
        usage=response.usage.model_dump() if response.usage else {},
    )


def stream_chat(
    messages,
    *,
    tools=None,
    thinking=None,
    on_text: Callable[[str], None] | None = None,
    on_reasoning: Callable[[str], None] | None = None,
    client=None,
    settings=None,
    **params,
) -> AssistantTurn:
    """A model call with streaming; the callbacks receive the deltas as they arrive."""
    settings = settings or load_settings()
    client = client or make_client(settings)
    request = _request(messages, tools, thinking, settings, params)
    stream = client.chat.completions.create(**request, stream=True, stream_options={"include_usage": True})

    content, reasoning = [], []
    calls: dict[int, dict] = {}  # index -> collected fragments
    finish_reason, usage = "", {}
    splitter = ThinkSplitter()

    def deliver(pieces):
        for kind, piece in pieces:
            (reasoning if kind == "reasoning" else content).append(piece)
            callback = on_reasoning if kind == "reasoning" else on_text
            if callback:
                callback(piece)

    for chunk in stream:
        if chunk.usage:
            usage = chunk.usage.model_dump()  # last chunk, sent because of include_usage
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        delta = choice.delta
        if reasoning_delta := _reasoning(delta):
            deliver([("reasoning", reasoning_delta)])
        if delta.content:
            deliver(splitter.feed(delta.content))
        for fragment in delta.tool_calls or []:
            slot = calls.setdefault(fragment.index, {"id": "", "name": "", "arguments": ""})
            if fragment.id:
                slot["id"] = fragment.id
            if fragment.function and fragment.function.name:
                slot["name"] = fragment.function.name
            if fragment.function and fragment.function.arguments:
                slot["arguments"] += fragment.function.arguments
        if choice.finish_reason:
            finish_reason = choice.finish_reason
    deliver(splitter.flush())

    return AssistantTurn(
        content="".join(content),
        reasoning="".join(reasoning),
        tool_calls=[ToolCall(**calls[index]) for index in sorted(calls)],
        finish_reason=finish_reason,
        usage=usage,
    )
