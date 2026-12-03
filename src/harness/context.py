"""Keep the conversation within a token budget: estimate, truncate, compact."""

from typing import Callable

from harness.client import chat
from harness.conversation import Conversation

CONTEXT_WINDOW = 262_144  # window of Qwen3.6-35B-A3B; local engines often load the model with less

SUMMARY_PREFIX = "[Summary of earlier conversation]\n"

SUMMARY_PROMPT = """\
You compress the transcript of an AI coding agent's session so the agent can continue \
without it. Write a concise summary that preserves:
- the user's request(s), quoted exactly;
- every fact the agent discovered that may still matter (file names, values, errors, findings);
- what has been done and what remains to do.
Omit pleasantries and raw tool output that no longer matters. Use short bullet points."""


def estimate_tokens(messages: list[dict]) -> int:
    """Rough token count: ~4 characters per token, plus a small overhead per message."""
    chars = 0
    for message in messages:
        chars += len(message.get("content") or "")
        for tool_call in message.get("tool_calls", []):
            chars += len(tool_call["function"]["name"]) + len(tool_call["function"]["arguments"])
    return chars // 4 + 4 * len(messages)


def truncate_old_tool_results(conversation: Conversation, *, keep_last: int = 3, max_chars: int = 500) -> None:
    """Truncates tool results the model has already seen, except the most recent `keep_last`.

    Results after the last assistant message are unseen (they answer the tool calls just
    requested) and always stay untouched, however many there are.
    """
    last_assistant = max((index for index, message in enumerate(conversation.messages) if message["role"] == "assistant"), default=-1)
    seen = conversation.messages[:last_assistant]
    tool_msgs = [message for message in seen if message["role"] == "tool"]
    for message in tool_msgs[: max(0, len(tool_msgs) - keep_last)]:
        text = message["content"]
        if len(text) > max_chars:
            message["content"] = text[:max_chars] + f"\n...[old tool output truncated, {len(text) - max_chars} chars dropped]"


def find_cut_index(messages: list[dict], keep_recent: int) -> int:
    """Split point between head (gets summarised) and tail (kept verbatim).

    Returns the latest index that leaves at least `keep_recent` messages in the tail and
    does not point at a tool result (that would separate it from its tool call). Returns the
    first non-system index when there is nothing to compact.
    """
    start = 1 if messages and messages[0]["role"] == "system" else 0
    for index in range(len(messages) - keep_recent, start, -1):
        if messages[index]["role"] != "tool":
            return index
    return start


def _render(messages: list[dict]) -> str:
    lines = []
    for message in messages:
        if message["role"] == "tool":
            lines.append(f"[tool result] {message['content'][:2000]}")
        else:
            if message.get("content"):
                lines.append(f"[{message['role']}] {message['content']}")
            for tool_call in message.get("tool_calls", []):
                lines.append(f"[tool call] {tool_call['function']['name']}({tool_call['function']['arguments'][:500]})")
    return "\n".join(lines)


def compact(conversation: Conversation, *, keep_recent: int = 6, client=None, settings=None) -> str:
    """Summarises everything before the cut in one message; system prompt and tail stay."""
    messages = conversation.messages
    start = 1 if messages and messages[0]["role"] == "system" else 0
    cut = find_cut_index(messages, keep_recent)
    if cut <= start:
        return ""
    turn = chat([{"role": "system", "content": SUMMARY_PROMPT},
                 {"role": "user", "content": _render(messages[start:cut])}],
                thinking=False, temperature=0, max_tokens=1500, client=client, settings=settings)
    summary = turn.content.strip()
    conversation.messages = messages[:start] + [{"role": "user", "content": SUMMARY_PREFIX + summary}] + messages[cut:]
    return summary


def make_compactor(budget_tokens: int, *, on_compact: Callable[[str], None] | None = None,
                   **compact_options) -> Callable[[Conversation], None]:
    """A before_model seam: compacts as soon as the estimate exceeds the budget."""

    def before_model(conversation: Conversation) -> None:
        if estimate_tokens(conversation.messages) > budget_tokens:
            summary = compact(conversation, **compact_options)
            if on_compact and summary:
                on_compact(summary)

    return before_model
