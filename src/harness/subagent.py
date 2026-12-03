"""Subagents: a tool that runs a fresh agent loop and returns only its final answer."""

from typing import Callable

from harness.conversation import Conversation
from harness.loop import run_agent
from harness.tools import Tool, ToolRegistry, tool


def make_task_tool(
    registry_factory: Callable[[], ToolRegistry],
    *,
    system_prompt: str,
    max_turns: int = 10,
    before_tool=None,
    on_event=None,
    client=None,
    settings=None,
    **params,
) -> Tool:
    """Builds the `task` tool. Every call starts a subagent with a fresh conversation.

    `registry_factory` supplies the subagent's tools; `task` itself should not be in
    there, so that subagents cannot start further subagents.
    """

    def task(description: str, prompt: str) -> str:
        """Delegate a self-contained subtask to a subagent with a fresh, empty context. It sees only `prompt`, so make it complete; you receive only its final answer."""
        conversation = Conversation(system=system_prompt)
        conversation.user(prompt)
        result = run_agent(conversation, registry_factory(), max_turns=max_turns, before_tool=before_tool,
                           on_event=on_event, client=client, settings=settings, **params)
        return f"[subagent: {description}, turns={result.turns}]\n{result.text}"

    return tool()(task)
