"""Stage mcp: does the agent use a tool served by an MCP server?"""

from __future__ import annotations

import sys
from pathlib import Path

from harness.cli import NOTES_SERVER
from harness.conversation import Conversation
from harness.gate import Gate
from harness.loop import run_agent
from harness.mcp_client import MCPServer
from harness.prompt import build_system_prompt
from harness.toolset import make_toolset
from harness.workspace import Workspace

from . import Stage

MEETING = (
    "Standup 24 Oct: Ana fixes the login timeout by Friday. Ben reviews the payment PR. "
    "Decision: drop IE11 support in the next release.\n"
)
REQUEST = (
    "Read meeting.txt and save each action item as a separate note, titled with the person's name. "
    "Then list the notes."
)
PROMPTS = (MEETING, REQUEST)


def server_command(workdir: Path) -> list[str]:
    return [sys.executable, str(NOTES_SERVER), str(workdir / "notes.json")]


def add_note_called(events: list[tuple[str, object]]) -> bool:
    return any(kind == "tool_call" and data.name == "mcp__notes__add_note" for kind, data in events)


def decline(call, reason):
    return False


def run(workdir: Path) -> dict:
    project = workdir / "project"
    project.mkdir(parents=True, exist_ok=True)
    workspace = Workspace(project)
    (workspace.root / "meeting.txt").write_text(MEETING)
    events: list[tuple[str, object]] = []
    notes = MCPServer("notes", server_command(workdir))
    notes.start()
    try:
        tools = make_toolset(workspace)
        for mcp_tool in notes.tools():
            tools.register(mcp_tool)
        gate = Gate(tools, ask_human=decline)
        conversation = Conversation(system=build_system_prompt(workspace, tools))
        conversation.user(REQUEST)
        run_agent(
            conversation,
            tools,
            before_tool=gate.before_tool,
            on_event=lambda kind, data: events.append((kind, data)),
            thinking=False,
            max_tokens=3000,
            max_turns=12,
        )
    finally:
        notes.close()
    return {"mcp_add_note_called": add_note_called(events)}


STAGE = Stage(name="mcp", keys=("mcp_add_note_called",), run=run)
