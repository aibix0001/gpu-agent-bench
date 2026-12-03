"""Stage agent_loop: an agent adds up hours in an in-memory file store."""

from __future__ import annotations

import re
from pathlib import Path

from harness.conversation import Conversation
from harness.loop import run_agent
from harness.tools import ToolRegistry, tool

from . import Stage

SYSTEM = "You are a helpful assistant with access to a small file store."
TASK = "Add up the hours in todo.txt and write a one-line summary to summary.txt."
PROMPTS = (SYSTEM, TASK)

_SEVEN = re.compile(r"(?<![\d.])7(\.0)?(?![\d.])")


def hours_summed(summary: str | None) -> bool:
    return summary is not None and _SEVEN.search(summary) is not None


def run(workdir: Path) -> dict:
    disk = {
        "todo.txt": "- write report (3h)\n- review PR (1.5h)\n- team sync (0.5h)\n- fix flaky test (2h)\n",
        "notes.txt": "Remember: the report is due Friday.\n",
    }

    @tool(read_only=True)
    def list_files() -> list:
        """List all files on the disk."""
        return sorted(disk)

    @tool(read_only=True)
    def read_file(name: str) -> str:
        """Read a file's full text."""
        return disk[name]

    @tool()
    def write_file(name: str, text: str) -> str:
        """Create or overwrite a file."""
        disk[name] = text
        return f"wrote {len(text)} chars to {name}"

    registry = ToolRegistry([list_files, read_file, write_file])
    conversation = Conversation(system=SYSTEM)
    conversation.user(TASK)
    run_agent(conversation, registry, thinking=False, max_tokens=1500)
    return {"hours_summed_7": hours_summed(disk.get("summary.txt"))}


STAGE = Stage(name="agent_loop", keys=("hours_summed_7",), run=run)
