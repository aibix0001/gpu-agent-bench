"""Stage sandbox: a coding agent writes and tests a small module in a workspace."""

from __future__ import annotations

from pathlib import Path

from harness.conversation import Conversation
from harness.loop import run_agent
from harness.toolset import make_toolset
from harness.workspace import Workspace

from . import Stage

SYSTEM = (
    "You are a coding agent working in a project directory. Use the tools to inspect and change files "
    "and to run commands. Work autonomously: verify your work by running it, and fix problems yourself. "
    "Use edit_file for small changes to existing files. Python is available as python3."
)
TASK = (
    "Create stats.py with functions mean(xs) and median(xs). Then create test_stats.py that checks both "
    "with plain asserts (odd and even length lists for median) and prints 'all tests passed'. Run it."
)
PROMPTS = (SYSTEM, TASK)


def tests_passed(output: str) -> bool:
    return "all tests passed" in output


def run(workdir: Path) -> dict:
    workspace = Workspace(workdir)
    tools = make_toolset(workspace)
    conversation = Conversation(system=SYSTEM)
    conversation.user(TASK)
    run_agent(conversation, tools, thinking=False, max_tokens=4000, max_turns=15)
    return {"tests_passed": tests_passed(workspace.run("python3 test_stats.py"))}


STAGE = Stage(name="sandbox", keys=("tests_passed",), run=run)
