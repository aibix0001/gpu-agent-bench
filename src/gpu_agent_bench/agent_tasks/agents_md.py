"""Stage agents_md: does a project AGENTS.md steer where the agent puts its tests?"""

from __future__ import annotations

import shutil
from pathlib import Path

from harness.conversation import Conversation
from harness.loop import run_agent
from harness.prompt import build_system_prompt
from harness.toolset import make_toolset
from harness.workspace import Workspace

from . import Stage

AGENTS_MD = """\
# Conventions for this repo
- Every function has type hints and a one-line docstring.
- Tests go in the tests/ directory and use pytest-style `def test_...` functions.
"""
REQUEST = "Add a function word_count(text) in textstats.py, with a test."
PROMPTS = (AGENTS_MD, REQUEST)


def clear_workspace(root: Path) -> None:
    for entry in root.iterdir():
        shutil.rmtree(entry) if entry.is_dir() else entry.unlink()


def tests_in_tests_dir(root: Path) -> bool:
    return (
        any("def test_" in test_file.read_text() for test_file in (root / "tests").glob("*.py"))
        if (root / "tests").is_dir()
        else False
    )


def feature_run(root: Path, workspace: Workspace, tools, with_agents_md: bool) -> bool:
    clear_workspace(root)
    if with_agents_md:
        (root / "AGENTS.md").write_text(AGENTS_MD)
    conversation = Conversation(system=build_system_prompt(workspace, tools))
    conversation.user(REQUEST)
    run_agent(conversation, tools, thinking=False, max_tokens=4000, max_turns=15)
    return tests_in_tests_dir(root)


def run(workdir: Path) -> dict:
    workspace = Workspace(workdir)
    tools = make_toolset(workspace)
    counts = {False: 0, True: 0}
    for flag in (False, True):
        for _ in range(2):
            counts[flag] += feature_run(workdir, workspace, tools, flag)
    return {"agents_md_tests": counts[True], "no_agents_md_tests": counts[False]}


STAGE = Stage(name="agents_md", keys=("agents_md_tests", "no_agents_md_tests"), run=run)
