"""Stage subagents: does delegating to a subagent keep the parent context small?"""

from __future__ import annotations

import random
from pathlib import Path

from harness.context import estimate_tokens
from harness.conversation import Conversation
from harness.loop import run_agent
from harness.prompt import build_system_prompt
from harness.subagent import make_task_tool
from harness.tools import ToolRegistry
from harness.toolset import make_toolset
from harness.workspace import Workspace

from . import Stage

TODOS = {
    "auth.py": "# TODO: passwords are compared with ==, use hmac.compare_digest (timing attack)",
    "billing.py": "# TODO: invoices over 10k EUR are rounded twice, customers get wrong totals",
    "export.py": "# TODO: rename variable tmp2 to something readable",
    "search.py": "# TODO: query runs once per result row (N+1), slow for big accounts",
    "ui_strings.py": "# TODO: fix typo 'recieve' in the welcome banner",
}
FILES = ["auth.py", "billing.py", "cache.py", "config.py", "db.py", "export.py",
         "jobs.py", "mail.py", "metrics.py", "search.py", "ui_strings.py", "utils.py"]
TASK = "Find every TODO comment in this project and give me a short summary, most important first."
SUB_EXTRA = "You are a subagent. Do the task and reply with a concise, complete final answer."
PARENT_SYSTEM = (
    "You are a lead agent. You cannot read files yourself: delegate investigation to "
    "subagents with the task tool, giving each a complete, self-contained prompt. "
    "Then answer the user from their reports."
)
PROMPTS = (*TODOS.values(), TASK, SUB_EXTRA, PARENT_SYSTEM)


def write_project(root: Path) -> None:
    rng = random.Random(7)
    for name in FILES:
        lines = []
        for helper_index in range(45):
            lines.append(f"def helper_{helper_index}(x):\n    return x * {rng.randint(2, 99)} + {rng.randint(0, 9)}\n")
        if name in TODOS:
            lines.insert(rng.randint(5, 40), TODOS[name] + "\n")
        (root / name).write_text("\n".join(lines))


def run(workdir: Path) -> dict:
    workspace = Workspace(workdir)
    write_project(workdir)
    full_tools = make_toolset(workspace)

    def reader_tools() -> ToolRegistry:
        return ToolRegistry([full_tools.get("list_dir"), full_tools.get("read_file")])

    solo = Conversation(system=build_system_prompt(workspace, reader_tools()))
    solo.user(TASK)
    run_agent(solo, reader_tools(), thinking=False, max_tokens=3000, max_turns=20)

    sub_system = build_system_prompt(workspace, reader_tools(), extra=SUB_EXTRA)
    task = make_task_tool(reader_tools, system_prompt=sub_system, max_turns=20, thinking=False, max_tokens=3000)
    calls: list[str] = []
    parent = Conversation(system=PARENT_SYSTEM)
    parent.user(TASK)
    result = run_agent(
        parent,
        ToolRegistry([task]),
        on_event=lambda kind, data: calls.append(data.name) if kind == "tool_call" else None,
        thinking=False,
        max_tokens=3000,
        max_turns=6,
    )
    return {
        "delegated": "task" in calls,
        "delegated_parent_turns": result.turns,
        "delegated_ctx": int(estimate_tokens(parent.messages)),
        "solo_ctx": int(estimate_tokens(solo.messages)),
    }


STAGE = Stage(name="subagents", keys=("delegated", "delegated_parent_turns", "delegated_ctx", "solo_ctx"), run=run)
