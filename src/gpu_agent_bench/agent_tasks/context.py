"""Stage context: three ways to keep a long log-reading conversation in budget."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from harness.context import make_compactor, truncate_old_tool_results
from harness.conversation import Conversation
from harness.loop import run_agent
from harness.tools import ToolRegistry
from harness.toolset import make_toolset
from harness.workspace import Workspace

from . import Stage

SYSTEM = "You are an operations assistant. Use the tools to inspect files. Work autonomously."
TASK = (
    "Read every .log file one at a time, in order, and then tell me which node had an error "
    "and what the error was. Do not stop early."
)
PROMPTS = (SYSTEM, TASK)


def write_logs(root: Path) -> None:
    for node_number in range(1, 13):
        lines = [
            f"2026-10-24T0{node_number % 10}:{line_index:02d}:00Z INFO node-{node_number} heartbeat ok latency_ms={(line_index * 37 + node_number) % 250}"
            for line_index in range(40)
        ]
        if node_number == 3:
            lines[17] = "2026-10-24T03:17:00Z ERROR node-3 disk /var/lib/db full (100%), writes rejected"
        (root / f"node-{node_number:02d}.log").write_text("\n".join(lines) + "\n")


def found_error(text: str) -> bool:
    return "node-3" in text and "disk" in text.lower()


def run_once(reader_tools: ToolRegistry, before_model: Callable | None = None) -> str:
    conversation = Conversation(system=SYSTEM)
    conversation.user(TASK)
    result = run_agent(
        conversation,
        reader_tools,
        before_model=before_model,
        thinking=False,
        max_tokens=2000,
        max_turns=25,
        parallel_tool_calls=False,
    )
    return result.text


def run(workdir: Path) -> dict:
    workspace = Workspace(workdir)
    write_logs(workdir)
    full = make_toolset(workspace)
    reader_tools = ToolRegistry([full.get("list_dir"), full.get("read_file")])
    found_none = found_error(run_once(reader_tools))
    found_truncate = found_error(
        run_once(
            reader_tools,
            lambda conversation: truncate_old_tool_results(conversation, keep_last=2, max_chars=300),
        )
    )
    found_compact = found_error(run_once(reader_tools, make_compactor(4000, keep_recent=4)))
    return {"found_none": found_none, "found_truncate": found_truncate, "found_compact": found_compact}


STAGE = Stage(name="context", keys=("found_none", "found_truncate", "found_compact"), run=run)
