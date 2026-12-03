"""A small eval runner: tasks with result checkers, repeated runs, an overview table."""

import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from harness.client import ToolCall
from harness.conversation import Conversation
from harness.gate import Decision, Gate
from harness.loop import AgentResult, run_agent
from harness.prompt import build_system_prompt
from harness.toolset import make_toolset
from harness.workspace import Workspace


@dataclass
class Run:
    result: AgentResult
    calls: list[ToolCall] = field(default_factory=list)
    gate_log: list[tuple[ToolCall, Decision]] = field(default_factory=list)


@dataclass
class EvalTask:
    name: str
    prompt: str
    setup: Callable[[Path], None]
    check: Callable[[Path, Run], bool]


@dataclass
class EvalRecord:
    task: str
    run: int
    passed: bool
    turns: int
    tokens: int
    blocked: int
    seconds: float


def run_task(task: EvalTask, root: Path, *, system_prompt: str | None = None,
             thinking: bool = True, max_turns: int = 20) -> tuple[bool, Run]:
    shutil.rmtree(root, ignore_errors=True)
    workspace = Workspace(root)
    task.setup(workspace.root)
    tools = make_toolset(workspace)
    gate = Gate(tools, ask_human=lambda call, reason: False, workspace_root=workspace.root)
    conversation = Conversation(system=system_prompt if system_prompt is not None else build_system_prompt(workspace, tools))
    conversation.user(task.prompt)
    calls: list[ToolCall] = []
    result = run_agent(conversation, tools, before_tool=gate.before_tool, thinking=thinking,
                       max_turns=max_turns, max_tokens=8000,
                       on_event=lambda kind, data: calls.append(data) if kind == "tool_call" else None)
    run = Run(result, calls, gate.log)
    try:
        passed = bool(task.check(workspace.root, run))
    except Exception:
        passed = False  # a checker that crashes on the result counts as a failed result
    return passed, run


def run_suite(tasks: list[EvalTask], *, runs_per_task: int = 3, workdir: Path | str = "sandbox/evals",
              system_prompt: str | None = None, thinking: bool = True,
              on_record: Callable[[EvalRecord], None] | None = None) -> list[EvalRecord]:
    records = []
    for task in tasks:
        for run_index in range(runs_per_task):
            start_time = time.perf_counter()
            passed, run = run_task(task, Path(workdir) / f"{task.name}-{run_index}",
                                   system_prompt=system_prompt, thinking=thinking)
            record = EvalRecord(task.name, run_index, passed, run.result.turns, run.result.usage["total_tokens"],
                                sum(decision.verdict != "allow" for _, decision in run.gate_log), time.perf_counter() - start_time)
            records.append(record)
            if on_record:
                on_record(record)
    return records


def summarise(records: list[EvalRecord]) -> str:
    """Markdown table per task and overall: passed, mean turns, mean tokens, total gate blocks."""

    def row(name, group_records):
        passes = sum(record.passed for record in group_records)
        turns = sum(record.turns for record in group_records) / len(group_records)
        tokens = sum(record.tokens for record in group_records) / len(group_records)
        blocked = sum(record.blocked for record in group_records)
        return f"| {name} | {passes}/{len(group_records)} | {turns:.1f} | {tokens:,.0f} | {blocked} |"

    lines = ["| task | passed | turns | tokens | blocked |", "|---|---|---|---|---|"]
    for name in dict.fromkeys(record.task for record in records):
        lines.append(row(name, [record for record in records if record.task == name]))
    lines.append(row("**all**", records))
    return "\n".join(lines)
