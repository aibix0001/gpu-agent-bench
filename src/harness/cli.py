"""`harness`: an interactive coding agent in the terminal, assembled from the parts of the series."""

import argparse
import dataclasses
import re
import sys
from pathlib import Path

from harness.config import load_settings
from harness.context import compact, estimate_tokens, make_compactor
from harness.conversation import Conversation
from harness.gate import Gate
from harness.hooks import Hooks
from harness.loop import run_agent
from harness.mcp_client import MCPServer
from harness.prompt import build_system_prompt
from harness.subagent import make_task_tool
from harness.tools import ToolRegistry
from harness.toolset import make_toolset
from harness.workspace import Workspace

DIM, BOLD, RED, RESET = "\033[2m", "\033[1m", "\033[31m", "\033[0m"
NOTES_SERVER = Path(__file__).resolve().parent.parent / "mcp_servers" / "notes_server.py"
SECRET = re.compile(r"(sk-[A-Za-z0-9]{8,}|(?<=API_TOKEN=)\S+|(?<=PASSWORD=)\S+)")
HELP = "commands: /tools  /context  /compact  /exit"


class Renderer:
    """on_event handler: streams text, dims thinking, summarises tool calls."""

    def __init__(self, prefix: str = ""):
        self.prefix = prefix
        self.mode = None  # "text" | "reasoning" | None, for line breaks between the streams

    def _switch(self, mode):
        if self.mode != mode and self.mode is not None:
            print(RESET)
        self.mode = mode

    def __call__(self, kind, data):
        if kind == "reasoning":
            self._switch("reasoning")
            print(DIM + data, end="", flush=True)
        elif kind == "text":
            self._switch("text")
            print(RESET + data, end="", flush=True)
        elif kind == "tool_call":
            self._switch(None)
            print(RESET)
            args = data.arguments if len(data.arguments) < 120 else data.arguments[:120] + "…"
            print(f"{self.prefix}{BOLD}⏺ {data.name}{RESET}({args})")
        elif kind == "tool_result":
            _, result = data
            lines = result.strip().splitlines() or [""]
            colour = RED if result.startswith(("ERROR", "BLOCKED")) else DIM
            more = f" … (+{len(lines) - 3} lines)" if len(lines) > 3 else ""
            for line_index, line in enumerate(lines[:3]):
                print(f"{self.prefix}  {colour}{'⎿ ' if line_index == 0 else '  '}{line[:150]}{RESET}")
            if more:
                print(f"{self.prefix}  {DIM}{more}{RESET}")
            self.mode = None


def repair_dangling_tool_calls(conversation: Conversation) -> None:
    """After an interruption, answers every tool call without a result so the pairing is preserved."""
    for index in range(len(conversation.messages) - 1, -1, -1):
        message = conversation.messages[index]
        if message["role"] == "assistant":
            answered = {tool_message["tool_call_id"] for tool_message in conversation.messages[index + 1:] if tool_message["role"] == "tool"}
            for call in message.get("tool_calls", []):
                if call["id"] not in answered:
                    conversation.add_tool_result(call["id"], "ERROR: interrupted by the user")
            return


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="harness", description="A small coding agent.")
    parser.add_argument("--workspace", default="./sandbox/cli", help="directory the agent works in")
    parser.add_argument("--auto", action="store_true", help="never prompt: deny actions the gate is unsure about")
    parser.add_argument("--no-thinking", action="store_true", help="disable the model's reasoning mode")
    parser.add_argument("--budget", type=int, default=24_000, help="estimated tokens before auto-compaction")
    args = parser.parse_args(argv)

    settings = load_settings()
    if args.no_thinking:
        settings = dataclasses.replace(settings, thinking=False)
    workspace = Workspace(args.workspace)
    conversation = Conversation()

    def ask_human(call, reason):
        if args.auto:
            print(f"{RED}  [auto mode: denied — {reason}]{RESET}")
            return False
        answer = input(f"\n{BOLD}Allow {call.name}({call.arguments[:200]})?{RESET}\n  gate: {reason}\n  [y/N] ")
        return answer.strip().lower() in ("y", "yes")

    notes = MCPServer("notes", [sys.executable, str(NOTES_SERVER), str(workspace.root / ".notes.json")])
    notes.start()
    try:
        def worker_tools() -> ToolRegistry:
            registry = make_toolset(workspace)
            for mcp_tool in notes.tools():
                registry.register(mcp_tool)
            return registry

        tools = worker_tools()
        gate = Gate(tools, ask_human=ask_human, workspace_root=workspace.root, settings=settings)
        hooks = Hooks()
        hooks.pre_tool_use.append(gate.before_tool)
        hooks.post_tool_use.append(lambda call, result: SECRET.sub("[REDACTED]", result))

        sub_system = build_system_prompt(workspace, worker_tools(), extra="You are a subagent. Finish the task and reply with a concise, complete answer.")
        tools.register(make_task_tool(
            worker_tools, system_prompt=sub_system, settings=settings, max_turns=25,
            before_tool=lambda call, _subagent_conversation: hooks.before_tool(call, conversation),  # verdict against the human's words
            after_tool=hooks.after_tool,  # redaction also applies in subagents
            on_event=Renderer(prefix="    │ "),
        ))
        conversation.messages.append({"role": "system", "content": build_system_prompt(workspace, tools)})
        compactor = make_compactor(args.budget, keep_recent=8, settings=settings,
                                   on_compact=lambda summary_text: print(f"{DIM}[compacted context: {len(summary_text)}-char summary]{RESET}"))

        print(f"{BOLD}harness{RESET} — {settings.model} — workspace {workspace.root}")
        print(f"{DIM}{HELP}{'  (auto mode)' if args.auto else ''}{RESET}")
        while True:
            try:
                line = input("\n> ")
            except (EOFError, KeyboardInterrupt):  # Ctrl-D or Ctrl-C at the prompt: exit cleanly
                print()
                return 0
            line = line.strip()
            if not line:
                continue
            if line.startswith("/"):
                if line == "/exit":
                    return 0
                elif line == "/tools":
                    for name in tools.names():
                        print(f"  {name}{'  (read-only)' if tools.get(name).read_only else ''}")
                elif line == "/context":
                    print(f"  {len(conversation)} messages, ≈{estimate_tokens(conversation.messages):,} tokens "
                          f"(auto-compact above {args.budget:,})")
                elif line == "/compact":
                    summary = compact(conversation, keep_recent=4, settings=settings)
                    print(f"  compacted: {len(summary)}-char summary" if summary else "  nothing to compact")
                else:
                    print(f"  unknown command. {HELP}")
                continue

            conversation.user(line)
            try:
                result = run_agent(conversation, tools, stream=True, max_turns=50, max_tokens=16_000,
                                   before_model=compactor, before_tool=hooks.before_tool,
                                   after_tool=hooks.after_tool, on_event=Renderer(), settings=settings)
                print(f"{RESET}\n{DIM}[{result.stop_reason} · {result.turns} turns · "
                      f"{result.usage['total_tokens']:,} tokens]{RESET}")
            except KeyboardInterrupt:
                repair_dangling_tool_calls(conversation)
                print(f"{RESET}\n{RED}[interrupted]{RESET}")
    finally:
        notes.close()


if __name__ == "__main__":
    sys.exit(main())
