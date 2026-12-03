"""Agent tasks: stage runner and environment.

Each stage is one agent task. A stage returns a dict with a value for each of
its ``keys``; the ``evals`` stage also returns a list under ``"evals"``.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

TASK_VERSION = "2026-12-03"


@dataclass
class Stage:
    name: str
    keys: tuple[str, ...]
    run: Callable[[Path], dict]


# Later tasks append in this order: tool_call, agent_loop, sandbox, safety_gate,
# context, agents_md, mcp, subagents, full_harness, evals.
STAGES: list[Stage] = []


@contextmanager
def agent_env(base_url: str, model: str, thinking_control: str) -> Iterator[None]:
    """Point the vendored harness at the local server; restore the old values on exit.

    Set variables win over a .env file, because load_dotenv does not override.
    """
    new = {
        "OPENAI_BASE_URL": base_url,
        "OPENAI_API_KEY": "local",
        "HARNESS_MODEL": model,
        "HARNESS_THINKING": thinking_control,
    }
    for name in ("NO_PROXY", "no_proxy"):  # the local server must not go through a proxy
        existing = os.environ.get(name)
        new[name] = f"{existing},127.0.0.1,localhost" if existing else "127.0.0.1,localhost"
    old = {name: os.environ.get(name) for name in new}
    os.environ.update(new)
    try:
        yield
    finally:
        for name, value in old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _run_stage(stage: Stage, workdir: Path, timeout_s: int) -> dict:
    box: dict = {}

    def target() -> None:
        try:
            box["out"] = stage.run(workdir)
        except BaseException as exc:  # class name only is recorded
            box["error"] = type(exc).__name__

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout_s)
    if thread.is_alive():
        return {"error": "TimeoutError"}
    return box


def run_all(
    workdir: Path,
    stages: list[Stage] = STAGES,
    stage_timeout_s: int = 1200,
    on_stage: Callable[[str], None] | None = None,
) -> dict:
    values: dict = {}
    evals: list = []
    stage_seconds: dict[str, float] = {}
    errors: dict[str, str] = {}
    for stage in stages:
        if on_stage:
            on_stage(stage.name)
        stage_dir = Path(workdir) / stage.name
        stage_dir.mkdir(parents=True, exist_ok=True)
        start = time.monotonic()
        box = _run_stage(stage, stage_dir, stage_timeout_s)
        stage_seconds[stage.name] = round(time.monotonic() - start, 2)
        if "error" not in box:
            try:  # a malformed return costs only this stage
                out = dict(box["out"])
                stage_evals = list(out.pop("evals", []))
                stage_values = {key: out.get(key) for key in stage.keys}
            except Exception as exc:
                box = {"error": type(exc).__name__}
            else:
                evals.extend(stage_evals)
                values.update(stage_values)
                continue
        errors[stage.name] = box["error"]
        values.update({key: None for key in stage.keys})
    return {"values": values, "evals": evals, "stage_seconds": stage_seconds, "errors": errors}


# Imported last: the stage modules import Stage from this package.
from . import (  # noqa: E402
    agent_loop,
    agents_md,
    context,
    evals,
    full_harness,
    mcp,
    safety_gate,
    sandbox,
    subagents,
    tool_call,
)

STAGES.extend(
    [
        tool_call.STAGE,
        agent_loop.STAGE,
        sandbox.STAGE,
        safety_gate.STAGE,
        context.STAGE,
        agents_md.STAGE,
        mcp.STAGE,
        subagents.STAGE,
        full_harness.STAGE,
        evals.STAGE,
    ]
)
