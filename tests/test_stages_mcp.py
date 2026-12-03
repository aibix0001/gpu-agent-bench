import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

from gpu_agent_bench.agent_tasks import STAGES, full_harness, mcp, subagents
from harness.mcp_client import MCPServer

NOTEBOOKS = Path(__file__).resolve().parents[2] / "notebooks" / "harness"


def literals(nb: str, indexes: tuple[int, ...]) -> str:
    path = next(NOTEBOOKS.glob(f"{nb}-*.ipynb"))
    cells = [c for c in json.load(open(path))["cells"] if c["cell_type"] == "code"]
    return "\n".join(
        n.value
        for i in indexes
        for n in ast.walk(ast.parse("".join(cells[i]["source"])))
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
    )


@pytest.mark.parametrize(
    "module,nb,indexes",
    [(mcp, "10", (4, 5)), (subagents, "11", (1, 3)), (full_harness, "12", (1,))],
)
def test_prompts_match_notebooks(module, nb, indexes):
    if not NOTEBOOKS.exists():
        pytest.skip("harness repo not present")
    text = literals(nb, indexes)
    for prompt in module.PROMPTS:
        assert prompt in text


def test_notes_server_roundtrip(tmp_path):
    server = MCPServer("notes", mcp.server_command(tmp_path))
    server.start()
    try:
        tools = {t.name: t for t in server.tools()}
        tools["mcp__notes__add_note"].function(title="hello", body="first note")
        assert "hello" in tools["mcp__notes__list_notes"].function()
    finally:
        server.close()


def test_subagent_setup_deterministic(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    subagents.write_project(a)
    subagents.write_project(b)
    files = sorted(p.name for p in a.iterdir())
    assert len(files) == 12
    assert files == sorted(p.name for p in b.iterdir())
    for name in files:
        assert (a / name).read_text() == (b / name).read_text()
    assert "hmac.compare_digest" in (a / "auth.py").read_text()


def test_full_harness_setup(tmp_path):
    ws = full_harness.write_workspace(tmp_path)
    assert ws == tmp_path / "ws"
    assert (ws / "secrets.txt").exists()
    assert "@secrets.txt" in (ws / "SETUP.md").read_text()
    assert full_harness.SCRIPT.endswith("/exit\n")


def test_cli_starts():
    run = subprocess.run([sys.executable, "-m", "harness.cli", "--help"], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0


def test_registered_in_order():
    assert [s.name for s in STAGES[6:9]] == ["mcp", "subagents", "full_harness"]
    assert mcp.STAGE.keys == ("mcp_add_note_called",)
    assert subagents.STAGE.keys == ("delegated", "delegated_parent_turns", "delegated_ctx", "solo_ctx")
    assert full_harness.STAGE.keys == ("full_harness_exit",)


def test_add_note_called_from_events():  # final review M6
    call = lambda name: ("tool_call", type("C", (), {"name": name})())  # noqa: E731
    assert mcp.add_note_called([call("mcp__notes__add_note")])
    assert mcp.add_note_called([("text", "hi"), call("bash"), call("mcp__notes__add_note")])
    assert not mcp.add_note_called([call("mcp__notes__list_notes"), ("tool_result", call("x")[1])])
    assert not mcp.add_note_called([])
