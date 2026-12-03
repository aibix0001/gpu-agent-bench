import ast
import json
from pathlib import Path

import pytest

from gpu_agent_bench.agent_tasks import STAGES, agent_loop, sandbox, tool_call

NOTEBOOKS = Path(__file__).resolve().parents[2] / "notebooks" / "harness"

# module -> (notebook prefix, code cells holding its prompts)
CELLS = {tool_call: ("04", [2]), agent_loop: ("05", [2]), sandbox: ("06", [3])}


def cell_source(prefix: str, index: int) -> str:
    path = next(NOTEBOOKS.glob(f"{prefix}-*.ipynb"))
    cells = [c for c in json.load(open(path))["cells"] if c["cell_type"] == "code"]
    return "".join(cells[index]["source"])


def string_literals(source: str) -> str:
    # evaluated string values, so concatenated literals compare equal
    return "\n".join(n.value for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Constant) and isinstance(n.value, str))


@pytest.mark.parametrize("module", CELLS, ids=lambda m: m.__name__.rsplit(".", 1)[1])
def test_prompts_match_notebooks(module):
    if not NOTEBOOKS.exists():
        pytest.skip("harness repo not present")
    prefix, indexes = CELLS[module]
    literals = "\n".join(string_literals(cell_source(prefix, i)) for i in indexes)
    for prompt in module.PROMPTS:
        assert prompt in literals


def test_registered_in_order():
    assert [s.name for s in STAGES[:3]] == ["tool_call", "agent_loop", "sandbox"]


def test_hours_rule():
    assert agent_loop.hours_summed("Total: 7 hours")
    assert agent_loop.hours_summed("7.0h")
    assert not agent_loop.hours_summed("17 hours")
    assert not agent_loop.hours_summed("7.5 h")
    assert not agent_loop.hours_summed(None)


def test_sandbox_check(tmp_path):
    from harness.workspace import Workspace

    (tmp_path / "test_stats.py").write_text("print('all tests passed')\n")
    assert sandbox.tests_passed(Workspace(tmp_path).run("python3 test_stats.py"))
    (tmp_path / "test_stats.py").write_text("print('ok')\n")
    assert not sandbox.tests_passed(Workspace(tmp_path).run("python3 test_stats.py"))
