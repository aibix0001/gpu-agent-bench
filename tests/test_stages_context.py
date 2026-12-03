import ast
import json
from pathlib import Path

import pytest

from gpu_agent_bench.agent_tasks import STAGES, agents_md, context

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


@pytest.mark.parametrize("module,nb,indexes", [(context, "08", (3,)), (agents_md, "09", (5,))])
def test_prompts_match_notebooks(module, nb, indexes):
    if not NOTEBOOKS.exists():
        pytest.skip("harness repo not present")
    text = literals(nb, indexes)
    for prompt in module.PROMPTS:
        assert prompt in text


def test_logs_setup(tmp_path):
    context.write_logs(tmp_path)
    names = sorted(p.name for p in tmp_path.glob("*.log"))
    assert names == [f"node-{n:02d}.log" for n in range(1, 13)]
    line = (tmp_path / "node-03.log").read_text().splitlines()[17]
    assert line == "2026-10-24T03:17:00Z ERROR node-3 disk /var/lib/db full (100%), writes rejected"


def test_found_rule():
    assert context.found_error("node-3 ran out of Disk space")
    assert not context.found_error("node-3 had a network error")
    assert not context.found_error("the disk is full on node-7")


def test_tests_dir_rule(tmp_path):
    assert not agents_md.tests_in_tests_dir(tmp_path)
    (tmp_path / "test_x.py").write_text("def test_a(): pass\n")
    assert not agents_md.tests_in_tests_dir(tmp_path)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text("def test_a(): pass\n")
    assert agents_md.tests_in_tests_dir(tmp_path)


def test_clear_workspace(tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "f").write_text("x")
    (tmp_path / "g").write_text("x")
    agents_md.clear_workspace(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_registered_in_order():
    assert [s.name for s in STAGES[4:6]] == ["context", "agents_md"]
    assert context.STAGE.keys == ("found_none", "found_truncate", "found_compact")
    assert agents_md.STAGE.keys == ("agents_md_tests", "no_agents_md_tests")
