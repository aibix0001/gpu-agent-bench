"""The vendored harness/ and mcp_servers/ are the harness repo's code with English comments."""
import ast
import importlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SRC = ROOT / "src"
VENDORED = sorted([*(SRC / "harness").glob("*.py"), *(SRC / "mcp_servers").glob("*.py")])
ORIGINALS = ROOT.parent  # the harness repo root, when the kit lives inside it

MODULES = ["loop", "toolset", "workspace", "gate", "context", "prompt", "subagent", "mcp_client", "evals", "cli"]
DOC_NODES = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def original_of(path: Path) -> Path:
    return ORIGINALS / path.relative_to(SRC)


def test_harness_imports():
    for name in MODULES:
        importlib.import_module(f"harness.{name}")
    from harness import cli
    from harness.client import chat  # noqa: F401
    assert cli.NOTES_SERVER.exists()
    assert cli.NOTES_SERVER == Path(cli.__file__).resolve().parent.parent / "mcp_servers" / "notes_server.py"


def _is_tool(node) -> bool:
    for dec in getattr(node, "decorator_list", []):
        dec = dec.func if isinstance(dec, ast.Call) else dec
        if (dec.attr if isinstance(dec, ast.Attribute) else getattr(dec, "id", "")) == "tool":
            return True
    return False


def _strip(orig_tree, vend_tree):
    """Drop every docstring except those of tool-decorated functions (translated, never sent to the
    model); the tool docstrings are the model's tool descriptions and stay in the compared tree."""
    for o, v in zip(ast.walk(orig_tree), ast.walk(vend_tree)):
        assert type(o) is type(v)
        if isinstance(o, DOC_NODES):
            if ast.get_docstring(o, clean=False) is not None and not _is_tool(o):
                o.body, v.body = o.body[1:], v.body[1:]
    return ast.dump(orig_tree), ast.dump(vend_tree)


@pytest.mark.parametrize("path", VENDORED, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_code_unchanged(path):
    orig = original_of(path)
    if not orig.exists():  # outside the harness repo there is nothing to compare with
        pytest.skip("harness repo not present")
    o, v = _strip(ast.parse(orig.read_text()), ast.parse(path.read_text()))
    assert o == v


def _tool_docs(path: Path) -> dict:
    return {n.name: ast.get_docstring(n, clean=False) for n in ast.walk(ast.parse(path.read_text()))
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_tool(n)}


@pytest.mark.parametrize("path", VENDORED, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_tool_docstrings_identical(path):
    # tool docstrings are the descriptions the model sees
    orig = original_of(path)
    if not orig.exists():
        pytest.skip("harness repo not present")
    assert _tool_docs(orig) == _tool_docs(path)


def test_tool_docstring_comparison_is_not_empty():
    # guards the test above against comparing two empty sets because _is_tool stopped matching
    assert any(_tool_docs(path) for path in VENDORED)


def test_no_german_left():
    for path in VENDORED:
        for number, line in enumerate(path.read_text().splitlines(), 1):
            assert not re.search(r"[äöüß]| (?:der|die|und|nicht) ", line), f"{path.name}:{number}: {line}"
