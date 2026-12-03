"""A minimal MCP server over stdio: a note store in a JSON file (path = argv[1])."""

import json
import sys
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

STORE = Path(sys.argv[1])
server = MCPServer("notes")


def _load() -> dict:
    return json.loads(STORE.read_text()) if STORE.exists() else {}


@server.tool(annotations=ToolAnnotations(read_only_hint=True))
def list_notes() -> list[str]:
    """List the titles of all notes."""
    return sorted(_load())


@server.tool(annotations=ToolAnnotations(read_only_hint=True))
def read_note(title: str) -> str:
    """Read one note by its exact title."""
    notes = _load()
    if title not in notes:
        raise ToolError(f"no note titled {title!r}")
    return notes[title]


@server.tool()
def add_note(title: str, body: str) -> str:
    """Create or replace a note."""
    notes = _load()
    notes[title] = body
    STORE.write_text(json.dumps(notes, indent=2))
    return f"saved note {title!r}"


if __name__ == "__main__":
    server.run("stdio")
