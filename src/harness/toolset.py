"""File and shell tools, bound to a workspace."""

import re

from harness.tools import ToolRegistry, tool
from harness.workspace import Workspace, cap


def make_toolset(workspace: Workspace) -> ToolRegistry:
    @tool(read_only=True)
    def read_file(path: str, offset: int = 0, limit: int = 2000) -> str:
        """Read a text file. Returns numbered lines starting at line `offset`."""
        lines = workspace.resolve(path).read_text(errors="replace").splitlines()
        chunk = lines[offset: offset + limit]
        body = "\n".join(f"{line_number:>5}\t{line}" for line_number, line in enumerate(chunk, offset + 1))
        if offset + limit < len(lines):
            body += f"\n[{len(lines) - offset - limit} more lines; use offset to read on]"
        return cap(body)

    @tool(read_only=True)
    def list_dir(path: str = ".") -> str:
        """List a directory; subdirectories end with '/'."""
        directory = workspace.resolve(path)
        names = sorted(entry.name + ("/" if entry.is_dir() else "") for entry in directory.iterdir())
        return cap("\n".join(names) or "(empty)")

    @tool(read_only=True)
    def grep(pattern: str, path: str = ".") -> str:
        """Search files under `path` for a regex. Returns file:line:text matches."""
        regex = re.compile(pattern)
        base = workspace.resolve(path)
        hits = []
        for file_path in sorted([base] if base.is_file() else base.rglob("*")):
            if not file_path.is_file():
                continue
            try:
                text = file_path.read_text()
            except (UnicodeDecodeError, OSError):
                continue  # binary or unreadable
            for line_number, line in enumerate(text.splitlines(), 1):
                if regex.search(line):
                    hits.append(f"{file_path.relative_to(workspace.root)}:{line_number}:{line}")
        return cap("\n".join(hits) or "(no matches)")

    @tool()
    def write_file(path: str, content: str) -> str:
        """Create or overwrite a file with the given content."""
        file_path = workspace.resolve(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content)
        return f"wrote {len(content)} chars to {path}"

    @tool()
    def edit_file(path: str, old: str, new: str) -> str:
        """Replace the exact string `old` with `new` in a file. `old` must occur exactly once."""
        file_path = workspace.resolve(path)
        text = file_path.read_text()
        count = text.count(old)
        if count == 0:
            raise ValueError("old string not found; read the file and copy the text exactly")
        if count > 1:
            raise ValueError(f"old string occurs {count} times; include more surrounding lines")
        file_path.write_text(text.replace(old, new))
        return f"edited {path}"

    @tool()
    def bash(command: str, timeout: int = 30) -> str:
        """Run a bash command in the workspace directory. Returns output and exit code."""
        return cap(workspace.run(command, timeout=timeout))

    return ToolRegistry([read_file, list_dir, grep, write_file, edit_file, bash])
