"""A directory the agent works in: path confinement, shell execution, output limits."""

import os
import signal
import subprocess
import threading
from pathlib import Path


class PathEscapeError(Exception):
    pass


def cap(text: str, limit: int = 10_000) -> str:
    """Truncates text to `limit` characters and notes how much was dropped."""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


class Workspace:
    def __init__(self, root: Path | str):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def resolve(self, path: str) -> Path:
        """Resolves a path from the model; rejects anything outside the root (also via symlinks)."""
        resolved_path = (self.root / path).resolve()
        if not resolved_path.is_relative_to(self.root):
            raise PathEscapeError(f"{path!r} is outside the workspace")
        return resolved_path

    def run(self, command: str, timeout: float = 30.0, max_bytes: int = 100_000) -> str:
        """Runs a bash command in the workspace. Returns output plus [exit N] or a timeout error."""
        process = subprocess.Popen(
            ["bash", "-c", command], cwd=self.root,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            start_new_session=True,  # own process group, so a timeout also kills child processes
        )
        kept, total = bytearray(), 0

        def drain():  # keep reading so the process never blocks; store only max_bytes
            nonlocal total
            for chunk in iter(lambda: process.stdout.read1(65536), b""):
                total += len(chunk)
                kept.extend(chunk[: max(0, max_bytes - len(kept))])

        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        try:
            code = process.wait(timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            reader.join(1)
            return f"ERROR: timed out after {timeout}s\n" + kept.decode(errors="replace")
        reader.join(1)
        output = kept.decode(errors="replace")
        if total > len(kept):
            output += f"\n...[truncated {total - len(kept)} bytes]"
        if output and not output.endswith("\n"):
            output += "\n"
        return f"{output}[exit {code}]"
