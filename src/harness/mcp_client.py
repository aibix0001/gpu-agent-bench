"""Binds MCP servers (async, separate processes) to the harness's synchronous tool registry."""

import asyncio
import concurrent.futures
import tempfile
import threading
from typing import Callable

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import Tool as MCPTool

from harness.tools import Tool


def mcp_tool_to_tool(server_name: str, mcp_tool: MCPTool, call: Callable[[str, dict], str]) -> Tool:
    """Wraps an MCP tool as a harness `Tool`; `call(name, args)` performs the tools/call."""
    return Tool(
        name=f"mcp__{server_name}__{mcp_tool.name}",
        description=mcp_tool.description or "",
        parameters=mcp_tool.input_schema,
        function=lambda **args: call(mcp_tool.name, args),
        read_only=bool(mcp_tool.annotations and mcp_tool.annotations.read_only_hint),
    )


class MCPServer:
    """An MCP server as a subprocess over stdio, usable from synchronous code."""

    def __init__(self, name: str, command: list[str]):
        self.name = name
        self.command = command
        self._errlog = tempfile.NamedTemporaryFile("w+", prefix=f"mcp-{name}-", suffix=".log", delete=False)

    def start(self, timeout: float = 30.0) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._ready = concurrent.futures.Future()
        self._main = asyncio.run_coroutine_threadsafe(self._run(), self._loop)
        try:
            self._ready.result(timeout)
        except BaseException as error:
            self._shutdown_loop()
            self._errlog.seek(0)
            stderr = self._errlog.read()[-800:]
            raise RuntimeError(f"MCP server {self.name!r} failed to start ({error!r}). Server stderr:\n{stderr}") from None

    async def _run(self) -> None:
        """Owns the connection for its whole lifetime: open, signal readiness, wait for close."""
        self._stop = asyncio.Event()
        params = StdioServerParameters(command=self.command[0], args=self.command[1:])
        try:
            async with stdio_client(params, errlog=self._errlog) as (read, write), ClientSession(read, write) as session:
                await session.initialize()
                self._session = session
                self._tools = (await session.list_tools()).tools
                self._ready.set_result(None)
                await self._stop.wait()
        except BaseException as error:
            if not self._ready.done():
                self._ready.set_exception(error)
            else:
                raise

    def _call(self, tool_name: str, args: dict) -> str:
        future = asyncio.run_coroutine_threadsafe(self._session.call_tool(tool_name, args), self._loop)
        result = future.result(120)
        text = "\n".join(block.text for block in result.content if getattr(block, "type", "") == "text")
        return f"ERROR: {text}" if result.is_error else text

    def tools(self) -> list[Tool]:
        return [mcp_tool_to_tool(self.name, mcp_tool, self._call) for mcp_tool in self._tools]

    def close(self) -> None:
        self._loop.call_soon_threadsafe(self._stop.set)
        try:
            self._main.result(10)
        finally:
            self._shutdown_loop()

    def _shutdown_loop(self) -> None:
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(5)
