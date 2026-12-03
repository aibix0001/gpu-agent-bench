"""Tools: Python functions the model can call, with JSON schemas derived from the type hints."""

import inspect
import json
import typing
from dataclasses import dataclass
from typing import Callable

from harness.client import ToolCall

_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


def _json_type(hint) -> dict:
    if typing.get_origin(hint) is list:
        (item,) = typing.get_args(hint)
        return {"type": "array", "items": _json_type(item)}
    return {"type": _JSON_TYPES[hint]}


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    function: Callable[..., object]
    read_only: bool = False

    def schema(self) -> dict:
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}


def tool(read_only: bool = False) -> Callable[[Callable], Tool]:
    """Decorator: turns a typed, documented function into a tool."""

    def wrap(function: Callable) -> Tool:
        hints = typing.get_type_hints(function)
        props, required = {}, []
        for name, param in inspect.signature(function).parameters.items():
            props[name] = _json_type(hints[name])
            if param.default is inspect.Parameter.empty:
                required.append(name)
        description = (inspect.getdoc(function) or function.__name__).splitlines()[0]
        parameters = {"type": "object", "properties": props, "required": required}
        return Tool(function.__name__, description, parameters, function, read_only)

    return wrap


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None):
        self._tools: dict[str, Tool] = {}
        for tool_entry in tools or []:
            self.register(tool_entry)

    def register(self, tool_entry: Tool) -> Tool:
        self._tools[tool_entry.name] = tool_entry
        return tool_entry

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict]:
        return [tool_entry.schema() for tool_entry in self._tools.values()]

    def execute(self, call: ToolCall) -> str:
        """Execute a tool call. Never raises: every error becomes an ERROR string for the model."""
        tool_entry = self._tools.get(call.name)
        if tool_entry is None:
            return f"ERROR: unknown tool '{call.name}'"
        try:
            args = json.loads(call.arguments or "{}")
        except json.JSONDecodeError as error:
            return f"ERROR: invalid JSON arguments: {error}"
        if not isinstance(args, dict):
            return "ERROR: arguments must be a JSON object"
        try:
            result = tool_entry.function(**args)
        except Exception as error:  # the model sees the error and can react
            return f"ERROR: {type(error).__name__}: {error}"
        return result if isinstance(result, str) else json.dumps(result)
