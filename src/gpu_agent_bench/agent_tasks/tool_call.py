"""Stage tool_call: one tool-call round trip with a weather tool."""

from __future__ import annotations

import json
from pathlib import Path

from harness.client import chat

from . import Stage

USER = "Should I bring an umbrella in Vienna today?"
PROMPTS = (USER,)

FAKE_WEATHER = {"vienna": "14°C, light rain", "graz": "17°C, sunny", "linz": "12°C, fog"}


def get_weather(city: str) -> str:
    return FAKE_WEATHER[city.lower()]


weather_schema = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city in Austria.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name, e.g. Vienna"}},
            "required": ["city"],
        },
    },
}


def run(workdir: Path) -> dict:
    messages = [{"role": "user", "content": USER}]
    turn = chat(messages, tools=[weather_schema], thinking=False, max_tokens=500)
    roundtrip = turn.finish_reason == "tool_calls"
    messages.append(turn.to_message())
    for call in turn.tool_calls:
        args = json.loads(call.arguments)
        result = get_weather(**args)
        messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    chat(messages, tools=[weather_schema], thinking=False, max_tokens=500)
    return {"tool_roundtrip": roundtrip}


STAGE = Stage(name="tool_call", keys=("tool_roundtrip",), run=run)
