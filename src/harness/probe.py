"""Checks whether an OpenAI-compatible endpoint can do everything the notebooks of this repo need."""

import json
import time
from dataclasses import dataclass

from harness.client import chat, make_client, stream_chat
from harness.config import Settings, load_settings

WEATHER_TOOL = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
WEATHER_QUESTION = [{"role": "user", "content": "What's the weather in Vienna? Use the tool."}]
SUM_QUESTION = [{"role": "user", "content": "What is 17 * 23? Reply with the number only."}]


@dataclass
class Check:
    name: str
    ok: bool | None  # None: cannot be determined
    detail: str
    advice: str = ""  # what to do when the check fails


def check_models(client, settings) -> Check:
    names = [model.id for model in client.models.list()]
    return Check("model is listed", settings.model in names, f"{len(names)} model(s): {', '.join(names[:5])}",
                 "set HARNESS_MODEL to one of the listed names, or load the model in the engine")


def check_chat(client, settings) -> Check:
    turn = chat([{"role": "user", "content": "Reply with the single word: ready"}], thinking=False,
                max_tokens=400, client=client, settings=settings)
    return Check("chat", "ready" in turn.content.lower(), f"answer={turn.content.strip()[:40]!r} finish_reason={turn.finish_reason}",
                 "an empty answer with finish_reason=length means thinking used up the budget: see 'thinking off'")


def check_stream(client, settings) -> Check:
    pieces = []
    turn = stream_chat([{"role": "user", "content": "Count from 1 to 5."}], thinking=False, max_tokens=400,
                       on_text=pieces.append, client=client, settings=settings)
    usage = turn.usage.get("completion_tokens")
    return Check("streaming with usage", len(pieces) > 1 and bool(usage), f"{len(pieces)} text deltas, completion_tokens={usage}",
                 "without usage in the stream, token accounting in notebooks 08 and 12 reads zero")


def check_thinking_on(client, settings) -> Check:
    response = client.chat.completions.create(model=settings.model, messages=SUM_QUESTION, max_tokens=1500)
    message = response.choices[0].message
    in_field = next((name for name in ("reasoning_content", "reasoning") if getattr(message, name, None)), None)
    in_text = (message.content or "").lstrip().startswith("<think>")
    where = f"field '{in_field}'" if in_field else "<think> tags in content (split by the client)" if in_text else "none"
    return Check("model thinks by default", None if where == "none" else True, f"reasoning arrives as: {where}",
                 "no reasoning seen: the model does not think, or the engine drops it. Both are fine for the notebooks")


def check_thinking_off(client, settings) -> Check:
    turn = chat(SUM_QUESTION, thinking=False, max_tokens=300, client=client, settings=settings)
    # What is checked is the switch, not the arithmetic: small models often get sums wrong without thinking
    ok = not turn.reasoning and bool(turn.content.strip()) and turn.finish_reason != "length"
    return Check("thinking off", ok, f"HARNESS_THINKING={settings.thinking_control}: reasoning={len(turn.reasoning)} chars, "
                 f"answer={turn.content.strip()[:20]!r}, finish_reason={turn.finish_reason}",
                 "try another HARNESS_THINKING value, or load a non-thinking model. Otherwise the gate classifier (07), "
                 "compaction (08) and labelling (F2, F3) run slowly or run out of tokens")


def check_tool_call(client, settings, *, stream=False) -> Check:
    call = stream_chat if stream else chat
    turn = call(WEATHER_QUESTION, tools=[WEATHER_TOOL], thinking=False, max_tokens=600, client=client, settings=settings)
    name = "tool call (streaming)" if stream else "tool call"
    advice = "enable the engine's tool-call parser (see the engine's notebook); without it notebooks 04 to 13 do not work"
    if not turn.tool_calls:
        return Check(name, False, f"no tool_calls; content={turn.content.strip()[:60]!r}", advice)
    try:
        arguments = json.loads(turn.tool_calls[0].arguments)
    except json.JSONDecodeError:
        return Check(name, False, f"arguments are not JSON: {turn.tool_calls[0].arguments[:60]!r}", advice)
    ok = turn.tool_calls[0].name == "get_weather" and "city" in arguments
    return Check(name, ok, f"{turn.tool_calls[0].name}({arguments}) finish_reason={turn.finish_reason}", advice)


def check_tool_result(client, settings) -> Check:
    first = chat(WEATHER_QUESTION, tools=[WEATHER_TOOL], thinking=False, max_tokens=600, client=client, settings=settings)
    if not first.tool_calls:
        return Check("tool result round trip", None, "skipped: no tool call to answer")
    messages = WEATHER_QUESTION + [first.to_message()] + [
        {"role": "tool", "tool_call_id": call.id, "content": "sunny, 21.5 degrees Celsius"} for call in first.tool_calls]
    second = chat(messages, tools=[WEATHER_TOOL], thinking=False, max_tokens=600, client=client, settings=settings)
    return Check("tool result round trip", "21" in second.content, f"answer={second.content.strip()[:60]!r}",
                 "the engine must accept role=tool messages and pass them to the model")


def check_context(client, settings, *, tokens: int = 12000) -> Check:
    filler = "The quick brown fox jumps over the lazy dog. " * (tokens // 10)  # about 10 tokens per sentence
    messages = [{"role": "user", "content": f"The secret code is 4711.\n\n{filler}\n\nWhat is the secret code? Reply with the number only."}]
    try:
        turn = chat(messages, thinking=False, max_tokens=300, client=client, settings=settings)
    except Exception as error:  # most engines reject overlong prompts with HTTP 400
        return Check(f"context of {tokens} tokens", False, f"rejected: {str(error)[:80]}",
                     "raise the context length in the engine (see the engine's notebook); the agent loop needs 16k or more")
    sent = turn.usage.get("prompt_tokens") or 0
    ok = "4711" in turn.content and sent > tokens * 0.8
    return Check(f"context of {tokens} tokens", ok, f"prompt_tokens={sent}, answer={turn.content.strip()[:40]!r}",
                 "the prompt was cut silently: raise the context length in the engine; the agent loop needs 16k or more")


def check_speed(client, settings) -> Check:
    start_time = time.perf_counter()
    turn = stream_chat([{"role": "user", "content": "Write about 150 words on why the sky is blue."}], thinking=False,
                       max_tokens=300, client=client, settings=settings)
    seconds = time.perf_counter() - start_time
    rate = (turn.usage.get("completion_tokens") or 0) / seconds
    return Check("speed", None if not rate else rate >= 10, f"{rate:.0f} tokens/s",
                 "below about 10 tokens/s the agent notebooks become slow, and F2/F3 (thousands of calls) take days")


CHECKS = [check_models, check_chat, check_stream, check_thinking_on, check_thinking_off, check_tool_call,
          lambda client, settings: check_tool_call(client, settings, stream=True), check_tool_result, check_context, check_speed]


def probe(settings: Settings | None = None, client=None) -> list[Check]:
    """All checks in order. A failure in one check does not abort the others."""
    settings = settings or load_settings()
    client = client or make_client(settings)
    results = []
    for check in CHECKS:
        try:
            results.append(check(client, settings))
        except Exception as error:
            results.append(Check(getattr(check, "__name__", "tool call (streaming)").removeprefix("check_"), False,
                                 f"{type(error).__name__}: {str(error)[:100]}", "the request itself failed: check URL, key and model name"))
    return results


def report(results: list[Check]) -> None:
    marks = {True: "ok  ", False: "FAIL", None: " ?  "}
    for result in results:
        print(f"{marks[result.ok]}  {result.name:26} {result.detail}")
    failed = [result for result in results if result.ok is False]
    print()
    for result in failed:
        print(f"→ {result.name}: {result.advice}")
    if not failed:
        print("All checks passed: this endpoint is fit for every notebook in the repo.")
