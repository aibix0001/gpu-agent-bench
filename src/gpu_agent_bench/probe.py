"""The agent checks and the speed measurement (copied from harness/probe.py and scripts/bench/probe.py, #39/#40)."""

import concurrent.futures as cf
import json
import statistics
import time
from dataclasses import dataclass

import httpx

from gpu_agent_bench.client import chat, make_client, stream_chat
from gpu_agent_bench.config import Settings, thinking_params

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
    advice: str = ""  # what to do if the check fails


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
    # the switch is checked, not the arithmetic: small models often miscalculate without thinking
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
    except Exception as error:  # most engines reject an over-long prompt with HTTP 400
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


def probe(settings: Settings, client=None) -> list[Check]:
    """All checks in order. An error in one check does not stop the others."""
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


# --- speed measurement, as in scripts/bench/probe.py of the harness repo (#39/#40) ---

PROMPTS = [
    "Write about 250 words on how a lighthouse keeper spends a winter night. Plain prose, no title.",
    "Explain in about 250 words how a bicycle gearbox works, for a curious teenager. Plain prose.",
    "Describe in about 250 words a market in a mountain village on a Saturday morning. Plain prose.",
    "In about 250 words, tell the history of the paperclip as a short story. Plain prose, no title.",
]


def stream_one(client, model, extra, prompt, max_tokens=400):
    t0 = time.perf_counter()
    first, usage, chunks = None, None, 0
    stream = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}], max_tokens=max_tokens, temperature=0,
        stream=True, stream_options={"include_usage": True}, extra_body=extra)
    for ev in stream:
        if ev.usage:
            usage = ev.usage
        if ev.choices and (ev.choices[0].delta.content or getattr(ev.choices[0].delta, "reasoning_content", None)):
            chunks += 1
            if first is None:
                first = time.perf_counter()
    t1 = time.perf_counter()
    tokens = usage.completion_tokens if usage and usage.completion_tokens else chunks
    first = first or t1
    return {"ttft": round(first - t0, 4), "tokens": tokens, "seconds": round(t1 - t0, 3),
            "decode_tps": round((tokens - 1) / (t1 - first), 2) if t1 > first and tokens > 1 else None,
            "prompt_tokens": usage.prompt_tokens if usage else None}


def run_probe(base_url: str, model: str, long_tokens: int = 28000, client=None) -> dict:
    """All checks plus decode, prefill and four parallel requests. A failing part is recorded, not fatal."""
    s = Settings(base_url=base_url.rstrip("/"), api_key="local", model=model)
    client = client or make_client(s)
    extra = thinking_params(s.thinking_control, False)
    res: dict = {}

    checks = probe(s, client)
    res["checks"] = {c.name: {"ok": c.ok, "detail": c.detail} for c in checks}
    try:  # tool call with thinking on: agents run that way
        turn = stream_chat(WEATHER_QUESTION, tools=[WEATHER_TOOL], thinking=True, max_tokens=3000, client=client, settings=s)
        ok = bool(turn.tool_calls) and turn.tool_calls[0].name == "get_weather"
        res["checks"]["tool call (thinking on)"] = {"ok": ok, "detail": (
            f"{turn.tool_calls[0].name}({turn.tool_calls[0].arguments[:60]})" if turn.tool_calls
            else f"no tool_calls; content={turn.content.strip()[:60]!r}")}
    except Exception as e:
        res["checks"]["tool call (thinking on)"] = {"ok": False, "detail": f"{type(e).__name__}: {str(e)[:100]}"}
    if long_tokens:
        c = check_context(client, s, tokens=long_tokens)
        res["checks"][c.name] = {"ok": c.ok, "detail": c.detail}
    res["checks_failed"] = [k for k, v in res["checks"].items() if v["ok"] is False]
    try:  # llama-server reports its context, slots and build here
        props = httpx.get(s.base_url.removesuffix("/v1") + "/props", timeout=5, trust_env=False).json()
        res["server"] = {"n_ctx": props.get("default_generation_settings", {}).get("n_ctx"),
                         "total_slots": props.get("total_slots"), "build": props.get("build_info")}
    except Exception:
        pass

    try:
        # warm-up, not counted: long enough that lazy kernel compilation and CUDA graph capture are done
        stream_one(client, s.model, extra, "Count from 1 to 60, separated by commas.", max_tokens=128)
        runs = [stream_one(client, s.model, extra, p) for p in PROMPTS[:3]]
        res["decode_runs"] = runs
        vals = [r["decode_tps"] for r in runs if r["decode_tps"]]
        res["decode_tps"] = round(statistics.median(vals), 2) if vals else None
        res["ttft_ms"] = round(statistics.median(r["ttft"] for r in runs) * 1000) if runs else None
    except Exception as e:
        res["decode_error"] = f"{type(e).__name__}: {str(e)[:200]}"

    try:
        warm = " ".join(f"Row {i}: a slow green turtle walks past the old stone mill at dawn." for i in range(520))
        stream_one(client, s.model, extra, warm + "\n\nHow many rows were there?", max_tokens=1)
        filler = " ".join(f"Line {i}: the quick brown fox jumps over the lazy dog near the river bank." for i in range(520))
        r = stream_one(client, s.model, extra, filler + "\n\nHow many lines were there? Answer with a number.", max_tokens=1)
        res["prefill"] = r
        res["prefill_tps"] = round(r["prompt_tokens"] / r["ttft"]) if r["prompt_tokens"] and r["ttft"] else None
    except Exception as e:
        res["prefill_error"] = f"{type(e).__name__}: {str(e)[:200]}"

    try:
        t0 = time.perf_counter()
        with cf.ThreadPoolExecutor(4) as pool:
            outs = list(pool.map(lambda p: stream_one(client, s.model, extra, p), PROMPTS))
        wall = time.perf_counter() - t0
        res["parallel"] = {"requests": 4, "wall_s": round(wall, 2), "tokens": sum(o["tokens"] for o in outs)}
        res["parallel_tps"] = round(res["parallel"]["tokens"] / wall, 1)
    except Exception as e:
        res["parallel_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return res
