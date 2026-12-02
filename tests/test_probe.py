import dataclasses

from conftest import FakeClient, completion

from gpu_agent_bench.probe import Check, check_context, check_thinking_off, check_tool_call, check_tool_result, report


def test_thinking_off_passes_when_no_reasoning_comes_back(settings):
    fake = FakeClient([completion(content="391")])
    assert check_thinking_off(fake, settings).ok is True


def test_thinking_off_fails_when_the_switch_is_ignored(settings):
    fake = FakeClient([completion(content="391", reasoning="17*23 is ...")])
    result = check_thinking_off(fake, dataclasses.replace(settings, thinking_control="none"))
    assert result.ok is False and "HARNESS_THINKING=none" in result.detail


def test_thinking_off_does_not_judge_the_arithmetic(settings):
    fake = FakeClient([completion(content="17 × 23 = **421**.")])  # small model, wrong arithmetic
    assert check_thinking_off(fake, settings).ok is True


def test_thinking_off_fails_when_the_answer_is_cut_off_or_empty(settings):
    cut_off = FakeClient([completion(content="17 × 23 is", finish_reason="length")])
    empty = FakeClient([completion(content="")])
    assert check_thinking_off(cut_off, settings).ok is False
    assert check_thinking_off(empty, settings).ok is False


def test_tool_call_fails_when_the_call_arrives_as_text(settings):
    fake = FakeClient([completion(content='<tool_call>{"name": "get_weather"}</tool_call>')])
    result = check_tool_call(fake, settings)
    assert result.ok is False and "no tool_calls" in result.detail


def test_tool_call_fails_on_broken_json_arguments(settings):
    fake = FakeClient([completion(tool_calls=[("c1", "get_weather", '{"city": "Vie')])])
    assert check_tool_call(fake, settings).ok is False


def test_tool_result_round_trip_sends_a_tool_message(settings):
    fake = FakeClient([completion(tool_calls=[("c1", "get_weather", '{"city": "Vienna"}')]),
                       completion(content="It is sunny at 21.5 degrees.")])
    assert check_tool_result(fake, settings).ok is True
    assert fake.requests[1]["messages"][-1] == {"role": "tool", "tool_call_id": "c1", "content": "sunny, 21.5 degrees Celsius"}


def test_context_fails_when_the_prompt_was_cut_silently(settings):
    fake = FakeClient([completion(content="I don't know")])  # conftest reports prompt_tokens=10
    result = check_context(fake, settings, tokens=12000)
    assert result.ok is False and "prompt_tokens=10" in result.detail


def test_context_fails_when_the_engine_rejects_the_prompt(settings):
    class Rejecting(FakeClient):
        def _create(self, **kwargs):
            raise RuntimeError("400 context length exceeded")
    assert check_context(Rejecting([]), settings).ok is False


def test_report_prints_advice_only_for_failures(capsys):
    report([Check("a", True, "fine", "unused"), Check("b", False, "broken", "fix b"), Check("c", None, "unknown", "meh")])
    out = capsys.readouterr().out
    assert "→ b: fix b" in out and "unused" not in out and "meh" not in out


# --- run_probe: the whole measurement against a rule-based fake endpoint ---

import ast  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from openai.types.chat import ChatCompletionChunk  # noqa: E402

from gpu_agent_bench.probe import PROMPTS, run_probe  # noqa: E402


class RuleFake:
    """Answers like a capable model: tool calls when tools are offered, the right facts otherwise."""

    def __init__(self):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.models = SimpleNamespace(list=lambda: [SimpleNamespace(id="m")])

    def _answer(self, kw):
        msgs = kw["messages"]
        if kw.get("tools") and msgs[-1]["role"] != "tool":
            return None
        return "ready. 1, 2, 3, 4, 5. 391. 4711. sunny, 21.5 degrees. 8"

    def _create(self, **kw):
        prompt_tokens = sum(len(str(m.get("content") or "")) for m in kw["messages"]) // 4
        text = self._answer(kw)
        if not kw.get("stream"):
            calls = None if text is not None else [("c1", "get_weather", '{"city": "Vienna"}')]
            r = completion(content=text, tool_calls=calls)
            r.usage.prompt_tokens = prompt_tokens
            return r
        return iter(self._chunks(text, prompt_tokens))

    def _chunks(self, text, prompt_tokens):
        def chunk(delta, finish=None, usage=None):
            return ChatCompletionChunk.model_validate({
                "id": "f", "object": "chat.completion.chunk", "created": 0, "model": "m",
                "choices": [] if usage else [{"index": 0, "delta": delta, "finish_reason": finish}],
                "usage": usage})
        if text is None:
            out = [chunk({"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                                          "function": {"name": "get_weather", "arguments": '{"city": "Vienna"}'}}]},
                         "tool_calls")]
        else:
            out = [chunk({"content": w + " "}) for w in text.split()] + [chunk({}, "stop")]
        return out + [chunk({}, usage={"prompt_tokens": prompt_tokens, "completion_tokens": len(out),
                                       "total_tokens": prompt_tokens + len(out)})]


def test_run_probe_keys():
    r = run_probe("http://127.0.0.1:1/v1", "m", long_tokens=2000, client=RuleFake())
    assert {"checks", "checks_failed", "decode_tps", "decode_runs", "ttft_ms", "prefill_tps", "parallel_tps"} <= r.keys()
    assert "base_url" not in r and "at" not in r
    assert r["checks"]["tool call (thinking on)"]["ok"] and r["checks"]["context of 2000 tokens"]["ok"]
    assert r["checks_failed"] == [] and len(r["decode_runs"]) == 3


def test_prompts_unchanged():  # the four decode prompts are the ones of the harness probe (#39/#40)
    src = (Path(__file__).parents[2] / "scripts/bench/probe.py")
    if not src.exists():  # outside the harness repo there is nothing to compare with
        return
    tree = ast.parse(src.read_text())
    harness = next(ast.literal_eval(n.value) for n in tree.body
                   if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "PROMPTS")
    assert PROMPTS == harness
