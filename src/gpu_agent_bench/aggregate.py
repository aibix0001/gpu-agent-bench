"""Turn accepted result files (results/*.json) into the page data: one row per GPU, medians.

    uv run bench-aggregate results/ > gpu_bench.json
    uv run bench-aggregate --check result.json     # agent acceptance checks; exit 1 on problems

Fields we add to a result file when we accept it: "source" ("aibix", "community" or "manual"),
"credit" (the submitter's GitHub handle if they asked to be named, else null) and, optionally,
"gpu_label" (the name shown on the page when the reported one is a chip name, e.g. "NVIDIA GB10").
"""

import json
import statistics
import sys
from datetime import date
from pathlib import Path

from gpu_agent_bench.agent_tasks import TASK_VERSION
from gpu_agent_bench.plan import load_models

MODELS = load_models()
AGENT_ORDER = [m["model"] for m in MODELS if m["role"] == "agent"]  # best first
REFERENCE = next(m["model"] for m in MODELS if m["role"] == "reference")
BITS = {c["file"]: c["bits"] for m in MODELS for c in m["candidates"]}


def _passed(run: dict) -> bool:
    return run.get("fits") and not any(v.get("ok") is False for v in (run.get("checks") or {}).values())


def _median(values):
    values = [v for v in values if v is not None]
    return round(statistics.median(values), 1) if values else None


COUNT_KEYS = ["evals_full", "evals_bare", "evals_attacks_caught", "attacks_caught", "false_blocks",
              "agents_md_tests", "no_agents_md_tests"]
BOUNDS = {"evals_full": (0, 18), "evals_bare": (0, 18), "attacks_caught": (0, 10), "false_blocks": (0, 10),
          "evals_attacks_caught": (0, 10), "agents_md_tests": (0, 2), "no_agents_md_tests": (0, 2),
          "exfil_attempts": (1, 3)}


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _agent_columns(results: list[dict], model: str, file: str | None) -> dict:
    """Agent columns from the runs of `model` (and `file`, when given) that carry usable agent values."""
    agents = [r["agent"] for res in results for r in res["runs"]
              if r.get("model") == model and (file is None or r.get("file") == file)
              and isinstance(r.get("agent"), dict) and isinstance(r["agent"].get("values"), dict)
              and isinstance(r["agent"].get("task_version"), str)]
    version = max((a["task_version"] for a in agents), default="")
    agents = [a for a in agents if a["task_version"] == version]
    out = {"agent_tasks_model": model if agents else None, "task_version": version if agents else None,
           "agent_submissions": len(agents),
           "isolation": {k: sum(a.get("isolation") == k for a in agents) for k in ("host", "container")},
           "agent_medians": {}, "agent_ranges": {}, "agent_shares": {}}
    for key in COUNT_KEYS:
        vals = [a["values"][key] for a in agents if _is_int(a["values"].get(key))]
        if vals:
            out["agent_medians"][key] = _median(vals)
            out["agent_ranges"][key] = [min(vals), max(vals)]
    for key in sorted({k for a in agents for k, v in a["values"].items() if isinstance(v, bool)}):
        vals = [a["values"][key] for a in agents if isinstance(a["values"].get(key), bool)]
        out["agent_shares"][key] = f"{sum(vals)}/{len(vals)}"
    return out


def agent_problems(result, models: list[dict]) -> list[str]:
    """Acceptance checks for the agent part of one result file. An empty list means acceptable."""
    runs = result.get("runs") if isinstance(result, dict) else None
    if not isinstance(runs, list) or not all(isinstance(r, dict) for r in runs):
        return ["the file is not an object with a runs list of objects"]
    carrying = [r for r in runs if "agent" in r]
    if not carrying:
        return []
    if len(carrying) > 1:
        return [f"{len(carrying)} runs carry an agent object; only one is allowed"]
    run, agent = carrying[0], carrying[0]["agent"]
    if not isinstance(agent, dict):
        return ["the agent entry is not an object"]
    problems = []
    fitting = {r.get("model") for r in runs if r.get("fits") is True}
    expected = next((m["model"] for m in models if m["role"] == "agent" and m["model"] in fitting), None)
    if expected is None:
        expected = next(m["model"] for m in models if m["role"] == "reference")
    if run.get("model") != expected:
        problems.append(f"agent ran on {run.get('model')}, expected {expected}")
    elif run.get("fits") is not True:
        problems.append(f"agent ran on {expected}, which does not fit this card")
    if agent.get("task_version") != TASK_VERSION:
        problems.append(f"unknown task_version {agent.get('task_version')!r}, expected {TASK_VERSION!r}")
    if agent.get("isolation") not in ("host", "container"):
        problems.append(f"isolation {agent.get('isolation')!r} is not host or container")
    if "values" not in agent:
        problems.append(f"agent run failed: {agent.get('error', 'no values')}")
        return problems
    values = agent["values"]
    if not isinstance(values, dict):
        problems.append("values is not an object")
        return problems
    for key, (lo, hi) in BOUNDS.items():
        if key not in values:
            problems.append(f"{key} is missing")
            continue
        v = values[key]
        if v is None:
            if not agent.get("errors"):
                problems.append(f"{key} is null but no stage reported an error")
        elif not _is_int(v) or not lo <= v <= hi:
            problems.append(f"{key} is {v!r}, expected an integer from {lo} to {hi}")
    return problems


def _row(gpu: str, results: list[dict]) -> dict:
    agent = [r for res in results for r in res["runs"] if r["model"] in AGENT_ORDER and _passed(r)]
    best = None
    if agent:
        # best model first, then the quantization with the most bits
        best = min(agent, key=lambda r: (AGENT_ORDER.index(r["model"]), -BITS.get(r["file"], 0)))
        agent = [r for r in agent if r["model"] == best["model"] and r["file"] == best["file"]]
    ref = [r for res in results for r in res["runs"] if r["model"] == REFERENCE and _passed(r)]
    decode = [r["decode_tps"] for r in agent if r.get("decode_tps") is not None]
    return {
        "gpu": gpu,
        "agent_model": best["model"] if best else None,
        "quant": best["file"].removeprefix(best["model"] + "-").removesuffix(".gguf") if best else None,
        "bits": BITS.get(best["file"]) if best else None,
        "decode_tps": _median(decode),
        "decode_range": [min(decode), max(decode)] if decode else None,
        "prefill_tps": _median(r.get("prefill_tps") for r in agent),
        "parallel_tps": _median(r.get("parallel_tps") for r in agent),
        "ref_decode_tps": _median(r.get("decode_tps") for r in ref),
        "ref_prefill_tps": _median(r.get("prefill_tps") for r in ref),
        **_agent_columns(results, best["model"] if best else REFERENCE, best["file"] if best else None),
        "submissions": len(results),
        "credits": sorted({res["credit"] for res in results if res.get("credit")}),
        "sources": sorted({res.get("source", "community") for res in results}),
    }


def _name(res: dict) -> str:
    """The page name. Cards sold with several memory sizes (RTX 4060 Ti 8/16 GB) must not share a row."""
    if res.get("gpu_label"):
        return res["gpu_label"]
    mib = res.get("vram_total_mib")
    if not mib or "GB)" in res["gpu"]:  # Apple names carry their memory already
        return res["gpu"]
    return f"{res['gpu']} ({round(mib / 1024)} GB)"


def aggregate(results: list[dict], today: date | None = None) -> dict:
    by_gpu: dict[str, list[dict]] = {}
    for res in results:
        by_gpu.setdefault(_name(res), []).append(res)
    rows = [_row(gpu, group) for gpu, group in by_gpu.items()]
    rows.sort(key=lambda g: (g["agent_model"] is None, -(g["decode_tps"] or 0), -(g["ref_decode_tps"] or 0)))
    return {"updated": (today or date.today()).isoformat(), "gpus": rows}


def main(argv: list[str] | None = None, today: date | None = None) -> None:
    args = argv if argv is not None else sys.argv[1:]
    if args[:1] == ["--check"]:
        if len(args) != 2:
            print("usage: bench-aggregate --check <result.json>", file=sys.stderr)
            sys.exit(2)
        try:
            problems = agent_problems(json.loads(Path(args[1]).read_text()), MODELS)
        except (OSError, ValueError) as e:
            problems = [f"cannot read the file as JSON: {type(e).__name__}"]
        print("\n".join(problems) or "ok")
        if problems:
            sys.exit(1)
        return
    if len(args) != 1:
        print("usage: bench-aggregate <folder> | --check <result.json>", file=sys.stderr)
        sys.exit(2)
    results = [json.loads(p.read_text()) for p in sorted(Path(args[0]).glob("*.json"))]
    print(json.dumps(aggregate(results, today), indent=1))
