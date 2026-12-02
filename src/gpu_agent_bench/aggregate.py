"""Turn accepted result files (results/*.json) into the page data: one row per GPU, medians.

    uv run bench-aggregate results/ > gpu_bench.json

Fields we add to a result file when we accept it: "source" ("aibix", "community" or "manual"),
"credit" (the submitter's GitHub handle if they asked to be named, else null) and, optionally,
"gpu_label" (the name shown on the page when the reported one is a chip name, e.g. "NVIDIA GB10").
"""

import json
import statistics
import sys
from datetime import date
from pathlib import Path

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
    folder = Path((argv if argv is not None else sys.argv[1:])[0])
    results = [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]
    print(json.dumps(aggregate(results, today), indent=1))
