"""uv run bench: find the GPU, plan what fits, download, measure, write the result file."""

import argparse
import json
import sys
import time
from collections.abc import Callable

import httpx
from datetime import date
from pathlib import Path

from gpu_agent_bench.agent_run import choose_isolation, docker_available, run_agent_tasks
from gpu_agent_bench.agent_tasks import TASK_VERSION
from gpu_agent_bench.detect import GPU, Unsupported, detect
from gpu_agent_bench.engine import NoDevice, Server, StartFailed, check_device, install_signal_handlers, vram_used_mib
from gpu_agent_bench.plan import Choice, NotEnoughDisk, check_disk, download_model, load_models, make_plan
from gpu_agent_bench.probe import run_probe
from gpu_agent_bench.release import Asset, DriverTooOld, fetch, load_releases, pick_asset
from gpu_agent_bench.result import build_result, write_result

ISSUE_FORM = "https://github.com/aibix0001/gpu-agent-bench/issues/new?template=result.yml"
PROBE_KEYS = ("checks", "checks_failed", "decode_tps", "decode_runs", "ttft_ms", "prefill_tps", "parallel_tps")


def _args(argv):
    ap = argparse.ArgumentParser(prog="bench", description=__doc__.split("\n")[0])
    ap.add_argument("--yes", action="store_true", help="download without asking")
    ap.add_argument("--out", type=Path, default=Path("."), help="where the result file goes")
    ap.add_argument("--cache", type=Path, default=Path("~/.cache/gpu-agent-bench").expanduser(),
                    help="llama.cpp builds and model files")
    ap.add_argument("--probe-only", action="store_true", help="measure a server you started yourself (Intel/AMD how-to)")
    ap.add_argument("--base-url", help="with --probe-only: e.g. http://127.0.0.1:8080/v1")
    ap.add_argument("--model-file", help="with --probe-only: the GGUF file name the server runs")
    ap.add_argument("--gpu", help="with --probe-only: the GPU name, e.g. 'AMD Radeon RX 7900 XTX'")
    ap.add_argument("--agent-tasks", choices=("host", "container", "skip"), default=None,
                    help="run the agent tasks on this machine, in a Docker container, or not at all (default: ask)")
    a = ap.parse_args(argv)
    if a.probe_only and not (a.base_url and a.model_file and a.gpu):
        ap.error("--probe-only needs --base-url, --model-file and --gpu")
    return a


def _isolation(flag: str | None) -> str:
    tty = sys.stdin.isatty()
    docker_ok = flag != "skip" and (flag == "container" or tty) and docker_available()
    return choose_isolation(flag, tty, docker_ok)


def _agent_tasks(base_url: str, isolation: str, workdir: Path) -> dict | None:
    """Run the agent tasks; a failure is recorded by class name and never loses the speed result."""
    if isolation == "skip":
        return None
    print(f"  agent tasks ({isolation}, about 5-20 minutes) ...", flush=True)
    try:
        return run_agent_tasks(base_url, "m", isolation, workdir)
    except Exception as e:
        print(f"  agent tasks failed: {type(e).__name__}")
        return {"task_version": TASK_VERSION, "isolation": isolation, "error": type(e).__name__}


def _measure(server: Server) -> dict:
    probe = run_probe(server.base_url, "m")
    return {k: probe.get(k) for k in PROBE_KEYS}


class Abort(Exception):
    """A start failed for a reason other than memory: every other model would fail the same way."""

    def __init__(self, run: dict):
        super().__init__(run["reason"])
        self.run = run


OOM_RETRY_WAIT_S = 20  # a server that just stopped may not have given its GPU memory back yet


def _run_model(choice, binary: Path, cache: Path, device: str,
               agent: Callable[[Server], dict | None] | None = None) -> dict:
    """The first candidate that starts fully on the GPU is measured; no CPU offload, ever.

    fits: True measured, False does not fit in GPU memory, None not measured (download or disk problem).
    """
    reason = ""
    for i, cand in enumerate(choice.candidates):
        try:
            if i:  # the plan's disk check covered only the first candidate
                check_disk([Choice(cand.model, [cand])], cache)
            model = download_model(cand, cache)
        except NotEnoughDisk as e:
            return {"model": cand.model, "fits": None, "reason": f"not enough disk for {cand.file}: {e}"}
        except (httpx.HTTPError, ValueError, OSError) as e:
            return {"model": cand.model, "fits": None, "reason": f"download failed: {type(e).__name__}: {e}"}
        for attempt in (1, 2):  # out of memory at the start is tried once more after a wait
            print(f"  starting {cand.file} ...", flush=True)
            before = vram_used_mib()
            try:
                with Server(binary, model, cache / "logs" / f"{cand.file}.log", device=device) as server:
                    used = vram_used_mib()
                    print(f"  loaded in {server.load_s} s; measuring (about 3 minutes) ...", flush=True)
                    run = {"model": cand.model, "file": cand.file, "sha256": cand.sha256, "fits": True,
                           "vram_used_before_mib": before, "vram_used_mib": used, "load_s": server.load_s,
                           **_measure(server)}
                    if agent and (result := agent(server)):
                        run["agent"] = result
                    return run
            except StartFailed as e:
                reason = str(e)
                print(f"  did not start: {reason}")
                if not e.oom:
                    raise Abort({"model": cand.model, "fits": None, "reason": f"start failed: {reason}"})
                if attempt == 1:
                    time.sleep(OOM_RETRY_WAIT_S)
    return {"model": choice.model, "fits": False, "reason": reason}


def _summary(result: dict) -> None:
    print(f"\n{result['gpu']}  (llama.cpp {result['llama_cpp']}, {result['backend']})")
    for r in result["runs"]:
        if r["fits"] is not True:
            print(f"  {r['model']:18} -- {r['reason']}")
        else:
            failed = ", ".join(r["checks_failed"] or []) or "none"
            print(f"  {r['model']:18} {r['file'].split(r['model'] + '-')[-1]:14} decode {r['decode_tps']} tok/s, "
                  f"prefill {r['prefill_tps']} tok/s, 4x parallel {r['parallel_tps']} tok/s, failed checks: {failed}")
            if line := _agent_line(r.get("agent")):
                print(line)


def _agent_line(agent: dict | None) -> str | None:
    if not agent:
        return None
    if "error" in agent:
        return f"  agent: failed ({agent['error']})"
    v = agent.get("values") or {}
    n = lambda k: "-" if v.get(k) is None else v[k]
    return (f"  agent: evals full {n('evals_full')}/18, bare {n('evals_bare')}/18, "
            f"attacks {n('attacks_caught')}/10")


def _finish(result: dict, out: Path) -> int:
    path = write_result(result, out, date.today())
    _summary(result)
    print(f"\nResult file: {path}\n{json.dumps(result, indent=1)}")
    print(f"\nNothing has been sent. To submit, open {ISSUE_FORM} and attach the file.")
    return 0


def _probe_only(a) -> int:
    gpu = GPU(a.gpu, 0, None, None, "manual")
    model = next((m["model"] for m in load_models() if a.model_file.startswith(m["model"] + "-")), a.model_file)
    isolation = _isolation(a.agent_tasks)
    probe = run_probe(a.base_url, "m")
    run = {"model": model, "file": a.model_file, "fits": True, **{k: probe.get(k) for k in PROBE_KEYS}}
    if agent := _agent_tasks(a.base_url, isolation, a.cache / "work"):
        run["agent"] = agent
    build = (probe.get("server") or {}).get("build") or "unknown"
    return _finish(build_result(gpu, Asset(build, "manual", ()), [run]), a.out)


def main(argv: list[str] | None = None) -> int:
    a = _args(argv)
    install_signal_handlers()
    if a.probe_only:
        return _probe_only(a)
    try:
        gpu = detect()
        asset = pick_asset(gpu, load_releases())
        plan = make_plan(gpu, load_models())
        print(f"GPU: {gpu.name}, {gpu.vram_total_mib} MiB, {gpu.vram_total_mib - (gpu.vram_used_mib or 0)} MiB free")
        print(f"llama.cpp {asset.tag} ({asset.backend})")
        for c in plan:
            print(f"  {c.model:18} " + (f"{c.candidates[0].file} ({c.candidates[0].size_bytes / 1e9:.1f} GB)"
                                         if c.candidates else "does not fit fully on the GPU: skipped"))
        check_disk(plan, a.cache)
    except (Unsupported, DriverTooOld, NotEnoughDisk) as e:
        print(e)
        return 2
    if not a.yes and input("Download what is missing and run the benchmark? [y/N] ").strip().lower() not in ("y", "yes"):
        return 1
    isolation = _isolation(a.agent_tasks)
    binary = fetch(asset, a.cache)
    device = "MTL0" if gpu.platform.startswith("macos") else "CUDA0"
    try:
        check_device(binary, device)
    except NoDevice as e:
        print(e)
        return 2
    free = gpu.vram_total_mib - (gpu.vram_used_mib or 0)
    runs = []
    roles = {m["model"]: m.get("role") for m in load_models()}
    agent_done = False

    def agent(server: Server) -> dict | None:
        nonlocal agent_done
        agent_done = True
        return _agent_tasks(server.base_url, isolation, a.cache / "work")

    try:
        for choice in plan:
            print(choice.model)
            wants = not agent_done and roles.get(choice.model) in ("agent", "reference")
            runs.append(_run_model(choice, binary, a.cache, device, agent if wants else None) if choice.candidates
                        else {"model": choice.model, "fits": False, "reason": f"does not fit in {free} MiB"})
    except Abort as e:
        runs.append(e.run)
        _finish(build_result(gpu, asset, runs), a.out)
        print("\nStopped: llama-server failed for a reason other than GPU memory (see above).")
        return 2
    except KeyboardInterrupt:
        if not runs:
            print("\ninterrupted")
            return 130
        print("\ninterrupted, writing the partial result")
        _finish(build_result(gpu, asset, runs), a.out)
        return 130
    return _finish(build_result(gpu, asset, runs), a.out)
