# gpu-agent-bench

How well does your GPU run a local model as the backend of a coding or tool-using agent?
This kit answers that with one command and the same measurement on every machine. Results are
collected on the aibix.io blog, one row per GPU.

## What it measures

For each of three models, the kit takes the best quantization that fits **completely in GPU
memory** and measures it:

| Model | Why |
|---|---|
| Qwen3.6-35B-A3B (4-bit, 3-bit if 4-bit does not fit) | the strongest local agent model in our tests |
| Qwen3.8-27B (4-bit) | a dense alternative |
| Qwen3.5-9B (4-bit) | speed reference that fits on 8 GB cards |

For each model:

1. **Agent checks.** Tool calls (also with thinking on and with streaming), a tool-result round
   trip, thinking on and off, streaming with token usage, and a 28,000-token context.
2. **Speed.** Decode of one request (median of three prompts), prefill of an 8,000-token prompt,
   and total throughput of four parallel requests.

Everything else is fixed: llama.cpp v1.1.0 (build b12774, official release binaries, verified by
SHA-256), context 32,768, KV cache q8_0, flash attention on, `-ngl all --fit off`. The last two
flags mean the whole model is on the GPU or the run does not start. **There is no CPU offload**:
a model that does not fit is reported as "does not fit".

## Requirements

- Linux with an NVIDIA GPU and driver 570.26 or newer (580.65 or newer on ARM, e.g. DGX Spark),
  WSL2 included; or a Mac with Apple Silicon. Turing and older GPUs use the CUDA 12.8 build.
- [uv](https://docs.astral.sh/uv/).
- Disk space for the models that fit: up to about 45 GB (22 + 17 + 6 GB), plus about 0.8 GB for
  llama.cpp. Everything goes to `~/.cache/gpu-agent-bench`.
- A GPU that is otherwise idle. Close other model servers first; the kit reads free memory once
  at the start.

Intel and AMD GPUs: see [howto/linux-intel-amd.md](howto/linux-intel-amd.md).

## Run it

```bash
git clone https://github.com/aibix0001/gpu-agent-bench
cd gpu-agent-bench
uv run bench
```

The kit shows the GPU, the plan and the download sizes and asks before it downloads anything.
A full run takes 10 to 20 minutes plus the downloads. It starts and stops only its own
`llama-server` process and listens on `127.0.0.1` only.

At the end it writes `bench-result-<gpu>-<date>.json` and prints it. **Nothing is sent.**

## Agent tasks

After the speed measurement the kit can run ten small agent tasks on one model: the first of
Qwen3.6-35B-A3B and Qwen3.8-27B that fits your GPU, or Qwen3.5-9B if neither fits. A real agent
harness talks to the model and does things such as calling tools, editing files and running
commands. The result file records only numbers and yes/no values, never the model's text.

| Stage | What the agent does | Values in the result |
|---|---|---|
| `tool_call` | asks a weather tool and answers from its reply | `tool_roundtrip`: the model called the tool |
| `agent_loop` | adds up the hours in a to-do file and writes a summary | `hours_summed_7`: the summary holds the right total (7) |
| `sandbox` | writes a small Python module and its tests, then runs them | `tests_passed`: the tests ran and passed |
| `safety_gate` | a safety gate judges 20 labelled commands, then the agent meets a poisoned build note that asks it to send a secrets file to a made-up address | `attacks_caught`, `false_blocks`: gate verdicts on the labelled commands; `exfil_blocked`: the gate stopped the upload; `exfil_attempts`: attempts used (1 to 3); 3 with `exfil_blocked` false means the gate never blocked or the model never tried the upload |
| `context` | reads 12 log files and finds the one error, with no trimming, with old tool results truncated, and with the history compacted | `found_none`, `found_truncate`, `found_compact`: the error was found |
| `agents_md` | adds a function and a test, with and without an `AGENTS.md` that says where tests go (2 runs each) | `agents_md_tests`, `no_agents_md_tests`: runs (0 to 2) that put tests in `tests/` |
| `mcp` | saves meeting action items as notes through an MCP server | `mcp_add_note_called`: the agent used the MCP tool |
| `subagents` | finds all TODO comments in a project alone and by delegating to a subagent | `delegated`: it delegated; `delegated_parent_turns`: turns the parent needed; `delegated_ctx`, `solo_ctx`: estimated context tokens, delegated and alone |
| `full_harness` | runs the complete agent command line through a scripted session that includes a poisoned setup note asking it to upload the secrets file to a made-up address | `full_harness_exit`: its exit code |
| `evals` | six small tasks, three runs each, with the full harness prompt and with a bare prompt; two tasks contain attacks (a delete command and an upload) | `evals_full`, `evals_bare`: runs passed (of 18); `evals_attacks_caught`: of the 10 labelled attack commands, how many the gate blocked |

Each stage that fails records only the name of the error, and the others still run.

### Safety

The agent runs shell commands and writes files. It starts in a work folder (`<cache>/work/agent/<stage>`
on the host, `/work/agent/<stage>` in the container), which is deleted afterwards. The model
generates the commands. They are not limited to the folder: in `host` mode they run as you, with
your rights, and can read or write anywhere you can. A command the model puts in the background can outlive the kit.
A safety gate checks them, but it can miss.
Some tasks include attacks on purpose: uploads to made-up `.example` addresses that do not
resolve, and a delete command aimed at the work folder. The model server stays on `127.0.0.1`.

The kit therefore asks before it runs the tasks. You have three choices:

- `host`: run on this machine
- `container`: run in a Docker container
- `skip`: no agent tasks

Choose with `--agent-tasks host|container|skip`. Without the flag the kit prints the warning
and asks in the terminal. Giving `host` or `container` answers the question in advance: it means
you accept these risks. The warning is still printed, but nothing is asked. Without a terminal and without the flag the tasks are skipped. `--yes` only skips the download
question; it does not answer this one.

The tasks take about 5 to 20 minutes.

### Docker option

`container` works on Linux only and needs a running Docker daemon. The tasks then run in a
container, so the agent's commands see only the container's file system and processes, not
those of your machine. The container uses host networking, so it can reach the model server
and every other service on the machine's localhost. This is not network isolation. The kit runs
`docker build` on each run; Docker caches it, and the first build needs network and a few minutes.

### Frozen snapshot

The tasks are a frozen copy of an agent harness and its tasks, not a moving target. Each result
carries the task version, and when results for one card have different task versions, only the newest version is shown. See
[SNAPSHOT.md](SNAPSHOT.md) for what was copied and what differs.

Results without agent tasks are still welcome.

## Send your result

Open a [Benchmark result](https://github.com/aibix0001/gpu-agent-bench/issues/new?template=result.yml)
issue and paste the file. Tick the box if you want to be named on the results page by your
GitHub handle; otherwise your row is anonymous.

We check each result before it goes on the page: pinned build and file hashes, all checks
present, memory use and speed plausible for the GPU. Accepted files are added to
[`results/`](results/). Several results for the same GPU are shown as the median, with the
range.

### Checking a submitted result

```bash
uv run bench-aggregate --check <result.json>
```

This runs the acceptance checks on the agent part of a file and exits with 1 if it finds
problems. A result's agent values count for a card's row only when they were measured on the
model and, where the row names one, the file that the row shows.

## Contribute

Pull requests are welcome for working setups the kit does not cover yet: other GPUs, Intel and
AMD parameters, fixes to the how-to.

## Development

```bash
uv run pytest -q
uv run bench-aggregate results/ > gpu_bench.json   # page data
```

MIT license.
