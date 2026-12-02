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

## Send your result

Open a [Benchmark result](https://github.com/aibix0001/gpu-agent-bench/issues/new?template=result.yml)
issue and paste the file. Tick the box if you want to be named on the results page by your
GitHub handle; otherwise your row is anonymous.

We check each result before it goes on the page: pinned build and file hashes, all checks
present, memory use and speed plausible for the GPU. Accepted files are added to
[`results/`](results/). Several results for the same GPU are shown as the median, with the
range.

## Contribute

Pull requests are welcome for working setups the kit does not cover yet: other GPUs, Intel and
AMD parameters, fixes to the how-to.

## Development

```bash
uv run pytest -q
uv run bench-aggregate results/ > gpu_bench.json   # page data
```

MIT license.
