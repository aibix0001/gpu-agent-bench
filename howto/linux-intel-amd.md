# Intel and AMD GPUs on Linux

The kit does not start llama.cpp for you on Intel or AMD GPUs. You start the server by hand
with the same flags, and the kit measures it. Results are marked "manual" on the page.

## 1. Get the llama.cpp build

Use the same release as the kit, llama.cpp v1.1.0 (build b12774), from
<https://github.com/ggml-org/llama.cpp/releases/tag/b12774>:

| GPU | Archive |
|---|---|
| AMD (ROCm 10) | `llama-b12774-bin-ubuntu-rocm-10.0-x64.tar.gz` |
| AMD or Intel (Vulkan) | `llama-b12774-bin-ubuntu-vulkan-x64.tar.gz` |
| Intel Arc (SYCL) | `llama-b12774-bin-ubuntu-sycl-fp16-x64.tar.gz` |

Unpack it and check that `./llama-server --list-devices` shows your GPU.

## 2. Get a model

Pick the first file that fits in your GPU memory, from the table in `models.json`
(`need_mib` is the memory in use after loading). For example, with 24 GB:

```bash
uvx --from huggingface_hub hf download unsloth/Qwen3.6-35B-A3B-GGUF Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --local-dir models
```

## 3. Start the server with the fixed flags

```bash
./llama-server -m models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --alias m --host 127.0.0.1 --port 8080 \
  -c 32768 -fa on -ctk q8_0 -ctv q8_0 --jinja -ngl all --fit off
```

If it does not start because memory is short, take the next smaller file. Do not move layers or
experts to the CPU (`--n-cpu-moe`, `-ot`, a lower `-ngl`): those runs are not comparable.

## 4. Measure

```bash
uv run bench --probe-only --base-url http://127.0.0.1:8080/v1 \
  --model-file Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --gpu "AMD Radeon RX 7900 XTX" \
  --agent-tasks host
```

`--agent-tasks host` also runs the ten agent tasks against the server you point at, and
`--agent-tasks container` runs them in Docker (Linux only). Giving the flag means you accept the
risks: the model's shell commands run as you in `host` mode. Read "Agent tasks" and "Safety" in the
README first. Without the flag the kit asks, and without a terminal it skips them.

Repeat steps 3 and 4 for each model that fits, then send the result files as described in the
README. Please mention the backend (ROCm, Vulkan or SYCL) in the notes.
