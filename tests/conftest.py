import copy
import os
import sys
from types import SimpleNamespace
from pathlib import Path

import pytest
from openai.types.chat import ChatCompletion

FAKE_SERVER = '''#!{python}
"""Stands in for llama-server: serves /v1/models on --port, or fails like an out-of-memory start."""
import http.server, json, sys
args = sys.argv[1:]
if {fail}:
    print("ggml_backend_cuda_buffer_type_alloc_buffer: allocating 21000 MiB on device 0: cudaMalloc failed: out of memory")
    print("llama_model_load: error loading model: failed to allocate CUDA0 buffer", flush=True)
    sys.exit(1)
port = int(args[args.index("--port") + 1])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({{"data": [{{"id": "m"}}]}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


def _write(tmp_path: Path, name: str, fail: bool) -> Path:
    p = tmp_path / name
    p.write_text(FAKE_SERVER.format(python=sys.executable, fail=fail))
    p.chmod(0o755)
    return p


@pytest.fixture
def fake_server(tmp_path):
    return _write(tmp_path, "llama-server", False)


@pytest.fixture
def fake_failing_server(tmp_path):
    return _write(tmp_path, "llama-server-oom", True)


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:  # a zombie still answers kill(0); it holds no memory
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split()[2] != "Z"
    except FileNotFoundError:
        return True


# --- copied from the harness tests: a fake OpenAI client that replays canned responses ---

def completion(content=None, tool_calls=None, reasoning=None, finish_reason=None):
    """Build a ChatCompletion like the proxy returns. tool_calls: [(id, name, args_json)]."""
    msg = {"role": "assistant", "content": content}
    if reasoning is not None:
        msg["reasoning_content"] = reasoning
    if tool_calls:
        msg["tool_calls"] = [
            {"id": i, "type": "function", "function": {"name": n, "arguments": a}}
            for i, n, a in tool_calls
        ]
    return ChatCompletion.model_validate({
        "id": "fake", "object": "chat.completion", "created": 0, "model": "fake",
        "choices": [{"index": 0, "message": msg,
                     "finish_reason": finish_reason or ("tool_calls" if tool_calls else "stop")}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    })


class FakeClient:
    """Mimics client.chat.completions.create; records every request's kwargs."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))  # the loop mutates messages afterwards
        return self.responses.pop(0)


@pytest.fixture
def settings():
    from gpu_agent_bench.config import Settings
    return Settings(base_url="http://fake/v1", api_key="k", model="fake")
