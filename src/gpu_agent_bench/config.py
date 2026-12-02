"""Endpoint settings and the thinking switch (copied from harness/config.py, without .env loading)."""

from dataclasses import dataclass

THINKING_CONTROLS = ("chat_template_kwargs", "reasoning_effort", "enable_thinking", "none")


@dataclass(frozen=True)
class Settings:
    base_url: str
    api_key: str
    model: str
    thinking: bool = True  # the model's thinking mode; can be overridden per call
    thinking_control: str = "chat_template_kwargs"  # how the engine switches thinking


def thinking_params(control: str, enable: bool) -> dict:
    """The extra request-body fields with which the chosen engine switches thinking."""
    if control == "chat_template_kwargs":  # llama.cpp, vLLM, SGLang: a chat-template option
        return {"chat_template_kwargs": {"enable_thinking": enable}}
    if control == "reasoning_effort":  # Ollama and others: an OpenAI API field; without it the model's default applies
        return {} if enable else {"reasoning_effort": "none"}
    if control == "enable_thinking":  # Unsloth: the same switch as its own body field
        return {"enable_thinking": enable}
    return {}  # "none": the engine has no switch
