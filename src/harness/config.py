"""Connection settings for the model endpoint, read from the environment or from .env."""

import os
from dataclasses import dataclass

from dotenv import find_dotenv, load_dotenv

THINKING_CONTROLS = ("chat_template_kwargs", "reasoning_effort", "enable_thinking", "none")


@dataclass(frozen=True)
class Settings:
    base_url: str
    api_key: str
    model: str
    thinking: bool = True  # thinking mode of the model; can be overridden per call
    thinking_control: str = "chat_template_kwargs"  # how the engine switches thinking


def thinking_params(control: str, enable: bool) -> dict:
    """The extra fields in the request body with which the chosen engine switches thinking."""
    if control == "chat_template_kwargs":  # llama.cpp, vLLM, SGLang: chat template option
        return {"chat_template_kwargs": {"enable_thinking": enable}}
    if control == "reasoning_effort":  # Ollama and others: OpenAI API field; without the field the model default applies
        return {} if enable else {"reasoning_effort": "none"}
    if control == "enable_thinking":  # Unsloth: the same switch as its own field in the body
        return {"enable_thinking": enable}
    return {}  # "none": the engine has no switch


def load_settings() -> Settings:
    """Read settings from environment variables; first load the nearest .env above the CWD."""
    path = find_dotenv(usecwd=True)
    if path:
        load_dotenv(path)
    missing = [name for name in ("OPENAI_BASE_URL", "HARNESS_MODEL") if not os.environ.get(name)]
    if missing:
        raise RuntimeError(f"{', '.join(missing)} not set: copy .env.example to .env and pick an engine "
                           "(see notebooks/inference/09-select-and-check.ipynb)")
    control = os.environ.get("HARNESS_THINKING", "chat_template_kwargs")
    if control not in THINKING_CONTROLS:
        raise RuntimeError(f"HARNESS_THINKING={control!r} is not one of {', '.join(THINKING_CONTROLS)}")
    return Settings(
        base_url=os.environ["OPENAI_BASE_URL"].rstrip("/"),
        api_key=os.environ.get("OPENAI_API_KEY") or "local",  # local engines mostly do not check the key
        model=os.environ["HARNESS_MODEL"],
        thinking_control=control,
    )
