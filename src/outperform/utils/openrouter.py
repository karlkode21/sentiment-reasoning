"""Shared OpenRouter client factory.

OpenRouter exposes an OpenAI-compatible API at https://openrouter.ai/api/v1,
so we use the official `openai` SDK with a custom base_url. One API key
(`OPENROUTER_API_KEY`) authorizes access to both the Llama-3.1-405B teacher
and the Claude Opus judge via a single account.

Model slugs below are OpenRouter IDs. Verify current availability at
https://openrouter.ai/models before running any expensive job.
"""
from __future__ import annotations
import os
from dotenv import load_dotenv

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Default model slugs on OpenRouter. Override via env or constructor args.
DEFAULT_TEACHER_MODEL = os.environ.get(
    "OPENROUTER_TEACHER_MODEL",
    "meta-llama/llama-3.1-405b-instruct",
)
DEFAULT_JUDGE_MODEL = os.environ.get(
    "OPENROUTER_JUDGE_MODEL",
    "anthropic/claude-opus-4.1",
)


def make_client():
    """Return an OpenAI-compatible client configured for OpenRouter."""
    load_dotenv()
    from openai import OpenAI
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Add it to .env or your shell environment."
        )
    # Optional but recommended by OpenRouter: set HTTP-Referer / X-Title headers
    # so usage shows up under a named app in your OpenRouter dashboard.
    default_headers = {
        "HTTP-Referer": os.environ.get("OPENROUTER_APP_URL", "https://github.com/outperform"),
        "X-Title": os.environ.get("OPENROUTER_APP_NAME", "SCoRD-CEGR"),
    }
    return OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=api_key,
        default_headers=default_headers,
    )
