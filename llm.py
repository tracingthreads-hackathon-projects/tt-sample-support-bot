"""Where the LLM calls go: OpenAI with OPENAI_API_KEY, or a local stand-in (stub_openai.py) when SAMPLE_OFFLINE=1."""

import os

MODEL = "gpt-4o-mini"


def settings() -> dict:
    if os.environ.get("SAMPLE_OFFLINE") == "1" or not os.environ.get("OPENAI_API_KEY"):
        from stub_openai import serve

        return {"api_key": "sk-offline-stub", "base_url": serve(), "model": MODEL}
    return {"api_key": os.environ["OPENAI_API_KEY"], "base_url": None, "model": MODEL}
