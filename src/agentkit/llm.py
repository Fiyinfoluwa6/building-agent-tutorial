"""One OpenAI-compatible client for every backend (Ollama, vLLM, llama.cpp, hosted open-weight APIs)."""
import os
from openai import OpenAI

DEFAULT_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b-instruct")


def make_client() -> OpenAI:
    """Ollama by default. For vLLM set LLM_BASE_URL=http://localhost:8000/v1 and LLM_MODEL=Qwen/Qwen2.5-7B-Instruct."""
    return OpenAI(
        base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
        api_key=os.getenv("LLM_API_KEY", "not-needed-locally"),
        timeout=float(os.getenv("LLM_TIMEOUT", "120")),
    )
