from .ollama   import OllamaClient
from .vllm     import VLLMClient
from .llamacpp import LlamaCppClient

_DEFAULTS = {
    "ollama":   "http://localhost:11434",
    "vllm":     "http://localhost:8000",
    "llamacpp": "http://localhost:8080",
}


def get_client(runtime: str, model: str, base_url: str = None):
    if runtime not in _DEFAULTS:
        raise ValueError(f"Unknown runtime: {runtime!r}")
    url = base_url or _DEFAULTS[runtime]
    if runtime == "ollama":
        return OllamaClient(url, model)
    elif runtime == "vllm":
        return VLLMClient(url, model)
    elif runtime == "llamacpp":
        return LlamaCppClient(url, model)
