from .vllm import VLLMClient


class LlamaCppClient(VLLMClient):
    pass  # same OpenAI-compat API, default port is 8080
