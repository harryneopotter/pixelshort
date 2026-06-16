import httpx


class OllamaClient:
    def __init__(self, base_url: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.model = model

    def ping(self):
        r = httpx.get(f"{self.base_url}/api/tags", timeout=5)
        r.raise_for_status()

    def tag_batch(self, b64_images: list[str], prompt: str) -> dict:
        payload = {
            "model": self.model,
            "messages": [{
                "role": "user",
                "content": prompt,
                "images": b64_images,
            }],
            "stream": False,
            "options": {
                "temperature": 0.1,
            },
        }
        # No token limit — let model generate naturally. 600s timeout allows real inference.
        r = httpx.post(f"{self.base_url}/api/chat", json=payload, timeout=600)
        r.raise_for_status()
        return r.json()

    def extract_text(self, response: dict) -> str:
        return response["message"]["content"]
