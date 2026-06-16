from openai import OpenAI


class VLLMClient:
    def __init__(self, base_url: str, model: str):
        self.client = OpenAI(base_url=f"{base_url}/v1", api_key="unused")
        self.model = model

    def ping(self):
        self.client.models.list()

    def tag_batch(self, b64_images: list[str], prompt: str):
        content = []
        for b64 in b64_images:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            })
        content.append({"type": "text", "text": prompt})

        return self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": content}],
            temperature=0.1,
        )  # No token limit — let model generate naturally

    def extract_text(self, response) -> str:
        return response.choices[0].message.content
