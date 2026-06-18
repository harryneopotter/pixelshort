_PROMPTS = {}


def register(version: str):
    def decorator(fn):
        _PROMPTS[version] = fn
        return fn
    return decorator


def get_prompt(version: str, n_images: int) -> str:
    if version not in _PROMPTS:
        raise ValueError(f"Unknown prompt version: {version!r}. Available: {list(_PROMPTS)}")
    return _PROMPTS[version](n_images)


@register("v1")
def _v1(n: int) -> str:
    image_instructions = "\n".join([
        f"IMAGE {i+1}: Output one JSON line for image {i+1}"
        for i in range(n)
    ])
    return f"""You are analyzing {n} images provided above, in order.

{image_instructions}

For each image, output exactly one JSON line in this format:
{{"img": 1, "tags": ["tag1", "tag2", ...], "category": "nature", "description": "sentence"}}

Rules:
- img: integer matching image number (1 to {n})
- tags: 5-15 descriptive lowercase tags (subjects, colors, lighting, mood, objects, setting)
- category: one of: nature, portrait, architecture, food, travel, event, document, screenshot, abstract, other
- description: one factual sentence about the image content
- CRITICAL: Every image MUST have exactly one JSON line. img values 1 to {n}.
- Output ONLY the {n} JSON lines. No preamble, explanation, or markdown."""
