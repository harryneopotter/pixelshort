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
    return f"""You are analyzing {n} image(s) provided above, numbered 1 to {n}.
For EACH image, output exactly one JSON object on its own line.
Output ONLY the JSON lines — no preamble, no explanation, no markdown fences.

Required format (one line per image, in order):
{{"img": 1, "tags": ["tag1", "tag2"], "category": "nature", "description": "one sentence"}}

Rules:
- img: integer 1 to {n}, must match image order exactly
- tags: 5 to 15 lowercase descriptive tags (subjects, colors, mood, lighting, objects, setting)
- category: exactly one of: nature, portrait, architecture, food, travel, event, document, screenshot, abstract, other
- description: one factual sentence describing the main content of the image
- Every image must have an entry. Do not skip any image.
- Do not output anything except the {n} JSON lines."""
