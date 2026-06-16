# PixelSort Benchmark Pipeline — Agent Guide

## What This Project Is

A CLI benchmarking harness for testing VLM image tagging across runtimes (Ollama, vLLM, llama.cpp) and Gemma 4 model variants. **Not a product.** No UI, no thumbnails, no folder organization, no FTS5, no HEIC/RAW, no async prefetch, no CLIP embeddings. The only goal is answering four feasibility questions before any product decisions are made.

**Hardware target:** RTX 4060 Ti 16GB  
**Primary model:** Gemma 4 12B / E4B variants  
**Input formats:** JPG, PNG, WEBP, BMP, TIFF

---

## Four Questions This Must Answer

1. **Tag quality at Q4** — Does Gemma 4 12B Q4 produce coherent, useful tags?
2. **JSON reliability** — Does the model reliably produce parseable structured output for batch inputs?
3. **Real throughput** — What is actual images/sec on the 4060 Ti at batch sizes 1, 4, 8?
4. **Multi-image coherence** — When 8 images are sent in one prompt, does the model correctly index all 8 responses?

---

## Project Structure

```
pixelsort-bench/
├── benchmark.py          # single entrypoint — CLI arg parsing + orchestration
├── config.yaml           # optional: save/load named run configs
├── requirements.txt
├── results.db            # auto-created on first run
├── report.py             # query results.db, print comparison tables
│
├── pipeline/
│   ├── __init__.py
│   ├── scanner.py        # walk dir, filter extensions, compute SHA-256
│   ├── encoder.py        # resize + JPEG re-encode + base64
│   ├── prompt.py         # versioned prompt templates
│   ├── parser.py         # extract + validate JSON from raw response
│   ├── db.py             # SQLite init, write_run, write_result
│   │
│   └── clients/
│       ├── __init__.py   # get_client() factory
│       ├── ollama.py     # Ollama /api/chat client
│       ├── vllm.py       # vLLM OpenAI-compat client
│       └── llamacpp.py   # llama.cpp server OpenAI-compat client
│
└── testset/              # ~200-500 image benchmark set
```

One entrypoint. No async. No CLI framework beyond `argparse`. All state lives in `results.db`.

---

## CLI

```bash
python benchmark.py \
  --images       /path/to/photos \
  --runtime      ollama \
  --model        gemma4:12b-q4_K_M \
  --batch-size   4 \
  --resize-px    512 \
  --prompt-ver   v1 \
  --max-images   500 \
  --base-url     http://localhost:11434 \
  --db           results.db \
  --notes        "first run, baseline"
```

### Parameters

| Parameter | Type | Default | Notes |
|-----------|------|---------|-------|
| `--images` | path | required | Directory to scan recursively |
| `--runtime` | enum | `ollama` | One of: `ollama`, `vllm`, `llamacpp` |
| `--model` | str | `gemma4:12b` | Model ID as the runtime expects it |
| `--batch-size` | int | `4` | Images per prompt. Test at 1, 4, 8. |
| `--resize-px` | int | `512` | Longest side after resize. Test at 512, 768, 1024. |
| `--prompt-ver` | str | `v1` | Prompt template version from `prompt.py` |
| `--max-images` | int | None | Cap images. Shuffle before truncating for representative sample. |
| `--base-url` | str | runtime default | Override inference server URL |
| `--db` | path | `results.db` | SQLite output. Shared across all runs. |
| `--notes` | str | `""` | Free-text annotation stored in `runs` table |
| `--config` | path | None | Load params from YAML. CLI flags override YAML. |

Runtime URL defaults: Ollama `:11434`, vLLM `:8000`, llama.cpp `:8080`.

### Config YAML (optional)

```yaml
baseline_12b:
  runtime: ollama
  model: gemma4:12b-q4_K_M
  batch_size: 4
  resize_px: 512
  prompt_ver: v1
  notes: "baseline 12B Q4, batch=4, 512px"
```

Run with: `python benchmark.py --config config.yaml --profile baseline_12b --images /mnt/photos`

---

## Pipeline Flow

### 1. Argument Resolution
Parse CLI args. Merge YAML if `--config` provided (CLI overrides YAML). Validate: directory exists, runtime is valid enum, `batch_size ≥ 1`, `resize_px` in `[256, 512, 768, 1024]`. **Fail fast before touching DB or inference server.**

### 2. Image Scan (`scanner.py`)
Walk directory recursively. Collect files with extensions `.jpg .jpeg .png .webp .bmp .tiff .tif` (case-insensitive). Compute SHA-256 for each. If `--max-images` set, **shuffle then truncate** (not alphabetical first-N). Return list of `(path, hash)` tuples.

### 3. DB Init + Run Record (`db.py`)
Create schema if not exists. Insert new row into `runs` with all config parameters. Return `run_id`. All subsequent writes reference this ID.

### 4. Runtime Ping
Before processing any images, ping the inference server:
- Ollama: `GET /api/tags`
- vLLM/llama.cpp: `GET /v1/models`

If unreachable, exit immediately with a clear error.

### 5. Batch Loop
Slice image list into batches of `batch_size`. For each batch:
- Encode all images via `encoder.py` (resize → JPEG re-encode → base64)
- Build prompt via `prompt.py`
- Send to runtime client
- Record wall-clock latency for the entire batch call
- Pass raw response to `parser.py`

### 6. Parse + Validate (`parser.py`)
Extract JSON lines from raw response. **Validate that exactly N results were returned for N input images** — if not, it's a parse failure regardless of JSON validity. Map results back to input images by index. **Store raw response unconditionally — never discard it.**

### 7. DB Write
Write one row per image to `image_results`. On parse failure, write the failure with `parse_success=0` and `parse_error` populated. **Continue to next batch — never abort a run on a single parse failure.**

### 8. Progress + Summary
Print progress every 10 batches: images processed, parse success rate so far, running avg latency. On completion, print: total images, parse rate, avg img/sec, run_id.

---

## Key Implementations

### encoder.py

```python
from PIL import Image
import base64, io

def encode_image(path: str, max_px: int = 512) -> str:
    img = Image.open(path).convert("RGB")  # handles RGBA, palette, greyscale
    img.thumbnail((max_px, max_px), Image.LANCZOS)  # preserves aspect ratio, never upscales
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85, optimize=True)
    return base64.b64encode(buf.getvalue()).decode()
```

Use `thumbnail()` not `resize()` — it preserves aspect ratio and never upscales. Original files are never modified.

### prompt.py

```python
def get_prompt(version: str, n_images: int) -> str:
    templates = {"v1": _v1, "v2": _v2}
    if version not in templates:
        raise ValueError(f"Unknown prompt version: {version}")
    return templates[version](n_images)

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
```

**Version every prompt change.** A prompt change without a version bump silently invalidates comparisons.

### parser.py

```python
@dataclass
class ParsedResult:
    img_index: int         # 0-based
    tags: list[str]
    category: str
    description: str
    parse_success: bool
    parse_error: Optional[str] = None

def parse_response(raw: str, expected_n: int) -> list[ParsedResult]:
    results = []
    lines = [l.strip() for l in raw.strip().splitlines() if l.strip().startswith("{")]

    if len(lines) != expected_n:
        err = f"Expected {expected_n} JSON lines, got {len(lines)}"
        return [ParsedResult(i, [], "", "", False, err) for i in range(expected_n)]

    for i, line in enumerate(lines):
        try:
            obj = json.loads(line)
            if obj.get("img") != i + 1:
                raise ValueError(f"img index mismatch: expected {i+1}, got {obj.get('img')}")
            results.append(ParsedResult(
                img_index=i,
                tags=obj.get("tags", []),
                category=obj.get("category", "other"),
                description=obj.get("description", ""),
                parse_success=True
            ))
        except (json.JSONDecodeError, ValueError) as e:
            results.append(ParsedResult(i, [], "", "", False, str(e)))

    return results
```

**Critical:** The most common failure mode is models producing fewer JSON lines than images sent (they silently skip the last 1–2 images). Count mismatch = parse failure even if the JSON is valid.

### clients/__init__.py (factory)

```python
from .ollama   import OllamaClient
from .vllm     import VLLMClient
from .llamacpp import LlamaCppClient

_DEFAULTS = {
    "ollama":   "http://localhost:11434",
    "vllm":     "http://localhost:8000",
    "llamacpp": "http://localhost:8080",
}

def get_client(runtime: str, model: str, base_url: str = None):
    url = base_url or _DEFAULTS[runtime]
    if runtime == "ollama":   return OllamaClient(url, model)
    elif runtime == "vllm":   return VLLMClient(url, model)
    elif runtime == "llamacpp": return LlamaCppClient(url, model)
    raise ValueError(f"Unknown runtime: {runtime}")
```

All clients expose the same interface: `ping()` and `tag_batch(b64_images: list[str], prompt: str) -> RawResponse`. The benchmark loop never knows which runtime it's talking to.

### Ollama client

```python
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
            "model":    self.model,
            "messages": [{"role": "user", "content": prompt, "images": b64_images}],
            "stream":   False,
            "options":  {"temperature": 0.1, "num_predict": 250 * len(b64_images)}
        }
        r = httpx.post(f"{self.base_url}/api/chat", json=payload, timeout=300)
        r.raise_for_status()
        return r.json()

    def extract_text(self, response: dict) -> str:
        return response["message"]["content"]
```

**Ollama multi-image caveat:** Start every new model variant with `batch_size=1`. Confirm single-image works before increasing batch size.

### vLLM client

```python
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
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        content.append({"type": "text", "text": prompt})
        return self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": content}],
            max_tokens=250 * len(b64_images),
            temperature=0.1
        )

    def extract_text(self, response) -> str:
        return response.choices[0].message.content
```

### llama.cpp client

```python
class LlamaCppClient(VLLMClient):
    pass  # same OpenAI-compat API, only default port differs (8080 vs 8000)
```

---

## Database Schema

```sql
-- one row per benchmark run
CREATE TABLE runs (
    run_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    runtime          TEXT NOT NULL,
    model            TEXT NOT NULL,
    batch_size       INTEGER NOT NULL,
    resize_px        INTEGER NOT NULL,
    prompt_version   TEXT NOT NULL,
    image_folder     TEXT NOT NULL,
    base_url         TEXT,
    started_at       TEXT NOT NULL,      -- ISO 8601
    ended_at         TEXT,
    total_images     INTEGER,
    success_count    INTEGER DEFAULT 0,
    fail_count       INTEGER DEFAULT 0,
    notes            TEXT DEFAULT ''
);

-- one row per image per run
CREATE TABLE image_results (
    result_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id           INTEGER NOT NULL REFERENCES runs(run_id),
    file_path        TEXT NOT NULL,
    file_hash        TEXT NOT NULL,      -- SHA-256, for cross-run comparison
    batch_index      INTEGER NOT NULL,
    batch_position   INTEGER NOT NULL,   -- 0-indexed within batch
    latency_ms       INTEGER,            -- total batch latency / batch_size
    tags             TEXT,               -- JSON array, null on failure
    category         TEXT,
    description      TEXT,
    raw_response     TEXT NOT NULL,      -- full VLM output, ALWAYS stored
    parse_success    INTEGER NOT NULL,   -- 1 / 0
    parse_error      TEXT,
    processed_at     TEXT NOT NULL       -- ISO 8601
);

CREATE INDEX idx_results_run   ON image_results(run_id);
CREATE INDEX idx_results_hash  ON image_results(file_hash);
CREATE INDEX idx_results_parse ON image_results(parse_success);
PRAGMA journal_mode = WAL;
PRAGMA synchronous  = NORMAL;
```

---

## Model Test Order

Test in this order — do not debug multiple variables simultaneously:

1. `gemma4:12b-q4_K_M` via **Ollama** — baseline, single image first
2. `gemma4:4b` (E4B) via **Ollama** — speed/quality floor
3. `gemma-4-12b-it-UD-Q4_K_XL.gguf` via **llama.cpp** — Unsloth dynamic quant
4. `google/gemma-4-12b-it` via **vLLM** — compressed-tensors W4A16
5. `gemma4:12b-q8_0` via **Ollama** — Q8 quality ceiling (only if Q4 quality is unacceptably low)
6. `gemma4:12b QAT` — if available on HuggingFace

### Batch Size Matrix

| Batch | Expected benefit | Risk | Watch for |
|-------|-----------------|------|-----------|
| 1 | Baseline latency, max coherence | Slow | Parse failure rate should be ~0 |
| 4 | Moderate throughput gain | Some models begin skipping images | Index mismatch, partial responses |
| 8 | Maximum throughput | High coherence failure risk, VRAM pressure | Skip rate, truncated JSON, wrong indices |

### Runtime Launch Commands

**vLLM (RTX 4060 Ti 16GB + Gemma 4 12B Q4):**
```bash
vllm serve google/gemma-4-12b-it \
  --quantization compressed-tensors \
  --max-model-len 8192 \
  --limit-mm-per-prompt image=8 \
  --gpu-memory-utilization 0.90 \
  --dtype bfloat16
```

**llama.cpp:**
```bash
./llama-server \
  -m gemma-4-12b-it-UD-Q4_K_XL.gguf \
  --host 0.0.0.0 --port 8080 \
  -ngl 99 --ctx-size 8192 --n-predict 2048
```

---

## report.py — Key Queries

```sql
-- Throughput + parse rate, all runs
SELECT r.run_id, r.runtime, r.model, r.batch_size, r.resize_px,
    COUNT(*) AS total,
    ROUND(AVG(ir.latency_ms), 1) AS avg_ms_per_img,
    ROUND(1000.0 / AVG(ir.latency_ms), 2) AS img_per_sec,
    ROUND(SUM(ir.parse_success) * 100.0 / COUNT(*), 1) AS parse_rate_pct,
    r.notes
FROM runs r JOIN image_results ir ON r.run_id = ir.run_id
GROUP BY r.run_id ORDER BY img_per_sec DESC;

-- Parse failure breakdown
SELECT r.model, r.batch_size, ir.parse_error, COUNT(*) AS n
FROM runs r JOIN image_results ir ON r.run_id = ir.run_id
WHERE ir.parse_success = 0
GROUP BY r.model, r.batch_size, ir.parse_error ORDER BY n DESC;

-- Tag vocabulary size (diversity proxy)
SELECT r.model, r.run_id,
    COUNT(DISTINCT j.value) AS unique_tags,
    ROUND(AVG(json_array_length(ir.tags)), 1) AS avg_tags_per_image
FROM runs r JOIN image_results ir ON r.run_id = ir.run_id
JOIN json_each(ir.tags) j WHERE ir.parse_success = 1
GROUP BY r.run_id ORDER BY unique_tags DESC;

-- Same image, different models (direct quality diff)
SELECT ir1.file_path,
    r1.model AS model_a, ir1.tags AS tags_a, ir1.description AS desc_a,
    r2.model AS model_b, ir2.tags AS tags_b, ir2.description AS desc_b
FROM image_results ir1
JOIN image_results ir2 ON ir1.file_hash = ir2.file_hash AND ir1.run_id != ir2.run_id
JOIN runs r1 ON ir1.run_id = r1.run_id
JOIN runs r2 ON ir2.run_id = r2.run_id
WHERE ir1.parse_success = 1 AND ir2.parse_success = 1 AND r1.run_id < r2.run_id
LIMIT 30;

-- Batch coherence — skip rate by batch size
SELECT r.model, r.batch_size,
    SUM(CASE WHEN ir.parse_error LIKE 'Expected%got%' THEN 1 ELSE 0 END) AS skip_failures,
    COUNT(*) AS total_images,
    ROUND(SUM(CASE WHEN ir.parse_error LIKE 'Expected%got%' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) AS skip_rate_pct
FROM runs r JOIN image_results ir ON r.run_id = ir.run_id
GROUP BY r.model, r.batch_size ORDER BY r.model, r.batch_size;
```

---

## Decision Criteria

A model+runtime combination is worth building the product pipeline around if:
- `parse_rate_pct ≥ 85%`
- `skip_rate_pct` at batch=4 `< 10%`
- `unique_tags` suggests genuine vocabulary diversity (not the same 20 tags on everything)
- Direct quality diff shows meaningful semantic tags, not generic ones

If no combination clears these bars → the prompt needs iteration before anything else. Feasibility conclusion is "not yet."

---

## Hard Out-of-Scope (do not build)

Thumbnails, folder organization UI, tag browsing UI, FTS5, HEIC/RAW support, crash recovery checkpointing, face detection, CLIP embeddings, speculative decoding, producer-consumer prefetch, async pipeline.
