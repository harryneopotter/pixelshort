# PixelSort Benchmark Pipeline — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a CLI benchmarking harness that tests VLM image tagging across runtimes (Ollama, vLLM, llama.cpp) and Gemma 4 model variants, recording all results in SQLite for comparison.

**Architecture:** Single entrypoint `benchmark.py` orchestrates a pipeline of focused modules — scan → encode → prompt → infer → parse → write. A shared `results.db` accumulates every run. `report.py` queries across runs for comparison.

**Tech Stack:** Python 3.11+, httpx, openai SDK, Pillow, PyYAML, SQLite (stdlib), argparse (stdlib)

---

## File Map

| File | Responsibility |
|------|---------------|
| `requirements.txt` | Dependencies |
| `pipeline/__init__.py` | Package marker |
| `pipeline/db.py` | SQLite schema, init, write_run, write_results, finish_run |
| `pipeline/scanner.py` | Walk directory, filter extensions, compute SHA-256 |
| `pipeline/encoder.py` | Resize image, JPEG re-encode, base64 |
| `pipeline/prompt.py` | Versioned prompt templates via `@register` decorator |
| `pipeline/parser.py` | Extract + validate JSON lines from raw VLM response |
| `pipeline/clients/__init__.py` | `get_client()` factory |
| `pipeline/clients/ollama.py` | Ollama `/api/chat` client |
| `pipeline/clients/vllm.py` | vLLM OpenAI-compat client |
| `pipeline/clients/llamacpp.py` | llama.cpp (inherits VLLMClient) |
| `benchmark.py` | CLI entrypoint — arg parsing, orchestration, batch loop |
| `report.py` | Query results.db, print comparison tables |
| `config.yaml` | Optional named run profiles |

All paths are relative to `/home/ryzenimg/projects/pixelshort/`.

---

## Task 1: Project Scaffold + Dependencies

**Files:**
- Create: `requirements.txt`
- Create: `pipeline/__init__.py`
- Create: `pipeline/clients/__init__.py` (empty for now — filled in Task 7)

- [ ] **Step 1: Create directory structure**

```bash
cd /home/ryzenimg/projects/pixelshort
mkdir -p pipeline/clients
mkdir -p testset
touch pipeline/__init__.py
```

- [ ] **Step 2: Write requirements.txt**

```txt
httpx
openai
Pillow
pyyaml
rich
```

Save to `/home/ryzenimg/projects/pixelshort/requirements.txt`.

- [ ] **Step 3: Install dependencies**

```bash
cd /home/ryzenimg/projects/pixelshort
pip install -r requirements.txt
```

Expected: All packages install without error. If `rich` causes issues, it can be removed — progress output falls back to plain `print()`.

- [ ] **Step 4: Verify imports**

```bash
python -c "import httpx, openai, PIL, yaml; print('all imports OK')"
```

Expected output: `all imports OK`

---

## Task 2: pipeline/db.py — Database Layer

**Files:**
- Create: `pipeline/db.py`

- [ ] **Step 1: Write pipeline/db.py**

```python
import sqlite3
import json
from datetime import datetime, timezone


SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    runtime          TEXT NOT NULL,
    model            TEXT NOT NULL,
    batch_size       INTEGER NOT NULL,
    resize_px        INTEGER NOT NULL,
    prompt_version   TEXT NOT NULL,
    image_folder     TEXT NOT NULL,
    base_url         TEXT,
    started_at       TEXT NOT NULL,
    ended_at         TEXT,
    total_images     INTEGER,
    success_count    INTEGER DEFAULT 0,
    fail_count       INTEGER DEFAULT 0,
    notes            TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS image_results (
    result_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id           INTEGER NOT NULL REFERENCES runs(run_id),
    file_path        TEXT NOT NULL,
    file_hash        TEXT NOT NULL,
    batch_index      INTEGER NOT NULL,
    batch_position   INTEGER NOT NULL,
    batch_latency_ms INTEGER,
    latency_ms       INTEGER,
    tags             TEXT,
    category         TEXT,
    description      TEXT,
    raw_response     TEXT NOT NULL,
    parse_success    INTEGER NOT NULL,
    parse_error      TEXT,
    processed_at     TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_results_run   ON image_results(run_id);
CREATE INDEX IF NOT EXISTS idx_results_hash  ON image_results(file_hash);
CREATE INDEX IF NOT EXISTS idx_results_parse ON image_results(parse_success);

PRAGMA journal_mode = WAL;
PRAGMA synchronous  = NORMAL;
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def init_db(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


def write_run(conn: sqlite3.Connection, params: dict) -> int:
    cur = conn.execute(
        """INSERT INTO runs
           (runtime, model, batch_size, resize_px, prompt_version,
            image_folder, base_url, started_at, notes)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            params["runtime"], params["model"], params["batch_size"],
            params["resize_px"], params["prompt_ver"], params["images"],
            params.get("base_url"), now_iso(), params.get("notes", ""),
        ),
    )
    conn.commit()
    return cur.lastrowid


def write_results(conn: sqlite3.Connection, rows: list[dict]):
    conn.executemany(
        """INSERT INTO image_results
           (run_id, file_path, file_hash, batch_index, batch_position,
            batch_latency_ms, latency_ms, tags, category, description,
            raw_response, parse_success, parse_error, processed_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        [
            (
                r["run_id"], r["file_path"], r["file_hash"],
                r["batch_index"], r["batch_position"],
                r["batch_latency_ms"], r["latency_ms"],
                json.dumps(r["tags"]) if r["tags"] is not None else None,
                r["category"], r["description"],
                r["raw_response"], r["parse_success"], r["parse_error"],
                now_iso(),
            )
            for r in rows
        ],
    )
    conn.commit()


def finish_run(conn: sqlite3.Connection, run_id: int, total: int, success: int, fail: int):
    conn.execute(
        """UPDATE runs SET ended_at=?, total_images=?, success_count=?, fail_count=?
           WHERE run_id=?""",
        (now_iso(), total, success, fail, run_id),
    )
    conn.commit()
```

- [ ] **Step 2: Verify db.py works**

```bash
cd /home/ryzenimg/projects/pixelshort
python -c "
from pipeline.db import init_db, write_run, write_results, finish_run

conn = init_db(':memory:')

params = {
    'runtime': 'ollama', 'model': 'gemma4:12b', 'batch_size': 4,
    'resize_px': 512, 'prompt_ver': 'v1', 'images': '/tmp/testset',
    'base_url': None, 'notes': 'test run',
}
run_id = write_run(conn, params)
assert run_id == 1, f'Expected run_id=1, got {run_id}'

write_results(conn, [{
    'run_id': run_id, 'file_path': '/tmp/a.jpg', 'file_hash': 'abc123',
    'batch_index': 0, 'batch_position': 0, 'batch_latency_ms': 1200,
    'latency_ms': 1200, 'tags': ['cat', 'indoor'], 'category': 'nature',
    'description': 'A cat on a couch.', 'raw_response': '{...}',
    'parse_success': 1, 'parse_error': None,
}])

finish_run(conn, run_id, 1, 1, 0)

row = conn.execute('SELECT * FROM runs WHERE run_id=1').fetchone()
assert row is not None
print('db.py OK — run_id created, result written, run finished')
"
```

Expected output: `db.py OK — run_id created, result written, run finished`

---

## Task 3: pipeline/scanner.py — Image Discovery

**Files:**
- Create: `pipeline/scanner.py`

- [ ] **Step 1: Write pipeline/scanner.py**

```python
import os
import hashlib
from pathlib import Path

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def scan(directory: str, max_images: int = None) -> list[tuple[str, str]]:
    found = []
    for root, _, files in os.walk(directory):
        for fname in files:
            if Path(fname).suffix.lower() in EXTENSIONS:
                found.append(os.path.join(root, fname))

    found.sort()  # deterministic order — same folder = same order every run

    if max_images is not None:
        found = found[:max_images]

    return [(p, sha256(p)) for p in found]
```

- [ ] **Step 2: Verify scanner.py**

```bash
cd /home/ryzenimg/projects/pixelshort
python -c "
import tempfile, os
from pipeline.scanner import scan, sha256

# Create dummy image files
with tempfile.TemporaryDirectory() as d:
    for name in ['b.jpg', 'a.png', 'c.webp', 'skip.txt']:
        open(os.path.join(d, name), 'wb').write(b'fake')

    results = scan(d)
    paths = [r[0] for r in results]
    names = [os.path.basename(p) for p in paths]

    assert names == ['a.png', 'b.jpg', 'c.webp'], f'Wrong order or filtering: {names}'
    assert all(len(h) == 64 for _, h in results), 'SHA-256 should be 64 hex chars'

    # Test max_images
    limited = scan(d, max_images=2)
    assert len(limited) == 2, f'Expected 2, got {len(limited)}'

    print('scanner.py OK — found 3 images, sorted, hashed, max_images works')
"
```

Expected output: `scanner.py OK — found 3 images, sorted, hashed, max_images works`

---

## Task 4: pipeline/encoder.py — Image Encoding

**Files:**
- Create: `pipeline/encoder.py`

- [ ] **Step 1: Write pipeline/encoder.py**

```python
import base64
import io
from PIL import Image


def encode_image(path: str, max_px: int = 512) -> str:
    img = Image.open(path).convert("RGB")
    img.thumbnail((max_px, max_px), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85, optimize=True)
    return base64.b64encode(buf.getvalue()).decode()
```

- [ ] **Step 2: Verify encoder.py**

```bash
cd /home/ryzenimg/projects/pixelshort
python -c "
import tempfile, os, base64
from PIL import Image
from pipeline.encoder import encode_image

with tempfile.TemporaryDirectory() as d:
    # Create a landscape image (1200x800) to test aspect ratio preservation
    img = Image.new('RGB', (1200, 800), color=(100, 150, 200))
    path = os.path.join(d, 'test.jpg')
    img.save(path, 'JPEG')

    b64 = encode_image(path, max_px=512)

    # Decode and check size
    from io import BytesIO
    decoded = Image.open(BytesIO(base64.b64decode(b64)))
    w, h = decoded.size
    assert max(w, h) == 512, f'Expected longest side=512, got {w}x{h}'
    assert min(w, h) < 512, f'Should have preserved aspect ratio'
    assert isinstance(b64, str), 'Should return a string'
    assert len(b64) > 100, 'Base64 output too short'

    print(f'encoder.py OK — 1200x800 → {w}x{h}, base64 length={len(b64)}')
"
```

Expected output: `encoder.py OK — 1200x800 → 512x341, base64 length=<some number>`

---

## Task 5: pipeline/prompt.py — Versioned Prompts

**Files:**
- Create: `pipeline/prompt.py`

- [ ] **Step 1: Write pipeline/prompt.py**

```python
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
```

- [ ] **Step 2: Verify prompt.py**

```bash
cd /home/ryzenimg/projects/pixelshort
python -c "
from pipeline.prompt import get_prompt

p1 = get_prompt('v1', 1)
assert '1 image(s)' in p1
assert 'numbered 1 to 1' in p1

p4 = get_prompt('v1', 4)
assert '4 image(s)' in p4
assert 'numbered 1 to 4' in p4

try:
    get_prompt('v99', 1)
    assert False, 'Should have raised ValueError'
except ValueError as e:
    assert 'v99' in str(e)

print('prompt.py OK — v1 generates for n=1 and n=4, unknown version raises ValueError')
"
```

Expected output: `prompt.py OK — v1 generates for n=1 and n=4, unknown version raises ValueError`

---

## Task 6: pipeline/parser.py — Response Parser

**Files:**
- Create: `pipeline/parser.py`

- [ ] **Step 1: Write pipeline/parser.py**

```python
import json
from dataclasses import dataclass
from typing import Optional


@dataclass
class ParsedResult:
    img_index: int
    tags: list[str]
    category: str
    description: str
    parse_success: bool
    parse_error: Optional[str] = None


def parse_response(raw: str, expected_n: int) -> list[ParsedResult]:
    lines = [l.strip() for l in raw.strip().splitlines() if l.strip().startswith("{")]

    if len(lines) != expected_n:
        err = f"Expected {expected_n} JSON lines, got {len(lines)}"
        return [ParsedResult(i, [], "", "", False, err) for i in range(expected_n)]

    results = []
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
                parse_success=True,
            ))
        except (json.JSONDecodeError, ValueError) as e:
            results.append(ParsedResult(i, [], "", "", False, str(e)))

    return results
```

- [ ] **Step 2: Verify parser.py — happy path**

```bash
cd /home/ryzenimg/projects/pixelshort
python -c "
from pipeline.parser import parse_response

raw = '''
{\"img\": 1, \"tags\": [\"cat\", \"indoor\"], \"category\": \"nature\", \"description\": \"A cat on a couch.\"}
{\"img\": 2, \"tags\": [\"dog\", \"outdoor\"], \"category\": \"nature\", \"description\": \"A dog in a park.\"}
'''

results = parse_response(raw, 2)
assert len(results) == 2
assert results[0].parse_success is True
assert results[0].tags == ['cat', 'indoor']
assert results[1].parse_success is True
assert results[1].description == 'A dog in a park.'
print('parser.py OK — happy path: 2 images parsed correctly')
"
```

Expected output: `parser.py OK — happy path: 2 images parsed correctly`

- [ ] **Step 3: Verify parser.py — count mismatch (the critical failure mode)**

```bash
cd /home/ryzenimg/projects/pixelshort
python -c "
from pipeline.parser import parse_response

# Model skipped the last image (most common real-world failure)
raw = '{\"img\": 1, \"tags\": [\"cat\"], \"category\": \"nature\", \"description\": \"A cat.\"}'

results = parse_response(raw, 2)  # expected 2, got 1
assert len(results) == 2, f'Should return 2 failure records, got {len(results)}'
assert all(r.parse_success is False for r in results)
assert 'Expected 2 JSON lines, got 1' in results[0].parse_error
print('parser.py OK — count mismatch returns failure records for all images in batch')
"
```

Expected output: `parser.py OK — count mismatch returns failure records for all images in batch`

- [ ] **Step 4: Verify parser.py — index mismatch**

```bash
cd /home/ryzenimg/projects/pixelshort
python -c "
from pipeline.parser import parse_response

# Model returned img=2 first (wrong order)
raw = '{\"img\": 2, \"tags\": [\"cat\"], \"category\": \"nature\", \"description\": \"A cat.\"}'

results = parse_response(raw, 1)
assert len(results) == 1
assert results[0].parse_success is False
assert 'mismatch' in results[0].parse_error
print('parser.py OK — img index mismatch caught')
"
```

Expected output: `parser.py OK — img index mismatch caught`

---

## Task 7: Runtime Clients

**Files:**
- Create: `pipeline/clients/ollama.py`
- Create: `pipeline/clients/vllm.py`
- Create: `pipeline/clients/llamacpp.py`
- Create: `pipeline/clients/__init__.py`

- [ ] **Step 1: Write pipeline/clients/ollama.py**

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
            "model": self.model,
            "messages": [{
                "role": "user",
                "content": prompt,
                "images": b64_images,
            }],
            "stream": False,
            "options": {
                "temperature": 0.1,
                "num_predict": 300 * len(b64_images),
            },
        }
        r = httpx.post(f"{self.base_url}/api/chat", json=payload, timeout=300)
        r.raise_for_status()
        return r.json()

    def extract_text(self, response: dict) -> str:
        return response["message"]["content"]
```

- [ ] **Step 2: Write pipeline/clients/vllm.py**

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
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            })
        content.append({"type": "text", "text": prompt})

        return self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": content}],
            max_tokens=300 * len(b64_images),
            temperature=0.1,
        )

    def extract_text(self, response) -> str:
        return response.choices[0].message.content
```

- [ ] **Step 3: Write pipeline/clients/llamacpp.py**

```python
from .vllm import VLLMClient


class LlamaCppClient(VLLMClient):
    pass  # same OpenAI-compat API, default port is 8080
```

- [ ] **Step 4: Write pipeline/clients/__init__.py**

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
    if runtime == "ollama":
        return OllamaClient(url, model)
    elif runtime == "vllm":
        return VLLMClient(url, model)
    elif runtime == "llamacpp":
        return LlamaCppClient(url, model)
    raise ValueError(f"Unknown runtime: {runtime!r}")
```

- [ ] **Step 5: Verify clients factory**

```bash
cd /home/ryzenimg/projects/pixelshort
python -c "
from pipeline.clients import get_client, OllamaClient, VLLMClient, LlamaCppClient

c = get_client('ollama', 'gemma4:12b')
assert isinstance(c, OllamaClient)
assert c.base_url == 'http://localhost:11434'
assert c.model == 'gemma4:12b'

c = get_client('vllm', 'google/gemma-4-12b-it', 'http://myserver:9000')
assert isinstance(c, VLLMClient)

c = get_client('llamacpp', 'gemma-4-12b-it-UD-Q4_K_XL')
assert isinstance(c, LlamaCppClient)

try:
    get_client('unknown', 'model')
    assert False
except ValueError as e:
    assert 'unknown' in str(e)

print('clients OK — factory returns correct types, custom base_url works, invalid runtime raises')
"
```

Expected output: `clients OK — factory returns correct types, custom base_url works, invalid runtime raises`

---

## Task 8: benchmark.py — Main Entrypoint

**Files:**
- Create: `benchmark.py`

- [ ] **Step 1: Write benchmark.py**

```python
import argparse
import os
import sys
import time
import yaml

from pipeline.scanner  import scan
from pipeline.encoder  import encode_image
from pipeline.prompt   import get_prompt
from pipeline.parser   import parse_response
from pipeline.db       import init_db, write_run, write_results, finish_run
from pipeline.clients  import get_client

VALID_RUNTIMES  = ("ollama", "vllm", "llamacpp")
VALID_RESIZE_PX = (256, 512, 768, 1024)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PixelSort Benchmark")
    p.add_argument("--images",      required=True,              help="Image directory")
    p.add_argument("--runtime",     default="ollama",           choices=VALID_RUNTIMES)
    p.add_argument("--model",       default="gemma4:12b",       help="Model identifier")
    p.add_argument("--batch-size",  type=int,   default=4,      dest="batch_size")
    p.add_argument("--resize-px",   type=int,   default=512,    dest="resize_px")
    p.add_argument("--prompt-ver",  default="v1",               dest="prompt_ver")
    p.add_argument("--max-images",  type=int,   default=None,   dest="max_images")
    p.add_argument("--base-url",    default=None,               dest="base_url")
    p.add_argument("--db",          default="results.db")
    p.add_argument("--notes",       default="")
    p.add_argument("--config",      default=None,               help="YAML config file")
    p.add_argument("--profile",     default=None,               help="Profile name in YAML config")
    return p


def load_config(config_path: str, profile: str) -> dict:
    with open(config_path) as f:
        data = yaml.safe_load(f)
    if profile not in data:
        raise ValueError(f"Profile {profile!r} not found in {config_path}. Available: {list(data)}")
    return data[profile]


def resolve_params(argv=None) -> dict:
    parser = build_parser()
    args = parser.parse_args(argv)
    params = vars(args)

    if params["config"]:
        if not params["profile"]:
            parser.error("--profile required when --config is used")
        yaml_params = load_config(params["config"], params["profile"])
        for k, v in yaml_params.items():
            cli_key = k.replace("-", "_")
            if cli_key in params and params[cli_key] == parser.get_default(cli_key):
                params[cli_key] = v

    if params["batch_size"] < 1:
        parser.error("--batch-size must be >= 1")
    if params["resize_px"] not in VALID_RESIZE_PX:
        parser.error(f"--resize-px must be one of {VALID_RESIZE_PX}")

    return params


def main():
    params = resolve_params()

    if not os.path.isdir(params["images"]):
        print(f"ERROR: --images path does not exist or is not a directory: {params['images']}")
        sys.exit(1)

    client = get_client(params["runtime"], params["model"], params["base_url"])
    print(f"Pinging {params['runtime']} at {params.get('base_url') or 'default URL'}...")
    try:
        client.ping()
    except Exception as e:
        print(f"ERROR: Cannot reach {params['runtime']} server: {e}")
        sys.exit(1)
    print("Runtime OK.")

    print(f"Scanning {params['images']}...")
    images = scan(params["images"], params["max_images"])
    if not images:
        print("ERROR: No images found.")
        sys.exit(1)
    print(f"Found {len(images)} images.")

    conn = init_db(params["db"])
    run_id = write_run(conn, params)
    print(f"Run ID: {run_id}")

    batch_size    = params["batch_size"]
    resize_px     = params["resize_px"]
    prompt_ver    = params["prompt_ver"]
    total         = len(images)
    success_count = 0
    fail_count    = 0
    all_latencies = []

    batches = [images[i:i + batch_size] for i in range(0, total, batch_size)]

    print(f"\nStarting benchmark: {len(batches)} batches × {batch_size} images")
    print(f"Model: {params['model']}  Runtime: {params['runtime']}  Prompt: {prompt_ver}\n")

    for batch_idx, batch in enumerate(batches):
        paths  = [p for p, _ in batch]
        hashes = [h for _, h in batch]

        try:
            b64_images = [encode_image(p, resize_px) for p in paths]
        except Exception as e:
            print(f"  [batch {batch_idx}] Encode error: {e} — skipping")
            fail_count += len(batch)
            continue

        prompt = get_prompt(prompt_ver, len(b64_images))

        t0 = time.perf_counter()
        try:
            response   = client.tag_batch(b64_images, prompt)
            raw_text   = client.extract_text(response)
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
        except Exception as e:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            raw_text   = ""
            print(f"  [batch {batch_idx}] Inference error: {e}")
            rows = [{
                "run_id": run_id, "file_path": paths[i], "file_hash": hashes[i],
                "batch_index": batch_idx, "batch_position": i,
                "batch_latency_ms": elapsed_ms,
                "latency_ms": elapsed_ms // len(batch),
                "tags": None, "category": None, "description": None,
                "raw_response": str(e), "parse_success": 0,
                "parse_error": f"inference_error: {e}",
            } for i in range(len(batch))]
            write_results(conn, rows)
            fail_count += len(batch)
            continue

        parsed     = parse_response(raw_text, len(b64_images))
        per_img_ms = elapsed_ms // len(batch)
        all_latencies.append(per_img_ms)

        rows = []
        for i, result in enumerate(parsed):
            if result.parse_success:
                success_count += 1
            else:
                fail_count += 1
            rows.append({
                "run_id": run_id, "file_path": paths[i], "file_hash": hashes[i],
                "batch_index": batch_idx, "batch_position": i,
                "batch_latency_ms": elapsed_ms,
                "latency_ms": per_img_ms,
                "tags": result.tags if result.parse_success else None,
                "category": result.category if result.parse_success else None,
                "description": result.description if result.parse_success else None,
                "raw_response": raw_text,
                "parse_success": 1 if result.parse_success else 0,
                "parse_error": result.parse_error,
            })

        write_results(conn, rows)

        if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(batches):
            processed   = (batch_idx + 1) * batch_size
            parse_rate  = success_count / max(success_count + fail_count, 1) * 100
            avg_ms      = sum(all_latencies) / len(all_latencies) if all_latencies else 0
            img_per_sec = 1000 / avg_ms if avg_ms else 0
            print(
                f"  [{batch_idx + 1}/{len(batches)}] "
                f"processed={min(processed, total)}  "
                f"parse_rate={parse_rate:.1f}%  "
                f"avg={avg_ms:.0f}ms/img  "
                f"throughput={img_per_sec:.2f} img/s"
            )

    finish_run(conn, run_id, total, success_count, fail_count)
    conn.close()

    avg_ms      = sum(all_latencies) / len(all_latencies) if all_latencies else 0
    img_per_sec = 1000 / avg_ms if avg_ms else 0
    parse_rate  = success_count / total * 100 if total else 0

    print(f"""
── Run Complete ─────────────────────────────────────
  run_id        : {run_id}
  total images  : {total}
  parse success : {success_count} ({parse_rate:.1f}%)
  parse failed  : {fail_count}
  avg latency   : {avg_ms:.0f} ms/img
  throughput    : {img_per_sec:.2f} img/s
  db            : {params['db']}
─────────────────────────────────────────────────────
""")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify benchmark.py — help works**

```bash
cd /home/ryzenimg/projects/pixelshort
python benchmark.py --help
```

Expected: Prints usage with all arguments (`--images`, `--runtime`, `--model`, `--batch-size`, `--resize-px`, `--prompt-ver`, `--max-images`, `--base-url`, `--db`, `--notes`, `--config`, `--profile`). No errors.

- [ ] **Step 3: Verify benchmark.py — arg validation**

```bash
cd /home/ryzenimg/projects/pixelshort
python benchmark.py --images /tmp --runtime ollama --batch-size 0 2>&1 | head -5
```

Expected: Error message containing `--batch-size must be >= 1`

```bash
python benchmark.py --images /tmp --resize-px 999 2>&1 | head -5
```

Expected: Error message containing `--resize-px must be one of`

- [ ] **Step 4: Verify benchmark.py — missing images dir**

```bash
cd /home/ryzenimg/projects/pixelshort
python benchmark.py --images /nonexistent/path --runtime ollama 2>&1
```

Expected: `ERROR: --images path does not exist or is not a directory: /nonexistent/path`

---

## Task 9: report.py — Results Reporting

**Files:**
- Create: `report.py`

- [ ] **Step 1: Write report.py**

```python
import argparse
import sqlite3


def connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def print_table(rows, headers):
    if not rows:
        print("  (no data)")
        return
    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, val in enumerate(row):
            col_widths[i] = max(col_widths[i], len(str(val) if val is not None else ""))
    fmt = "  " + "  ".join(f"{{:<{w}}}" for w in col_widths)
    print(fmt.format(*headers))
    print("  " + "  ".join("-" * w for w in col_widths))
    for row in rows:
        print(fmt.format(*[str(v) if v is not None else "" for v in row]))


def throughput(conn):
    print("\n── Throughput + Parse Rate (all runs) ──────────────────────\n")
    rows = conn.execute("""
        SELECT
            r.run_id,
            r.runtime,
            r.model,
            r.batch_size,
            r.resize_px,
            COUNT(*) AS total,
            ROUND(AVG(ir.latency_ms), 1) AS avg_ms_per_img,
            ROUND(1000.0 / AVG(ir.latency_ms), 2) AS img_per_sec,
            ROUND(SUM(ir.parse_success) * 100.0 / COUNT(*), 1) AS parse_rate_pct,
            r.notes
        FROM runs r
        JOIN image_results ir ON r.run_id = ir.run_id
        GROUP BY r.run_id
        ORDER BY img_per_sec DESC
    """).fetchall()
    print_table(rows, ["run_id", "runtime", "model", "batch", "resize_px", "total",
                        "avg_ms", "img/s", "parse%", "notes"])


def failures(conn):
    print("\n── Parse Failure Breakdown ──────────────────────────────────\n")
    rows = conn.execute("""
        SELECT r.model, r.batch_size, ir.parse_error, COUNT(*) AS n
        FROM runs r
        JOIN image_results ir ON r.run_id = ir.run_id
        WHERE ir.parse_success = 0
        GROUP BY r.model, r.batch_size, ir.parse_error
        ORDER BY n DESC
    """).fetchall()
    print_table(rows, ["model", "batch_size", "error", "count"])


def vocabulary(conn):
    print("\n── Tag Vocabulary Size (diversity proxy) ────────────────────\n")
    rows = conn.execute("""
        SELECT r.model, r.run_id,
            COUNT(DISTINCT j.value) AS unique_tags,
            ROUND(AVG(json_array_length(ir.tags)), 1) AS avg_tags_per_image
        FROM runs r
        JOIN image_results ir ON r.run_id = ir.run_id
        JOIN json_each(ir.tags) j
        WHERE ir.parse_success = 1
        GROUP BY r.run_id
        ORDER BY unique_tags DESC
    """).fetchall()
    print_table(rows, ["model", "run_id", "unique_tags", "avg_tags/img"])


def skip_rate(conn):
    print("\n── Batch Coherence — Skip Rate by Batch Size ────────────────\n")
    rows = conn.execute("""
        SELECT r.model, r.batch_size,
            SUM(CASE WHEN ir.parse_error LIKE 'Expected%got%' THEN 1 ELSE 0 END) AS skip_failures,
            COUNT(*) AS total_images,
            ROUND(
                SUM(CASE WHEN ir.parse_error LIKE 'Expected%got%' THEN 1 ELSE 0 END)
                * 100.0 / COUNT(*), 1
            ) AS skip_rate_pct
        FROM runs r
        JOIN image_results ir ON r.run_id = ir.run_id
        GROUP BY r.model, r.batch_size
        ORDER BY r.model, r.batch_size
    """).fetchall()
    print_table(rows, ["model", "batch_size", "skip_failures", "total", "skip_rate%"])


def diff(conn, run_a: int, run_b: int, limit: int = 20):
    print(f"\n── Direct Quality Diff: run {run_a} vs run {run_b} ─────────\n")
    rows = conn.execute("""
        SELECT
            ir1.file_path,
            r1.model AS model_a, ir1.tags AS tags_a, ir1.description AS desc_a,
            r2.model AS model_b, ir2.tags AS tags_b, ir2.description AS desc_b
        FROM image_results ir1
        JOIN image_results ir2
            ON  ir1.file_hash = ir2.file_hash
            AND ir1.run_id != ir2.run_id
        JOIN runs r1 ON ir1.run_id = r1.run_id
        JOIN runs r2 ON ir2.run_id = r2.run_id
        WHERE ir1.parse_success = 1 AND ir2.parse_success = 1
          AND ir1.run_id = ? AND ir2.run_id = ?
        LIMIT ?
    """, (run_a, run_b, limit)).fetchall()

    if not rows:
        print("  (no overlapping images with successful parses found)")
        return

    for row in rows:
        print(f"\n  {row['file_path']}")
        print(f"    [{row['model_a']}] tags: {row['tags_a']}")
        print(f"             desc: {row['desc_a']}")
        print(f"    [{row['model_b']}] tags: {row['tags_b']}")
        print(f"             desc: {row['desc_b']}")


def main():
    parser = argparse.ArgumentParser(description="PixelSort Benchmark Reporter")
    parser.add_argument("--db", default="results.db")
    parser.add_argument("--report", default="all",
                        choices=["all", "throughput", "failures", "vocabulary", "skip", "diff"])
    parser.add_argument("--run-a", type=int, help="run_id A for diff report")
    parser.add_argument("--run-b", type=int, help="run_id B for diff report")
    parser.add_argument("--limit", type=int, default=20, help="Row limit for diff")
    args = parser.parse_args()

    conn = connect(args.db)

    if args.report in ("all", "throughput"):
        throughput(conn)
    if args.report in ("all", "failures"):
        failures(conn)
    if args.report in ("all", "vocabulary"):
        vocabulary(conn)
    if args.report in ("all", "skip"):
        skip_rate(conn)
    if args.report == "diff":
        if not args.run_a or not args.run_b:
            parser.error("--run-a and --run-b required for diff report")
        diff(conn, args.run_a, args.run_b, args.limit)

    conn.close()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify report.py — help works**

```bash
cd /home/ryzenimg/projects/pixelshort
python report.py --help
```

Expected: Prints usage with `--db`, `--report`, `--run-a`, `--run-b`, `--limit`. No errors.

- [ ] **Step 3: Verify report.py — runs against empty DB**

```bash
cd /home/ryzenimg/projects/pixelshort
python report.py --db /tmp/empty_test.db --report all
```

Expected: Prints all four section headers with `(no data)` under each. No crash.

---

## Task 10: config.yaml — Named Run Profiles

**Files:**
- Create: `config.yaml`

- [ ] **Step 1: Write config.yaml**

```yaml
baseline_12b:
  runtime: ollama
  model: gemma4:12b-q4_K_M
  batch_size: 4
  resize_px: 512
  prompt_ver: v1
  notes: "baseline 12B Q4, batch=4, 512px"

e4b_speed:
  runtime: ollama
  model: gemma4:4b
  batch_size: 8
  resize_px: 512
  prompt_ver: v1
  notes: "E4B speed run, batch=8"

llamacpp_12b:
  runtime: llamacpp
  model: gemma-4-12b-it-UD-Q4_K_XL
  base_url: http://localhost:8080
  batch_size: 4
  resize_px: 512
  prompt_ver: v1
  notes: "llama.cpp Unsloth UD-Q4_K_XL"
```

- [ ] **Step 2: Verify config.yaml parsing**

```bash
cd /home/ryzenimg/projects/pixelshort
python -c "
import yaml
with open('config.yaml') as f:
    data = yaml.safe_load(f)

assert 'baseline_12b' in data
assert data['baseline_12b']['model'] == 'gemma4:12b-q4_K_M'
assert data['baseline_12b']['batch_size'] == 4
assert 'e4b_speed' in data
assert 'llamacpp_12b' in data
print('config.yaml OK — all 3 profiles load correctly')
"
```

Expected output: `config.yaml OK — all 3 profiles load correctly`

---

## Task 11: Full Integration Verification

This task verifies all modules work together. It does not require a running inference server — it uses a mock.

- [ ] **Step 1: Write and run integration test**

```bash
cd /home/ryzenimg/projects/pixelshort
python -c "
import tempfile, os
from PIL import Image
from pipeline.db      import init_db, write_run, write_results, finish_run
from pipeline.scanner import scan
from pipeline.encoder import encode_image
from pipeline.prompt  import get_prompt
from pipeline.parser  import parse_response
from pipeline.clients import get_client

# Create a temp testset with 2 real images
with tempfile.TemporaryDirectory() as testset:
    for name in ['photo1.jpg', 'photo2.jpg']:
        img = Image.new('RGB', (800, 600), color=(100, 150, 200))
        img.save(os.path.join(testset, name), 'JPEG')

    # Scan
    images = scan(testset)
    assert len(images) == 2, f'Expected 2 images, got {len(images)}'

    # Encode
    b64_images = [encode_image(p, 512) for p, _ in images]
    assert len(b64_images) == 2
    assert all(isinstance(b, str) and len(b) > 100 for b in b64_images)

    # Prompt
    prompt = get_prompt('v1', 2)
    assert '2 image(s)' in prompt

    # Parse (simulate a perfect model response)
    fake_response = '''
{\"img\": 1, \"tags\": [\"blue\", \"solid\"], \"category\": \"abstract\", \"description\": \"A solid blue rectangle.\"}
{\"img\": 2, \"tags\": [\"blue\", \"solid\"], \"category\": \"abstract\", \"description\": \"Another solid blue rectangle.\"}
'''
    parsed = parse_response(fake_response, 2)
    assert all(r.parse_success for r in parsed), [r.parse_error for r in parsed]

    # DB write
    with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
        db_path = f.name

    try:
        conn = init_db(db_path)
        params = {
            'runtime': 'ollama', 'model': 'gemma4:12b', 'batch_size': 2,
            'resize_px': 512, 'prompt_ver': 'v1', 'images': testset,
            'base_url': None, 'notes': 'integration test',
        }
        run_id = write_run(conn, params)
        rows = [{
            'run_id': run_id, 'file_path': images[i][0], 'file_hash': images[i][1],
            'batch_index': 0, 'batch_position': i,
            'batch_latency_ms': 1000, 'latency_ms': 500,
            'tags': parsed[i].tags, 'category': parsed[i].category,
            'description': parsed[i].description,
            'raw_response': fake_response, 'parse_success': 1, 'parse_error': None,
        } for i in range(2)]
        write_results(conn, rows)
        finish_run(conn, run_id, 2, 2, 0)

        count = conn.execute('SELECT COUNT(*) FROM image_results WHERE run_id=?', (run_id,)).fetchone()[0]
        assert count == 2, f'Expected 2 rows in image_results, got {count}'
        conn.close()
        print('Integration OK — scan → encode → prompt → parse → db write all work end-to-end')
    finally:
        os.unlink(db_path)
"
```

Expected output: `Integration OK — scan → encode → prompt → parse → db write all work end-to-end`

- [ ] **Step 2: Verify benchmark.py --help still works after all files are written**

```bash
cd /home/ryzenimg/projects/pixelshort
python benchmark.py --help
python report.py --help
```

Expected: Both print usage cleanly with no import errors.

- [ ] **Step 3: Confirm final file structure**

```bash
cd /home/ryzenimg/projects/pixelshort
find . -name "*.py" -o -name "*.yaml" -o -name "*.txt" | grep -v __pycache__ | sort
```

Expected files present:
```
./benchmark.py
./config.yaml
./pipeline/__init__.py
./pipeline/clients/__init__.py
./pipeline/clients/llamacpp.py
./pipeline/clients/ollama.py
./pipeline/clients/vllm.py
./pipeline/db.py
./pipeline/encoder.py
./pipeline/parser.py
./pipeline/prompt.py
./pipeline/scanner.py
./report.py
./requirements.txt
```

---

## Task 12: Smoke Test Against Live Ollama (Requires Ollama Running)

Only run this task once Ollama is installed and `gemma4:12b-q4_K_M` is pulled.

- [ ] **Step 1: Confirm Ollama is running**

```bash
curl http://localhost:11434/api/tags
```

Expected: JSON response listing available models. Should include `gemma4:12b-q4_K_M`.

If not installed:
```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull gemma4:12b-q4_K_M
```

- [ ] **Step 2: Put a few real images in testset/**

```bash
ls /home/ryzenimg/projects/pixelshort/testset/
```

Expected: At least 5 image files (.jpg, .png, or .webp). If empty, copy some in:
```bash
cp /path/to/your/photos/*.jpg /home/ryzenimg/projects/pixelshort/testset/
```

- [ ] **Step 3: Run smoke test — batch=1, 5 images**

```bash
cd /home/ryzenimg/projects/pixelshort
python benchmark.py \
  --images ./testset \
  --runtime ollama \
  --model gemma4:12b-q4_K_M \
  --batch-size 1 \
  --max-images 5 \
  --notes "smoke test batch=1"
```

Expected: Prints run ID, processes 5 images, prints final summary. No crash.

- [ ] **Step 4: Verify smoke test results in DB**

```bash
cd /home/ryzenimg/projects/pixelshort
python report.py --report throughput
python report.py --report failures
```

Expected for throughput: One row in the table showing the run. `parse%` should ideally be 100.0 for batch=1.

Expected for failures: `(no data)` if all 5 parsed successfully, or a list of errors if not. Either is useful information.

- [ ] **Step 5: Check raw DB directly**

```bash
cd /home/ryzenimg/projects/pixelshort
python -c "
import sqlite3, json
conn = sqlite3.connect('results.db')
rows = conn.execute('SELECT file_path, tags, description, parse_success FROM image_results').fetchall()
for row in rows:
    print(f'  {row[0]}')
    print(f'    tags: {row[1]}')
    print(f'    desc: {row[2]}')
    print(f'    ok:   {row[3]}')
    print()
"
```

Expected: Actual tags and descriptions for your test images. Read them — this is the primary quality signal.

---

## Self-Review Checklist

**Spec coverage:**
- [x] Four feasibility questions — benchmark captures all data needed to answer them
- [x] All CLI parameters from spec
- [x] All three runtimes (ollama, vllm, llamacpp)
- [x] DB schema matches spec exactly, including `batch_latency_ms` alongside `latency_ms`
- [x] `raw_response` always stored unconditionally
- [x] Count mismatch = parse failure even if JSON is valid (Task 6 Step 3)
- [x] Parse failures written to DB, run continues (benchmark.py)
- [x] Progress every 10 batches
- [x] All five report queries
- [x] config.yaml profiles

**Type consistency:**
- `parse_response()` returns `list[ParsedResult]` — used correctly in benchmark.py
- `scan()` returns `list[tuple[str, str]]` — destructured as `(path, hash)` everywhere
- `write_run()` takes `params: dict` with keys matching argparse dest names — consistent
- `get_client()` returns instances of `OllamaClient | VLLMClient | LlamaCppClient` — all have `ping()`, `tag_batch()`, `extract_text()` — consistent
