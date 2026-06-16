# PixelSort Benchmark Pipeline — Implementation Guide

## Prerequisites

- Python 3.11+
- RTX 4060 Ti 16GB with CUDA 12.x drivers
- At least one runtime installed (Ollama is easiest to start)
- A fixed folder of test images (same folder used for every run)

---

## Step 1 — Create Project Structure

```bash
mkdir -p pixelsort-bench/pipeline/clients
mkdir -p pixelsort-bench/testset
cd pixelsort-bench
touch pipeline/__init__.py pipeline/clients/__init__.py
```

---

## Step 2 — requirements.txt

```txt
httpx
openai
Pillow
pyyaml
rich
```

Install:

```bash
pip install -r requirements.txt
```

`rich` is optional but makes progress output readable. If you want to skip it, replace all `Console`/`Progress` calls with plain `print()`.

---

## Step 3 — pipeline/db.py

Creates the schema, writes run records, writes per-image results.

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

---

## Step 4 — pipeline/scanner.py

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

No shuffle. Fixed folder + sorted order = identical input across all runs.

---

## Step 5 — pipeline/encoder.py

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

---

## Step 6 — pipeline/prompt.py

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

To add a new prompt version later, just add a new `@register("v2")` function in this file. Nothing else changes.

---

## Step 7 — pipeline/parser.py

```python
import json
from dataclasses import dataclass, field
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

---

## Step 8 — pipeline/clients/ollama.py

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

---

## Step 9 — pipeline/clients/vllm.py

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

---

## Step 10 — pipeline/clients/llamacpp.py

```python
from .vllm import VLLMClient


class LlamaCppClient(VLLMClient):
    pass  # same OpenAI-compat API, default port is 8080
```

---

## Step 11 — pipeline/clients/__init__.py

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

---

## Step 12 — benchmark.py

The single entrypoint. Orchestrates everything.

```python
import argparse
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


# ── Arg parsing ──────────────────────────────────────────────────────────────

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
        # CLI overrides YAML — only fill in what CLI left at its default
        for k, v in yaml_params.items():
            cli_key = k.replace("-", "_")
            if cli_key in params and params[cli_key] == parser.get_default(cli_key):
                params[cli_key] = v

    # Validate
    if params["batch_size"] < 1:
        parser.error("--batch-size must be >= 1")
    if params["resize_px"] not in VALID_RESIZE_PX:
        parser.error(f"--resize-px must be one of {VALID_RESIZE_PX}")

    return params


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    params = resolve_params()

    import os
    if not os.path.isdir(params["images"]):
        print(f"ERROR: --images path does not exist or is not a directory: {params['images']}")
        sys.exit(1)

    # Runtime ping
    client = get_client(params["runtime"], params["model"], params["base_url"])
    print(f"Pinging {params['runtime']} at {params.get('base_url') or 'default URL'}...")
    try:
        client.ping()
    except Exception as e:
        print(f"ERROR: Cannot reach {params['runtime']} server: {e}")
        sys.exit(1)
    print("Runtime OK.")

    # Scan images
    print(f"Scanning {params['images']}...")
    images = scan(params["images"], params["max_images"])
    if not images:
        print("ERROR: No images found.")
        sys.exit(1)
    print(f"Found {len(images)} images.")

    # DB init
    conn = init_db(params["db"])
    run_id = write_run(conn, params)
    print(f"Run ID: {run_id}")

    # Batch loop
    batch_size   = params["batch_size"]
    resize_px    = params["resize_px"]
    prompt_ver   = params["prompt_ver"]
    total        = len(images)
    success_count = 0
    fail_count    = 0
    all_latencies = []

    batches = [images[i:i + batch_size] for i in range(0, total, batch_size)]

    print(f"\nStarting benchmark: {len(batches)} batches × {batch_size} images")
    print(f"Model: {params['model']}  Runtime: {params['runtime']}  Prompt: {prompt_ver}\n")

    for batch_idx, batch in enumerate(batches):
        paths  = [p for p, _ in batch]
        hashes = [h for _, h in batch]

        # Encode
        try:
            b64_images = [encode_image(p, resize_px) for p in paths]
        except Exception as e:
            print(f"  [batch {batch_idx}] Encode error: {e} — skipping")
            fail_count += len(batch)
            continue

        prompt = get_prompt(prompt_ver, len(b64_images))

        # Inference
        t0 = time.perf_counter()
        try:
            response     = client.tag_batch(b64_images, prompt)
            raw_text     = client.extract_text(response)
            elapsed_ms   = int((time.perf_counter() - t0) * 1000)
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

        # Parse
        parsed = parse_response(raw_text, len(b64_images))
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

        # Progress every 10 batches
        if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(batches):
            processed = (batch_idx + 1) * batch_size
            parse_rate = success_count / max(success_count + fail_count, 1) * 100
            avg_ms = sum(all_latencies) / len(all_latencies) if all_latencies else 0
            img_per_sec = 1000 / avg_ms if avg_ms else 0
            print(
                f"  [{batch_idx + 1}/{len(batches)}] "
                f"processed={min(processed, total)}  "
                f"parse_rate={parse_rate:.1f}%  "
                f"avg={avg_ms:.0f}ms/img  "
                f"throughput={img_per_sec:.2f} img/s"
            )

    # Finish
    finish_run(conn, run_id, total, success_count, fail_count)
    conn.close()

    avg_ms = sum(all_latencies) / len(all_latencies) if all_latencies else 0
    img_per_sec = 1000 / avg_ms if avg_ms else 0
    parse_rate = success_count / total * 100 if total else 0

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

---

## Step 13 — report.py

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

---

## Step 14 — Runtime Server Setup

### Ollama

```bash
# Install
curl -fsSL https://ollama.com/install.sh | sh

# Pull models
ollama pull gemma4:12b-q4_K_M
ollama pull gemma4:4b

# Server starts automatically on install.
# Verify:
curl http://localhost:11434/api/tags
```

### vLLM

```bash
pip install vllm

# Launch for RTX 4060 Ti 16GB
vllm serve google/gemma-4-12b-it \
  --quantization compressed-tensors \
  --max-model-len 8192 \
  --limit-mm-per-prompt image=8 \
  --gpu-memory-utilization 0.90 \
  --dtype bfloat16

# Verify:
curl http://localhost:8000/v1/models
```

### llama.cpp

```bash
# Build
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j

# Download Unsloth GGUF (check HuggingFace for latest filename)
# huggingface-cli download unsloth/gemma-4-12b-it-GGUF --include "*.UD-Q4_K_XL.gguf"

# Launch
./build/bin/llama-server \
  -m gemma-4-12b-it-UD-Q4_K_XL.gguf \
  --host 0.0.0.0 --port 8080 \
  -ngl 99 --ctx-size 8192 --n-predict 2048

# Verify:
curl http://localhost:8080/v1/models
```

---

## Step 15 — Test Order

Always follow this sequence. Don't debug multiple variables at once.

### Phase 1 — Smoke test (batch=1, single image)

```bash
python benchmark.py \
  --images ./testset \
  --runtime ollama \
  --model gemma4:12b-q4_K_M \
  --batch-size 1 \
  --max-images 5 \
  --notes "smoke test batch=1"
```

Check: Does it finish? Are 5 rows in the DB? Is parse_success=1?

```bash
python report.py --report throughput
python report.py --report failures
```

### Phase 2 — Full Ollama 12B baseline

```bash
python benchmark.py \
  --images ./testset \
  --runtime ollama \
  --model gemma4:12b-q4_K_M \
  --batch-size 1 \
  --resize-px 512 \
  --prompt-ver v1 \
  --notes "12b q4 batch=1 baseline"

python benchmark.py \
  --images ./testset \
  --runtime ollama \
  --model gemma4:12b-q4_K_M \
  --batch-size 4 \
  --notes "12b q4 batch=4"

python benchmark.py \
  --images ./testset \
  --runtime ollama \
  --model gemma4:12b-q4_K_M \
  --batch-size 8 \
  --notes "12b q4 batch=8"
```

### Phase 3 — Ollama E4B

```bash
python benchmark.py --images ./testset --runtime ollama \
  --model gemma4:4b --batch-size 1 --notes "e4b batch=1"

python benchmark.py --images ./testset --runtime ollama \
  --model gemma4:4b --batch-size 4 --notes "e4b batch=4"

python benchmark.py --images ./testset --runtime ollama \
  --model gemma4:4b --batch-size 8 --notes "e4b batch=8"
```

### Phase 4 — Resize comparison (on whichever model looked best)

```bash
python benchmark.py --images ./testset --runtime ollama \
  --model gemma4:12b-q4_K_M --batch-size 4 --resize-px 768 --notes "12b 768px"

python benchmark.py --images ./testset --runtime ollama \
  --model gemma4:12b-q4_K_M --batch-size 4 --resize-px 1024 --notes "12b 1024px"
```

### Phase 5 — llama.cpp (if Ollama baseline is solid)

```bash
python benchmark.py --images ./testset --runtime llamacpp \
  --model gemma-4-12b-it-UD-Q4_K_XL \
  --base-url http://localhost:8080 \
  --batch-size 1 --notes "llamacpp UD-Q4_K_XL batch=1"
```

### Phase 6 — vLLM

```bash
python benchmark.py --images ./testset --runtime vllm \
  --model google/gemma-4-12b-it \
  --base-url http://localhost:8000 \
  --batch-size 4 --notes "vllm compressed-tensors batch=4"
```

---

## Step 16 — Reading Results

After each phase, run:

```bash
# Summary of all runs
python report.py --report all

# Skip rate — key signal for batch coherence
python report.py --report skip

# Direct tag comparison between two runs
python report.py --report diff --run-a 1 --run-b 2
```

The diff report is the most valuable one — read actual tag output side by side to judge quality beyond the numbers.

---

## config.yaml (optional — save named profiles)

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

Run a profile:

```bash
python benchmark.py --config config.yaml --profile baseline_12b --images ./testset
```
