# PixelSort Benchmark Pipeline

A lean, CLI-driven benchmarking harness for testing Vision Language Models (VLMs) on image tagging tasks across multiple runtimes and model variants.

**Purpose:** Answer four critical feasibility questions before building product:
1. Does the model produce coherent, useful tags at the target quantization?
2. Does it reliably produce parseable structured output for batch inputs?
3. What is the actual throughput on your hardware?
4. How coherent are multi-image responses (does it correctly index images)?

No UI. No product features. Every variable is a parameter. Every run is recorded in SQLite for analysis.

---

## Quick Start

### Prerequisites

- **Python 3.11+**
- **Hardware**: RTX 4060 Ti 16GB (baseline; adjust for your GPU)
- **Inference Server**: One of:
  - [Ollama](https://ollama.com) (easiest to start)
  - [vLLM](https://github.com/vllm-project/vllm)
  - [llama.cpp](https://github.com/ggml-org/llama.cpp)

### Installation

```bash
pip install -r requirements.txt
```

### Run Your First Benchmark

```bash
# 1. Start an inference server (Ollama example)
ollama serve

# In another terminal:

# 2. Run benchmark on 5 images, batch size 1
python3 benchmark.py \
  --images /path/to/your/images \
  --runtime ollama \
  --model gemma4:12b-q4_K_M \
  --batch-size 1 \
  --max-images 5 \
  --verbose

# 3. View results
python3 report.py --report all
```

---

## Features

✅ **Three Runtime Support**
- Ollama (`/api/chat` endpoint)
- vLLM (OpenAI-compatible API)
- llama.cpp (OpenAI-compatible API)

✅ **Comprehensive Image Processing**
- Recursive directory scanning (includes subdirectories)
- Deterministic file ordering (same folder = same order every run)
- SHA-256 hashing for cross-run image matching
- Aspect-ratio-preserving resize + JPEG re-encode + base64

✅ **Structured Output Validation**
- JSON line extraction and validation
- **Critical:** Detects when models skip images in batch (count mismatch = automatic failure)
- Index mismatch detection
- Malformed JSON handling

✅ **Versioned Prompts**
- Define multiple prompt templates
- Track which prompt was used per run
- Easy to iterate and compare

✅ **Production-Grade Database**
- SQLite schema with `runs` and `image_results` tables
- Full raw model response stored unconditionally
- Cross-run analysis via SHA-256 image hashing
- WAL mode for reliability

✅ **Five Analytical Reports**
1. **Throughput** — images/sec, parse rate per run
2. **Failures** — categorized parse errors by model/batch-size
3. **Vocabulary** — tag diversity per model
4. **Skip Rate** — batch coherence analysis
5. **Direct Diff** — side-by-side tag comparison across models

✅ **Named Run Profiles**
- Save benchmark configurations in YAML
- Repeat runs with `--config` + `--profile`
- Mix CLI overrides with saved profiles

---

## CLI Usage

### Basic Command

```bash
python3 benchmark.py \
  --images /path/to/photos \
  --runtime ollama \
  --model gemma4:12b-q4_K_M \
  --batch-size 4 \
  --resize-px 512 \
  --prompt-ver v1 \
  --notes "descriptive note"
```

### All Parameters

| Parameter | Type | Default | Notes |
|-----------|------|---------|-------|
| `--images` | path | required | Directory to scan (recursive) |
| `--runtime` | enum | `ollama` | `ollama`, `vllm`, or `llamacpp` |
| `--model` | str | `gemma4:12b` | Model ID as runtime expects it |
| `--batch-size` | int | `4` | Images per prompt (test 1, 4, 8) |
| `--resize-px` | int | `512` | Longest side in pixels: 256, 512, 768, 1024 |
| `--prompt-ver` | str | `v1` | Prompt template version |
| `--max-images` | int | None | Cap total images (useful for smoke tests) |
| `--base-url` | str | runtime default | Override inference server URL |
| `--db` | path | `results.db` | SQLite output file (shared across runs) |
| `--notes` | str | `""` | Annotation stored in `runs` table |
| `--config` | path | None | Load params from YAML file |
| `--profile` | str | None | Profile name in YAML config |
| `--verbose` | flag | off | Show subdirectory scan summary |

### Examples

**Smoke test (5 images, batch=1):**
```bash
python3 benchmark.py --images ./photos --batch-size 1 --max-images 5
```

**Full run with custom URL:**
```bash
python3 benchmark.py \
  --images /mnt/photos \
  --runtime vllm \
  --model google/gemma-4-12b-it \
  --base-url http://gpu-server:8000 \
  --batch-size 4
```

**With verbose output:**
```bash
python3 benchmark.py --images /photos --verbose --notes "detailed scan"
```

**Using a saved profile:**
```bash
python3 benchmark.py --config config.yaml --profile baseline_12b --images /photos
```

---

## Configuration Profiles (config.yaml)

Save named run configurations to avoid repetitive CLI typing:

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

vllm_test:
  runtime: vllm
  model: google/gemma-4-12b-it
  base_url: http://localhost:8000
  batch_size: 4
  resize_px: 512
  prompt_ver: v1
```

Run a profile:
```bash
python3 benchmark.py --config config.yaml --profile baseline_12b --images /photos
```

CLI flags override YAML values.

---

## Viewing Results

### Quick Summary

```bash
python3 report.py --report all
```

Shows all four tables: throughput, failures, vocabulary, skip_rate.

### Individual Reports

```bash
# Throughput and parse rates
python3 report.py --report throughput

# Parse failure breakdown
python3 report.py --report failures

# Tag vocabulary diversity
python3 report.py --report vocabulary

# Batch coherence (critical for batch_size > 1)
python3 report.py --report skip

# Side-by-side tag comparison
python3 report.py --report diff --run-a 1 --run-b 2
```

### Direct Database Query

```bash
python3 -c "
import sqlite3
conn = sqlite3.connect('results.db')
rows = conn.execute('SELECT run_id, model, batch_size, COUNT(*) FROM image_results GROUP BY 1,2,3').fetchall()
for r in rows:
    print(f'Run {r[0]}: {r[1]} batch={r[2]} total={r[3]}')
"
```

---

## Understanding the Database

### Schema

**`runs` table:** One row per benchmark run
- Config parameters (runtime, model, batch_size, resize_px, prompt_version)
- Timing (started_at, ended_at)
- Tallies (total_images, success_count, fail_count)
- Annotation (notes)

**`image_results` table:** One row per image per run
- Image metadata (file_path, file_hash)
- Batch info (batch_index, batch_position, batch_latency_ms, latency_ms)
- Model output (tags, category, description)
- Full raw response (always stored unconditionally)
- Parse status (parse_success, parse_error)

### Key Insights

- **`file_hash` (SHA-256):** Link same image across runs to compare model behavior
- **`raw_response`:** Always stored — essential for debugging parse failures
- **`parse_error` matching `'Expected%got%'`:** Indicates model skipped images in batch (use for skip_rate analysis)
- **`batch_latency_ms`:** Total time for entire batch; divide by batch_size for per-image estimate

---

## Architecture

```
benchmark.py          ← Main CLI entrypoint, orchestration
├── pipeline/
│   ├── scanner.py    ← Walk dirs, SHA-256, recursive scan
│   ├── encoder.py    ← Resize, JPEG, base64
│   ├── prompt.py     ← Versioned templates via @register
│   ├── parser.py     ← JSON extract + validate + count mismatch detection
│   ├── db.py         ← SQLite schema, init, write
│   └── clients/
│       ├── ollama.py      ← httpx-based /api/chat
│       ├── vllm.py        ← OpenAI SDK client
│       └── llamacpp.py    ← Inherits from vllm
└── report.py         ← Query results, print tables

results.db            ← SQLite (auto-created)
config.yaml           ← Optional: named profiles
```

**Pipeline Flow:**
1. **Scan** — Walk directory, filter by extension, compute SHA-256, sort deterministically
2. **Encode** — PIL resize (thumbnail, preserves aspect), JPEG re-encode, base64
3. **Prompt** — Versioned template generator (tracks version per run)
4. **Infer** — Client sends batch to runtime, records wall-clock latency
5. **Parse** — Extract JSON lines, validate count, detect index mismatches
6. **Write** — Insert to SQLite (one row per image, always store raw response)
7. **Report** — Query across runs, compare models, identify patterns

---

## Testing Strategy

### Recommended Test Order

Don't debug multiple variables at once. Follow this sequence:

**Phase 1 — Smoke Test (batch=1, 5 images)**
```bash
python3 benchmark.py --images ./testset --batch-size 1 --max-images 5 --notes "smoke test"
python3 report.py --report throughput
python3 report.py --report failures
```
Check: Does it finish? Are parse errors expected?

**Phase 2 — Full Baseline (batch 1, 4, 8)**
```bash
python3 benchmark.py --images ./testset --batch-size 1 --notes "baseline batch=1"
python3 benchmark.py --images ./testset --batch-size 4 --notes "baseline batch=4"
python3 benchmark.py --images ./testset --batch-size 8 --notes "baseline batch=8"
python3 report.py --report skip
```
Check: At what batch size does coherence degrade?

**Phase 3 — Resize Comparison (on best batch size)**
```bash
python3 benchmark.py --images ./testset --batch-size 4 --resize-px 768 --notes "768px"
python3 benchmark.py --images ./testset --batch-size 4 --resize-px 1024 --notes "1024px"
```
Check: Does higher resolution improve tag quality or just throughput?

**Phase 4 — Alternative Runtimes**
```bash
python3 benchmark.py --images ./testset --runtime vllm --base-url http://gpu-server:8000 --notes "vllm"
python3 report.py --report diff --run-a 1 --run-b 2
```
Check: Tags substantively different? Same image parsed differently?

---

## Troubleshooting

### "ERROR: Cannot reach [runtime] server"
- Check inference server is running (`curl http://localhost:11434/api/tags` for Ollama)
- Verify `--base-url` matches server address

### "ERROR: No images found"
- Check directory path exists and contains image files (jpg, png, webp, bmp, tiff)
- Scanner includes subdirectories recursively
- Use `--verbose` to see scan summary

### Parse failures (20-40% expected)
- Models sometimes produce incomplete JSON or timeout on complex images
- This is **normal** for vision models on real photos
- Check `parse_error` in `report.py --report failures` to see what went wrong
- Raw response is in database for debugging: `python3 -c "import sqlite3; c = sqlite3.connect('results.db'); print(c.execute('SELECT raw_response FROM image_results LIMIT 1').fetchone()[0])"`

### High latency / low throughput
- Reduce `--resize-px` (faster encode, less VRAM)
- Increase `--batch-size` (amortize overhead)
- Check GPU memory usage (`nvidia-smi`)
- Verify inference server isn't overloaded (watch `/api/tags` response time)

---

## Decision Criteria

A model+runtime is ready for product if:
- **Parse rate ≥ 85%** — at least 85% of images tagged successfully
- **Skip rate at batch=4 < 10%** — model doesn't skip images in multi-image batches
- **Unique tags suggest diversity** — not repeating same 20 tags on every image
- **Direct diff shows semantic tags** — not generic ("photo", "image", "color")

If no combination clears these bars → **the prompt needs iteration** before anything else. The model is not ready.

---

## Advanced Usage

### Custom Prompts

Edit `pipeline/prompt.py` and add a new template:

```python
@register("v2")
def _v2(n: int) -> str:
    return f"""Analyze {n} image(s). Output JSON with:
- img: 1 to {n}
- tags: 8-12 descriptive tags
- quality_score: 1-5
...
"""
```

Then use it:
```bash
python3 benchmark.py --prompt-ver v2 --images /photos
```

Prompt version is recorded in database per run — changes don't confound results.

### Batch Latency vs Per-Image Latency

The database stores both:
- `batch_latency_ms` — total time for entire batch call
- `latency_ms` — batch_latency_ms ÷ batch_size

For throughput analysis, use `latency_ms`. For infrastructure planning (GPU queue depth), use `batch_latency_ms`.

### Cross-Run Image Comparison

Find the same image in different runs and compare tags:

```bash
python3 report.py --report diff --run-a 1 --run-b 2 --limit 5
```

Shows 5 images that appear in both runs with their tags side-by-side.

---

## Project Structure

```
pixelshort/
├── README.md                       ← You are here
├── benchmark.py                    ← Main entrypoint
├── report.py                       ← Reporting tool
├── config.yaml                     ← Named profiles (example)
├── requirements.txt
├── results.db                      ← Auto-created, shared across runs
├── pipeline/
│   ├── __init__.py
│   ├── db.py
│   ├── scanner.py
│   ├── encoder.py
│   ├── prompt.py
│   ├── parser.py
│   └── clients/
│       ├── __init__.py
│       ├── ollama.py
│       ├── vllm.py
│       └── llamacpp.py
├── testset/                        ← Your benchmark images
│   └── photo1.jpg
│   └── photo2.jpg
│   └── ...
└── .git/
```

---

## Limitations & Non-Scope

**This is a benchmarking harness, not a product.**

Out of scope:
- UI, dashboards, web interface
- Real-time tagging
- Thumbnail generation
- Folder organization
- Tag browsing or search
- HEIC/RAW support
- Face detection
- CLIP embeddings
- Caching or prefetch optimization (post-feasibility only)

---

## Getting Help

- Check `python3 benchmark.py --help` for all CLI options
- Run `python3 report.py --help` for reporting options
- See `agent.md` for detailed architecture notes
- View `implementation.md` for technical specification

---

## License

This is a feasibility benchmark harness. Use it to validate model choice and infrastructure before committing to product implementation.

**Last Updated:** June 2026
