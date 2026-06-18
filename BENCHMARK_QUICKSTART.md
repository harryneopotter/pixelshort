# Quick Start: Runtime Comparison

Compares **Ollama**, **vLLM**, and **llama.cpp** running the same QAT-quantized Gemma 4 12B model. Optional second run measures the **MTP** advantage in vLLM.

Profiles referenced below live in [`config.yaml`](config.yaml).

## Step 1: Verify Ollama is Running

```bash
curl http://localhost:11434/api/tags
```

If not running, start it in a separate terminal:

```bash
ollama serve
```

## Step 2: Start vLLM Server

In a **new terminal**, from the repo root:

```bash
bash run_vllm.sh
```

Auto-detects the cached QAT GGUF (downloads on first run) and serves on port 8000.
Wait for it to load (~1-2 min). You should see `Serving model with base_url: http://localhost:8000`.

For the MTP model instead (Phase 2 comparison):

```bash
bash run_vllm_mtp.sh
```

## Step 3: Start llama.cpp Server (Optional)

```bash
bash run_llamacpp.sh
```

Auto-builds llama.cpp to `/tmp/llama.cpp` if not present, then serves on port 8080.

## Step 4: Run Your First Comparison

Set `IMAGE_DIR` to your benchmark photo directory and export it:

```bash
export IMAGE_DIR=/path/to/your/images
```

Available profiles in `config.yaml`:

| Profile | Runtime | What it tests |
|---|---|---|
| `ollama_qat_baseline` | Ollama | QAT Q4 baseline |
| `vllm_qat_gguf` | vLLM | Same QAT Q4 model via vLLM GGUF loader |
| `llamacpp_qat_gguf` | llama.cpp | Same QAT Q4 model via llama.cpp server |
| `vllm_mtp_nvfp4` | vLLM | MTP NVFP4 (paired with `vllm_qat_gguf` to show MTP advantage) |
| `ollama_qat_batch1` | Ollama | Coherence at batch=1 |
| `ollama_qat_batch8` | Ollama | Coherence at batch=8 |

Smoke test examples (10 images each):

```bash
python3 benchmark.py --config config.yaml --profile ollama_qat_baseline \
  --images "$IMAGE_DIR" --max-images 10 --notes "smoke_ollama"

python3 benchmark.py --config config.yaml --profile vllm_qat_gguf \
  --images "$IMAGE_DIR" --max-images 10 --notes "smoke_vllm"
```

## Step 5: Full QAT vs MTP Comparison Suite

```bash
bash run_all_benchmarks.sh
```

Edit the `IMAGES_DIR=` line near the top of that script if your photo directory differs.

## Step 6: Compare Results

```bash
python3 report.py --report throughput
python3 report.py --report skip
python3 report.py --report failures
python3 report.py --report diff --run-a 1 --run-b 2
```

## What to Look For

| Metric | Ollama QAT | vLLM QAT GGUF | llama.cpp QAT GGUF |
|---|---|---|---|
| **Throughput** | baseline | often 1.1-1.3x | varies |
| **Latency/img** | current machine's floor | expected lower | varies |
| **Parse Success** | Watch for batch issues | Should match | Should match |
| **Skip Rate** | Elevated at batch>1 | Watch at batch>1 | Watch at batch>1 |

Then add an MTP run (`--profile vllm_mtp_nvfp4`) and run `report.py --report diff --run-a <vllm_qat_run_id> --run-b <vllm_mtp_run_id>` to isolate the MTP advantage independent of runtime.

## One-Shot Server Launch

`start_servers.sh` brings up Ollama + vLLM + llama.cpp together. Recommended invocation:

```bash
tmux new-session -d -s benchmark
tmux send-keys -t benchmark:0 '/path/to/pixelshort/start_servers.sh' Enter
```

Then run `benchmark.py` in another terminal.
