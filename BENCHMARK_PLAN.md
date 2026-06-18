# Benchmark Plan: QAT vs MTP Comparison

## Objective
Measure:
1. **Runtime performance** (Ollama vs vLLM vs llama.cpp) on same QAT model
2. **Quantization advantage** (MTP vs QAT) in vLLM
3. **Batch coherence** at different batch sizes

## Phase 1: QAT Quantization — Runtime Comparison

Same model (`Q4_0 GGUF QAT`), different runtimes.

### Test 1: Ollama QAT
```bash
ollama serve
# In another terminal:
python3 benchmark.py --config config.yaml --profile ollama_qat_baseline \
  --images "/home/ryzenimg/Documents/Nikon Z6 backup 2021 onwards" \
  --max-images 30 --notes "run1_ollama_qat"

# Kill Ollama
pkill ollama && sleep 2
```
**Records**: latency, throughput, parse rate with Ollama QAT

### Test 2: vLLM QAT (same model as Test 1)
```bash
bash run_vllm.sh  # Will load Q4_0 GGUF since model path auto-detects
# Actually — need to point to GGUF explicitly since vLLM won't auto-pick
GGUF_PATH=~/.cache/huggingface/hub/models--igorls--gemma-4-12B-it-qat-q4_0-unquantized-heretic-GGUF/snapshots/*/Gemma*.gguf
vllm serve "$GGUF_PATH" --gpu-memory-utilization 0.90 --port 8000

# In another terminal:
python3 benchmark.py --config config.yaml --profile vllm_qat_gguf \
  --images "/home/ryzenimg/Documents/Nikon Z6 backup 2021 onwards" \
  --max-images 30 --notes "run2_vllm_qat"
```
**Records**: Compare throughput vs Ollama QAT

### Test 3: llama.cpp QAT (same model)
```bash
bash run_llamacpp.sh  # Auto-finds cached GGUF

# In another terminal:
python3 benchmark.py --config config.yaml --profile llamacpp_qat_gguf \
  --images "/home/ryzenimg/Documents/Nikon Z6 backup 2021 onwards" \
  --max-images 30 --notes "run3_llamacpp_qat"
```
**Records**: Compare throughput vs Ollama & vLLM QAT

### Phase 1 Analysis
```bash
python3 report.py --report throughput
```
Shows:
- Which runtime is fastest on QAT?
- Latency difference per image
- Throughput (img/sec) ranking

## Phase 2: MTP vs QAT — Quantization Comparison

Same runtime (vLLM), different quantizations.

### Test 4: vLLM MTP (faster tokens)
```bash
# Use MTP model startup
bash run_vllm_mtp.sh  # (need to create this)

python3 benchmark.py --config config.yaml --profile vllm_mtp_nvfp4 \
  --images "/home/ryzenimg/Documents/Nikon Z6 backup 2021 onwards" \
  --max-images 30 --notes "run4_vllm_mtp"
```
**Records**: Compare latency vs Test 2 (vLLM QAT)

### Phase 2 Analysis
```bash
python3 report.py --report diff --run-a 2 --run-b 4
```
Shows:
- Does MTP reduce latency per image?
- Parse success rate difference?
- Tag quality difference?

## Phase 3: Batch Coherence

### Test 5: Ollama QAT Batch=1
```bash
ollama serve

python3 benchmark.py --config config.yaml --profile ollama_qat_batch1 \
  --images "/home/ryzenimg/Documents/Nikon Z6 backup 2021 onwards" \
  --max-images 30 --notes "run5_batch1"
```

### Test 6: Ollama QAT Batch=8
```bash
python3 benchmark.py --config config.yaml --profile ollama_qat_batch8 \
  --images "/home/ryzenimg/Documents/Nikon Z6 backup 2021 onwards" \
  --max-images 30 --notes "run6_batch8"
```

### Phase 3 Analysis
```bash
python3 report.py --report skip
```
Shows:
- At what batch size does coherence degrade?
- Skip rate (does model skip images)?

## Summary Table

After all tests, you'll have:

| Test | Runtime | Model | Batch | Latency | Throughput | Notes |
|------|---------|-------|-------|---------|-----------|-------|
| 1 | Ollama | QAT | 4 | baseline | 1x | |
| 2 | vLLM | QAT | 4 | ? | ? | Runtime comparison |
| 3 | llama.cpp | QAT | 4 | ? | ? | Runtime comparison |
| 4 | vLLM | MTP | 4 | ? | ? | Quantization advantage |
| 5 | Ollama | QAT | 1 | ? | ? | Coherence baseline |
| 6 | Ollama | QAT | 8 | ? | ? | Batch stress test |

## Next Steps

1. Ensure all models are cached (check background downloads)
2. Run Phase 1 (3 tests, ~10 min each)
3. Compare Phase 1 results
4. Run Phase 2 (1 test, ~10 min)
5. Compare Phase 2 (MTP advantage)
6. Run Phase 3 (batch coherence)
7. Generate final report

Ready to start?
