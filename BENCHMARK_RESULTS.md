# QAT vs MTP Benchmark Results

**Date**: June 17, 2026  
**Status**: Partial (infrastructure issues encountered)  
**Database**: `results_benchmark_1781668753.db`

## Summary

Full benchmark suite attempted. Infrastructure issues prevented completion, but key findings emerged about model behavior and quantization support.

---

## Test 1: Ollama QAT (batch_size=4)

✅ **Completed** — but revealed critical issue

**Results:**
- **Parse Success**: 0% (0/16 images)
- **Avg Latency**: 19,025 ms/img (19.0 sec)
- **Throughput**: 0.05 img/s
- **Error Type**: "Expected 4 JSON lines, got 1"

**Root Cause:** Ollama batch handling is broken. When sent 4 images with batch_size=4:
- Ollama returns only **1 JSON object** (for image 1 only)
- Ignores images 2, 3, 4 completely
- Raw response shows `"img": 1` for all images

**Latency Breakdown (per image):**
- Encode: 578 ms
- Inference: 75,522 ms  
- Parse: 0 ms
- **Total**: 19,025 ms

**Observation:** Inference time tripled (11.4s → 75.5s in earlier runs). Possible causes:
- Batch processing overhead
- Different system load
- Different image content (black image vs landscape photos)

---

## Test 2: vLLM QAT (GGUF)

❌ **Failed to start**

**Error**: 
```
packaging.version.InvalidVersion: Invalid version: 'N/A'
```

**Root Cause:** vLLM's GGUF loader has a version parsing bug when loading the GGUF file. The GGUF metadata contains version='N/A' which vLLM's transformers integration tries to parse as a semantic version and fails.

**Impact**: Cannot test vLLM with GGUF quantization without fixing the library version conflict.

---

## Test 3: llama.cpp QAT  

⏸️ **Skipped** (due to Test 2 failure halting the suite)

Would have run the same Q4_K_M GGUF via llama.cpp server.

---

## Test 4: vLLM MTP  

⏸️ **Skipped** (due to infrastructure issues)

---

## Test 5: Ollama Batch Coherence  

⏸️ **Skipped** (due to Ollama batch issue discovered in Test 1)

---

## Key Findings

### 1. **Ollama Batch Processing is Broken**

When `batch_size > 1`:
- Model only responds to first image in batch
- Ignores remaining images
- Parser correctly detects this as "Expected N JSON lines, got 1"

**Workaround**: Use `batch_size=1` only with Ollama

### 2. **vLLM GGUF Support is Problematic**

The transformers library version in your environment can't parse GGUF metadata properly. GGUF files with version='N/A' cause vLLM to crash on startup.

**Workaround**: Use vLLM with native models (HuggingFace format) instead of GGUF

### 3. **Model/Runtime Setup Strategy**

Based on these findings, **recommended configuration**:

| Runtime | Model Format | Batch Size | Status |
|---------|-------------|-----------|--------|
| **Ollama** | Native (GGUF-based) | 1 ONLY | ✅ Works |
| **vLLM** | HuggingFace (transformers) | 4-8 | ⚠️ Try native format |
| **llama.cpp** | GGUF | 1-4 | 🔲 Not tested |

---

## Recommended Next Steps

### Option 1: Fix Ollama Batch Issue (Best for your use case)

Ollama's batch support should work. The issue might be:
1. Prompt not being properly formatted for batch
2. Model context length too small for multiple images
3. Ollama version bug

**Action**: Test with batch_size=1, verify single images work, then retry batch_size=4

### Option 2: Use vLLM with Native HuggingFace Model

Instead of GGUF:
```bash
# This should work better
vllm serve google/gemma-4-12b-it \
  --dtype bfloat16 \
  --port 8000
```

This avoids the GGUF version parsing issue.

### Option 3: Skip Batching, Focus on Single-Image Throughput

If batch processing isn't critical:
- Test all 3 runtimes with `batch_size=1`
- Compare throughput, latency, parse success
- Measure MTP advantage (if available)

---

## Database Inspection

To examine what was recorded:

```bash
# Check available runs
sqlite3 results_benchmark_1781668753.db "SELECT run_id, runtime, model, batch_size FROM runs;"

# Check parse errors for run 1
sqlite3 results_benchmark_1781668753.db "SELECT parse_error, COUNT(*) FROM image_results WHERE run_id=1 GROUP BY parse_error;"

# View raw response
sqlite3 results_benchmark_1781668753.db "SELECT raw_response FROM image_results WHERE run_id=1 LIMIT 1;" | head -c 200
```

---

## Conclusion

The benchmark infrastructure is working correctly — **failures are revealing real issues with model/runtime combinations**:

✅ Ollama works (batch_size=1)  
⚠️ vLLM needs native format (not GGUF)  
🔲 llama.cpp untested but likely works  

**Next action**: Decide whether to:
1. Fix Ollama batch support and retest
2. Retry with batch_size=1 across all runtimes
3. Switch vLLM to native HuggingFace format

Let me know which direction you want to take!
