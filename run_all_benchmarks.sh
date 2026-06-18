#!/bin/bash
# Sequential benchmark runner: QAT vs MTP comparison
# Records all results and generates comparison report at the end

set -e

IMAGES_DIR="/home/ryzenimg/Documents/Nikon Z6 backup 2021 onwards"
MAX_IMAGES=30
DB="results_benchmark_$(date +%s).db"

echo "═══════════════════════════════════════════════════════════════"
echo "  PixelSort Benchmark: QAT vs MTP Comparison"
echo "  Started: $(date)"
echo "  Database: $DB"
echo "═══════════════════════════════════════════════════════════════"
echo ""

# Check GGUF is cached (new HF cache structure)
echo "Checking model caches..."
if [ ! -f "$(ls ~/.cache/huggingface/models--igorls--gemma-4-12B-it-qat-q4_0-unquantized-heretic-GGUF/snapshots/*/*Q4_K_M.gguf 2>/dev/null | head -1)" ]; then
    echo "⚠️  GGUF still downloading, waiting..."
    while [ ! -f "$(ls ~/.cache/huggingface/models--igorls--gemma-4-12B-it-qat-q4_0-unquantized-heretic-GGUF/snapshots/*/*Q4_K_M.gguf 2>/dev/null | head -1)" ]; do
        sleep 5
        echo -n "."
    done
    echo " ✅"
fi

# ============================================================================
# PHASE 1: QAT QUANTIZATION COMPARISON (same model, different runtimes)
# ============================================================================

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  PHASE 1: QAT Quantization — Runtime Comparison"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# Test 1: Ollama QAT
echo "[Test 1/5] Ollama QAT baseline..."
echo "  Starting Ollama..."
ollama serve > /tmp/ollama.log 2>&1 &
OLLAMA_PID=$!
sleep 3

echo "  Running benchmark..."
python3 benchmark.py --config config.yaml --profile ollama_qat_baseline \
  --images "$IMAGES_DIR" --max-images $MAX_IMAGES \
  --db "$DB" \
  --notes "phase1_test1_ollama_qat_baseline"

echo "  Stopping Ollama..."
kill $OLLAMA_PID 2>/dev/null || true
sleep 2

echo "✅ Test 1 complete"
echo ""

# Test 2: vLLM QAT
echo "[Test 2/5] vLLM QAT (same model as Test 1)..."
echo "  Starting vLLM..."
bash run_vllm.sh > /tmp/vllm.log 2>&1 &
VLLM_PID=$!
sleep 5

echo "  Running benchmark..."
python3 benchmark.py --config config.yaml --profile vllm_qat_gguf \
  --images "$IMAGES_DIR" --max-images $MAX_IMAGES \
  --db "$DB" \
  --notes "phase1_test2_vllm_qat_gguf"

echo "  Stopping vLLM..."
kill $VLLM_PID 2>/dev/null || true
sleep 2

echo "✅ Test 2 complete"
echo ""

# Test 3: llama.cpp QAT
echo "[Test 3/5] llama.cpp QAT (same model)..."
echo "  Starting llama.cpp..."
bash run_llamacpp.sh > /tmp/llamacpp.log 2>&1 &
LLAMACPP_PID=$!
sleep 3

echo "  Running benchmark..."
python3 benchmark.py --config config.yaml --profile llamacpp_qat_gguf \
  --images "$IMAGES_DIR" --max-images $MAX_IMAGES \
  --db "$DB" \
  --notes "phase1_test3_llamacpp_qat_gguf"

echo "  Stopping llama.cpp..."
kill $LLAMACPP_PID 2>/dev/null || true
sleep 2

echo "✅ Test 3 complete"
echo ""

# ============================================================================
# PHASE 2: MTP vs QAT (same runtime, different quantizations)
# ============================================================================

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  PHASE 2: MTP vs QAT — Quantization Advantage"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# Test 4: vLLM MTP
echo "[Test 4/5] vLLM MTP (faster tokens)..."
echo "  Starting vLLM with MTP..."
bash run_vllm_mtp.sh > /tmp/vllm_mtp.log 2>&1 &
VLLM_MTP_PID=$!
sleep 5

echo "  Running benchmark..."
python3 benchmark.py --config config.yaml --profile vllm_mtp_nvfp4 \
  --images "$IMAGES_DIR" --max-images $MAX_IMAGES \
  --db "$DB" \
  --notes "phase2_test4_vllm_mtp_nvfp4"

echo "  Stopping vLLM MTP..."
kill $VLLM_MTP_PID 2>/dev/null || true
sleep 2

echo "✅ Test 4 complete"
echo ""

# ============================================================================
# PHASE 3: BATCH COHERENCE
# ============================================================================

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  PHASE 3: Batch Coherence"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# Test 5: Ollama batch=8
echo "[Test 5/5] Ollama QAT batch=8 (coherence test)..."
echo "  Starting Ollama..."
ollama serve > /tmp/ollama2.log 2>&1 &
OLLAMA2_PID=$!
sleep 3

echo "  Running benchmark..."
python3 benchmark.py --config config.yaml --profile ollama_qat_batch8 \
  --images "$IMAGES_DIR" --max-images $MAX_IMAGES \
  --db "$DB" \
  --notes "phase3_test5_ollama_qat_batch8_coherence"

echo "  Stopping Ollama..."
kill $OLLAMA2_PID 2>/dev/null || true
sleep 2

echo "✅ Test 5 complete"
echo ""

# ============================================================================
# GENERATE REPORTS
# ============================================================================

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  GENERATING COMPARISON REPORTS"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

echo "📊 THROUGHPUT COMPARISON"
echo "────────────────────────────────────────────────────────────"
python3 report.py --report throughput --db "$DB"

echo ""
echo "📊 FAILURE ANALYSIS"
echo "────────────────────────────────────────────────────────────"
python3 report.py --report failures --db "$DB"

echo ""
echo "📊 BATCH COHERENCE (Skip Rate)"
echo "────────────────────────────────────────────────────────────"
python3 report.py --report skip --db "$DB"

echo ""
echo "📊 RUNTIME COMPARISON: Ollama vs vLLM vs llama.cpp (QAT)"
echo "────────────────────────────────────────────────────────────"
python3 report.py --report diff --run-a 1 --run-b 2 --db "$DB" --limit 5

echo ""
echo "📊 QUANTIZATION ADVANTAGE: vLLM QAT vs MTP"
echo "────────────────────────────────────────────────────────────"
python3 report.py --report diff --run-a 2 --run-b 4 --db "$DB" --limit 5

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  ✅ BENCHMARK SUITE COMPLETE"
echo "═══════════════════════════════════════════════════════════════"
echo ""
echo "Results database: $DB"
echo "View results anytime with:"
echo "  python3 report.py --report throughput --db $DB"
echo "  python3 report.py --report skip --db $DB"
echo ""
echo "Completed: $(date)"
echo ""
