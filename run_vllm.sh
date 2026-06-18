#!/bin/bash
# Start vLLM with QAT GGUF model (no re-download, uses cached version)

export HF_HOME=~/.cache/huggingface

# Find the cached GGUF model (new HF cache structure: models-- not hub/models--)
GGUF_PATH=$(ls ~/.cache/huggingface/models--igorls--gemma-4-12B-it-qat-q4_0-unquantized-heretic-GGUF/snapshots/*/*Q4_K_M.gguf 2>/dev/null | head -1)

if [ -z "$GGUF_PATH" ]; then
    echo "❌ GGUF model not cached yet. Downloading..."
    hf download igorls/gemma-4-12B-it-qat-q4_0-unquantized-heretic-GGUF --cache-dir ~/.cache/huggingface
    GGUF_PATH=$(ls ~/.cache/huggingface/hub/models--igorls--gemma-4-12B-it-qat-q4_0-unquantized-heretic-GGUF/snapshots/*/*.gguf 2>/dev/null | head -1)
fi

if [ -z "$GGUF_PATH" ]; then
    echo "❌ Failed to find or download GGUF model"
    exit 1
fi

echo "✅ Using cached GGUF: $GGUF_PATH"
echo "Starting vLLM on port 8000..."
echo ""

vllm serve "$GGUF_PATH" \
  --gpu-memory-utilization 0.90 \
  --max-model-len 8192 \
  --port 8000
