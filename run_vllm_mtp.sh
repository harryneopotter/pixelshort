#!/bin/bash
# Start vLLM with MTP model (no re-download, uses cached version)

export HF_HOME=~/.cache/huggingface

# Find the cached MTP model path
MODEL_PATH=$(ls -d ~/.cache/huggingface/hub/models--sakamakismile--gemma-4-12B-coder-fable5-composer2.5-MTP-NVFP4/snapshots/*/ 2>/dev/null | head -1)

if [ -z "$MODEL_PATH" ]; then
    echo "❌ Model not cached yet. Downloading..."
    hf download sakamakismile/gemma-4-12B-coder-fable5-composer2.5-MTP-NVFP4 --cache-dir ~/.cache/huggingface
    MODEL_PATH=$(ls -d ~/.cache/huggingface/hub/models--sakamakismile--gemma-4-12B-coder-fable5-composer2.5-MTP-NVFP4/snapshots/*/ 2>/dev/null | head -1)
fi

if [ -z "$MODEL_PATH" ]; then
    echo "❌ Failed to find or download model"
    exit 1
fi

echo "✅ Using cached MTP model: $MODEL_PATH"
echo "Starting vLLM with MTP on port 8000..."
echo ""

vllm serve "$MODEL_PATH" \
  --gpu-memory-utilization 0.90 \
  --max-model-len 8192 \
  --port 8000
