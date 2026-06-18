#!/bin/bash
# Start llama.cpp with GGUF QAT model (no re-download, uses cached version)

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

# Build llama.cpp if not already built
if [ ! -f "/tmp/llama.cpp/build/bin/llama-server" ]; then
    echo "Building llama.cpp..."
    cd /tmp/llama.cpp
    cmake -B build -DGGML_CUDA=ON -q
    cmake --build build --config Release -j$(nproc) -q
fi

echo "✅ Using cached GGUF: $GGUF_PATH"
echo "Starting llama.cpp on port 8080..."
echo ""

/tmp/llama.cpp/build/bin/llama-server \
  -m "$GGUF_PATH" \
  --host 0.0.0.0 \
  --port 8080 \
  -ngl 99 \
  --ctx-size 8192
