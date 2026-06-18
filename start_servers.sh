#!/bin/bash
# Start all three inference servers for benchmarking.
# Delegates to run_vllm.sh / run_llamacpp.sh so command flags live in one place.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "Starting PixelSort benchmark servers..."
echo ""

if [ -z "$TMUX" ]; then
    echo "⚠️  Recommended: Run this in tmux so you can manage multiple servers"
    echo "   tmux new-session -d -s benchmark"
    echo "   tmux send-keys -t benchmark:0 'source ${SCRIPT_DIR}/start_servers.sh' Enter"
    echo ""
fi

# Terminal 1: Ollama
echo "🔧 [1/3] Starting Ollama (port 11434)..."
ollama serve &
OLLAMA_PID=$!
sleep 2

# Terminal 2: vLLM (delegates to run_vllm.sh — keeps QAT GGUF logic in one place)
echo "🔧 [2/3] Starting vLLM (port 8000)..."
bash "${SCRIPT_DIR}/run_vllm.sh" &
VLLM_PID=$!
sleep 3

# Terminal 3: llama.cpp (delegates to run_llamacpp.sh — handles build + cache)
echo "🔧 [3/3] Starting llama.cpp (port 8080)..."
bash "${SCRIPT_DIR}/run_llamacpp.sh" &
LLAMACPP_PID=$!
sleep 2

echo ""
echo "✅ Servers started!"
echo ""
echo "Testing connectivity..."
sleep 1

echo -n "  Ollama:    "
curl -s http://localhost:11434/api/tags > /dev/null && echo "✅" || echo "❌"

echo -n "  vLLM:      "
curl -s http://localhost:8000/v1/models > /dev/null && echo "✅" || echo "❌"

echo -n "  llama.cpp: "
curl -s http://localhost:8080/v1/models > /dev/null && echo "✅" || echo "❌"

echo ""
echo "Ready to run benchmarks! In another terminal:"
echo ""
echo "  export IMAGE_DIR=/path/to/your/images"
echo ""
echo "  # Ollama QAT baseline"
echo "  python3 ${SCRIPT_DIR}/benchmark.py --config ${SCRIPT_DIR}/config.yaml \\"
echo "    --profile ollama_qat_baseline --images \"\$IMAGE_DIR\" --max-images 10 \\"
echo "    --notes \"Ollama QAT smoke\""
echo ""
echo "  # vLLM QAT GGUF (matches config.yaml vllm_qat_gguf profile)"
echo "  python3 ${SCRIPT_DIR}/benchmark.py --config ${SCRIPT_DIR}/config.yaml \\"
echo "    --profile vllm_qat_gguf --images \"\$IMAGE_DIR\" --max-images 10 \\"
echo "    --notes \"vLLM QAT smoke\""
echo ""
echo "  # Or run the full QAT vs MTP suite:"
echo "  bash ${SCRIPT_DIR}/run_all_benchmarks.sh"
echo ""
echo "Press Ctrl+C to stop all servers."
echo ""

wait
