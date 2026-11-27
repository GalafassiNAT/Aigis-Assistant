#!/usr/bin/env bash
# Script de inicializacao do LLM Brain da Aigis no Linux (Vulkan / Flash Attention)
# Suporta dois perfis via LLAMA_PROFILE:
#   - fast (padrao): Qwen2.5-7B 100% na VRAM da GPU (f16 KV + FA ON + cache-reuse 256)
#   - moe          : Modelo MoE grande hibrido (Attention/KV na GPU + Experts na CPU/RAM)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLAMA_PROFILE="${LLAMA_PROFILE:-fast}"
LLAMA_THREADS="${LLAMA_THREADS:-8}"
LLAMA_FLASH_ATTN="${LLAMA_FLASH_ATTN:-on}"
LLAMA_CACHE_REUSE="${LLAMA_CACHE_REUSE:-256}"
LLAMA_CONTEXT="${LLAMA_CONTEXT:-8192}"
LLAMA_NICE="${LLAMA_NICE:-0}"

if [ "$LLAMA_PROFILE" = "moe" ]; then
    DEFAULT_MOE_MODEL=""
    for cand in "$SCRIPT_DIR"/models/*gemma-4*A4B*.gguf "$SCRIPT_DIR"/models/*30B*A3B*.gguf "$SCRIPT_DIR"/models/*moe*.gguf; do
        if [ -f "$cand" ]; then
            DEFAULT_MOE_MODEL="$cand"
            break
        fi
    done
    MODEL_PATH="${LLAMA_MODEL_PATH:-${DEFAULT_MOE_MODEL:-$SCRIPT_DIR/models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf}}"
    LLAMA_KV_CACHE_TYPE="${LLAMA_KV_CACHE_TYPE:-q8_0}"
    LLAMA_CPU_MOE="${LLAMA_CPU_MOE:-all}"
else
    MODEL_PATH="${LLAMA_MODEL_PATH:-$SCRIPT_DIR/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf}"
    LLAMA_KV_CACHE_TYPE="${LLAMA_KV_CACHE_TYPE:-f16}"
fi

# Procura binario do llama-server
LLAMA_BIN="${LLAMA_SERVER_BIN:-}"
if [ -z "$LLAMA_BIN" ]; then
    if [ -f "$HOME/Projects/llama.cpp/build/bin/llama-server" ]; then
        LLAMA_BIN="$HOME/Projects/llama.cpp/build/bin/llama-server"
    elif command -v llama-server &>/dev/null; then
        LLAMA_BIN="$(command -v llama-server)"
    else
        echo "[ERRO] llama-server nao encontrado!"
        echo "Defina LLAMA_SERVER_BIN=/caminho/para/llama-server"
        exit 1
    fi
fi

if [ ! -f "$MODEL_PATH" ]; then
    echo "[ERRO] Modelo GGUF nao encontrado em: $MODEL_PATH"
    if [ "$LLAMA_PROFILE" = "moe" ]; then
        echo "Baixe com: /home/nora/micromamba/envs/aigis/bin/python tests/benchmark_moe_ablation.py --download UD-Q4_K_XL"
    fi
    exit 1
fi

EXTRA_ARGS=()
if [ "$LLAMA_PROFILE" = "moe" ]; then
    if [ -n "${LLAMA_OVERRIDE_TENSOR:-}" ]; then
        EXTRA_ARGS+=(-ot "$LLAMA_OVERRIDE_TENSOR")
    elif [ "$LLAMA_CPU_MOE" = "all" ]; then
        EXTRA_ARGS+=(--cpu-moe)
    elif [ "$LLAMA_CPU_MOE" != "0" ]; then
        EXTRA_ARGS+=(--n-cpu-moe "$LLAMA_CPU_MOE")
    fi
fi
if [ -n "${LLAMA_REASONING:-}" ]; then
    EXTRA_ARGS+=(--reasoning "$LLAMA_REASONING")
fi
if [ -n "${LLAMA_REASONING_BUDGET:-}" ]; then
    EXTRA_ARGS+=(--reasoning-budget "$LLAMA_REASONING_BUDGET")
fi

echo "============================================================"
echo " INICIANDO CEREBRO NEURAL DA AIGIS (Perfil: $LLAMA_PROFILE)"
echo "============================================================"
echo "Binario:  $LLAMA_BIN"
echo "Modelo:   $MODEL_PATH"
echo "Porta:    8080 | Offload: -ngl 99 | Contexto: $LLAMA_CONTEXT"
echo "Perf:     threads=$LLAMA_THREADS | FA=$LLAMA_FLASH_ATTN | KV=$LLAMA_KV_CACHE_TYPE | cache-reuse=$LLAMA_CACHE_REUSE | nice=$LLAMA_NICE"
if [ "$LLAMA_PROFILE" = "moe" ]; then
    echo "MoE:      cpu_moe=${LLAMA_CPU_MOE} | override_tensor=${LLAMA_OVERRIDE_TENSOR:-auto} | reasoning=${LLAMA_REASONING:-auto} (budget=${LLAMA_REASONING_BUDGET:-default})"
fi
echo "============================================================"
echo

exec nice -n "$LLAMA_NICE" "$LLAMA_BIN" \
    -m "$MODEL_PATH" \
    --port 8080 \
    -ngl 99 \
    --alias qwen-coder \
    -c "$LLAMA_CONTEXT" \
    -np 1 \
    -t "$LLAMA_THREADS" \
    -fa "$LLAMA_FLASH_ATTN" \
    -ctk "$LLAMA_KV_CACHE_TYPE" \
    -ctv "$LLAMA_KV_CACHE_TYPE" \
    --cache-reuse "$LLAMA_CACHE_REUSE" \
    -b 2048 \
    -ub 512 \
    "${EXTRA_ARGS[@]}"
