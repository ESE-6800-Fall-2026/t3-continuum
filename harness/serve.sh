#!/usr/bin/env bash
set -euo pipefail

mode=$1
checkout=$2
shift 2
harness=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
model=NousResearch/Meta-Llama-3.1-8B-Instruct
revision=d10aef7999a2b5ba950ab3974312feeedbfe0b77
dependencies=(--with 'vllm==0.10.2')
mode_args=()

case "$mode" in
    vllm) ;;
    cpu-offload)
        dependencies+=(--with "${CONTINUUM_LMCACHE_WHEEL:?missing patched lmcache wheel}")
        export LMCACHE_TRACK_USAGE=false LMCACHE_LOCAL_CPU=True LMCACHE_MAX_LOCAL_CPU_SIZE=5
        mode_args+=(--kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}')
        ;;
    continuum-preview|continuum-no-pin|continuum-adaptive|continuum-adaptive-release)
        if [[ $(git -C "$checkout" rev-parse HEAD) != 316a58794a6ff86b216e579b74fd56ed0c5a911f ]]; then
            printf 'the continuum checkout must be at 316a5879\n' >&2
            exit 1
        fi
        for patch in "$harness"/continuum-replay-{tool-name,pin-events,pin-toggle}.patch \
            "$harness"/continuum-adaptive-ttl.patch; do
            if ! git -C "$checkout" apply --reverse --check "$patch" 2>/dev/null; then
                git -C "$checkout" apply "$patch"
            fi
        done
        cp -- "$harness/adaptive_ttl.py" "$checkout/vllm/v1/core/adaptive_ttl.py"
        dependencies=(--with-editable "$checkout")
        mode_args+=(--scheduling-policy continuum)
        unset CONTINUUM_FROZEN_TTL_SECONDS
        export CONTINUUM_DISABLE_KV_PINNING=0 CONTINUUM_TTL_POLICY=fixed CONTINUUM_PAPER_EVICTION=0
        case "$mode" in
            continuum-no-pin) export CONTINUUM_DISABLE_KV_PINNING=1 ;;
            continuum-adaptive|continuum-adaptive-release)
                for variable in CONTINUUM_PREFILL_PROFILE CONTINUUM_TOOL_HISTORY; do
                    if [[ ! -f "${!variable:-}" ]]; then
                        printf '%s must name an existing file for %s\n' "$variable" "$mode" >&2
                        exit 1
                    fi
                done
                export CONTINUUM_TTL_POLICY=adaptive
                if [[ "$mode" == continuum-adaptive-release ]]; then
                    export CONTINUUM_PAPER_EVICTION=1
                fi
                ;;
        esac
        ;;
    *) printf 'unknown serving mode: %s\n' "$mode" >&2; exit 2 ;;
esac

if [[ -n "${CONTINUUM_MAX_NUM_SEQS:-}" ]]; then
    mode_args+=(--max-num-seqs "$CONTINUUM_MAX_NUM_SEQS")
fi
export VLLM_USE_V1=1 VLLM_NO_USAGE_STATS=1
export OTEL_EXPORTER_OTLP_TRACES_PROTOCOL=http/protobuf
run=(uv run --no-project --python 3.11 --with 'transformers==4.56.2' --with 'hf-transfer==0.1.9'
    --with 'opentelemetry-exporter-otlp-proto-http==1.35.0' "${dependencies[@]}")

if [[ "${1:-}" == prepare ]]; then
    exec "${run[@]}" python -c 'import vllm; print("vllm", vllm.__version__)'
fi
exec "${run[@]}" vllm serve \
    "$model" --revision "$revision" --tokenizer-revision "$revision" \
    --host 127.0.0.1 --port 8000 --otlp-traces-endpoint http://127.0.0.1:4318/v1/traces \
    --tensor-parallel-size 1 --block-size 16 --dtype bfloat16 \
    --max-model-len "$CONTINUUM_MAX_MODEL_LEN" --num-gpu-blocks-override "$CONTINUUM_GPU_BLOCKS" \
    --enable-prefix-caching --enable-prompt-tokens-details \
    --enable-chunked-prefill --max-num-batched-tokens "$CONTINUUM_BATCHED_TOKENS" \
    "${mode_args[@]}"
