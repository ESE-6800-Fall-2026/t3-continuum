#!/usr/bin/env bash
set -eo pipefail

if [[ "$#" -lt 4 ]]; then
    printf 'usage: bash run_pressure_sweep.sh authors-checkout trace-dir results-dir seed [seed ...]\n' >&2
    exit 2
fi

checkout=$(cd -- "$1" && pwd)
trace_dir=$(cd -- "$2" && pwd)
mkdir -p -- "$3"
results=$(cd -- "$3" && pwd)
shift 3
seeds=("$@")
load=${CONTINUUM_SWEEP_LOAD:?}
manifest=${CONTINUUM_SWEEP_MANIFEST:?}
turns=${CONTINUUM_SWEEP_TURNS:?}
read -r -a modes <<< "${CONTINUUM_SWEEP_MODES:?}"
replay_options=()
if [[ -n "${CONTINUUM_SWEEP_SESSIONS:-}" ]]; then
    replay_options+=(--sessions "$CONTINUUM_SWEEP_SESSIONS")
fi
if [[ "$load" != pressure ]]; then
    replay_options+=(--shuffle-traces)
fi
experiment_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
server_pid=
receiver_pid=

stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$results/stages.log"; }

stop_process_group() {
    local pid=$1
    [[ -n "$pid" ]] || return 0
    kill -TERM -- "-$pid" 2>/dev/null || true
    for attempt in {1..12}; do
        if ! kill -0 -- "-$pid" 2>/dev/null; then
            break
        fi
        sleep 1
    done
    kill -KILL -- "-$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
}

cleanup() {
    stop_process_group "$server_pid"
    server_pid=
    stop_process_group "$receiver_pid"
    receiver_pid=
}

trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

run_cell() {
    local seed=$1 mode=$2
    local name=$seed-$load-$mode
    local run=$results/$name
    if [[ -f "$run/complete" ]]; then
        return 0
    fi
    if [[ -d "$run" ]]; then
        mv -- "$run" "$run.incomplete.$(date -u +%s)" || return 1
    fi
    mkdir -p "$run" || return 1
    export RUN_OUTPUT_DIR=$run
    setsid uv run --no-project --python 3.11 --with 'opentelemetry-proto==1.35.0' \
        python "$experiment_dir/collect_queue.py" "$run/queue.jsonl" > "$run/collector.log" 2>&1 < /dev/null &
    receiver_pid=$!
    # a previous server can hold gpu memory for a while after its process group
    # exits (slower with a large pinned lmcache buffer); vllm refuses to start
    # until enough is free.
    if command -v nvidia-smi >/dev/null; then
        for attempt in {1..90}; do
            used=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)
            [[ "$used" =~ ^[0-9]+$ ]] && (( used < 2048 )) && break
            sleep 2
        done
    fi
    stage "$name starting"
    setsid bash "$experiment_dir/serve.sh" "$mode" "$checkout" > "$run/server.log" 2>&1 < /dev/null &
    server_pid=$!
    local ready=0
    for attempt in {1..200}; do
        if curl -fsS --max-time 2 "http://127.0.0.1:8000/health" >/dev/null 2>&1; then
            ready=1
            break
        fi
        if ! kill -0 "$server_pid" 2>/dev/null; then break; fi
        sleep 3
    done
    if [[ "$ready" != 1 ]] || ! kill -0 "$receiver_pid" 2>/dev/null; then
        stage "$name startup failed"
        cleanup
        return 1
    fi
    stage "$name healthy"
    if ! timeout --foreground "${CONTINUUM_SWEEP_TIMEOUT:-360}" uv run --no-project --python 3.11 python "$experiment_dir/replay.py" --mode "$mode" \
        --manifest "$manifest" --load "$load" --seed "$seed" \
        --turns "$turns" --timeout "${CONTINUUM_REQUEST_TIMEOUT:-180}" \
        --max-model-len "$CONTINUUM_MAX_MODEL_LEN" --trace-dir "$trace_dir" \
        "${replay_options[@]}" \
        > "$run/replay.json" 2> "$run/replay.log"; then
        stage "$name replay failed"
        cleanup
        return 1
    fi
    sleep 6
    cleanup
    if ! PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$(dirname -- "$experiment_dir")" uv run --no-project --python 3.11 python -c \
        'from pathlib import Path; from sys import argv; from harness.summarize_pilot import summarize; summarize(Path(argv[1]), argv[2], argv[3])' \
        "$run" "$load" "$mode" > "$run/validation.log" 2>&1; then
        stage "$name telemetry failed"
        return 1
    fi
    touch "$run/complete" || return 1
    stage "$name complete"
}

# rotate the starting mode across the paired seeds.
for index in "${!seeds[@]}"; do
    for ((offset = 0; offset < ${#modes[@]}; offset++)); do
        mode=${modes[$(((index + offset) % ${#modes[@]}))]}
        if ! run_cell "${seeds[$index]}" "$mode"; then
            printf 'see logs under %s/%s-%s-%s\n' "$results" "${seeds[$index]}" "$load" "$mode" >&2
            exit 1
        fi
    done
done
if [[ "${CONTINUUM_PRESSURE_APPEND_NO_PIN:-0}" == 1 ]]; then
    for seed in "${seeds[@]}"; do
        run_cell "$seed" continuum-no-pin || exit 1
    done
fi
