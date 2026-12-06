#!/usr/bin/env bash
set -eo pipefail

# Single-card Ascend 950 DeepSeek V4 CPU MoE on Model Runner V2.
CARD="${CARD:-${NPU:-0}}"
MODEL="${MODEL:-${MODEL_PATH:-/home/data/DeepSeek-V4-Flash-0731}}"
PORT="${PORT:-8144}"

[[ "$CARD" =~ ^[0-9]+$ ]] || { echo 'CARD must identify one container-visible NPU.' >&2; exit 2; }
[[ "$PORT" =~ ^[1-9][0-9]{0,4}$ ]] && (( PORT <= 65535 )) || {
    echo 'PORT must be between 1 and 65535.' >&2
    exit 2
}
[[ -r "$MODEL/model.safetensors.index.json" ]] || {
    printf 'Model index missing under %s\n' "$MODEL" >&2
    exit 2
}

# Initialize the same CANN and ATB runtime used by the test container.
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi="${ATB_CXX_ABI:-1}"

export ASCEND_RT_VISIBLE_DEVICES="$CARD"
export VLLM_USE_V2_MODEL_RUNNER=1
export TASK_QUEUE_ENABLE=1
export OMP_NUM_THREADS=1
export OMP_PROC_BIND=false
export VLLM_USE_FASTOKENS=1
ulimit -l unlimited

graph='{
  "mode": 0,
  "cudagraph_mode": "FULL_DECODE_ONLY",
  "cudagraph_capture_sizes": [8, 16, 24, 32]
}'

draft='{
  "method": "dspark",
  "num_speculative_tokens": 7,
  "enforce_eager": true,
  "enable_adaptive_verification": false
}'

# Preserve the native CPU MoE thread affinities after model warmup.
ascend='{
  "enable_cpu_binding": false,
  "expert_offload_config": {
    "enabled": true,
    "num_device_experts": 84,
    "cpu_moe": {
      "enabled": true,
      "cpuinfer_threads": 32,
      "max_num_tokens": 32,
      "lrc_enabled": true,
      "prefetch_enabled": true,
      "diagnostics_enabled": false
    }
  }
}'

# The historical service allowed four sequences. AISBench controls BS1.
args=(
    vllm serve "$MODEL"
    --host 127.0.0.1
    --port "$PORT"
    --served-model-name deepseek_v4
    --tensor-parallel-size 1
    --max-num-seqs 4
    --max-model-len 8192
    --max-num-batched-tokens 8192
    --gpu-memory-utilization 0.90
    --block-size 32
    --safetensors-load-strategy prefetch
    --tokenizer-mode deepseek_v4
    --reasoning-parser deepseek_v4
    --kv-cache-dtype fp8
    --attention_config.indexer_kv_dtype fp8
    --async-scheduling
    --compilation-config "$graph"
    --additional-config "$ascend"
    --speculative-config "$draft"
)

printf 'COMMAND'
printf ' %q' "${args[@]}"
printf '\n'
exec "${args[@]}"

