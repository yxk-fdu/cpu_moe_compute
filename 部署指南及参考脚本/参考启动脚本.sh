#!/usr/bin/env bash
# Single-card DeepSeek V4 CPU MoE on Model Runner V2 (vllm-ascend PR #23993).
# This baseline has no hot-expert table loader. LRC starts with zero scores.
set -eo pipefail

: "${WORKSPACE:?Set WORKSPACE to the directory containing the source checkouts}"
: "${LOG_ROOT:?Set LOG_ROOT to the run log directory}"
CARD=${CARD:-${NPU:-}}
MODEL=${MODEL:-${MODEL_PATH:-}}
: "${CARD:?Set CARD to the verified container-visible NPU ID}"
: "${MODEL:?Set MODEL to the DeepSeek V4 checkpoint directory}"

PORT=${PORT:-8144}
BS=${BS:-1}
CPU_THREADS=${CPU_THREADS:-32}
CPU_MOE_DIAGNOSTICS=${CPU_MOE_DIAGNOSTICS:-0}
CPU_MOE_CHECK_ONLY=${CPU_MOE_CHECK_ONLY:-0}

case "$BS" in 1|4) ;; *) echo 'BS must be 1 or 4' >&2; exit 2 ;; esac
[[ "$CARD" =~ ^[0-9]+$ ]] || { echo 'CARD must identify one NPU' >&2; exit 2; }
[[ "$PORT" =~ ^[1-9][0-9]{0,4}$ ]] && (( PORT <= 65535 )) || {
    echo 'PORT must be between 1 and 65535' >&2; exit 2;
}
[[ "$CPU_THREADS" == auto || "$CPU_THREADS" =~ ^[1-9][0-9]*$ ]] || {
    echo 'CPU_THREADS must be a positive integer or auto' >&2; exit 2;
}
for flag in "$CPU_MOE_DIAGNOSTICS" "$CPU_MOE_CHECK_ONLY"; do
    [[ "$flag" == 0 || "$flag" == 1 ]] || { echo 'CPU MoE flags must be 0 or 1' >&2; exit 2; }
done

export ASCEND_REPO=${ASCEND_REPO:-$WORKSPACE/vllm-ascend}
export VLLM_REPO=${VLLM_REPO:-$WORKSPACE/vllm}
export CPU_MOE_REPO=${CPU_MOE_REPO:-$WORKSPACE/cpu_moe_compute}
export MODEL CARD PORT BS CPU_THREADS CPU_MOE_DIAGNOSTICS

if ! python3 -c 'import acl' >/dev/null 2>&1; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi

export ASCEND_RT_VISIBLE_DEVICES="$CARD"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1 VLLM_LOGGING_LEVEL=INFO
export ASCEND_CONNECT_TIMEOUT=10000 ASCEND_TRANSFER_TIMEOUT=10000
export VLLM_ENGINE_READY_TIMEOUT_S=10000 VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000

mkdir -p "$LOG_ROOT"
RUN_DIR=$(mktemp -d "$(realpath "$LOG_ROOT")/v2-bs${BS}-$(date +%Y%m%d-%H%M%S).XXXXXX")
export RUN_DIR
exec > >(tee -a "$RUN_DIR/server.log") 2>&1

GRAPH='{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,3,4,8,16,24,32,48]}'
DRAFT='{"method":"dspark","num_speculative_tokens":7,"enforce_eager":true,"enable_adaptive_verification":false}'
export GRAPH DRAFT

python3 - <<'PY'
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import subprocess

run = Path(os.environ["RUN_DIR"])
pins = {
    "ASCEND_REPO": "97831c71bb24754ec7d130ac748e0e7029049d98",
    "VLLM_REPO": "65ada0c40e18d1100deee9c3deb351326a309e82",
    # Pin the wheel sources independently of this launcher's own commit.
    "CPU_MOE_REPO": "39b924d77905af2e060097bce0773c740fbfb51a",
}
for key, expected in pins.items():
    repo = Path(os.environ[key]).resolve()
    head = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    actual = head
    if key == "CPU_MOE_REPO":
        actual = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD:cpu_moe/backend"], text=True).strip()
    if actual != expected:
        raise SystemExit(f"{key}: expected {expected}, found {actual} at {head}")
    status = subprocess.check_output(["git", "-C", repo, "status", "--porcelain"], text=True)
    print(f"{key} {head} {repo}")
    (run / f"{key.lower()}-status.txt").write_text(status)

model = Path(os.environ["MODEL"])
config = json.loads((model / "config.json").read_text())
if (
    config.get("model_type") != "deepseek_v4"
    or config.get("expert_dtype") != "fp4"
    or config.get("hidden_act") != "silu"
    or config.get("swiglu_limit") != 10.0
    or not config.get("num_nextn_predict_layers")
):
    raise SystemExit("Expected DeepSeek V4 with FP4 experts, SwiGLU clamp 10 and DSpark weights")
weights = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
if not any(key.startswith("mtp.") for key in weights):
    raise SystemExit("Checkpoint index has no DSpark/MTP weights")
missing = sorted(name for name in set(weights.values()) if not (model / name).is_file())
if missing:
    raise SystemExit(f"Missing checkpoint shards: {missing}")

import acl
import torch
import torch_npu
import vllm
import vllm_ascend
from cpu_moe_compute import _kernels
from cpu_moe_compute._dispatch import NativeHostPlanner
from vllm_ascend.ascend_config import ExpertOffloadConfig

if metadata.version("cpu-moe-compute") != "0.3.1":
    raise SystemExit("Expected the Ascend-enabled cpu-moe-compute 0.3.1 wheel")

for module, key in ((vllm, "VLLM_REPO"), (vllm_ascend, "ASCEND_REPO")):
    if not Path(module.__file__).resolve().is_relative_to(Path(os.environ[key]).resolve()):
        raise SystemExit(f"Unexpected {module.__name__} import: {module.__file__}")
for name in ("native_dispatch_api", "native_cpu_handle", "available_worker_pool_cpus"):
    if not hasattr(_kernels, name):
        raise SystemExit(f"Missing CPU MoE native interface: {name}")
if not hasattr(_kernels.moe, "NZMOE"):
    raise SystemExit("CPU MoE native module lacks NZMOE")

print(f"Architecture: {platform.machine()}")
for name in ("vllm", "vllm-ascend", "torch", "torch-npu", "cpu-moe-compute"):
    print(f"{name} version: {metadata.version(name)}")
for module in (acl, torch, torch_npu, vllm, vllm_ascend, _kernels):
    print(f"{module.__name__} path: {module.__file__}")
print(f"Native planner: {NativeHostPlanner.__module__}")
print(f"CANN home: {os.environ.get('ASCEND_HOME_PATH', 'unset')}")
for line in Path("/proc/self/status").read_text().splitlines():
    if line.startswith(("Cpus_allowed_list:", "Mems_allowed_list:")):
        print(line)

if torch.npu.device_count() != 1:
    raise SystemExit("Expected exactly one visible NPU after applying CARD")
device_name = torch.npu.get_device_name(0)
if "950" not in device_name:
    raise SystemExit(f"Expected Ascend 950, found {device_name}")
print(f"Selected NPU {os.environ['CARD']} -> logical npu:0 ({device_name})")

threads = os.environ["CPU_THREADS"]
cpu = dict(enabled=True, max_num_tokens=48, lrc_enabled=True,
           prefetch_enabled=True, prefetch_max_transfers=1)
if threads != "auto":
    cpu["cpuinfer_threads"] = int(threads)
if os.environ["CPU_MOE_DIAGNOSTICS"] == "1":
    cpu.update(diagnostics_enabled=True, diagnostics_dir=str(run / "cpu-diagnostics"))

# CPU and H2D costs are calibrated at startup. Keep the PR defaults for the
# single threadpool, admission transfer cap and uncalibrated NPU fixed cost.
offload = dict(enabled=True, num_device_experts=84, cpu_moe=cpu)
effective = ExpertOffloadConfig(**offload).cpu_moe
print(f"CPU MoE defaults: pools={effective.threadpool_count}, "
      f"max_transfers={effective.balance_max_transfers}, fixed_us={effective.balance_npu_fixed_us}")
print("Hot expert preload: unsupported by this V2 baseline")
additional = dict(enable_cpu_binding=False, expert_offload_config=offload)
(run / "additional-config.json").write_text(json.dumps(additional) + "\n")
(run / "launch-config.json").write_text(json.dumps({
    "card": os.environ["CARD"], "model": str(model), "port": int(os.environ["PORT"]),
    "batch_size": int(os.environ["BS"]), "compilation": json.loads(os.environ["GRAPH"]),
    "speculative": json.loads(os.environ["DRAFT"]), "additional": additional,
}, indent=2) + "\n")
PY

if [[ "$CPU_MOE_CHECK_ONLY" == 1 ]]; then
    echo "Preflight complete; service not started. Run directory: $RUN_DIR"
    exit 0
fi

ulimit -l unlimited
args=(
    vllm serve "$MODEL" --host 0.0.0.0 --port "$PORT" --served-model-name deepseek_v4
    --dtype bfloat16 --tensor-parallel-size 1 --data-parallel-size 1 --pipeline-parallel-size 1
    --no-async-scheduling --seed 1024 --max-num-seqs "$BS"
    --max-model-len 267000 --max-num-batched-tokens 32000 --enable-prefix-caching
    --gpu-memory-utilization 0.94 --kv-cache-dtype fp8 --trust-remote-code
    --tokenizer-mode deepseek_v4 --tool-call-parser deepseek_v4 --enable-auto-tool-choice
    --reasoning-parser deepseek_v4 --aggregate-engine-logging --api-server-count 1
    --safetensors-load-strategy prefetch --shutdown-timeout 60
    --compilation-config "$GRAPH" --speculative-config "$DRAFT"
    --additional-config "$(cat "$RUN_DIR/additional-config.json")"
)
printf '%q ' "${args[@]}" > "$RUN_DIR/command.sh"
printf '\n' >> "$RUN_DIR/command.sh"
exec "${args[@]}"
