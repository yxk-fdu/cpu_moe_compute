#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
build=${1:?Usage: bash build.sh /absolute/new/build/directory}
[[ "$build" = /* && ! -e "$build" ]] || { echo "Choose a new absolute build directory" >&2; exit 2; }
python_bin=${PYTHON:-python}
args=()
if pybind_dir=$("$python_bin" -m pybind11 --cmakedir 2>/dev/null); then
    args+=("-Dpybind11_DIR=$pybind_dir")
fi
cmake -S "$src" -B "$build/cmake" -DCMAKE_BUILD_TYPE=Release \
    -DPython_EXECUTABLE="$(command -v "$python_bin")" "${args[@]}"
cmake --build "$build/cmake" --parallel "${CPUINFER_PARALLEL:-4}"
cmake --install "$build/cmake" --prefix "$build/package"
(cd "$build" && PYTHONPATH="$build/package" "$python_bin" -c 'from cpu_moe_compute import _kernels as e; assert e.moe.NZMOE and e.native_dispatch_api() and e.native_cpu_handle and e.available_worker_pool_cpus and hasattr(e.WorkerPoolConfig(), "subpool_cpus")')
echo "CPU_MOE_BUILD=$build/package"
