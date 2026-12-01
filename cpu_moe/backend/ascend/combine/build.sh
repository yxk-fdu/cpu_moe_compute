#!/usr/bin/env bash
# Standalone mapped-DRAM copy kernel; source CANN before invoking.
set -euo pipefail
SRC=$(cd "$(dirname "$0")" && pwd)
BUILD=${1:?Usage: build.sh /absolute/build/directory}
SOC=${2:-ascend950pr_9599}
: "${ASCEND_HOME_PATH:?Source the CANN set_env.sh first}"
export CMAKE_GENERATOR="Unix Makefiles"
cmake -S "$SRC" -B "$BUILD" -DSOC_VERSION="$SOC" -DCMAKE_BUILD_TYPE=Release -DASCEND_HOME_PATH="$ASCEND_HOME_PATH"
cmake --build "$BUILD" -j4
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
TD=$("${PYTHON:-python}" -c 'import torch,os; print(os.path.dirname(torch.__file__))')
ND=$("${PYTHON:-python}" -c 'import importlib.util,os; print(os.path.dirname(importlib.util.find_spec("torch_npu").origin))')
ABI=$("${PYTHON:-python}" -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
g++ -shared -fPIC -std=c++17 -O2 -D_GLIBCXX_USE_CXX11_ABI="$ABI" \
 -I"$ASCEND_HOME_PATH/include" -I"$TD/include" -I"$TD/include/torch/csrc/api/include" \
 -I"$ND/include" -I"$SRC" "$SRC/dispatch.cpp" \
 -L"$BUILD/lib" -lcpu_moe_mapped_combine -L"$TD/lib" -ltorch -lc10 -ltorch_python -L"$ND/lib" -ltorch_npu \
 -Wl,-rpath,'$ORIGIN' -Wl,-rpath,"$TD/lib" -Wl,-rpath,"$ND/lib" \
 -o "$BUILD/lib/libcpu_moe_mapped_combine_dispatch.so"
