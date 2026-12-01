# Build against the same Torch, torch_npu and CANN used by the serving worker.
set(CPU_MOE_SOC_VERSION "ascend950pr_9599" CACHE STRING "AscendC target SoC")
if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    message(FATAL_ERROR "Source the matching CANN set_env.sh before building")
endif()
set(cann "$ENV{ASCEND_HOME_PATH}")
execute_process(COMMAND "${CMAKE_COMMAND}" -E env TORCH_DEVICE_BACKEND_AUTOLOAD=0 "${Python_EXECUTABLE}" -c
    "import torch; from importlib.util import find_spec; from pathlib import Path; print(Path(torch.__file__).parent, Path(find_spec('torch_npu').origin).parent, int(torch._C._GLIBCXX_USE_CXX11_ABI), sep=chr(10))"
    OUTPUT_VARIABLE paths OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE status)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "Could not query the worker's torch and torch_npu installation")
endif()
string(REPLACE "\n" ";" paths "${paths}")
list(GET paths 0 torch_dir)
list(GET paths 1 npu_dir)
list(GET paths 2 torch_abi)

pybind11_add_module(_dispatch NO_EXTRAS bindings/dispatch.cpp transfer/weight_dma.cpp)
target_include_directories(_dispatch PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(_dispatch PRIVATE -ffp-contract=off)
target_link_libraries(_dispatch PRIVATE Threads::Threads ${CMAKE_DL_LIBS})

pybind11_add_module(_stream_wait NO_EXTRAS transfer/stream_wait.cpp)
target_include_directories(_stream_wait PRIVATE "${torch_dir}/include" "${torch_dir}/include/torch/csrc/api/include"
    "${npu_dir}/include" "${cann}/include")
target_compile_definitions(_stream_wait PRIVATE _GLIBCXX_USE_CXX11_ABI=${torch_abi})
target_link_directories(_stream_wait PRIVATE "${npu_dir}/lib" "${torch_dir}/lib" "${cann}/lib64")
target_link_libraries(_stream_wait PRIVATE torch_npu c10 ascendcl)
install(TARGETS _dispatch _stream_wait LIBRARY DESTINATION cpu_moe_compute)

set(combine_build "${CMAKE_CURRENT_BINARY_DIR}/ascendc_make")
set(kernel "${combine_build}/lib/libcpu_moe_mapped_combine.so")
set(dispatch "${combine_build}/lib/libcpu_moe_mapped_combine_dispatch.so")
add_custom_command(OUTPUT "${kernel}" "${dispatch}"
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHON=${Python_EXECUTABLE}" bash
        "${CMAKE_CURRENT_SOURCE_DIR}/transfer/mapped_combine/build.sh" "${combine_build}" "${CPU_MOE_SOC_VERSION}"
    DEPENDS transfer/mapped_combine/build.sh transfer/mapped_combine/CMakeLists.txt transfer/mapped_combine/config_ascendc.cmake transfer/mapped_combine/dispatch.cpp transfer/mapped_combine/mapped_combine.cpp
    VERBATIM)
add_custom_target(mapped_combine ALL DEPENDS "${kernel}" "${dispatch}")
install(FILES "${kernel}" "${dispatch}" DESTINATION cpu_moe_compute/transfer/lib)
