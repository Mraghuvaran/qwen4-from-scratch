# gemv_bench: from-scratch quantized GEMV kernels (C++17, stdlib + intrinsics only).
# No external dependencies, no ggml/llama.cpp/ONNX linking.
cmake_minimum_required(VERSION 3.16)
project(gemv_bench CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# MSVC builds baseline /arch:AVX2 per the task spec. The VNNI int path needs an
# AVX512-capable MSVC arch flag plus the __AVXVNNI__ macro; enable optionally:
#   cmake -DQK_MSVC_AVX512=ON ...   (adds /arch:AVX512, still runtime-guarded)
option(QK_MSVC_AVX512 "MSVC: use /arch:AVX512 instead of /arch:AVX2" OFF)
# GCC/Clang build -march=native by default (enables AVX2/FMA/F16C/AVXVNNI/
# AVX512VNNI on Zen 5); disable for a portable baseline binary.
option(QK_NATIVE_ARCH "GCC/Clang: -march=native" ON)
# Define QK_FORCE_EXACT_FMA (disable the int8-activation VNNI path) at configure time:
#   cmake -DQK_FORCE_EXACT_FMA=ON ...

add_executable(gemv_bench gemv_bench.cpp)

if(QK_FORCE_EXACT_FMA)
    target_compile_definitions(gemv_bench PRIVATE QK_FORCE_EXACT_FMA)
endif()

if(MSVC)
    if(QK_MSVC_AVX512)
        target_compile_options(gemv_bench PRIVATE /O2 /arch:AVX512 /W4 /permissive-)
    else()
        target_compile_options(gemv_bench PRIVATE /O2 /arch:AVX2 /W4 /permissive-)
    endif()
else()
    target_compile_options(gemv_bench PRIVATE -O3 -Wall -Wextra)
    if(QK_NATIVE_ARCH)
        target_compile_options(gemv_bench PRIVATE -march=native)
    endif()
endif()

enable_testing()
add_test(NAME selftest COMMAND gemv_bench --selftest)
