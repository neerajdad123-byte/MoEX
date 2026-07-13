# MoEx — independent MoE inference engine.
# Builds our OWN CUDA kernels + host code. NO llama.cpp dependency.
cmake_minimum_required(VERSION 3.28)
project(MoEx CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES "89")   # RTX 40xx (Ampere+); change to your card
                                          # 75=T4, 86=RTX30xx, 89=RTX40xx, 90=H100

# ---- engine headers ----
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# ---- CUDA kernels (our own, adapted from llama.cpp algorithms) ----
file(GLOB MOEX_CU src/moex_cuda/*.cu)
add_library(moex_kernels STATIC ${MOEX_CU})

# ---- host engine ----
add_executable(moex
    src/moex.cpp
    src/offload_memory_manager.cpp
    src/transfer_scheduler.cpp
    src/predictor_stack.cpp
    src/correctness_guardrail.cpp
    src/domain_profiler.cpp
)
target_link_libraries(moex PRIVATE moex_kernels)
target_compile_options(moex PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)

# ---- tools (GGUF shim; not linked into the exe) ----
# add_library(moex_gguf STATIC tools/gguf_load.cpp)

message(STATUS "MoEx: building independent engine (no llama.cpp)")
