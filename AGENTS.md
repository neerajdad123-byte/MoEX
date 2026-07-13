# AGENTS.md — MoEx

Engine for **per-expert MoE weight offload**. Independent of llama.cpp
(no dependency, no vendored copy). Reads llama.cpp's *optimized kernel
algorithms* (FlashAttention-2 tiling, per-group int4 dequant, top-k
MoE router) as inspiration but implements them as MoEx code.

## Hard rules (do not violate)
- **On a predictor miss, STALL — never substitute an expert.**
  Experts are not fungible; substitution silently corrupts output.
  (`offload_memory_manager.cpp` `ensure_resident`, `credictness_guardrail.cpp`)
- **No 10k-line kitchen-sink.** Copy only the kernels the target
  model (Qwen3-30B-A3B) actually dispatches. See spec §10 for the
  minimal kernel set (flash_attn, topk_moe, mmq/mmid are ~95%).
- **Ceiling first.** Phase A proves the offload math hits 40+ tok/s
  with a 100%-oracle predictor *before* ML work begins.

## Layout
- `include/moex/` engine headers
- `src/moex.cpp` decode loop + ceiling harness (most important file)
- `src/moex_cuda/kernels.cu` our CUDA kernels
- `src/offload_memory_manager.cpp` the novel per-expert hierarchy
- `tools/gguf_load.cpp` minimal GGUF loader shim (TODO: full parse)
- `download_model.py` stdlib-only, STOP/RESUME-safe (size-verified)
- `docs/superpowers/specs/2026-07-13-moex-v1-design.md` the spec

## Build
`cmake -B build -DCMAKE_CUDA_ARCHITECTURES=89 && cmake --build build`

## Tests
`python download_model.py --self-test` verifies the resume logic locally
(no network). Real model: `python download_model.py` (~17.35 GiB, resumable).
