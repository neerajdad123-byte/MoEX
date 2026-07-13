# MoEx — Mixture-of-Experts eXecution

A **standalone MoE inference engine** for the GPU-memory-constrained regime.
MoEx keeps **each expert of each layer as an independently pageable object**
in a GPU↔CPU memory hierarchy, predicts the expert path N tokens ahead,
and overlaps weight transfer with compute. It is built to run models that
**don't fit resident in VRAM** — e.g. Qwen3-30B-A3B (Q4_K_M, ~15.3 GB)
on a **6 GB card** (~5.2 GB usable working set, ~1.65 GB active).

> This is the offload engine. vLLM / llama.cpp keep every expert resident
> and only page the KV-cache. MoEx's novelty is the **per-expert weight
> offload hierarchy + predictor**. Value exists *only* in the offload regime.

## Status
- **Phase A (this repo):** Offload memory manager + oracle predictor +
  transfer scheduler + correctness guardrail. Measure the **100%-hit ceiling**
  (~40+ tok/s target proves the offload math is fast enough).
- **Phase B:** real PredictorStack (Markov, 2-bit branch counter,
  3-level, domain profiler) trained from a 500-prompt trace.

See [`docs/superpowers/specs/2026-07-13-moex-v1-design.md`](docs/superpowers/specs/2026-07-13-moex-v1-design.md)
for the full design.

## Build (native Windows 11)
Requires: **MSVC v143**, **CUDA Toolkit 12.x**, **CMake 3.28+**.
```powershell
git clone https://github.com/neerajdad123-byte/MoEX.git
cd MoEX
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=89   # 89=RTX40xx; 75=T4 86=30xx 90=H100
cmake --build build --config Release
```
(No llama.cpp in the tree — MoEx is fully independent.)

## Download the model (STOP / RESUME safe)
```powershell
python download_model.py        # Qwen3-30B-A3B Q4_K_M (~17.35 GiB)
# Ctrl+C to STOP, re-run the SAME command to RESUME (byte-exact).
# Verified: 206 Partial Content on HF's CDN through the 302 redirect.
```

## Run the ceiling harness
```powershell
.\build\Release\moex.exe Qwen_Qwen3-30B-A3B-Q4_K_M.gguf 5G 100
# args: <model> <vram_budget> <n_tokens>
# Prints tok/s, prefetch/stall/hit counts, DMA bytes.
```

## Your ideas, in this engine
| # | Idea | Where |
|---|------|-------|
| 1 | Domain-Profiled Preload | `src/domain_profiler.cpp` |
| 2 | 3-Level Confidence Predictor | `include/moex/predictor_stack.h` |
| 3 | Causal Chain Markov | Phase B (PredictorStack) |
| 4 | 2-bit Branch Predictor | Phase B (lead feature) |
| 5 | Expert Embedding + Neighbor | Phase B — **prefetch, never substitute** |
| 6 | Dynamic Domain Detection | `domain_profiler.cpp` — **+hysteresis** |
| 7 | Dual-Load Speculative | `transfer_scheduler` — **prefetch, not double-compute** |
| 8 | Expert Lifecycle | `offload_memory_manager.cpp` (COOLING evicted before COLD) |
| 9 | PCIe-aware TransferScheduler | `transfer_scheduler.cpp` (dual CUDA stream) |
| 10/11 | Fused expert decode | `kernels.cu` (`launch_expert_gemm`) |
| 12 | Per-expert quant (hot=FP16, cold=Q4) | `offload_memory_manager` |
| 13 | AutoBudgetSolver | `offload_memory_manager::recompute_budget` |
| 17 | CorrectnessGuardrail | `credictness_guardrail.cpp` (stall, never substitute) |
