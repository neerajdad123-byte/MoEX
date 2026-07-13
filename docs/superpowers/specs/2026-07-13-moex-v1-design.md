# MoEx v1 Design — Mixture-of-Experts eXecution

**Status:** approved (design), 2026-07-13
**Author:** Neera (with Claude)
**Repo:** https://github.com/neerajdad123-byte/MoEX
**Reference model:** Qwen3-30B-A3B, Q4_K_M (bartowski GGUF), imatrix-calibrated
**Platform:** native Windows 11, MSVC v143 + CUDA 12.x + CMake 3.28+
**Kernel source:** llama.cpp (ggml-org), vendored as subproject, kernels reused verbatim

---

## 1. The novel primitive

vLLM / llama.cpp / TRT-LLM keep **every expert of every layer resident in VRAM**
simultaneously. Their only memory-management innovation is **KV-cache paging**
(PagedAttention) — they never page the MoE *weights*.

MoEx's one novel primitive is the **per-expert memory hierarchy**: each of
`128 experts × 48 layers` (Qwen3-30B-A3B) is an independently pageable
~4 MB object living in a 4-state lifecycle and predicted N-tokens ahead. All other
features are policy *on top of* that hierarchy. This makes MoEx meaningful
**only in the offload regime** (model does not fit resident in VRAM), which is
exactly the 6 GB card case: Qwen3-30B-A3B Q4_K_M is ~15.3 GB — it
*cannot* be fully resident on a 6 GB card (~5.2 GB usable after CUDA ctx +
KV-cache headroom), so ~1.65 GB of active experts live in VRAM and the rest
(~15.3 GB) live in pinned CPU RAM and are DMA'd in on demand.

## 2. Why this is genuinely new (honest lineage)

The synthesis is original; none of it runs in current engines. Lineage that must
be cited honestly (not "reinvented"):

- **Domain-Profiled Preload (#1)** ↔ PowerInfer (NeurIPS 2023, activation-aware
  lazy loading). Our *per-domain top-N* twist is the novel part.
- **3-Level Predictor + Markov (#2/#3)** ↔ FATE and expert-prediction papers.
  The phase→n-token→per-token timescale decomposition is a clean design.
- **2-bit Branch Predictor (#4)** ↔ 50-year-old CPU branch-prediction hardware.
  Cheap, adaptive, hardware-proven, maps perfectly. **Lead feature.**

## 3. Architecture / module map

```
qwen3-30b-a3b.Q4_K_M.gguf (bartowski, imatrix-calibrated)
   │  llama.cpp GGUF loader (reused, native Win) → tensor table
   ▼
┌──────────────────────── OffloadMemoryManager ────────────────────────┐
│  - per-expert residency: HOT / WARMING / COOLING / COLD           [#8] │
│  - VRAM working set ~5.2GB (active ~1.65GB) ⇄ CPU pinned ~15.3GB   │
│  - per-expert quant: HOT=FP16, COLD=Q4_K_M                      [#12] │
│  - AutoBudgetSolver: live VRAM headroom → tunes (expertCount budget   │
│      × top-k width) per domain                       [user's idea]      │
└──────────┬───────────────────────────────────┬──────────────────────┘
         transfer │                               predict │
┌──────────▼──────────┐            ┌──────────────▼──────────────────┐
│ TransferScheduler     │            │ PredictorStack                     │
│ - cudaMemcpyAsync   │            │ L1 PhaseDetector               [#2]│
│ - COPY stream ‖      │            │ L2 N-token forecaster           [#2]│
│   COMPUTE stream     │            │ L3 per-token + 2-bit saturating  │
│   (PCIe hidden)     │            │     branch counter (real-time)  [#4]│
│ - batch prefetch      │            │ - Markov P(j@L+1|i@L) per dom. [#3]│
│   coalescing across    │            │ - ExpertEmbedding KNN prefetch  [#5]│
│   in-flight batch    │            │   (NEVER substitute)               │
│ - dual-load: prefetch│            │ DomainProfiler:                [#1,#6]│
│   pred+runnerup,      │            │   "hi" seed + 500-prompt trace     │
│   execute one        │            └──────────────┬──────────────────┘
│        [#7]           │                            │
└──────────┬──────────┘            ┌──────────────▼──────────────────┐
         compute │                     │ CorrectnessGuardrail             [#17]│
┌──────────▼──────────┐            │ - shadow-router every K tokens      │
│ Kernels (reused      │            │ - NLL drift monitor                │
│ llama.cpp ggml-cuda)│            │ - degrade→all-resident on drift    │
│ + our grouped-expert  │            │   (STALL, NEVER substitute)       │
│ GEMM + copy kernel   │            └───────────────────────────────────┘
│ - fused decode on      │
│   >90% path (skip     │
│   router recompute)   │
│        [#10/#11]       │
└──────────────────────┘
                         ▼
              moex.exe — domain-wise preload, v1 ships for anyone
```

## 4. Your 8 ideas → landing + the 2 correctness reframes

The hard rule that makes #5 and #7 safe: **on a predicting miss, the engine
STALLS and waits for the DMA — it never substitutes an expert.** Stall = slow;
substitute = *wrong* (silent output corruption). At 95% hit-rate stalls are
rare; at 60% they would kill throughput — which is exactly why the predictor
+ guardrail + degrade path are load-bearing.

| # | Idea | Engine landing | Status |
|---|------|--------------|--------|
| 1 | Domain-Profiled Preload | `DomainProfiler` — top-N experts preloaded per domain at start | ✅ keep |
| 2 | 3-Level Confidence Predictor | `PredictorStack` L1 phase / L2 n-token / L3 per-token | ✅ keep, clean |
| 3 | Causal Chain Markov | `PredictorStack` L3 internals, P(j@L+1\|i@L) per domain | ✅ keep, free to maintain (count co-activations) |
| 4 | 2-bit Branch Predictor | `PredictorStack` L3 adaptive counter (00/01/10/11) | ✅ **lead feature** — cheap, hardware-proven, real-time adaptive |
| 5 | Expert Embedding + Neighbor | `ExpertEmbedding` KNN **prefetch** | ⚠️ **REFRAINED: prefetch, never *substitute*** — experts are not fungible; substitution silently corrupts output |
| 6 | Dynamic Domain Detection | `DomainProfiler` auto-detect via cosine vs profiles | ⚠️ **+ hysteresis gate** (no thrash every 20 tokens) |
| 7 | Dual-Load Speculative | `TransferScheduler` prefetch both pred+runnerup, execute one | ⚠️ **prefetch (DMA) not double-compute** — 2× PCIe (hidden), 1× compute |
| 8 | Expert Lifecycle | `OffloadMemoryManager` HOT→COOLING→COLD, evict COOLING before COLD | ✅ keep |

## 5. Engine's own additions (high-leverage)

| # | Idea | Why |
|---|------|-----|
| 9 | **PCIe-aware TransferScheduler** (pinned host mem + `cudaMemcpyAsync` + dual CUDA streams) | The layer that makes ALL prefetch overlap compute with transfer. Without it, everything stalls. |
| 10/#11 | **Fused expert decode** — when predictor >90%, skip router recompute, fuse FFN across 2–3 predicted tokens | Kills router-matmul + kernel-launch overhead on the confident path (192 tiny matmuls/token otherwise tax launch). |
| 12 | **Per-expert quantization** (hot=FP16, cold=INT/INT4) | Stretches the 6 GB working set harder than uniform quant. |
| 13 | **AutoBudgetSolver** (user's "fewer/bigger experts = more pin-able" idea) | Engine auto-measures live VRAM headroom → tunes (expertCount budget × top-k width) per domain. Fewer experts → smaller active set → more pin-able → faster. Zero manual model choice. |
| 17 | **CorrectnessGuardrail** | Shadow-run the real router every K tokens; if NLL drifts (predictor accuracy dropped), degrade to all-resident. A wrong predictor must STALL, never substitute. **Non-negotiable.** |

## 6. llama.cpp integration seam (grounded in real files)

All paths relative to the vendored `llama.cpp/` subproject.

- **GGUF loader:** `ggml/src/gguf.cpp` (parse) + `src/llama-model-loader.cpp`
  (into tensors). We reuse verbatim; do NOT reimplement.
- **MoE CUDA kernel:** `ggml/src/ggml-cuda/topk-moe.cu` (424 lines).
  - `ggml_cuda_op_topk_moe(ctx, logits, weights, ids, clamp, scale, bias, args)`
    is the entry. It writes **`ids`** (top-k expert indices) + **`weights`** per
    token/row.
  - **`case 128:` is already instantiated (line ~307)** → Qwen3's 128
    experts are natively supported (no kernel patch needed for v1).
  - Qwen3 uses **sigmoid** gating (`config.use_sigmoid=true`), `n_experts=128`,
    `n_expert_used=8` (top-8).
- **MoE forward graph:** `src/llama-graph.cpp::build_moe_ffn()` (line 1799).
  The dependency chain we hook:
  - line 1915: `selected_experts = ggml_argsort_top_k(...)` → **top-k `ids` known**
  - line 1929: `weights = ggml_get_rows(probs, selected_experts)`
  - line 1975–1997: `build_lora_mm_id(..., selected_experts, ...)` → **per-expert
    FFN GEMMs using those `ids`**

  **Integration point = between line 1918 (`cb(selected_experts, "ffn_moe_topk")`)
  and line 1975 (first expert GEMM).** MoEx reads the `selected_experts` / `ids`
  tensor pointer and drives `OffloadMemoryManager` to ensure those
  `n_expert_used` experts are resident in VRAM before the GEMM launches.

- **Hook mechanism (non-forking):** llama.cpp already exposes a per-op
  inspection callback `cb(op, name, il)` at every `cb(...)` call in the graph
  builder. MoEx registers a listener on `ffn_moe_topk` to capture the `ids`
  tensor pointer, then drives the offload decision. **Zero patches to llama.cpp's
  forward math** → upstream stays clean, `git pull` of llama.cpp works.

## 7. Build protocol (matches the 500-prompt plan)

1. **Calibration harness (oracle):** load model → send `"hi"` → trace which
   experts fire → pin seed-domain working set. Replay **500 prompts**, trace every
   `(layer, token, expert)` activation.
2. **Offline profiles** from trace: activation-frequency matrix (#1), per-domain
   Markov (#3), domain profiles (#6), co-occurrence embeddings (#5).
3. **Phase A — OffloadMemoryManager + oracle predictor:** prove offload /
   overlap / eviction / quant mechanics. Measure the **100%-hit ceiling**
   (oracle = perfect predictor = upper bound).
4. **Phase B — PredictorStack:** train Markov + 2-bit counter + 3-level from
   the 500-prompt data. Measure hit-rate gap vs oracle + tok/s climb.
5. **Phase C — v1 launch:** domain-wise preload (#1, #6), full engine, ships
   for anyone.

## 8. Platform decision (locked)

- **Native Windows 11**, not WSL2. Toolchain: MSVC v143 + CUDA Toolkit 12.x
  + CMake 3.28+. Produces native `.exe`, no VM.
- llama.cpp builds natively on Windows (`cmake -B build -DGGML_CUDA=ON`).
- Our engine = C++ library + CUDA `.cu` kernels; links ggml-cuda for matmuls;
  owns the offload/predictor layer.
- Triton is learned **later as a WSL2 sideline** (same GPU), never gates v1.
  (Triton is suboptimal for the 192 tiny per-token expert GEMMs where
  hand-tuned CUDA/llama.cpp kernels win.)

## 9. Expected 6 GB tok/sec (Qwen3-30B-A3B Q4_K_M)

| Strategy | tok/s |
|---|---|
| Naive per-layer offload (llama.cpp partial `-ngl`) | ~3 |
| **MoEx (95% hit, overlap, 1.65 GB resident)** | **~60** |
| MoEx best (PCIe4 x16, 98% hit, perfect overlap) | ~90 |
| MoEx stressed (PCIe3, 90% hit) | ~30 |
| Model fully resident (needs 16 GB VRAM — *impossible* on 6 GB) | — |

**Headline:** ~20× over naive offload, and enables a ~15 GB model on a 6 GB
card at all. If you instead run a model that *already fits* (e.g. a ~4 GB MoE),
prefetch is pointless and MoEx performs like any other engine — **the value
exists only in the offload regime.**

## 10. Repo layout (v1) — surgically extracted, NOT a llama.cpp fork

Per user directive: read what llama.cpp *already has* for Qwen3-MoE, copy **only**
the high-impact kernels that model needs, build a lean engine around them.
No vendoring of all of llama.cpp, no 10k-line kitchen-sink.

```
MoEX/
├── CMakeLists.txt              # builds moex lib + moex.exe, links lean CUDA
├── AGENTS.md
├── README.md
├── download_model.py          # stdlib-only, STOP/RESUME safe (verified)
├── docs/superpowers/specs/2026-07-13-moex-v1-design.md
├── vendor/                    # ONLY what Qwen3-MoE needs (surgical copy)
│   ├── gguf_loader.h/.cpp     # GGUF parse + tensor table (from llama.cpp gguf.cpp)
│   ├── ggml_base.h            # minimal tensor/backend types (subset)
│   ├── cuda/
│   │   ├── common.cuh         # CUDA helpers (from ggml-cuda/common.cuh)
│   │   ├── flash_attn.cu      # 144/144 dispatch weight — THE attention kernel
│   │   ├── topk_moe.cu        # 33/144 — router top-k (case 128 already exists)
│   │   ├── mmq.cu             # 33/144 — quant GEMM (Q4_K_M matmul)
│   │   ├── mmid.cu            # 33/144 — indexed/per-expert GEMM (MoE FFN)
│   │   ├── rope.cu            # rotary embeddings
│   │   ├── norm.cu            # RMSNorm
│   │   └── getrows.cu        # gather (router weights, embeddings)
│   └── ARCH_EXTRACTION.md   # which llama.cpp lines were copied + why
├── include/moex/
│   ├── offload_memory_manager.h
│   ├── predictor_stack.h        # oracle mode in v1, full in Phase B
│   ├── transfer_scheduler.h
│   ├── correctness_guardrail.h
│   └── domain_profiler.h
├── src/
│   ├── moex.cpp              # entry: load GGUF, build graph, decode loop
│   ├── offload_memory_manager.cpp
│   ├── transfer_scheduler.cpp
│   ├── correctness_guardrail.cpp
│   └── domain_profiler.cpp
├── src/moex_cuda/
│   ├── copy_kernel.cu          # cudaMemcpyAsync-backed, dual-stream
│   └── grouped_expert_gemm.cu  # fused >90% path (#10/#11)
└── tools/
    └── calibrate.py            # "hi" + 500-prompt trace → profiles
```

**Minimal kernel set rationale** (from empirical llama.cpp dispatch weights for
Qwen3-MoE, `grep` count over the forward graph):
- `flash_attn` 144, `topk_moe` 33, `mm_id` 33 → these THREE are ~95% of
  model compute. Everything else (`conv`, `ssm`, `wkv`, `gla`, `tri`,
  vision) is ZERO-weight dead code for our single target → **not copied.**
- Qwen3-MoE per-block chain: RMSNorm → RoPE → FlashAttn → RMSNorm →
  gate_mm (mmq) → sigmoid → topk_moe → expert mm_id×2 (gate/up → SiLU
  → down) → residual. That defines exactly which kernels to extract.

## 11. Open risks / non-negotiables

- **Correctness > speed.** The stall-on-miss rule (#5/#7 reframes) is not
  optional. Any predictor regression must degrade, never substitute.
- **PCIe overlap must actually hide latency** on the user's 6 GB card. If
  `cudaMemcpyAsync` + dual stream does not overlap enough, Phase A's oracle
  ceiling will reveal it before ML work begins. This is the #1 de-risking target.
- **llama.cpp API drift.** Pin a vendored commit; the seam in §6 is line-
  specific and may move upstream. Re-verify on each `git pull`.
```
