// MoEx — independent MoE inference engine.
// kernels.h : host-side declarations for our own CUDA kernels.
// These are ADAPTED FROM llama.cpp's optimized algorithms (FlashAttention-2
// tiling, per-group int4 dequant, top-k MoE router) but written as MoEx
// code with our per-expert offload memory model. No llama.cpp link at runtime.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace moex {

// ---- Q4_K_M dequant + grouped per-expert GEMM (the hot path) ----------
// One launch per (layer, expert). Weights are Q4_K_M in CPU/VRAM; the
// kernel dequantizes in registers and accumulates in FP16/FP32.
//   A : [n_tokens, n_embd]      (activations, FP16, in VRAM)
//   W : [n_embd, n_ff]          (expert weights, Q4_K_M, in VRAM)
//   C : [n_tokens, n_ff]        (output, FP16, in VRAM)
// On a 100%-hit oracle run these are already resident => no DMA.
struct GemmParams {
    const void* A;       // FP16
    const void* W;       // Q4_K_M packed
    void*       C;       // FP16 out
    int n_tokens;
    int n_embd;
    int n_ff;
    float scale;          // expert weight gating scale (sigmoid path)
    cudaStream_t stream;
};

void launch_expert_gemm(const GemmParams& p);

// ---- Router: gate matmul (FP16) + sigmoid + top-k select ------------
// Produces the top-k expert `ids` + `weights` per token. This is the JIT
// ground-truth our PredictorStack is later trained/validated against.
struct RouterParams {
    const void* gate_w;  // [n_expert, n_embd] FP16
    const void* gate_b;  // [n_expert]      FP16 (may be null)
    const void* x;       // [n_embd, n_tokens] FP16
    int32_t* ids;     // [n_expert_used, n_tokens] out
    float*   weights; // [n_expert_used, n_tokens] out
    int n_expert;
    int n_expert_used;
    int n_embd;
    int n_tokens;
    bool has_bias;
    cudaStream_t stream;
};

void launch_router(const RouterParams& p);

// ---- FlashAttention-2 (causal, our KV path) ---------------------------
// IO-aware tiling; never materializes the NxN attention matrix. This is how
// we hold the KV-cache memory budget low enough to leave VRAM for experts.
struct AttnParams {
    const void* Q;  // [n_heads, n_q, n_dim] FP16
    const void* K;  // [n_heads, n_kv, n_dim] FP16  (KV-cache slice)
    const void* V;  // [n_heads, n_kv, n_dim] FP16
    void*       O;  // [n_heads, n_q, n_dim] FP16 out
    int n_heads;
    int n_q;
    int n_kv;
    int n_dim;
    float scale;
    cudaStream_t stream;
};

void launch_flash_attn(const AttnParams& p);

// ---- RoPE (rotary embeddings) ------------------------------------------
struct RopeParams {
    void* x;          // [n_embd, n_tokens] FP16 in/out
    const float* cos; // [n_tokens, n_dim/2]
    const float* sin; // [n_tokens, n_dim/2]
    int n_embd;
    int n_tokens;
    int n_dim;
    cudaStream_t stream;
};

void launch_rope(const RopeParams& p);

// ---- RMSNorm ------------------------------------------------------------
struct NormParams {
    const void* x;     // [n_embd, n_tokens] FP16
    const void* w;     // [n_embd] FP16 (weight)
    void*       y;     // [n_embd, n_tokens] FP16 out
    int n_embd;
    int n_tokens;
    float eps;
    cudaStream_t stream;
};

void launch_rms_norm(const NormParams& p);

// ---- SiLU activation (MoE FFN gate) -----------------------------------
struct SiluParams {
    void* x;       // [n, ] FP16 in/out (gate path)
    int n;
    cudaStream_t stream;
};

void launch_silu(const SiluParams& p);

// ---- Pinned host<->device transfer (TransferScheduler backs this) --------
// Dual-stream overlap: this runs on a COPY stream while compute uses COMPUTE.
void launch_copy_async(void* dst, const void* src, size_t bytes,
                      cudaStream_t copy_stream);

}  // namespace moex
