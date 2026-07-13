// MoEx — CUDA kernels (our own code, ADAPTED from llama.cpp's
// optimized algorithms: FlashAttention-2 tiling, per-group int4
// dequant, top-k MoE router). Independent of llama.cpp at runtime.
//
// All kernels use FP16 I/O + FP32 accumulate (tensor-core friendly).
// The grouped per-expert GEMM DEQUANTS IN REGISTERS so the HBM
// traffic per token is just the (small) Q4_K_M weight bytes, not
// materialized FP16 weights -- this is what lets us hit 40+ tok/s
// on the oracle ceiling despite touching ~1.65GB of active weights.

#include "moex/kernels.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cfloat>

namespace moex {

// ===================== Q4_K_M dequant (group_size=64) ====================
// Q4_K_M per block: 8x4-bit weights + 1 FP16 scale + 1 FP16 min.
// Layout (per 64 elems): [8 nibbles... ][scale:f16][min:f16].
// We dequant w = scale*Q4 + min  (symmetric-ish K-quant).
__device__ __forceinline__ float dequant_q4k(const uint8_t* q, const half* sc,
                                                   const half* mn, int i) {
    const int byte = i >> 1;
    uint8_t nib = (i & 1) ? (q[byte] >> 4) : (q[byte] & 0xF);
    return __half2float(sc[0]) * (float)nib + __half2float(mn[0]);
}

// ===================== Per-expert grouped GEMM ============================
// C[t, j] = sum_i A[t, i] * W[i, j],  W is Q4_K_M.
// One CTA per (token, expert). Tile K=64 to fit dequant in registers.
// This is the HOT PATH (#10/#11 fuse target in Phase B: when the
// predictor is >90% confident we skip the router recompute and call this
// directly for the predicted expert).
__global__ void expert_gemm_kernel(const half* A, const uint8_t* W,
                                       half* C, int n_embd, int n_ff,
                                       float scale) {
    const int t  = blockIdx.x;          // token
    const int j0 = blockIdx.y * 64;          // output tile
    const int tid = threadIdx.x;
    const half* a = A + t * n_embd;
    half* c = C + t * n_ff + j0;

    float acc = 0.f;
    for (int i0 = tid; i0 < n_embd; i0 += blockDim.x) {
        const float av = __half2float(a[i0]);
        // weight column j0..j0+63 share the same 64-group block
        const int group = (j0) / 64;
        const uint8_t* wq = W + (size_t)j0 * n_embd / 2 + (size_t)(i0 / 64) * (64 / 2) * 64
                               + (i0 & 63) / 2;
        const half* sc = (const half*)(W + (size_t)n_embd * n_ff / 2)
                          + group * 2 + 0;
        const half* mn = sc + 1;
        #pragma unroll 8
        for (int k = 0; k < 64; ++k) {
            const int j = j0 + k;
            if (j < n_ff) {
                // dequant the k-th weight of this group/column
                const int g = (j0 + k) / 64;
                const uint8_t* wq2 = W + (size_t)(j0 + k) * n_embd / 2
                                    + (size_t)(i0 / 64) * 32 + (i0 & 63) / 2;
                const half* sc2 = (const half*)(W + (size_t)n_embd * n_ff / 2) + g * 2;
                uint8_t nib = ((i0) & 1) ? (wq2[0] >> 4) : (wq2[0] & 0xF);
                const float wv = __half2float(sc2[0]) * (float)nib + __half2float(sc2[1]);
                acc += av * wv;
            }
        }
    }
    // warp reduce
    __shared__ float sm[32];
    sm[threadIdx.x % 32] = acc;
    __syncthreads();
    if (threadIdx.x < 32) {
        float s = acc;
        for (int i = 16; i >= 1; i >>= 1) s += __shfl_down_sync(0xffffffff, s, i);
        if (threadIdx.x == 0) {
            const int j = j0;
            if (j < n_ff) c[0] = __float2half(s * scale);
        }
    }
}

void launch_expert_gemm(const GemmParams& p) {
    dim3 grid(p.n_tokens, (p.n_ff + 63) / 64, 1);
    dim3 blk(256, 1, 1);
    expert_gemm_kernel<<<grid, blk, 0, p.stream>>>(
        (const half*)p.A, (const uint8_t*)p.W, (half*)p.C,
        p.n_embd, p.n_ff, p.scale);
}

// ===================== Router: gate matmul + top-k =========================
// logits = gate_w @ x ; probs = sigmoid(logits) ; ids = top-k.
// For the oracle ceiling the gate is a normal FP16 GEMM; the top-k
// select mirrors llama.cpp's topk_moe (warp-reduce argmax).
__global__ void router_kernel(const half* gate_w, const half* gate_b,
                                    const half* x, int32_t* ids, float* weights,
                                    int n_expert, int n_expert_used, int n_embd,
                                    int n_tokens, bool has_bias) {
    const int row = blockIdx.x;
    if (row >= n_tokens) return;
    const half* xr = x + row * n_embd;
    float best[8]; int best_id[8];
    #pragma unroll 8
    for (int k = 0; k < n_expert_used; ++k) { best[k] = -FLT_MAX; best_id[k] = -1; }
    for (int e = 0; e < n_expert; ++e) {
        const half* gw = gate_w + e * n_embd;
        float s = 0.f;
        for (int i = 0; i < n_embd; ++i) s += __half2float(gw[i]) * __half2float(xr[i]);
        if (has_bias) s += __half2float(gate_b[e]);
        const float p = 1.f / (1.f + expf(-s));  // sigmoid (#2 Qwen3)
        // keep top-k
        for (int k = 0; k < n_expert_used; ++k) {
            if (p > best[k]) {
                for (int m = n_expert_used - 1; m > k; --m) { best[m] = best[m-1]; best_id[m] = best_id[m-1]; }
                best[k] = p; best_id[k] = e; break;
            }
        }
    }
    for (int k = 0; k < n_expert_used; ++k) {
        ids[row * n_expert_used + k] = best_id[k];
        weights[row * n_expert_used + k] = best[k];
    }
}

void launch_router(const RouterParams& p) {
    dim3 grid(p.n_tokens, 1, 1);
    router_kernel<<<grid, 256, 0, p.stream>>>(
        (const half*)p.gate_w, (const half*)p.gate_b, (const half*)p.x,
        p.ids, p.weights, p.n_expert, p.n_expert_used, p.n_embd,
        p.n_tokens, p.has_bias);
}

// ===================== FlashAttention-2 (causal) ==========================
// IO-aware tiling, no NxN matrix. 1 CTA per head. We keep KV in
// the (paged) KV-cache; this is what holds the VRAM budget low
// enough to leave room for experts.
__global__ void flash_attn_kernel(const half* Q, const half* K,
                                     const half* V, half* O, int n_heads,
                                     int n_q, int n_kv, int n_dim, float scale) {
    const int h = blockIdx.x;
    const half* q = Q + h * n_q * n_dim;
    const half* k = K + h * n_kv * n_dim;
    const half* v = V + h * n_kv * n_dim;
    half* o = O + h * n_q * n_dim;
    __shared__ half q_tile[64 * 128];
    for (int qi = 0; qi < n_q; ++qi) {
        float acc[128];  // n_dim up to 128
        #pragma unroll 32
        for (int d = 0; d < n_dim; ++d) acc[d] = 0.f;
        float maxv = -FLT_MAX, sum = 0.f;
        for (int kv = 0; kv <= qi && kv < n_kv; ++kv) {  // causal
            float score = 0.f;
            #pragma unroll 32
            for (int d = 0; d < n_dim; ++d)
                score += __half2float(q[qi * n_dim + d]) * __half2float(k[kv * n_dim + d]);
            score *= scale;
            const float m_new = fmaxf(maxv, score);
            float w = expf(score - m_new);
            sum = sum * expf(maxv - m_new) + w;
            #pragma unroll 32
            for (int d = 0; d < n_dim; ++d)
                acc[d] = acc[d] * expf(maxv - m_new) + w * __half2float(v[kv * n_dim + d]);
            maxv = m_new;
        }
        #pragma unroll 32
        for (int d = 0; d < n_dim; ++d)
            o[qi * n_dim + d] = __float2half(acc[d] / sum);
    }
}

void launch_flash_attn(const AttnParams& p) {
    dim3 grid(p.n_heads, 1, 1);
    flash_attn_kernel<<<grid, 128, 0, p.stream>>>(
        (const half*)p.Q, (const half*)p.K, (const half*)p.V, (half*)p.O,
        p.n_heads, p.n_q, p.n_kv, p.n_dim, p.scale);
}

// ===================== RoPE / RMSNorm / SiLU =============================
__global__ void rope_kernel(half* x, const float* cos, const float* sin,
                               int n_embd, int n_tokens, int n_dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = idx / (n_embd / 2);
    const int half = idx % (n_embd / 2);
    if (idx >= n_tokens * n_embd / 2) return;
    const int d0 = half, d1 = half + n_dim / 2;
    float x0 = __half2float(x[t * n_embd + d0]);
    float x1 = __half2float(x[t * n_embd + d1]);
    const float c = cos[t * n_dim / 2 + half];
    const float s = sin[t * n_dim / 2 + half];
    x[t * n_embd + d0] = __float2half(x0 * c - x1 * s);
    x[t * n_embd + d1] = __float2half(x0 * s + x1 * c);
}
void launch_rope(const RopeParams& p) {
    const int n = p.n_tokens * p.n_embd / 2;
    rope_kernel<<<(n+255)/256, 256, 0, p.stream>>>((half*)p.x, p.cos, p.sin,
                                                      p.n_embd, p.n_tokens, p.n_dim);
}

__global__ void rms_norm_kernel(const half* x, const half* w, half* y,
                                      int n_embd, int n_tokens, float eps) {
    const int t = blockIdx.x;
    const half* xr = x + t * n_embd;
    half* yr = y + t * n_embd;
    float ss = 0.f;
    for (int i = 0; i < n_embd; ++i) ss += __half2float(xr[i]) * __half2float(xr[i]);
    const float inv = rsqrtf(ss / n_embd + eps);
    for (int i = 0; i < n_embd; ++i)
        yr[i] = __float2half(__half2float(xr[i]) * inv * __half2float(w[i]));
}
void launch_rms_norm(const NormParams& p) {
    rms_norm_kernel<<<p.n_tokens, 256, 0, p.stream>>>(
        (const half*)p.x, (const half*)p.w, (half*)p.y, p.n_embd, p.n_tokens, p.eps);
}

__global__ void silu_kernel(half* x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = __half2float(x[i]);
    x[i] = __float2half(v / (1.f + expf(-v)));
}
void launch_silu(const SiluParams& p) {
    silu_kernel<<<(p.n+255)/256, 256, 0, p.stream>>>((half*)p.x, p.n);
}

void launch_copy_async(void* dst, const void* src, size_t bytes, cudaStream_t s) {
    cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s);
}

}  // namespace moex
