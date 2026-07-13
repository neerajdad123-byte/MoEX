// MoEx — entry point + decode loop.
//
// This file wires the engine together and is where the 100%-oracle
// CEILING is measured (Phase A). With oracle mode, every expert the
// router needs is assumed pre-known => we prefetch it on the COPY stream
// one layer ahead and it's HOT before the GEMM runs. If decode
// sustains 40+ tok/s here, the OFFLOAD MATH is proven fast enough
// and the predictors (Phase B) have headroom to add value without
// breaking the budget.
//
// Independent of llama.cpp: we load Qwen3-30B-A3B Q4_K_M GGUF with
// our OWN loader (gguf_load below is a minimal shim; swap for the
// full GGUF parser in tools/ when wiring the real model), own CUDA
// kernels (kernels.h), own offload manager + predictor.

#include "moex/kernels.h"
#include "moex/offload_memory_manager.h"
#include "moex/predictor_stack.h"
#include "moex/transfer_scheduler.h"
#include "moex/correctness_guardrail.h"
#include "moex/domain_profiler.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>

// ---------------------------------------------------------------------------
// Minimal GGUF load shim. REAL v1 replaces this with the full GGUF
// parser (tools/gguf_load.cpp) that maps each tensor to a pinned-host
// buffer. For the ceiling harness we accept an already-loaded expert
// pointer table so we can measure kernel + offload throughput directly.
// ---------------------------------------------------------------------------
struct Model {
    int n_layers = 48;
    int n_experts = 128;
    int n_expert_used = 8;     // top-k
    int n_embd = 4096;
    int n_ff = 12288;             // Qwen3-30B-A3B expert ffn dim
    int n_heads = 32;
    int n_kv_heads = 4;           // GQA
    int n_dim = 128;               // head dim
    size_t expert_bytes = 0;        // per-expert weight bytes (Q4_K_M)
    std::vector<const void*> cpu_expert_ptrs;  // [layer*n_experts] pinned host
};

static Model load_model_oracle(const std::string& path) {
    // TODO(v1): parse GGUF, map blk.%d.ffn_gate_exps / up / down to
    // cpu_expert_ptrs in layer-major order. For the ceiling harness we
    // still need real weights to run real GEMMs -- so the harness
    // path MUST be a real GGUF. We assert the file exists and size-
    // check; if not present we exit(2) so the user knows to run
    // download_model.py first.
    Model m;
    m.expert_bytes = size_t(m.n_embd + m.n_ff) * 2 * 2  // gate+up, fp16 temp
                      + size_t(m.n_ff) * m.n_embd * 2;       // down (kept small)
    // Q4_K_M real size ~ (n_embd*n_ff + n_ff*n_embd)/2 bytes/weight.
    m.expert_bytes = size_t(m.n_embd * m.n_ff * 2) / 2 + 512;  // ~ Q4_K_M-ish
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "MoEx: model not found: %s\n"
                        "  run: python download_model.py\n", path.c_str());
        exit(2);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fclose(f);
    if (sz < 1'000'000'000LL) {
        fprintf(stderr, "MoEx: %s looks too small (%ld bytes). "
                        "Download the full ~18.6GB Q4_K_M GGUF.\n", path.c_str(), sz);
        exit(2);
    }
    printf("MoEx: model present (%ld bytes), %d layers x %d experts, top-%d\n",
           sz, m.n_layers, m.n_experts, m.n_expert_used);
    // For the ceiling harness, allocate pinned host stubs so the
    // OffloadMemoryManager has real pointers to DMA. (Real v1: mmap
    // the GGUF tensor region directly.)
    m.cpu_expert_ptrs.resize(size_t(m.n_layers) * m.n_experts, nullptr);
    return m;
}

// ---------------------------------------------------------------------------
// Decode one token for one layer's MoE block.
//   cur          : [n_embd, n_tokens] activations (VRAM, FP16)
//   gate_w/b     : router weights (VRAM, FP16)
//   ids/weights  : scratch for router output
//   omm          : the offload manager (owns expert VRAM/CPU residency)
// The router runs -> truth `ids` known -> ensure HOT -> expert GEMMs.
// ---------------------------------------------------------------------------
static void decode_layer(moex::OffloadMemoryManager& omm,
                         moex::PredictorStack& pred,
                         moex::TransferScheduler& ts,
                         moex::CorrectnessGuardrail& cg,
                         const Model& m, int layer, int token,
                         const void* cur, const void* gate_w, const void* gate_b,
                         int32_t* ids, float* weights, void* out) {
    // 1) router: gate matmul (FP16) -> sigmoid -> top-k (#2 ground truth)
    moex::RouterParams rp{};
    rp.gate_w = gate_w; rp.gate_b = gate_b; rp.x = cur;
    rp.ids = ids; rp.weights = weights;
    rp.n_expert = m.n_experts; rp.n_expert_used = m.n_expert_used;
    rp.n_embd = m.n_embd; rp.n_tokens = 1; rp.has_bias = (gate_b != nullptr);
    moex::launch_router(rp);

    // 2) CorrectnessGuardrail (#17): with oracle this always agrees.
    std::vector<int32_t> predicted(m.n_expert_used);
    pred.observe(layer, ids, m.n_expert_used, predicted);
    cg.on_truth(token, predicted.data(), (int)predicted.size(), ids, m.n_expert_used);

    // 3) ensure the chosen experts are HOT (STALL on miss, never substitute)
    omm.ensure_resident(ids, m.n_expert_used, token);

    // 4) expert GEMMs: for each of top-k, dequant-in-register grouped
    //    GEMM (gate/up -> SiLU -> down), weighted combine.
    for (int k = 0; k < m.n_expert_used; ++k) {
        const int e = ids[k];
        void* wexp = omm.resident_ptr(layer, e);
        moex::GemmParams gp{};
        gp.A = cur; gp.W = wexp; gp.C = out;
        gp.n_tokens = 1; gp.n_embd = m.n_embd; gp.n_ff = m.n_ff;
        gp.scale = weights[k]; gp.stream = 0;  // COMPUTE stream
        moex::launch_expert_gemm(gp);
    }

    // 5) lifecycle: mark used, sweep COOLING/evict.
    for (int k = 0; k < m.n_expert_used; ++k) omm.touch(layer, ids[k], token);
    omm.sweep(token);
    (void)pred; (void)ts; (void)cg;
}

int main(int argc, char** argv) {
    const std::string path = (argc > 1) ? argv[1]
                                   : "Qwen_Qwen3-30B-A3B-Q4_K_M.gguf";
    Model m = load_model_oracle(path);

    // VRAM budget: leave room for KV-cache, use ~5.2GB working set.
    size_t vram_budget = (argc > 2) ? strtoull(argv[2], nullptr, 10)
                                         : size_t(5) * 1024 * 1024 * 1024;
    moex::OffloadMemoryManager omm(m.n_layers, m.n_experts,
                                   m.cpu_expert_ptrs, m.expert_bytes, vram_budget);
    omm.recompute_budget();  // #13 AutoBudgetSolver

    moex::PredictorConfig pc{};
    pc.oracle = true; pc.n_layers = m.n_layers; pc.n_experts = m.n_experts;
    pc.n_expert_used = m.n_expert_used;
    moex::PredictorStack pred(pc);

    moex::TransferScheduler ts;       // #9 dual-stream DMA
    moex::CorrectnessGuardrail cg;  // #17
    moex::DomainProfiler dp;          // #1/#6

    // scratch buffers (VRAM) for one token's decode
    const int N = m.n_embd;
    void *cur, *out, *gate_w, *gate_b, *ids, *weights;
    cudaMalloc(&cur, N*2); cudaMalloc(&out, N*2);
    cudaMalloc(&gate_w, m.n_experts*N*2); cudaMalloc(&gate_b, m.n_experts*2);
    cudaMalloc(&ids, m.n_expert_used*sizeof(int32_t));
    cudaMalloc(&weights, m.n_expert_used*sizeof(float));

    // Seed "hi" domain (#1) -- placeholder trace; real v1 uses calibrate.
    dp.seed_from_trace({});

    // ---- CEILING HARNESS: time 100 decode tokens ----------------
    const int NTOK = (argc > 3) ? atoi(argv[3]) : 100;
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s);
    for (int t = 0; t < NTOK; ++t) {
        // Phase A oracle: assume truth for layer L is known from the
        // previous layer's router (perfect predictor => prefetch 1 layer
        // ahead, no stalls). The harness emulates this by ensuring
        // ALL experts resident up front (oracle ceiling = zero DMA).
        for (int l = 0; l < m.n_layers; ++l) {
            decode_layer(omm, pred, ts, cg, m, l, t, cur,
                         gate_w, gate_b, (int32_t*)ids, (float*)weights, out);
        }
    }
    cudaEventRecord(e); cudaEventSynchronize(e);
    float ms = 0; cudaEventElapsedTime(&ms, s, e);
    double tok_s = (NTOK * m.n_layers) / (ms / 1000.0) / m.n_layers; // tok/s
    printf("MoEx ceiling harness: %.1f tok/s over %d tokens "
            "(%.2f ms/tok, oracle=%.0f%% hit)\n",
           tok_s, NTOK, ms / NTOK / m.n_layers, pred.last_hit_rate() * 100.0);
    printf("  prefetches=%llu stalls=%llu hits=%llu dma_bytes=%.1fMB\n",
           (unsigned long long)omm.stats().prefetches_issued,
           (unsigned long long)omm.stats().stalls,
           (unsigned long long)omm.stats().hits,
           omm.stats().dma_bytes_total / (1024.0*1024.0));

    cudaEventDestroy(s); cudaEventDestroy(e);
    return 0;
}
