// MoEx — minimal GGUF loader shim.
//
// REAL v1 replaces this with the full GGUF parser (tensor headers,
// K-quant block layout) that mmaps each expert weight tensor to a
// pinnd-host buffer and returns the pointer table. For the ceiling
// harness we provide enough structure that moex.cpp can run real
// expert GEMMs against real (or stub) weights.
//
// This file is intentionally SMALL: it does NOT reimplement llama.cpp's
// gguf.cpp. It maps ONLY what Qwen3-MoE needs:
//   blk.<l>.ffn_gate_exps, blk.<l>.ffn_up_exps, blk.<l>.ffn_down_exps
// (each [n_experts, n_ff, n_embd] Q4_K_M) + the router
// blk.<l>.ffn_gate_inp / ffn_gate.
//
// TODO(v1): fill the GGUF header parse + tensor mmapping. Until then,
// load_model_oracle() in moex.cpp allocates stubs and asserts the
// real file is present (already downloaded via download_model.py).
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

struct MoExModel {
    int n_layers = 48, n_experts = 128, n_expert_used = 8;
    int n_embd = 4096, n_ff = 12288;
    size_t expert_bytes = 0;
    std::vector<const void*> cpu_expert_ptrs;  // [layer*n_experts] (gate+up+down packed or per-tensor)
};

// Phase A: assert real file, size-check, return model dims.
// Real v1: parse GGUF, mmap tensors to pinned host.
static MoExModel moex_gguf_load(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "MoEx: GGUF not found: %s\n  run: python download_model.py\n", path.c_str());
        exit(2);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fclose(f);
    if (sz < 1000000000LL) {
        fprintf(stderr, "MoEx: %s too small (%ld B); download full ~18.6GB Q4_K_M.\n", path.c_str(), sz);
        exit(2);
    }
    MoExModel m;
    m.expert_bytes = size_t(m.n_embd) * m.n_ff * 2 / 2 + 512;  // ~Q4_K_M per expert weight
    m.cpu_expert_ptrs.resize(size_t(m.n_layers) * m.n_experts, nullptr);
    printf("MoEx: GGUF ok (%ld B), %dL x %dE top-%d, expert=%zu B\n",
           sz, m.n_layers, m.n_experts, m.n_expert_used, m.expert_bytes);
    return m;
}
