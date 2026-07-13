// MoEx — OffloadMemoryManager
// Owns the per-expert GPU<->CPU memory hierarchy. Each of
// (n_layers * n_experts) experts is an independently pageable object in a
// 4-state lifecycle. This is the engine's novel primitive (#8 lifecycle,
// #12 per-expert quant, #13 AutoBudgetSolver).
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <cuda_runtime.h>  // cudaStream_t (header must be self-sufficient)

namespace moex {

// Lifecycle states (#8). Eviction priority is the inverse of "heat":
//   COLD  < WARMING < HOT < COOLING
// A COOLING expert has had its chance and is evicted BEFORE a COLD
// one (which was never loaded). See eviction priority note in .cpp.
enum class ExpertState : uint8_t {
    COLD,     // not in VRAM (weights live in pinned CPU RAM)
    WARMING,  // prefetch DMA issued, not yet arrived
    HOT,      // resident in VRAM, usable
    COOLING,  // resident but unused for N tokens -> next to evict
};

struct ExpertHandle {
    int layer;
    int expert;
    ExpertState state = ExpertState::COLD;
    void* vram_ptr   = nullptr;  // resident weights (Q4_K_M or FP16)
    const void* cpu_ptr = nullptr;  // pinned host weights (always present)
    size_t n_bytes   = 0;
    int   last_used_tok = -1;
    // AutoBudgetSolver (#13): per-expert quant choice.
    bool hot_is_fp16 = false;   // else Q4_K_M (cheaper, resident)
};

// Configuration derived from live VRAM headroom (#13 AutoBudgetSolver).
struct Budget {
    size_t vram_working_set;  // bytes available for experts + KV
    int    top_k;              // routed experts per token (model default = 8)
    int    cooling_tokens;     // N tokens idle => COOLING
    bool   per_expert_fp16;   // HOT experts kept FP16 (more VRAM, more speed)
};

class OffloadMemoryManager {
public:
    // model weights: one CPU pointer per (layer, expert). n_experts per layer.
    OffloadMemoryManager(int n_layers, int n_experts,
                         const std::vector<const void*>& cpu_expert_ptrs,
                         size_t expert_bytes,
                         size_t vram_budget_bytes);

    ~OffloadMemoryManager();

    // AutoBudgetSolver (#13): measure live VRAM, set top_k + quant policy.
    // Called once at startup and re-called on domain switch (#6).
    void recompute_budget();
    const Budget& budget() const { return budget_; }

    // Core entry each decode step. Given the ground-truth `ids` chosen by
    // the router, ensure those experts are HOT before the GEMM runs.
    //
    // HARD RULE: on a miss we STALL (wait for DMA) -- we NEVER
    // substitute a neighbor. Stall = slow; substitute = silently wrong.
    // Returns the VRAM pointers for the requested experts, in `ids` order.
    // `predicted_ids` (may be empty) drives PREFETCH of next-layer experts
    // on the COPY stream (overlapped, never blocking).
    void ensure_resident(const int32_t* ids, int n_ids, int token,
                        const int32_t* predicted_ids = nullptr, int n_pred = 0);

    // Mark an expert used (updates last_used_tok, HOT/COOLING).
    void touch(int layer, int expert, int token);

    // Lifecycle sweep: promote WARMING->HOT on DMA done, HOT->COOLING
    // after `cooling_tokens`, evict COOLING before COLD.
    void sweep(int token);

    // Pointer access for the kernel launcher.
    void* resident_ptr(int layer, int expert) const;
    ExpertState state(int layer, int expert) const;

    // ---- stats for the calibration/ceiling harness ----
    struct Stats {
        uint64_t prefetches_issued = 0;
        uint64_t stalls              = 0;  // misses that blocked compute
        uint64_t hits                = 0;
        double   dma_bytes_total    = 0;
    };
    const Stats& stats() const { return stats_; }

private:
    int n_layers_, n_experts_;
    std::vector<ExpertHandle> experts_;  // indexed layer*n_experts + expert
    size_t expert_bytes_, vram_budget_;
    void*  vram_pool_   = nullptr;  // our own VRAM arena (cudaMalloc)
    void*  pinned_pool_  = nullptr;  // host pinned (cudaMallocHost)
    cudaStream_t copy_stream_;
    Budget budget_;
    Stats stats_;

    // TODO(user): EVICTION PRIORITY (your #8 decision).
    // Implement the comparator that picks which resident expert to evict when
    // the VRAM arena is full. The spec says: COOLING before COLD.
    // Write the < operator here:
    //   int score(ExpertState s) { return s==COOLING?0 : s==COLD?1 : 2; }
    //   -> evict lowest score first. Confirm this matches your intent,
    //   then fill sweep() to use it.
    int eviction_priority(const ExpertHandle& e) const;

    // TODO(user): BUDGET DECISION (#13 AutoBudgetSolver).
    // Given vram_budget_bytes_ and current headroom, pick:
    //   - top_k (model default 8; drop toward 2 under pressure)
    //   - per_expert_fp16 (true = HOT experts kept FP16, needs more VRAM)
    // The spec ties this to your "fewer/bigger experts = more pin-able"
    // idea: under tight VRAM, prefer wider top-k OFF (smaller active
    // set) so more experts stay resident. Fill recompute_budget().
    void decide_budget();

    ExpertHandle& at(int l, int e) {
        return experts_[l * n_experts_ + e];
    }
    const ExpertHandle& at(int l, int e) const {
        return experts_[l * n_experts_ + e];
    }
};

}  // namespace moex
