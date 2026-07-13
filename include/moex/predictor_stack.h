// MoEx — PredictorStack
// Phase A ships ORACLE mode: it knows the ground-truth `ids`
// (because the router already ran) and reports 100% accuracy. That is
// the UPPER BOUND ceiling we measure first.
//
// Phase B (later) fills this with the real models:
//   L1 PhaseDetector (#2): prefill / early-decode / steady / ctx-switch
//   L2 N-token forecaster (#2): P(experts in next 5-50 tok)
//   L3 per-token + 2-bit saturating branch counter (#4 #2):
//       adaptive confidence, prefetch gate.
//   Markov P(j@L+1 | i@L) per domain (#3).
//   DomainProfiler auto-detect (#6) from activation cosine vs profiles.
//   ExpertEmbedding KNN prefetch (#5) -- NEVER substitute.
#pragma once
#include <cstdint>
#include <vector>

namespace moex {

struct PredictorConfig {
    bool oracle = true;        // Phase A: trust ground truth
    int  n_layers;
    int  n_experts;
    int  n_expert_used;     // top-k
    // TODO(Phase B): add per-domain Markov tables, branch-counter
    // arrays, domain profile vectors, embedding matrix here.
};

class PredictorStack {
public:
    explicit PredictorStack(const PredictorConfig& cfg) : cfg_(cfg) {}

    // Given the ground-truth ids the router just produced for `layer`,
    // return the predicted expert ids for the NEXT layer (L3).
    //
    // ORACLE (Phase A): returns the ground-truth of the NEXT layer
    // -- but the decode loop only KNOWS current-layer truth, so for the
    // oracle ceiling we instead prefetch using current truth shifted by 1
    // layer applied to the NEXT layer's gate. The harness wires this
    // so Phase A measures pure offload + overlap with a perfect
    // predictor (100% hit). See moex.cpp decode loop for the wiring.
    //
    // Returns empty in oracle mode for "predict next" (we rely on the
    // JIT truth); the real value is Phase B's look-ahead.
    std::vector<int32_t> predict_next(int layer, const int32_t* cur_ids,
                                   int n_cur) const;

    // Record an observation (for Phase B training / accuracy telemetry).
    void observe(int layer, const int32_t* truth_ids, int n,
                 const std::vector<int32_t>& predicted);

    // Phase-A oracle accuracy = 1.0 always (we trust truth).
    double last_hit_rate() const { return hit_rate_; }

    const PredictorConfig& cfg() const { return cfg_; }

private:
    PredictorConfig cfg_;
    double hit_rate_ = 1.0;   // oracle
    uint64_t n_pred_ = 0, n_hit_ = 0;
};

}  // namespace moex
