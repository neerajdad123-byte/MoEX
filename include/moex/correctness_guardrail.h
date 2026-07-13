// MoEx — CorrectnessGuardrail (#17)
// Non-negotiable: a wrong predictor must STALL (degrade to
// all-resident / recompute), NEVER silently substitute an expert.
//
// Mechanism: every K tokens, shadow-run the real router for a layer
// and compare its `ids` to the predictor's. If NLL / agreement drifts
// past a threshold, trip the guardrail -> engine falls back to
// "ensure ALL experts resident" (safe, slow) until re-validated.
//
// Phase A: present + wired (it always agrees, since oracle = truth),
// but the threshold + fallback are real so Phase B's risk is contained.
#pragma once
#include <cstdint>

namespace moex {

class CorrectnessGuardrail {
public:
    struct Config {
        int   shadow_every_k = 16;   // validate every K tokens
        double agree_floor  = 0.95;  // below this -> trip
    };

    explicit CorrectnessGuardrail(const Config& c = Config{}) : cfg_(c) {}

    // Returns true if the predictor agrees with ground truth for this layer.
    bool on_truth(int token, const int32_t* predictor_ids, int n_pred,
                   const int32_t* truth_ids, int n_truth);

    bool tripped() const { return tripped_; }
    void reset() { tripped_ = false; agree_run_ = 0; agree_hits_ = 0; }

private:
    Config cfg_;
    bool   tripped_    = false;
    uint64_t shadow_calls_ = 0;
    uint64_t agree_run_   = 0;  // running agree windows
    uint64_t agree_hits_  = 0;
};

}  // namespace moex
