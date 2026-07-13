// MoEx — DomainProfiler (#1 preload, #6 auto-detect)
// Builds a per-domain activation profile (which top-N experts fire) and
// auto-detects the active domain from the first ~20 tokens' activation
// vector via cosine similarity -- with a HYSTERESIS gate so we don't
// thrash the preload strategy every 20 tokens (#6 reframe).
//
// Phase A: profile container + the "hi" seed-pin API. Phase B fills
// the cosine classifier + hysteresis + per-domain Markov seeding.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>

namespace moex {

class DomainProfiler {
public:
    // Seed the "hi" / default domain: pin the top-N experts per layer
    // from a single traced prompt (#1). Called once at startup, then
    // re-driven by calibrate.py's 500-prompt trace to build per-domain
    // profiles.
    void seed_from_trace(const std::vector<std::vector<int32_t>>& per_layer_ids);

    // Register a named domain profile (from the 500-prompt harness).
    void add_domain(const std::string& name,
                    const std::vector<std::vector<int32_t>>& per_layer_ids,
                    int top_n);

    // Auto-detect current domain (#6). Returns the domain name whose
    // activation profile best matches `cur_activation`. Hysteresis:
    // only switches if the new match beats the current by `margin`.
    // TODO(Phase B): cosine sim vs stored profile vectors + hysteresis.
    std::string detect(const std::vector<int32_t>& cur_activation,
                        double margin = 0.10) const;

    // Top-N resident experts for `domain` (used to preload at start).
    const std::vector<int32_t>* top_experts_for(const std::string& domain) const;

    const std::unordered_map<std::string, std::vector<int32_t>>& domains() const {
        return domains_;
    }

private:
    std::unordered_map<std::string, std::vector<int32_t>> domains_;
    std::string active_ = "default";
};

}  // namespace moex
