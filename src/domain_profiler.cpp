// MoEx — DomainProfiler implementation (#1 preload, #6 auto-detect).
#include "moex/domain_profiler.h"
#include <algorithm>

namespace moex {

void DomainProfiler::seed_from_trace(
    const std::vector<std::vector<int32_t>>& per_layer_ids) {
    // Phase A: store the seed trace as the "default" domain so we
    // can pin its top-N experts at startup. Real v1 feeds the 500-
    // prompt calibrate.py trace here to build per-domain profiles.
    std::vector<int32_t> flat;
    for (const auto& layer : per_layer_ids)
        for (int32_t e : layer) flat.push_back(e);
    domains_["default"] = flat;
    active_ = "default";
}

void DomainProfiler::add_domain(
    const std::string& name,
    const std::vector<std::vector<int32_t>>& per_layer_ids, int /*top_n*/) {
    std::vector<int32_t> flat;
    for (const auto& layer : per_layer_ids)
        for (int32_t e : layer) flat.push_back(e);
    domains_[name] = flat;
}

std::string DomainProfiler::detect(const std::vector<int32_t>& /*cur_activation*/,
                                  double /*margin*/) const {
    // TODO(Phase B): cosine similarity vs each domain's profile vector,
    // with hysteresis (only switch if new match beats current by
    // `margin`) so we don't thrash preload every 20 tokens (#6).
    return active_;  // oracle: stick with current domain
}

const std::vector<int32_t>* DomainProfiler::top_experts_for(
    const std::string& domain) const {
    auto it = domains_.find(domain);
    return it == domains_.end() ? nullptr : &it->second;
}

}  // namespace moex
