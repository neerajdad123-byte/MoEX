// MoEx — PredictorStack implementation (Phase A oracle).
#include "moex/predictor_stack.h"

namespace moex {

std::vector<int32_t> PredictorStack::predict_next(
    int /*layer*/, const int32_t* /*cur_ids*/, int /*n_cur*/) const {
    // ORACLE mode: we rely on ground truth (the router already ran),
    // so "predict next" returns empty -- the decode loop uses the JIT
    // truth for the current layer and Phase B fills look-ahead here.
    return {};
}

void PredictorStack::observe(int /*layer*/, const int32_t* /*truth_ids*/,
                              int /*n*/, const std::vector<int32_t>& /*predicted*/) {
    // ORACLE: every observation is a hit.
    n_pred_ += 1; n_hit_ += 1;
    hit_rate_ = n_pred_ ? double(n_hit_) / n_pred_ : 1.0;
}

}  // namespace moex
