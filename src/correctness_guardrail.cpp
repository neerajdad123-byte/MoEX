// MoEx — CorrectnessGuardrail implementation (#17).
#include "moex/correctness_guardrail.h"

namespace moex {

bool CorrectnessGuardrail::on_truth(int token, const int32_t* predictor_ids,
                                     int n_pred, const int32_t* truth_ids,
                                     int n_truth) {
    if (tripped_) return false;
    if (n_pred == 0 || n_truth == 0) return true;  // no prediction to check

    // Count agreements between predictor and ground truth for this layer.
    int agree = 0;
    for (int i = 0; i < n_pred && i < n_truth; ++i)
        if (predictor_ids[i] == truth_ids[i]) ++agree;
    const double a = double(agree) / n_truth;

    // Rolling window over shadow_every_k calls.
    ++shadow_calls_;
    agree_run_ += agree;
    agree_hits_ += n_truth;

    if (shadow_calls_ >= (uint64_t)cfg_.shadow_every_k) {
        const double window = double(agree_run_) / agree_hits_;
        if (window < cfg_.agree_floor) {
            tripped_ = true;  // degrade to all-resident; never substitute
        }
        shadow_calls_ = agree_run_ = agree_hits_ = 0;
    }
    (void)a; (void)token;
    return !tripped_;
}

}  // namespace moex
