// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct SamplingParams {
    // 0: greedy, the first largest logit (first_argmax); else 1e-6 to 1e6.
    double temperature = 1.0;
    // The nucleus: the likeliest tokens whose probabilities first reach top_p of the whole. 1: every token.
    double top_p = 1.0;
    // The top_k likeliest tokens only. 0: no limit.
    size_t top_k = 0;
    uint64_t seed = 0;
};

// Draws tokens from softmax(logits / temperature), restricted by top_k and then top_p, with the same token for the
// same logits, parameters and step on every host: the uniform draw comes from (seed, step) alone, and every weight and
// sum is IEEE arithmetic in a fixed order (no host exp, no fused multiply-add, no order that depends on the vector
// width). A token's weight is the float e^x with x = (logit - largest logit) * float(1 / temperature), 0 where x < -87;
// sums are doubles.
//
// Order of the likeliest tokens: larger logit first, then lower index. Without top_k or top_p, the token drawn is the
// first whose running weight (summed by blocks, then within its block in index order) passes u * total; with them, the
// candidates are summed in likeliest-first order. Allocates only in its constructor.
class Sampler {
  public:
    // vocabulary: a positive multiple of 8.
    explicit Sampler(size_t vocabulary);

    int32_t sample(const float *logits, const SamplingParams &params, uint64_t step);

    // e^x for x <= 0, the exp sample() uses (exposed for tests).
    static float exp_nonpositive(float x);
    // The uniform draw in [0, 1) for (seed, step), a multiple of 2^-53.
    static double uniform(uint64_t seed, uint64_t step);

  private:
    size_t vocabulary_;
    std::vector<float> weights_;
    std::vector<double> block_sums_;
    std::vector<int32_t> candidates_;
};
