// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "sampling.h"

#include "simd.h"
#include "tensor.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace {

// Eight lanes whatever the target, so lane sums have one order everywhere.
typedef int32_t vec_i32x8 __attribute__((vector_size(32)));

constexpr size_t block = 256;
// Weights below e^-87 are 0, so 2^n below stays a normal float.
constexpr float lowest_exponent = -87.0f;

// e^x for x <= 0 on floats or lanes of them (0 for x < -87 or NaN): x = n ln2 + r with |r| <= ln2/2 (Cody and Waite's
// split of ln2, whose high part times any n here is exact), e^r by its Taylor series to r^7 (error below 2^-27), times
// 2^n.
template<class T, class I> T exp_lanes(T x) {
    // Clamped first, so NaN and far-negative x never reach the exponent bits.
    const T clamped = x >= lowest_exponent ? x : T{} + lowest_exponent;
    // n = round(x / ln2) in the low bits of shifted (exact while |n| < 2^22), which then become 2^n's exponent field
    // with integer arithmetic only.
    const T shifted = clamped * 1.44269504f + 0x1.8p23f;
    const T n = shifted - 0x1.8p23f;
    const T r = (clamped - n * 0.693359375f) - n * -2.12194440e-4f;
    T p = T{} + 1.0f / 5040.0f;
    for (const float c : {1.0f / 720.0f, 1.0f / 120.0f, 1.0f / 24.0f, 1.0f / 6.0f, 0.5f, 1.0f, 1.0f}) {
        p = p * r + c;
    }
    const I bits = (std::bit_cast<I>(shifted) - std::bit_cast<int32_t>(0x1.8p23f) + 127) << 23;
    const T scaled = p * std::bit_cast<T>(bits);
    return x >= lowest_exponent ? scaled : T{} + 0.0f;
}

uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

} // namespace

float Sampler::exp_nonpositive(float x) {
    return exp_lanes<float, int32_t>(x);
}

double Sampler::uniform(uint64_t seed, uint64_t step) {
    const uint64_t bits = mix64(seed + 0x9E3779B97F4A7C15ull * (mix64(step + 0x9E3779B97F4A7C15ull) | 1));
    return double(bits >> 11) * 0x1p-53;
}

Sampler::Sampler(size_t vocabulary)
    : vocabulary_(vocabulary), weights_((vocabulary + block - 1) / block * block, 0.0f),
      block_sums_((vocabulary + block - 1) / block), candidates_(vocabulary) {
    if (vocabulary == 0 || vocabulary % 8 || vocabulary > size_t(INT32_MAX)) {
        throw std::invalid_argument("sampling needs a vocabulary of a positive multiple of 8 tokens");
    }
}

int32_t Sampler::sample(const float *logits, const SamplingParams &params, uint64_t step) {
    if (!(params.temperature == 0.0 || (params.temperature >= 1e-6 && params.temperature <= 1e6)) ||
        !(params.top_p > 0.0 && params.top_p <= 1.0)) {
        throw std::invalid_argument("temperature must be 0 or 1e-6 to 1e6, and top_p above 0 and at most 1");
    }
    const size_t top = first_argmax(logits, vocabulary_);
    if (params.temperature == 0.0 || params.top_k == 1) {
        return int32_t(top);
    }
    const float largest = logits[top];
    if (!std::isfinite(largest)) {
        throw std::runtime_error("sampling needs a finite largest logit");
    }
    const float scale = float(1.0 / params.temperature);

    // Weights, and their sums by block: eight float lanes, then as doubles ((0 + 1) + (2 + 3)) + ((4 + 5) + (6 + 7)).
    double total = 0.0;
    for (size_t b = 0; b * block < vocabulary_; ++b) {
        vec_f32x8 lanes{};
        for (size_t i = b * block; i < std::min(vocabulary_, (b + 1) * block); i += 8) {
            const vec_f32x8 w = exp_lanes<vec_f32x8, vec_i32x8>((vec_load<vec_f32x8>(logits + i) - largest) * scale);
            vec_store(weights_.data() + i, w);
            lanes += w;
        }
        double sum[8];
        for (size_t lane = 0; lane < 8; ++lane) {
            sum[lane] = double(lanes[lane]);
        }
        block_sums_[b] = ((sum[0] + sum[1]) + (sum[2] + sum[3])) + ((sum[4] + sum[5]) + (sum[6] + sum[7]));
        total += block_sums_[b];
    }
    const double u = uniform(params.seed, step);

    if (params.top_k == 0 && params.top_p == 1.0) {
        const double target = u * total;
        double running = 0.0;
        size_t b = 0;
        while (b + 1 < block_sums_.size() && running + block_sums_[b] <= target) {
            running += block_sums_[b++];
        }
        size_t last = top;
        for (size_t i = b * block; i < std::min(vocabulary_, (b + 1) * block); ++i) {
            if (weights_[i] > 0.0f) {
                running += double(weights_[i]);
                last = i;
                if (running > target) {
                    return int32_t(i);
                }
            }
        }
        return int32_t(last); // Only when rounding leaves the block's sum short of target.
    }

    // The likeliest tokens: the weighted ones with logits at or above a bound, lowered until they hold top_k tokens or
    // the nucleus. Any such set is a prefix of the likeliest-first order, so the bounds tried don't change the result.
    auto likelier = [logits](int32_t a, int32_t b) {
        return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
    };
    for (double threshold = -4.0;; threshold -= 4.0) {
        const bool all = threshold < double(lowest_exponent);
        const float bound = float(double(largest) + threshold * params.temperature);
        size_t count = 0;
        for (size_t i = 0; i < vocabulary_; ++i) {
            if (weights_[i] > 0.0f && (all || logits[i] >= bound)) {
                candidates_[count++] = int32_t(i);
            }
        }
        if (params.top_k && count < params.top_k && !all) {
            continue;
        }
        const size_t kept = params.top_k ? std::min(count, params.top_k) : count;
        std::partial_sort(candidates_.begin(), candidates_.begin() + ptrdiff_t(kept),
                          candidates_.begin() + ptrdiff_t(count), likelier);
        double whole = total;
        if (params.top_k) {
            whole = 0.0;
            for (size_t c = 0; c < kept; ++c) {
                whole += double(weights_[size_t(candidates_[c])]);
            }
        }
        const double needed = params.top_p * whole;
        double nucleus_sum = 0.0;
        size_t nucleus = 0;
        while (nucleus < kept && nucleus_sum < needed) {
            nucleus_sum += double(weights_[size_t(candidates_[nucleus++])]);
        }
        if (nucleus_sum < needed && !all && !params.top_k) {
            continue;
        }
        const double target = u * nucleus_sum;
        double running = 0.0;
        for (size_t c = 0; c < nucleus; ++c) {
            running += double(weights_[size_t(candidates_[c])]);
            if (running > target) {
                return candidates_[c];
            }
        }
        return candidates_[nucleus - 1]; // Only when rounding leaves the sum short of target.
    }
}
