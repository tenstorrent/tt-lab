// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "serve.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

class Tokenizer;

enum class TtFirmwareBackend {
    sim,
    silicon,
};

struct TtMeshConfig {
    static constexpr size_t max_chips = 4;
    static constexpr size_t tiles_per_chip = 8;
    size_t shard_count = tiles_per_chip;

    constexpr bool valid() const {
        return shard_count == tiles_per_chip || shard_count == max_chips * tiles_per_chip;
    }
    constexpr size_t chip_count() const {
        return shard_count == max_chips * tiles_per_chip ? max_chips : 1;
    }
    constexpr size_t local_shard_count() const {
        return shard_count / chip_count();
    }
};

// Report device stage cycles and host phase timings at the end of a run.
void tt_enable_profiling();

// Where the weights come from: a Hugging Face checkpoint directory (--hf), converted at load.
struct TtModelFiles {
    const char *hf_path = nullptr;
};

// One prompt of a run: harmony-formatted text, its tokens and the most tokens to generate after it.
struct TtPrompt {
    std::string formatted;
    std::vector<int32_t> tokens;
    size_t generation_limit = 0;
};

// With several prompts (--sim only), the weights are loaded once and each prompt runs in a child process forked from
// the loaded simulator, at most `jobs` at a time; each child prints what a run of that prompt alone would, in prompt
// order.
void run_tt_firmware_inference(TtFirmwareBackend backend, const char *sim_path, const TtModelFiles &model,
                               const Tokenizer &tokenizer, const std::vector<TtPrompt> &prompts, TtMeshConfig mesh,
                               size_t prefill_chunk, size_t jobs);
// serve's engine on the simulator or silicon, the weights loaded and a context of `context` positions allocated.
std::unique_ptr<ServeEngine> make_tt_serve_engine(TtFirmwareBackend backend, const char *sim_path,
                                                  const TtModelFiles &model, TtMeshConfig mesh, size_t context,
                                                  size_t prefill_chunk);
// The whole prompt goes through prefill commands of prefill_chunk tokens (0: the most a command takes; 1: token
// commands), checked at the end of each, before the decode chain.
void run_tt_firmware_proxy_check(TtFirmwareBackend backend, const char *sim_path, const TtModelFiles &model,
                                 const std::vector<TtPrompt> &prompts, size_t layer_limit, TtMeshConfig mesh,
                                 size_t prefill_chunk, size_t jobs);
// Prints the prompt, then the greedy tokens from next on until eos or generation_limit, each one after from
// step(token, position), and the prefill and decode rates.
void print_generation(const Tokenizer &tokenizer, const std::string &formatted_prompt, size_t prompt_count,
                      size_t generation_limit, int32_t eos, double prefill_seconds, int32_t next,
                      const std::function<int32_t(int32_t, size_t)> &step);
void run_device_proxy_generation(const TtModelFiles &model, const Tokenizer &tokenizer,
                                 const std::string &formatted_prompt, const int32_t *prompt_tokens, size_t prompt_count,
                                 size_t generation_limit);
void run_device_proxy_check(const TtModelFiles &model, const int32_t *prompt_tokens, size_t prompt_count,
                            size_t layer_limit);
