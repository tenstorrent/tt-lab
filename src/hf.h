// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "requant.h"
#include "safetensors.h"
#include "tensor.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <vector>

// What tt-lab reads from a Hugging Face gpt-oss checkpoint's config.json. Everything else in it must be gpt-oss's
// fixed values, which tt-lab hardcodes.
struct HfConfig {
    size_t layers = 0;
    size_t experts = 0;
    int32_t eos_token_id = 0;
    size_t vocab_size = 0;
};

HfConfig read_hf_config(const std::string &directory);

// The device weights of a Hugging Face gpt-oss checkpoint as records with llama.cpp's tensor names
// ("blk.0.attn_q.weight"), in the formats and order the device image takes (the order places them in DRAM). Payloads
// are converted on request from the checkpoint's read-only mmaps, single-threaded. The CPU model reads the same
// records: matrices as their BF16 values in place, the rest widened to F32.
class HfWeights {
  public:
    struct Record {
        std::string name;
        uint32_t format = 0;
        std::vector<uint64_t> shape; // The contiguous dimension is first.
        uint64_t size = 0;
    };

    explicit HfWeights(const std::string &directory);
    ~HfWeights();

    const HfConfig &config() const {
        return config_;
    }
    const std::vector<Record> &records() const {
        return records_;
    }
    // Record i's payload as stored in the checkpoint (BF16 rows in the same order), or null if it must be converted.
    const std::byte *view(size_t i) const;
    void convert(size_t i, const ByteSink &sink) const;
    // One expert's BFP8 strips of an expert record.
    void convert_expert(size_t i, size_t expert, const ByteSink &sink) const;
    // A record's values widened from the checkpoint's BF16 to F32 (the CPU model's biases, norms, sinks and router
    // weights), built on first use; null if there is no such record.
    const CpuTensor *f32_tensor(std::string_view name) const;
    // A matrix record's BF16 values where the checkpoint stores them; null if there is no such record.
    const CpuTensor *bf16_tensor(std::string_view name) const;
    // An expert weight record (name without ".bfp8") where the checkpoint stores its MXFP4 blocks.
    Mxfp4Matrix expert_matrix(std::string_view name) const;

  private:
    struct Source;

    size_t find(std::string_view name) const;
    Mxfp4Matrix expert_matrix(size_t i) const;

    HfConfig config_;
    SafetensorsCheckpoint checkpoint_;
    std::vector<Record> records_;
    std::vector<Source> sources_;
    // The checkpoint tensors record i is the last to read and no record uses in place: convert(i) releases them.
    std::vector<std::vector<const SafetensorsTensor *>> released_after_;
    mutable std::deque<std::vector<float>> f32_values_;
    mutable std::deque<CpuTensor> cpu_tensors_;
};
