// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

struct SafetensorsTensor {
    std::string dtype;
    std::vector<uint64_t> shape; // Row-major: the contiguous dimension is last.
    const std::byte *data = nullptr;
    uint64_t size = 0;
};

// A read-only view of a Hugging Face checkpoint directory: every shard named in
// DIRECTORY/model.safetensors.index.json, memory-mapped.
class SafetensorsCheckpoint {
  public:
    explicit SafetensorsCheckpoint(const char *directory);
    ~SafetensorsCheckpoint();

    SafetensorsCheckpoint(const SafetensorsCheckpoint &) = delete;
    SafetensorsCheckpoint &operator=(const SafetensorsCheckpoint &) = delete;

    const SafetensorsTensor *tensor(std::string_view name) const;
    // Drops a tensor's pages, rounded out to whole pages, from this process (MADV_DONTNEED). The mappings are
    // MAP_PRIVATE and PROT_READ, so the pages are clean copies of the file: a later read faults the same bytes back in
    // from the page cache or the file.
    void release(const SafetensorsTensor &tensor) const;

  private:
    struct Mapping {
        const std::byte *bytes = nullptr;
        size_t size = 0;
    };

    void open_shard(const std::string &path);

    std::vector<Mapping> mappings_;
    std::unordered_map<std::string, SafetensorsTensor> tensors_;
};
