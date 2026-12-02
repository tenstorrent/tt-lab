// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "safetensors.h"

#include "json.h"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <set>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

[[noreturn]] void fail(const std::string &message) {
    throw std::runtime_error(message);
}

// Bytes per element of the dtypes a checkpoint may hold; 0 for any other.
uint64_t dtype_bytes(const std::string &dtype) {
    return dtype == "BF16" ? 2 : dtype == "F32" ? 4 : dtype == "U8" ? 1 : 0;
}

} // namespace

SafetensorsCheckpoint::SafetensorsCheckpoint(const char *directory) {
    if constexpr (std::endian::native != std::endian::little) {
        fail("only little-endian hosts are supported");
    }
    const std::string index_path = std::string(directory) + "/model.safetensors.index.json";
    const JsonValue index = read_json_file(index_path);
    const JsonValue &weight_map = index.at("weight_map");
    std::set<std::string> shards;
    for (const auto &[name, shard_value] : weight_map.members) {
        const std::string &shard = shard_value.string();
        if (shard.empty() || shard.find('/') != std::string::npos || shard[0] == '.') {
            fail(index_path + ": unsupported shard name " + shard);
        }
        shards.insert(shard);
    }
    if (shards.empty()) {
        fail(index_path + ": empty weight_map");
    }
    for (const std::string &shard : shards) {
        open_shard(std::string(directory) + "/" + shard);
    }
    for (const auto &[name, shard_value] : weight_map.members) {
        if (!tensor(name)) {
            fail(index_path + ": " + name + " is not in " + shard_value.string());
        }
    }
}

SafetensorsCheckpoint::~SafetensorsCheckpoint() {
    for (const Mapping &mapping : mappings_) {
        munmap((void *)mapping.bytes, mapping.size);
    }
}

const SafetensorsTensor *SafetensorsCheckpoint::tensor(std::string_view name) const {
    const auto found = tensors_.find(std::string(name));
    return found == tensors_.end() ? nullptr : &found->second;
}

void SafetensorsCheckpoint::release(const SafetensorsTensor &tensor) const {
    const uintptr_t page = uintptr_t(sysconf(_SC_PAGESIZE));
    const uintptr_t data = uintptr_t(tensor.data);
    for (const Mapping &mapping : mappings_) {
        const uintptr_t begin = uintptr_t(mapping.bytes);
        const uintptr_t end = begin + mapping.size;
        if (data < begin || data >= end) {
            continue;
        }
        // The mapping starts on a page, so rounding down stays inside it.
        const uintptr_t first = data & ~(page - 1);
        const uintptr_t last = std::min(end, (data + tensor.size + page - 1) & ~(page - 1));
        if (madvise((void *)first, last - first, MADV_DONTNEED) != 0) {
            fail("cannot release checkpoint pages: " + std::string(std::strerror(errno)));
        }
        return;
    }
    fail("tensor is not in a checkpoint mapping");
}

void SafetensorsCheckpoint::open_shard(const std::string &path) {
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        fail("cannot open " + path + ": " + std::strerror(errno));
    }
    struct stat status{};
    if (fstat(fd, &status) != 0 || status.st_size < 8) {
        close(fd);
        fail("cannot use " + path + ": not a safetensors file");
    }
    const size_t size = size_t(status.st_size);
    // Read-only and file-backed: the shard's pages are page cache, which the kernel can drop and reread.
    void *address = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (address == MAP_FAILED) {
        fail("cannot mmap " + path + ": " + std::strerror(errno));
    }
    const auto *bytes = (const std::byte *)address;
    mappings_.push_back({bytes, size});

    uint64_t header_size;
    std::memcpy(&header_size, bytes, sizeof(header_size));
    if (header_size > size - 8) {
        fail(path + ": safetensors header is larger than the file");
    }
    const std::byte *data = bytes + 8 + header_size;
    const uint64_t data_size = size - 8 - header_size;
    const JsonValue header = parse_json(std::string_view((const char *)(bytes + 8), header_size), path);
    if (header.kind != JsonValue::Kind::object) {
        fail(path + ": safetensors header is not an object");
    }
    for (const auto &[name, entry] : header.members) {
        if (name == "__metadata__") {
            continue;
        }
        SafetensorsTensor tensor;
        tensor.dtype = entry.at("dtype").string();
        for (const JsonValue &dimension : entry.at("shape").items) {
            tensor.shape.push_back(dimension.integer());
        }
        const std::vector<JsonValue> &offsets = entry.at("data_offsets").items;
        if (offsets.size() != 2 || offsets[0].integer() > offsets[1].integer() || offsets[1].integer() > data_size) {
            fail(path + ": bad data offsets for " + name);
        }
        uint64_t elements = 1;
        for (uint64_t dimension : tensor.shape) {
            if (dimension != 0 && elements > std::numeric_limits<uint64_t>::max() / dimension) {
                fail(path + ": tensor too large: " + name);
            }
            elements *= dimension;
        }
        tensor.data = data + offsets[0].integer();
        tensor.size = offsets[1].integer() - offsets[0].integer();
        const uint64_t element_bytes = dtype_bytes(tensor.dtype);
        if (!element_bytes || elements > tensor.size || tensor.size != elements * element_bytes) {
            fail(path + ": unsupported dtype or size for " + name);
        }
        if (!tensors_.emplace(name, std::move(tensor)).second) {
            fail(path + ": duplicate tensor " + name);
        }
    }
}
