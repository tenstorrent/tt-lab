// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "tt_backend.h"

#include "constants.h"
#include "hf.h"
#include "mmio_fence.h"
#include "model.h"
#include "requant.h"
#include "tensor.h"
#include "tokenizer.h"
#include "tt_matvec.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#include "ioctl.h"
#pragma GCC diagnostic pop

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

void close_device_fd(int fd) {
    if (fd >= 0) {
        close(fd);
    }
}

constexpr uint64_t bar0_base = 0x100000000ull;
constexpr uint64_t bar4_base = 0x800000000ull;
constexpr uint32_t bar0_tlb_cfg_base = 0x1FC00000u;
constexpr uint64_t bar0_tlb_window_bytes = 2ull * 1024 * 1024;
constexpr uint64_t peer_bar_bytes = TtMeshConfig::tiles_per_chip * 2 * bar0_tlb_window_bytes;
constexpr uint64_t tile_reg_window_base = 0xFFA00000ull;
constexpr uint32_t bar4_first_tlb = 202;
// Two BAR0 windows past the shards' (L1 and registers) for idle tiles' L1 and registers, and where their copies start
// (the ARC firmware writes TT_L1_ARC_FW_SCRATCH_ADDR on every Tensix).
constexpr uint32_t l1_scratch_window = 2u * TtMeshConfig::tiles_per_chip;
constexpr uint32_t l1_scratch_base = 0x1000u;
// Each shard has a group of helper tiles on the same row in the next usable columns (helper h's shard index
// (1 + h) * TT_MAX_GLOBAL_SHARDS + the shard's; the firmware gives them work: helper 0, the partner, is also the decode
// attention helper at 32 tiles), started and stopped with the shards, each with two BAR0 windows (L1 and registers)
// past the idle tiles', outside the peer mappings (peer_bar_bytes).
constexpr uint32_t partner_window = l1_scratch_window + 2u;
static_assert(partner_window * bar0_tlb_window_bytes >= peer_bar_bytes);
constexpr size_t max_helpers = (bar4_first_tlb - partner_window) / (2 * TtMeshConfig::tiles_per_chip);
static_assert(max_helpers <= TT_MAX_HELPERS);
constexpr size_t bh_dram_channels = 8;
bool profiling_enabled = false;
constexpr uint64_t bh_dram_channel_window_bytes = 4ull * 1024 * 1024 * 1024;
constexpr uint64_t bh_dram_channel_usable_bytes = 4080ull * 1024 * 1024;
constexpr uint32_t brisc_soft_reset_bit = 0x800;
constexpr uint32_t all_riscv_reset_bits = 0x47800;
constexpr uint32_t soft_reset_addr = 0xFFB121B0u;
constexpr uint32_t pcie_tile_coord = 19u | (24u << 6);
constexpr size_t gpt_oss_query_width = TT_GPT_OSS_QUERY_WIDTH;
constexpr size_t gpt_oss_kv_width = TT_GPT_OSS_KV_WIDTH;
constexpr size_t proxy_b_values_count = gpt_oss_query_width;
constexpr uint8_t brisc_20b_1chip[] = {
#include "brisc_20b_1chip.inc"
};
constexpr uint8_t brisc_20b_4chips[] = {
#include "brisc_20b_4chips.inc"
};
constexpr uint8_t brisc_120b_4chips[] = {
#include "brisc_120b_4chips.inc"
};
// The BRISC image built for each mapping (rules.py), by shard and expert count.
struct BriscImage {
    size_t shards;
    uint32_t experts;
    const uint8_t *bytes;
    uint32_t size;
};
constexpr BriscImage brisc_images[] = {
    {8, TT_GPT_OSS_20B_EXPERTS, brisc_20b_1chip, sizeof(brisc_20b_1chip)},
    {32, TT_GPT_OSS_20B_EXPERTS, brisc_20b_4chips, sizeof(brisc_20b_4chips)},
    {32, TT_GPT_OSS_120B_EXPERTS, brisc_120b_4chips, sizeof(brisc_120b_4chips)},
};
// Each image ends with its run-once code, over the matvec input (brisc.ld).
static_assert(sizeof(brisc_20b_1chip) <= TT_L1_SENTINEL_ADDR && sizeof(brisc_20b_4chips) <= TT_L1_SENTINEL_ADDR &&
                  sizeof(brisc_120b_4chips) <= TT_L1_SENTINEL_ADDR,
              "BRISC firmware overlaps the L1 control block");
static_assert(TT_BFP8_STRIP_BYTES == requant_bfp8_strip_bytes, "firmware BFP8 strip size must match the host's");

struct TensixShard {
    uint32_t coord = 0;
    uint32_t dram_channel = 0;
    uint32_t dram_coord = 0;
};

/* Translated coordinates. Shard 0 reaches physical DRAM row 1; the other endpoints
   are on their consuming tile's row, keeping bulk responses on separate NoC rows. */
constexpr std::array<TensixShard, TT_MAX_SHARDS> default_tensix_shards = {{
    {1 | (2 << 6), 0, 17 | (13 << 6)},
    {1 | (3 << 6), 1, 17 | (17 << 6)},
    {1 | (4 << 6), 2, 17 | (19 << 6)},
    {1 | (5 << 6), 3, 17 | (21 << 6)},
    {1 | (6 << 6), 7, 18 | (23 << 6)},
    {1 | (8 << 6), 6, 18 | (20 << 6)},
    {1 | (10 << 6), 5, 18 | (16 << 6)},
    {1 | (11 << 6), 4, 18 | (14 << 6)},
}};

static_assert(
    [] {
        constexpr uint32_t dram_rows[] = {0, 1, 11, 2, 10, 3, 9, 4, 8, 5, 7, 6};
        for (size_t i = 0; i < default_tensix_shards.size(); ++i) {
            const auto &tile = default_tensix_shards[i];
            const uint32_t y = tile.dram_coord >> 6;
            if (y < 12 || y >= 24 || (tile.dram_coord & 63) != 17 + tile.dram_channel / 4 ||
                (y - 12) / 3 != tile.dram_channel % 4 || dram_rows[y - 12] != (i == 0 ? 1 : tile.coord >> 6)) {
                return false;
            }
            for (size_t j = 0; j < i; ++j) {
                if (tile.dram_channel == default_tensix_shards[j].dram_channel ||
                    (tile.coord >> 6) == (default_tensix_shards[j].coord >> 6)) {
                    return false;
                }
            }
        }
        return true;
    }(),
    "shards must own distinct DRAM channels and rows with matching endpoints");

void validate_mesh_config(TtMeshConfig mesh) {
    static_assert(TT_MAX_SHARDS == TtMeshConfig::tiles_per_chip);
    if (!mesh.valid()) {
        throw std::runtime_error("--chips supports only 1 or 4");
    }
}

struct SiliconMapping {
    uint32_t id = TENSTORRENT_MAPPING_UNUSED;
    uint64_t base = 0;
    uint64_t size = 0;
    uint8_t *map = nullptr;
};

struct SiliconDevice {
    int fd = -1;
    SiliconMapping resource0_uc;
    SiliconMapping resource2_wc;
};

struct TtSimApi {
    void *handle = nullptr;
    void (*init)() = nullptr;
    void (*exit)() = nullptr;
    uint32_t (*pci_config_rd32)(uint32_t bdf, uint32_t offset) = nullptr;
    void (*pci_mem_rd_bytes)(uint64_t paddr, void *dst, uint32_t size) = nullptr;
    void (*pci_mem_wr_bytes)(uint64_t paddr, const void *src, uint32_t size) = nullptr;
    void (*set_pci_dma_mem_callbacks)(void (*rd)(uint64_t paddr, void *dst, uint32_t size),
                                      void (*wr)(uint64_t paddr, const void *src, uint32_t size)) = nullptr;
    void (*clock)(uint32_t clocks) = nullptr;
};

struct TtFirmwareRuntime {
    TtFirmwareBackend backend = TtFirmwareBackend::sim;
    TtSimApi api;
    std::array<SiliconDevice, TtMeshConfig::max_chips> devices;
    struct ChipBars {
        uint64_t bar0 = 0;
        uint64_t bar4 = 0;
    };
    std::array<ChipBars, TtMeshConfig::max_chips> bars;
    // Each chip's /dev/tenstorrent index (with --sim, the simulator's chip index).
    std::array<uint32_t, TtMeshConfig::max_chips> device_ids{0, 1, 2, 3};
    std::array<uint32_t, TtMeshConfig::max_chips> worker_columns{1, 1, 1, 1};
    std::array<std::array<uint32_t, max_helpers>, TtMeshConfig::max_chips> helper_columns{};
    std::array<std::array<uint64_t, TtMeshConfig::max_chips>, TtMeshConfig::max_chips> peer_bars{};
    size_t chip_count = 0;
    bool sim_initialized = false;
    const std::byte *sim_embedding = nullptr;
    uint64_t sim_embedding_bytes = 0;
    std::byte *sim_logits = nullptr;
    // Idle Tensix tiles a chip (find_idle_tiles), each with the L1 byte its next copy may start at.
    std::array<std::vector<std::pair<uint32_t, uint32_t>>, TtMeshConfig::max_chips> idle_tiles;
    std::array<size_t, TtMeshConfig::max_chips> idle_next{};
};

TtFirmwareRuntime *current_runtime;

uint32_t worker_coord(size_t chip, size_t local) {
    return (default_tensix_shards[local].coord & ~63u) | current_runtime->worker_columns[chip];
}

// Only the 32-shard mapping's decode splits attention with the partner tiles.
bool mesh_has_partners(TtMeshConfig mesh) {
    return mesh.shard_count > TT_GPT_OSS_KV_HEADS;
}

// Helper tiles a shard: 7 (64 tiles a chip), or TTLAB_HELPERS.
size_t helper_count() {
    static const size_t count = [] {
        const char *v = std::getenv("TTLAB_HELPERS");
        const long n = v ? std::strtol(v, nullptr, 10) : 7;
        if (n < 1 || n > long(max_helpers)) {
            throw std::runtime_error("TTLAB_HELPERS must be 1 to " + std::to_string(max_helpers));
        }
        return size_t(n);
    }();
    return count;
}

uint32_t partner_coord(size_t chip, size_t local, size_t helper = 0) {
    return (default_tensix_shards[local].coord & ~63u) | current_runtime->helper_columns[chip][helper];
}

// The helpers' threshold in runs (TT_L1_HELPER_RUNS_ADDR): TT_HELPER_RUNS_DEFAULT, or TTLAB_HELPER_RUNS (at least 1).
uint32_t helper_runs() {
    static const uint32_t runs = [] {
        const char *v = std::getenv("TTLAB_HELPER_RUNS");
        const long n = v ? std::strtol(v, nullptr, 10) : long(TT_HELPER_RUNS_DEFAULT);
        if (n < 1 || n > 1024) {
            throw std::runtime_error("TTLAB_HELPER_RUNS must be 1 to 1024");
        }
        return uint32_t(n);
    }();
    return runs;
}

// Physical Tensix columns to treat as harvested on top of the firmware's mask: TTLAB_EXTRA_HARVEST, comma-separated
// DEVICE:COLUMN pairs (e.g. "1:2,3:14"), DEVICE the /dev/tenstorrent index (with --sim, the simulator's chip index).
// It can only take columns away; a column the firmware harvested stays harvested.
uint32_t extra_harvested_columns(size_t chip) {
    static const std::map<uint32_t, uint32_t> masks = [] {
        std::map<uint32_t, uint32_t> result;
        const char *v = std::getenv("TTLAB_EXTRA_HARVEST");
        const std::string_view text = v ? v : "";
        const auto number = [&](std::string_view field) {
            uint32_t n = 0;
            const auto parsed = std::from_chars(field.data(), field.data() + field.size(), n);
            if (field.empty() || parsed.ec != std::errc{} || parsed.ptr != field.data() + field.size()) {
                throw std::runtime_error("TTLAB_EXTRA_HARVEST must be DEVICE:COLUMN pairs separated by commas, not \"" +
                                         std::string(text) + "\"");
            }
            return n;
        };
        for (size_t start = 0; start < text.size();) {
            const size_t end = std::min(text.find(',', start), text.size());
            const std::string_view pair = text.substr(start, end - start);
            const size_t colon = pair.find(':');
            const uint32_t device = number(pair.substr(0, colon));
            const uint32_t column = number(colon == pair.npos ? std::string_view{} : pair.substr(colon + 1));
            if (column < 1 || column > 16 || column == 8 || column == 9) {
                throw std::runtime_error("TTLAB_EXTRA_HARVEST column " + std::to_string(column) +
                                         " is not a physical Tensix column (1-7, 10-16)");
            }
            result[device] |= 1u << column;
            start = end + 1;
        }
        return result;
    }();
    const auto found = masks.find(current_runtime->device_ids[chip]);
    return found == masks.end() ? 0 : found->second;
}

const TtFirmwareRuntime::ChipBars &chip_bars(size_t chip) {
    if (!current_runtime || chip >= current_runtime->chip_count) {
        throw std::runtime_error("PCI access to an unopened chip");
    }
    return current_runtime->bars[chip];
}

void copy_from_mmio_scalar(void *dst, const volatile uint8_t *src, uint32_t size) {
    if ((((uintptr_t)dst | (uintptr_t)src | size) & 3u) == 0) {
        auto *d = (uint32_t *)dst;
        const volatile auto *s = (const volatile uint32_t *)src;
        for (uint32_t i = 0; i < size / 4; ++i) {
            d[i] = s[i];
        }
    } else {
        auto *d = (uint8_t *)dst;
        for (uint32_t i = 0; i < size; ++i) {
            d[i] = src[i];
        }
    }
}

void copy_to_mmio_scalar(volatile uint8_t *dst, const void *src, uint32_t size) {
    if ((((uintptr_t)dst | (uintptr_t)src | size) & 3u) == 0) {
        volatile auto *d = (volatile uint32_t *)dst;
        const auto *s = (const uint32_t *)src;
        for (uint32_t i = 0; i < size / 4; ++i) {
            d[i] = s[i];
        }
    } else {
        const auto *s = (const uint8_t *)src;
        for (uint32_t i = 0; i < size; ++i) {
            dst[i] = s[i];
        }
    }
}

typedef uint8_t u8x32 __attribute__((vector_size(32)));

void copy_to_mmio_wc(volatile uint8_t *dst, const void *src, uint32_t size) {
    while (((uintptr_t)dst & 31u) != 0 && size >= 32) {
        if ((((uintptr_t)dst | (uintptr_t)src) & 3u) == 0) {
            *(volatile uint32_t *)dst = *(const uint32_t *)src;
            dst += 4;
            src = (const uint8_t *)src + 4;
            size -= 4;
        } else {
            *dst++ = *(const uint8_t *)src;
            src = (const uint8_t *)src + 1;
            --size;
        }
    }
    if (((uintptr_t)dst & 31u) == 0 && size >= 32) {
        const uint32_t vectors = size / 32;
        volatile auto *d = (volatile u8x32 *)dst;
        const auto *s = (const uint8_t *)src;
        for (uint32_t i = 0; i < vectors; ++i) {
            u8x32 value;
            std::memcpy(&value, s + i * 32, sizeof(value));
            d[i] = value;
        }
        const uint32_t bytes = vectors * 32;
        dst += bytes;
        src = (const uint8_t *)src + bytes;
        size -= bytes;
    }
    if (size == 0) {
        return;
    }
    copy_to_mmio_scalar(dst, src, size);
}

struct SiliconAddress {
    volatile uint8_t *ptr;
    bool wc;
};

SiliconAddress silicon_pci_mem_ptr(uint64_t paddr, uint32_t size) {
    const size_t chip = size_t(paddr >> 36);
    const auto &bars = chip_bars(chip);
    const SiliconDevice &device = current_runtime->devices[chip];
    const auto in_mapping = [&](const SiliconMapping &mapping, uint64_t base) {
        return paddr >= base && size <= mapping.size && paddr - base <= mapping.size - size;
    };
    if (in_mapping(device.resource0_uc, bars.bar0)) {
        return {device.resource0_uc.map + (paddr - bars.bar0), false};
    }
    if (in_mapping(device.resource2_wc, bars.bar4)) {
        return {device.resource2_wc.map + (paddr - bars.bar4), true};
    }
    throw std::runtime_error("silicon PCI memory address is outside mapped BARs");
}

void silicon_pci_mem_rd_bytes(uint64_t paddr, void *dst, uint32_t size) {
    fence_before_mmio_read();
    copy_from_mmio_scalar(dst, silicon_pci_mem_ptr(paddr, size).ptr, size);
    fence_after_mmio_read();
}

void silicon_pci_mem_wr_bytes(uint64_t paddr, const void *src, uint32_t size) {
    const SiliconAddress target = silicon_pci_mem_ptr(paddr, size);
    if (target.wc) {
        copy_to_mmio_wc(target.ptr, src, size);
    } else {
        copy_to_mmio_scalar(target.ptr, src, size);
    }
    fence_after_mmio_write();
}

void silicon_clock(uint32_t) {}

struct DramRegion {
    uint32_t channel = 0;
    uint64_t offset = 0;
    uint64_t size = 0;
};

struct WeightTensor {
    std::string name;
    uint32_t format = 0;
    std::vector<uint64_t> shape;
    const std::byte *data = nullptr;
    uint64_t size = 0;
    std::array<uint32_t, TT_MAX_GLOBAL_SHARDS> stripe_channel = {};
    std::array<uint64_t, TT_MAX_GLOBAL_SHARDS> stripe_offset = {};
    std::array<DramRegion, TtMeshConfig::max_chips> chip_regions = {};
    bool dram_striped = false;
    bool dram_loaded = false;
    // Set for expert strips converted on demand (data is null outside DeviceWeights::with_payload).
    const class DeviceWeights *converter = nullptr;
    // Instead of DRAM, a copy a chip in an idle tile's L1 (preload_tensor_per_chip).
    std::array<uint32_t, TtMeshConfig::max_chips> l1_coord = {};
    std::array<uint32_t, TtMeshConfig::max_chips> l1_addr = {};
};

struct DramCursor {
    explicit DramCursor(TtMeshConfig mesh) : offset(mesh.chip_count() * bh_dram_channels) {
        validate_mesh_config(mesh);
    }
    std::vector<uint64_t> offset;
    // The weight load, reported with the peak once the rest is allocated.
    double loaded_gib = 0.0;
    size_t loaded_channels = 0;
    double load_seconds = 0.0;
};

// Converted HF expert matrices kept for the device proxy, which reuses them every token. Past this, a matrix is
// converted again on each use, so a proxy check of all of 120b's layers stays bounded.
constexpr uint64_t hf_expert_cache_bytes = 32ull << 30;

// The model's device tensors, from a Hugging Face checkpoint converted at load. Converted BF16 tensors stay in memory
// (~2.5 GB for 20b, ~3.1 GB for 120b; the embedding, norms and biases are views of the checkpoint's read-only mmaps);
// expert strips are converted when used.
class DeviceWeights {
  public:
    explicit DeviceWeights(const TtModelFiles &model) {
        load_hf(model.hf_path);
    }

    DeviceWeights(const DeviceWeights &) = delete;
    DeviceWeights &operator=(const DeviceWeights &) = delete;

    const WeightTensor &tensor(std::string_view name) const {
        const auto found = index_.find(std::string(name));
        if (found == index_.end()) {
            throw std::runtime_error("missing weight tensor " + std::string(name));
        }
        return tensors_[found->second];
    }

    std::vector<WeightTensor> &tensors() {
        return tensors_;
    }

    size_t layer_count() const {
        return layer_count_;
    }

    size_t expert_count() const {
        return expert_count_;
    }

    int32_t eos_token_id() const {
        return hf_->config().eos_token_id;
    }

    // The checkpoint, for GptOssModel.
    const HfWeights &hf() const {
        return *hf_;
    }

    // Runs use() with the tensor's payload in tensor.data, converting expert strips first if they need it.
    template<class F> void with_payload(WeightTensor &tensor, F use) const {
        if (tensor.data) {
            use();
            return;
        }
        std::vector<std::byte> payload;
        payload.reserve(tensor.size);
        hf_->convert(hf_index(tensor), [&](const void *data, size_t size) {
            payload.insert(payload.end(), (const std::byte *)data, (const std::byte *)data + size);
        });
        tensor.data = payload.data();
        use();
        tensor.data = nullptr;
    }

    // One expert's BFP8 strips, valid until the next call.
    const std::byte *expert_strips(const WeightTensor &tensor, size_t expert) const {
        const uint64_t bytes = tensor.size / expert_count_;
        if (tensor.data) {
            return tensor.data + expert * bytes;
        }
        const auto key = std::make_pair(&tensor, expert);
        if (const auto found = expert_cache_.find(key); found != expert_cache_.end()) {
            return found->second.data();
        }
        const bool keep = expert_cache_used_ + bytes <= hf_expert_cache_bytes;
        std::vector<std::byte> &payload = keep ? expert_cache_[key] : expert_scratch_;
        payload.clear();
        payload.reserve(bytes);
        hf_->convert_expert(hf_index(tensor), expert, [&](const void *data, size_t size) {
            payload.insert(payload.end(), (const std::byte *)data, (const std::byte *)data + size);
        });
        expert_cache_used_ += keep ? bytes : 0;
        return payload.data();
    }

  private:
    size_t hf_index(const WeightTensor &tensor) const {
        return size_t(&tensor - tensors_.data());
    }

    void load_hf(const char *directory) {
        const auto begin = std::chrono::steady_clock::now();
        hf_ = std::make_unique<HfWeights>(directory);
        layer_count_ = hf_->config().layers;
        expert_count_ = hf_->config().experts;
        const std::vector<HfWeights::Record> &records = hf_->records();
        tensors_.resize(records.size());
        uint64_t converted = 0;
        for (size_t i = 0; i < records.size(); ++i) {
            WeightTensor &tensor = tensors_[i];
            tensor.name = records[i].name;
            tensor.format = records[i].format;
            tensor.shape = records[i].shape;
            tensor.size = records[i].size;
            index_.emplace(tensor.name, i);
            if (tensor.format == weight_format_bfp8_strip) {
                tensor.converter = this;
            } else if (!(tensor.data = hf_->view(i))) {
                std::vector<std::byte> &payload = converted_.emplace_back();
                payload.reserve(tensor.size);
                hf_->convert(i, [&](const void *data, size_t size) {
                    payload.insert(payload.end(), (const std::byte *)data, (const std::byte *)data + size);
                });
                tensor.data = payload.data();
                converted += payload.size();
            }
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        std::fprintf(stderr, "converted HF BF16 tensors: %.3f GiB, %.3f s\n",
                     double(converted) / (1024.0 * 1024.0 * 1024.0), seconds);
    }

    size_t layer_count_ = 0;
    size_t expert_count_ = 0;
    std::vector<WeightTensor> tensors_;
    std::unordered_map<std::string, size_t> index_;
    std::unique_ptr<HfWeights> hf_;
    std::vector<std::vector<std::byte>> converted_;
    mutable std::map<std::pair<const WeightTensor *, size_t>, std::vector<std::byte>> expert_cache_;
    mutable std::vector<std::byte> expert_scratch_;
    mutable uint64_t expert_cache_used_ = 0;
};

// One expert's BFP8 strips of an expert tensor, wherever they come from.
const uint8_t *expert_strips(const WeightTensor &tensor, size_t expert) {
    return (const uint8_t *)(tensor.converter ? tensor.converter->expert_strips(tensor, expert)
                                              : tensor.data + expert * (tensor.size / tensor.shape[2]));
}

template<class T> void load_symbol(TtSimApi &api, T &dst, const char *name) {
    dlerror();
    dst = (T)dlsym(api.handle, name);
    const char *error = dlerror();
    if (error || !dst) {
        throw std::runtime_error("missing libttsim symbol " + std::string(name));
    }
}

bool ttsim_peer_address(uint64_t paddr, uint32_t size) {
    if (!current_runtime) {
        return false;
    }
    // Peer DMA targets the BAR0 L1/register windows, not host pointers.
    for (size_t chip = 0; chip < current_runtime->chip_count; ++chip) {
        const uint64_t base = chip_bars(chip).bar0;
        if (paddr >= base && size <= peer_bar_bytes && paddr - base <= peer_bar_bytes - size) {
            return true;
        }
    }
    return false;
}

constexpr uint64_t sim_embedding_noc_base = 0x800000000000ull;
constexpr uint64_t sim_logits_noc_base = 0x900000000000ull;
constexpr uint64_t dma_logits_bytes = TT_GPT_OSS_VOCAB * sizeof(float);

void ttsim_dma_rd_bytes(uint64_t paddr, void *dst, uint32_t size) {
    if (ttsim_peer_address(paddr, size)) {
        current_runtime->api.pci_mem_rd_bytes(paddr, dst, size);
        return;
    }
    const uint64_t at = paddr - sim_embedding_noc_base;
    if (!current_runtime || !current_runtime->sim_embedding || paddr < sim_embedding_noc_base ||
        at > current_runtime->sim_embedding_bytes || size > current_runtime->sim_embedding_bytes - at) {
        throw std::runtime_error("device read host memory outside the embedding table");
    }
    std::memcpy(dst, current_runtime->sim_embedding + at, size);
}

void ttsim_dma_wr_bytes(uint64_t paddr, const void *src, uint32_t size) {
    if (ttsim_peer_address(paddr, size)) {
        current_runtime->api.pci_mem_wr_bytes(paddr, src, size);
        return;
    }
    const uint64_t at = paddr - sim_logits_noc_base;
    if (!current_runtime || !current_runtime->sim_logits || paddr < sim_logits_noc_base || at > dma_logits_bytes ||
        size > dma_logits_bytes - at) {
        throw std::runtime_error("device wrote host memory outside the logits buffer");
    }
    std::memcpy(current_runtime->sim_logits + at, src, size);
}

void write_u32(TtSimApi &api, uint64_t addr, uint32_t value) {
    api.pci_mem_wr_bytes(addr, &value, sizeof(value));
}

uint32_t read_u32(TtSimApi &api, uint64_t addr) {
    uint32_t value = 0;
    api.pci_mem_rd_bytes(addr, &value, sizeof(value));
    return value;
}

uint32_t dram_coord(size_t channel) {
    static constexpr uint32_t coords[bh_dram_channels] = {
        17 | (12 << 6), 17 | (15 << 6), 17 | (18 << 6), 17 | (21 << 6),
        18 | (12 << 6), 18 | (15 << 6), 18 | (18 << 6), 18 | (21 << 6),
    };
    return coords[channel % bh_dram_channels];
}

uint32_t dram_coord(size_t channel, size_t shard) {
    if (channel / bh_dram_channels != shard / TtMeshConfig::tiles_per_chip) {
        throw std::runtime_error("firmware DRAM reference crosses chips");
    }
    const auto &tile = default_tensix_shards[shard % TtMeshConfig::tiles_per_chip];

    return channel % bh_dram_channels == tile.dram_channel ? tile.dram_coord : dram_coord(channel);
}

void write_tlb_cfg(TtSimApi &api, size_t chip, uint32_t tlb, uint32_t cfg0, uint32_t cfg1, uint32_t cfg2) {
    const uint64_t cfg_addr = chip_bars(chip).bar0 + bar0_tlb_cfg_base + uint64_t(tlb * 3) * 4;
    write_u32(api, cfg_addr + 0, cfg0);
    write_u32(api, cfg_addr + 4, cfg1);
    write_u32(api, cfg_addr + 8, cfg2);
}

void configure_bar0_window(TtSimApi &api, size_t chip, uint32_t window, uint32_t coord, uint64_t local_addr) {
    const uint64_t addr_bits = local_addr >> 21;
    const uint32_t cfg0 = uint32_t(addr_bits);
    const uint32_t cfg1 = uint32_t(addr_bits >> 32) | (coord << 11);
    write_tlb_cfg(api, chip, window, cfg0, cfg1, 0);
}

void configure_bar4_window(TtSimApi &api, size_t chip, uint32_t window, uint32_t coord, uint64_t local_addr) {
    write_tlb_cfg(api, chip, bar4_first_tlb + window, uint32_t(local_addr >> 32), coord, 0);
}

void configure_tile_windows(TtSimApi &api, TtMeshConfig mesh) {
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        const size_t chip = shard / TtMeshConfig::tiles_per_chip;
        const size_t local = shard % TtMeshConfig::tiles_per_chip;
        configure_bar0_window(api, chip, uint32_t(local * 2), worker_coord(chip, local), 0);
        configure_bar0_window(api, chip, uint32_t(local * 2 + 1), worker_coord(chip, local), tile_reg_window_base);
        for (size_t helper = 0; helper < helper_count(); ++helper) {
            const uint32_t window = partner_window + uint32_t((helper * TtMeshConfig::tiles_per_chip + local) * 2);
            configure_bar0_window(api, chip, window, partner_coord(chip, local, helper), 0);
            configure_bar0_window(api, chip, window + 1u, partner_coord(chip, local, helper), tile_reg_window_base);
        }
    }
}

void configure_dram_windows(TtSimApi &api, TtMeshConfig mesh) {
    for (size_t chip = 0; chip < mesh.chip_count(); ++chip) {
        for (size_t channel = 0; channel < bh_dram_channels; ++channel) {
            configure_bar4_window(api, chip, uint32_t(channel), dram_coord(channel), 0);
        }
    }
}

uint64_t tile_l1_addr(size_t shard, uint32_t addr) {
    return chip_bars(shard / TtMeshConfig::tiles_per_chip).bar0 +
           uint64_t((shard % TtMeshConfig::tiles_per_chip) * 2) * bar0_tlb_window_bytes + addr;
}

uint64_t tile_reg_addr(size_t shard, uint32_t addr) {
    return chip_bars(shard / TtMeshConfig::tiles_per_chip).bar0 +
           uint64_t((shard % TtMeshConfig::tiles_per_chip) * 2 + 1) * bar0_tlb_window_bytes + uint64_t(addr) -
           tile_reg_window_base;
}

uint64_t partner_l1_addr(size_t shard, uint32_t addr, size_t helper = 0) {
    const size_t local = helper * TtMeshConfig::tiles_per_chip + shard % TtMeshConfig::tiles_per_chip;
    return chip_bars(shard / TtMeshConfig::tiles_per_chip).bar0 +
           uint64_t(partner_window + local * 2) * bar0_tlb_window_bytes + addr;
}

uint64_t partner_reg_addr(size_t shard, uint32_t addr, size_t helper = 0) {
    return partner_l1_addr(shard, 0, helper) + bar0_tlb_window_bytes + uint64_t(addr) - tile_reg_window_base;
}

void configure_worker_placement(TtSimApi &api, TtMeshConfig mesh) {
    // One chip has no couriers: its workers take the first usable column.
    const bool one_chip = mesh.chip_count() == 1;
    for (size_t chip = 0; chip < mesh.chip_count(); ++chip) {
        const size_t shard = chip * TtMeshConfig::tiles_per_chip;
        const auto reg = [&](uint32_t offset) { return read_u32(api, tile_reg_addr(shard, 0xFFB20000u + offset)); };
        const auto translated_x = [&](uint32_t x) { return (reg(0x118u + x / 6u * 4u) >> (x % 6u * 5u)) & 31u; };
        if (!(reg(0x100u) & (1u << 14)) || reg(0x150u) != 0 || reg(0x154u) != 3) {
            throw std::runtime_error("unexpected worker coordinate translation configuration");
        }
        const uint32_t pcie_column = translated_x(19u);
        const uint32_t extra = extra_harvested_columns(chip);
        const uint32_t harvested = reg(0x108u) | extra;
        const std::string extra_note = extra ? " with TTLAB_EXTRA_HARVEST" : "";
        constexpr uint32_t columns[] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 10u, 11u, 12u, 13u, 14u, 15u, 16u};
        const auto usable = [&](uint32_t x) {
            const uint32_t physical = translated_x(x);
            return physical >= 1u && physical <= 16u && physical != 8u && physical != 9u &&
                   !(harvested & (1u << physical));
        };
        uint32_t column = 0;
        uint32_t fallback = 0;
        for (uint32_t x : columns) {
            if (!usable(x)) {
                continue;
            }
            if (!fallback) {
                fallback = x;
            }
            if (!one_chip && translated_x(x) == pcie_column) {
                column = x;
            }
        }
        if (!column) {
            if (!fallback) {
                throw std::runtime_error("no active Tensix column available" + extra_note);
            }
            column = fallback;
            if (!one_chip) {
                std::fprintf(stderr,
                             "warning: chip %zu PCIe-aligned physical Tensix column %u is unavailable (harvested); "
                             "using logical column %u (physical %u), which may reduce PCIe performance\n",
                             chip, pcie_column, column, translated_x(column));
            }
        }
        const uint32_t physical = translated_x(column);
        current_runtime->worker_columns[chip] = column;
        // The helper tiles' columns: the usable ones physically nearest the workers', nearest first.
        const auto distance = [&](uint32_t x) {
            return uint32_t(std::abs(int32_t(translated_x(x)) - int32_t(physical)));
        };
        std::vector<uint32_t> group{column};
        for (size_t helper = 0; helper < helper_count(); ++helper) {
            uint32_t partner = 0;
            for (uint32_t x : columns) {
                if (usable(x) && std::find(group.begin(), group.end(), x) == group.end() &&
                    (!partner || distance(x) < distance(partner))) {
                    partner = x;
                }
            }
            if (!partner) {
                throw std::runtime_error("not enough active Tensix columns for " + std::to_string(helper_count()) +
                                         " helper tiles a shard" + extra_note);
            }
            current_runtime->helper_columns[chip][helper] = partner;
            group.push_back(partner);
        }
        // The strip chain runs worker -> helper 0 -> helper 1 ... on NOC 0, which routes east (+x) round the ring: in
        // nearest-first order the hops back west go round the whole ring and share links with the others, so chain
        // the same tiles in ring order from the worker instead.
        auto &helpers = current_runtime->helper_columns[chip];
        std::sort(helpers.begin(), helpers.begin() + helper_count(), [&](uint32_t a, uint32_t b) {
            return (translated_x(a) + 17u - physical) % 17u < (translated_x(b) + 17u - physical) % 17u;
        });
        if (extra) {
            std::fprintf(stderr, "chip %zu (device %u): TTLAB_EXTRA_HARVEST mask 0x%x; workers in physical column %u\n",
                         chip, current_runtime->device_ids[chip], extra, physical);
        }
        // Use the bootstrap register window to verify every candidate before starting firmware.
        for (size_t local = 0; local < TtMeshConfig::tiles_per_chip; ++local) {
            for (uint32_t x : group) {
                const uint32_t coord = (default_tensix_shards[local].coord & ~63u) | x;
                const uint32_t tile_physical = translated_x(x);
                configure_bar0_window(api, chip, 1u, coord, tile_reg_window_base);
                if ((reg(0x44u) & 4095u) != ((coord & ~63u) | tile_physical) || (reg(0x148u) & 4095u) != coord ||
                    (reg(0x108u) & (1u << tile_physical)) || (reg(0x110u) & (1u << (coord >> 6)))) {
                    throw std::runtime_error("worker placement failed physical/logical/harvesting verification");
                }
            }
        }
    }
    configure_tile_windows(api, mesh);
}

uint64_t dram_addr(size_t channel, uint64_t offset) {
    return chip_bars(channel / bh_dram_channels).bar4 +
           uint64_t(channel % bh_dram_channels) * bh_dram_channel_window_bytes + offset;
}

void write_mesh_config_to_l1(TtSimApi &api, TtMeshConfig mesh) {
    static_assert(TtMeshConfig::max_chips - 1 <= TtMeshConfig::tiles_per_chip);
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        write_u32(api, tile_l1_addr(shard, TT_L1_SHARD_INDEX_ADDR), uint32_t(shard));
        write_u32(api, tile_l1_addr(shard, TT_L1_PEER_INDEX_ADDR), uint32_t(shard % TtMeshConfig::tiles_per_chip));
        TtPcieExchange exchange{};
        const size_t chip = shard / TtMeshConfig::tiles_per_chip;
        const size_t courier = shard % TtMeshConfig::tiles_per_chip;
        if (courier + 1 < mesh.chip_count()) {
            const uint64_t offset = courier * 2 * bar0_tlb_window_bytes;
            const uint64_t send = current_runtime->peer_bars[chip][(chip + courier + 1) % mesh.chip_count()] + offset;
            const uint64_t source =
                current_runtime->peer_bars[chip][(chip + mesh.chip_count() - courier - 1) % mesh.chip_count()] + offset;
            exchange.send_lo = uint32_t(send);
            exchange.send_hi = uint32_t(send >> 32);
            exchange.source_lo = uint32_t(source);
            exchange.source_hi = uint32_t(source >> 32);
            exchange.coord = pcie_tile_coord;
        }
        api.pci_mem_wr_bytes(tile_l1_addr(shard, TT_PCIE_EXCHANGE_ADDR), &exchange, sizeof(exchange));
        for (size_t peer = 0; peer < TT_MAX_SHARDS; ++peer) {
            write_u32(api, tile_l1_addr(shard, TT_L1_SHARD_COORD_ADDR + uint32_t(peer * sizeof(uint32_t))),
                      worker_coord(chip, peer));
        }
        write_u32(api, tile_l1_addr(shard, TT_L1_PARTNER_COORD_ADDR), partner_coord(chip, courier));
        write_u32(api, tile_l1_addr(shard, TT_L1_HELPER_RUNS_ADDR), helper_runs());
        write_u32(api, tile_l1_addr(shard, TT_L1_HELPER_COUNT_ADDR), uint32_t(helper_count()));
        write_u32(api, tile_l1_addr(shard, TT_L1_CHAIN_UP_ADDR), 0);
        write_u32(api, tile_l1_addr(shard, TT_L1_CHAIN_DOWN_ADDR), partner_coord(chip, courier));
        for (size_t helper = 0; helper < helper_count(); ++helper) {
            write_u32(api, tile_l1_addr(shard, TT_L1_HELPER_COORD_ADDR + uint32_t(helper * sizeof(uint32_t))),
                      partner_coord(chip, courier, helper));
            write_u32(api, partner_l1_addr(shard, TT_L1_PARTNER_COORD_ADDR, helper), worker_coord(chip, courier));
            write_u32(api, partner_l1_addr(shard, TT_L1_SHARD_INDEX_ADDR, helper),
                      uint32_t((1 + helper) * TT_MAX_GLOBAL_SHARDS + shard));
            // Its peers: the same helper of each local peer (on one chip it gathers its expert pass groups with them).
            write_u32(api, partner_l1_addr(shard, TT_L1_PEER_INDEX_ADDR, helper), uint32_t(courier));
            for (size_t peer = 0; peer < TT_MAX_SHARDS; ++peer) {
                const uint32_t addr = TT_L1_SHARD_COORD_ADDR + uint32_t(peer * sizeof(uint32_t));
                write_u32(api, partner_l1_addr(shard, addr, helper), partner_coord(chip, peer, helper));
            }
            write_u32(api, partner_l1_addr(shard, TT_L1_HELPER_RUNS_ADDR, helper), helper_runs());
            write_u32(api, partner_l1_addr(shard, TT_L1_CHAIN_UP_ADDR, helper),
                      helper ? partner_coord(chip, courier, helper - 1) : worker_coord(chip, courier));
            write_u32(api, partner_l1_addr(shard, TT_L1_CHAIN_DOWN_ADDR, helper),
                      helper + 1 < helper_count() ? partner_coord(chip, courier, helper + 1) : 0);
        }
    }
}

uint64_t align_u64(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

void write_dram_bytes(TtSimApi &api, uint32_t channel, uint64_t offset, const std::byte *data, uint64_t size) {
    constexpr uint64_t chunk_size = 64ull * 1024 * 1024;
    uint64_t copied = 0;
    while (copied < size) {
        const uint64_t remaining = size - copied;
        const uint32_t chunk = uint32_t(std::min(remaining, chunk_size));
        api.pci_mem_wr_bytes(dram_addr(channel, offset + copied), data + copied, chunk);
        copied += chunk;
    }
}

void validate_bfp_tensor_strip_geometry(const WeightTensor &tensor) {
    constexpr uint64_t strip_bytes = TT_BFP8_STRIP_BYTES;
    constexpr uint64_t strips_per_expert = TT_GPT_OSS_DIM / TT_MVMUL_TILE_DIM;

    if (tensor.format != weight_format_bfp8_strip) {
        return;
    }
    if ((tensor.size % strip_bytes) != 0) {
        throw std::runtime_error("BFP8 tensor is not a whole number of 2880x16 strips: " + tensor.name);
    }
    if (tensor.shape.size() != 3 || tensor.shape[0] != TT_GPT_OSS_DIM || tensor.shape[1] != TT_GPT_OSS_DIM ||
        (tensor.shape[2] != TT_GPT_OSS_20B_EXPERTS && tensor.shape[2] != TT_GPT_OSS_120B_EXPERTS)) {
        throw std::runtime_error("BFP8 tensor has unsupported silicon geometry: " + tensor.name);
    }
    if (tensor.size / strip_bytes != strips_per_expert * tensor.shape[2]) {
        throw std::runtime_error("BFP8 tensor has unexpected silicon strip count: " + tensor.name);
    }
}

bool is_fp32_bias(const WeightTensor &tensor) {
    return tensor.name.ends_with("attn_q.bias") || tensor.name.ends_with("attn_k.bias") ||
           tensor.name.ends_with("attn_output.bias") || tensor.name.ends_with("ffn_gate_inp.bias");
}

bool should_preload_tensor(const WeightTensor &tensor) {
    return !is_fp32_bias(tensor);
}

bool should_widen_to_f32(const WeightTensor &tensor) {
    return tensor.format == weight_format_bf16_linear && tensor.name.ends_with("_norm.weight");
}

bool is_bfp8_expert_weight(const WeightTensor &tensor) {
    if (tensor.format != weight_format_bfp8_strip) {
        return false;
    }
    return tensor.name.ends_with("ffn_gate_exps.weight.bfp8") || tensor.name.ends_with("ffn_up_exps.weight.bfp8") ||
           tensor.name.ends_with("ffn_down_exps.weight.bfp8");
}

bool is_output_weight(const WeightTensor &tensor) {
    return tensor.name == "output.weight";
}

bool is_attention_output_weight(const WeightTensor &tensor) {
    return tensor.name.ends_with("attn_output.weight");
}

bool is_qkv_projection_weight(const WeightTensor &tensor) {
    return tensor.name.ends_with("attn_q.weight") || tensor.name.ends_with("attn_k.weight") ||
           tensor.name.ends_with("attn_v.weight");
}

bool is_expert_down_weight(const WeightTensor &tensor) {
    return tensor.name.ends_with("ffn_down_exps.weight.bfp8");
}

bool is_router_weight(const WeightTensor &tensor) {
    return tensor.format == weight_format_bf16_tensix && tensor.name.ends_with("ffn_gate_inp.weight");
}

DramRegion alloc_dram_region_in_channel(DramCursor &cursor, uint32_t channel, uint64_t size, uint64_t alignment) {
    if (channel >= cursor.offset.size()) {
        throw std::runtime_error("DRAM allocation channel is outside the mesh");
    }
    uint64_t offset = align_u64(cursor.offset[channel], alignment);

    if (size > bh_dram_channel_usable_bytes) {
        throw std::runtime_error("requested DRAM allocation is larger than one channel");
    }
    if (offset > bh_dram_channel_usable_bytes || size > bh_dram_channel_usable_bytes - offset) {
        const uint64_t available = offset < bh_dram_channel_usable_bytes ? bh_dram_channel_usable_bytes - offset : 0;

        throw std::runtime_error("DRAM allocation of " + std::to_string(size >> 20) + " MiB does not fit in channel " +
                                 std::to_string(channel) + " (" + std::to_string(available >> 20) + " MiB free)");
    }

    DramRegion region;
    region.channel = channel;
    region.offset = offset;
    region.size = size;
    cursor.offset[channel] = offset + size;
    return region;
}

DramRegion alloc_dram_region(DramCursor &cursor, uint64_t size, uint64_t alignment, size_t chip = 0) {
    if (chip >= cursor.offset.size() / bh_dram_channels) {
        throw std::runtime_error("DRAM allocation chip is outside the mesh");
    }
    const size_t first = chip * bh_dram_channels;
    const size_t end = first + bh_dram_channels;
    size_t chosen = end;

    if (size > bh_dram_channel_usable_bytes) {
        throw std::runtime_error("requested DRAM allocation is larger than one channel");
    }
    for (size_t channel = first; channel < end; ++channel) {
        const uint64_t offset = align_u64(cursor.offset[channel], alignment);

        if (offset <= bh_dram_channel_usable_bytes && size <= bh_dram_channel_usable_bytes - offset) {
            if (chosen == end || offset < align_u64(cursor.offset[chosen], alignment)) {
                chosen = channel;
            }
        }
    }
    if (chosen == end) {
        throw std::runtime_error("DRAM allocations do not fit in chip " + std::to_string(chip));
    }
    return alloc_dram_region_in_channel(cursor, uint32_t(chosen), size, alignment);
}

void report_dram_usage(const DramCursor &cursor) {
    const auto peak = std::max_element(cursor.offset.begin(), cursor.offset.end());

    std::fprintf(stderr, "loaded weights into device DRAM: %.3f GiB, %zu channels, %.3f s, ", cursor.loaded_gib,
                 cursor.loaded_channels, cursor.load_seconds);
    std::fprintf(stderr, "peak %.1f of %.0f MiB (channel %zu)\n", double(*peak) / (1024.0 * 1024.0),
                 double(bh_dram_channel_usable_bytes) / (1024.0 * 1024.0), size_t(peak - cursor.offset.begin()));
}

uint32_t shard_dram_channel(size_t shard) {
    return uint32_t(shard / TtMeshConfig::tiles_per_chip * bh_dram_channels) +
           default_tensix_shards[shard % TtMeshConfig::tiles_per_chip].dram_channel;
}

void preload_embedding_stripes(TtSimApi &api, WeightTensor &tensor, DramCursor &cursor, TtMeshConfig mesh) {
    constexpr uint64_t row_bytes = TT_GPT_OSS_DIM * sizeof(uint16_t);
    const uint64_t stripe_bytes = (TT_GPT_OSS_VOCAB / mesh.shard_count) * row_bytes;

    if (tensor.format != weight_format_bf16_linear || tensor.shape.size() != 2 || tensor.shape[0] != TT_GPT_OSS_DIM ||
        tensor.shape[1] != TT_GPT_OSS_VOCAB || tensor.size != TT_GPT_OSS_VOCAB * row_bytes) {
        throw std::runtime_error("token embedding has unsupported geometry");
    }
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        const DramRegion region = alloc_dram_region_in_channel(cursor, shard_dram_channel(shard), stripe_bytes, 64);

        write_dram_bytes(api, region.channel, region.offset, tensor.data + shard * stripe_bytes, stripe_bytes);
        tensor.stripe_channel[shard] = region.channel;
        tensor.stripe_offset[shard] = region.offset;
    }
    tensor.dram_striped = true;
    tensor.dram_loaded = true;
}

void flush_window_writes(TtSimApi &api, uint64_t window_addr);

// The unharvested Tensix tiles no shard uses, with their RISCs held in reset. Every unharvested tile is clocked.
void find_idle_tiles(TtSimApi &api, TtMeshConfig mesh) {
    for (size_t chip = 0; chip < mesh.chip_count(); ++chip) {
        const size_t shard = chip * mesh.local_shard_count();
        const auto reg = [&](uint32_t offset) { return read_u32(api, tile_reg_addr(shard, 0xFFB20000u + offset)); };
        const auto translated_x = [&](uint32_t x) { return (reg(0x118u + x / 6u * 4u) >> (x % 6u * 5u)) & 31u; };
        const uint32_t harvested = reg(0x108u) | extra_harvested_columns(chip);
        const uint32_t rows_off = reg(0x110u);
        if (!(reg(0x100u) & (1u << 14))) {
            throw std::runtime_error("unexpected worker coordinate translation configuration");
        }
        for (uint32_t y = 2u; y <= 11u; ++y) {
            for (uint32_t x : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 10u, 11u, 12u, 13u, 14u, 15u, 16u}) {
                const uint32_t physical = translated_x(x);
                const uint32_t coord = x | (y << 6);
                bool skip = physical < 1u || physical > 16u || physical == 8u || physical == 9u ||
                            (harvested & (1u << physical)) || (rows_off & (1u << y));
                for (size_t local = 0; local < mesh.local_shard_count(); ++local) {
                    skip |= worker_coord(chip, local) == coord;
                    for (size_t helper = 0; helper < helper_count(); ++helper) {
                        skip |= partner_coord(chip, local, helper) == coord;
                    }
                }
                if (skip) {
                    continue;
                }
                configure_bar0_window(api, chip, l1_scratch_window + 1u, coord, tile_reg_window_base);
                const uint64_t reset = chip_bars(chip).bar0 + (l1_scratch_window + 1u) * bar0_tlb_window_bytes +
                                       soft_reset_addr - tile_reg_window_base;
                write_u32(api, reset, all_riscv_reset_bits);
                flush_window_writes(api, reset);
                current_runtime->idle_tiles[chip].push_back({coord, l1_scratch_base});
            }
        }
    }
    std::fprintf(stderr,
                 "layout: %zu chip%s, %zu worker tiles a chip with %zu helper tiles each, %zu idle tiles on chip 0\n",
                 mesh.chip_count(), mesh.chip_count() == 1 ? "" : "s", mesh.local_shard_count(), helper_count(),
                 current_runtime->idle_tiles[0].size());
}

// Expert biases go to idle tiles' L1, one tensor a tile in turn: their per-token reads (all eight shards' slices of
// each one) then wait on no DRAM channel that a shard streams its expert weights from.
void preload_tensor_per_chip(TtSimApi &api, WeightTensor &tensor, DramCursor &cursor, TtMeshConfig mesh,
                             const std::byte *data, uint64_t bytes) {
    if (tensor.name.ends_with("_exps.bias")) {
        for (size_t chip = 0; chip < mesh.chip_count(); ++chip) {
            auto &tiles = current_runtime->idle_tiles[chip];
            size_t &next = current_runtime->idle_next[chip];
            size_t tried = 0;
            for (; tried < tiles.size() && align_u64(tiles[next].second, 64) + bytes > TT_L1_BYTES; ++tried) {
                next = (next + 1) % tiles.size();
            }
            if (tried == tiles.size()) {
                // The idle tiles' L1 is full (many helper tiles leave few idle): this copy goes to DRAM.
                const DramRegion region = alloc_dram_region(cursor, bytes, 64, chip);
                tensor.chip_regions[chip] = region;
                write_dram_bytes(api, region.channel, region.offset, data, bytes);
                continue;
            }
            auto &[coord, used] = tiles[next];
            const uint32_t at = uint32_t(align_u64(used, 64));
            const uint64_t window = chip_bars(chip).bar0 + l1_scratch_window * bar0_tlb_window_bytes;
            configure_bar0_window(api, chip, l1_scratch_window, coord, 0);
            api.pci_mem_wr_bytes(window + at, data, uint32_t(bytes));
            flush_window_writes(api, window + at);
            tensor.l1_coord[chip] = coord;
            tensor.l1_addr[chip] = at;
            used = uint32_t(at + bytes);
            next = (next + 1) % tiles.size();
        }
        tensor.dram_loaded = true;
        return;
    }
    for (size_t chip = 0; chip < mesh.chip_count(); ++chip) {
        const DramRegion region = alloc_dram_region(cursor, bytes, 64, chip);
        tensor.chip_regions[chip] = region;
        write_dram_bytes(api, region.channel, region.offset, data, bytes);
    }
    tensor.dram_loaded = true;
}

void widen_tensor_to_f32_dram(TtSimApi &api, WeightTensor &tensor, DramCursor &cursor, TtMeshConfig mesh) {
    const size_t count = size_t(tensor.size / sizeof(uint16_t));
    const uint16_t *source = (const uint16_t *)tensor.data;
    std::vector<float> widened(count);

    for (size_t i = 0; i < count; ++i) {
        widened[i] = std::bit_cast<float>(uint32_t(source[i]) << 16);
    }

    preload_tensor_per_chip(api, tensor, cursor, mesh, (const std::byte *)widened.data(),
                            uint64_t(count) * sizeof(float));
}

void preload_router_weight(TtSimApi &api, WeightTensor &tensor, DramCursor &cursor, TtMeshConfig mesh) {
    if (tensor.format != weight_format_bf16_tensix || tensor.shape.size() != 2 || tensor.shape[0] != TT_GPT_OSS_DIM ||
        (tensor.shape[1] != TT_GPT_OSS_20B_EXPERTS && tensor.shape[1] != TT_GPT_OSS_120B_EXPERTS) ||
        tensor.size != tensor.shape[0] * tensor.shape[1] * sizeof(uint16_t)) {
        throw std::runtime_error("router weight has unsupported geometry: " + tensor.name);
    }
    const size_t parts = tt_router_shards(uint32_t(tensor.shape[1]), uint32_t(mesh.local_shard_count()));
    const uint64_t bytes = tensor.size / parts;
    uint64_t common_offset = 0;

    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        const uint32_t channel = shard_dram_channel(shard);
        const uint64_t offset = align_u64(cursor.offset[channel], 64);

        common_offset = std::max(common_offset, offset);
    }
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        const uint32_t channel = shard_dram_channel(shard);

        cursor.offset[channel] = common_offset;
        const DramRegion region = alloc_dram_region_in_channel(cursor, channel, bytes, 64);

        if (region.offset + region.size > uint64_t(UINT32_MAX)) {
            throw std::runtime_error("replicated tensor offset exceeds firmware address range: " + tensor.name);
        }
        tensor.stripe_channel[shard] = region.channel;
        tensor.stripe_offset[shard] = region.offset;
        write_dram_bytes(api, region.channel, region.offset, tensor.data + (shard % parts) * bytes, bytes);
    }
    tensor.dram_striped = true;
    tensor.dram_loaded = true;
}

enum class StripeKind {
    none,
    expert,
    logits,
    attention_output,
    qkv
};

StripeKind stripe_kind(const WeightTensor &tensor) {
    if (is_bfp8_expert_weight(tensor)) {
        return StripeKind::expert;
    }
    if (is_output_weight(tensor)) {
        return StripeKind::logits;
    }
    if (is_attention_output_weight(tensor)) {
        return StripeKind::attention_output;
    }
    if (is_qkv_projection_weight(tensor)) {
        return StripeKind::qkv;
    }
    return StripeKind::none;
}

// Each item is a matrix stored in output-row blocks; expert weights have multiple items. Rotated items (gate and up)
// take their rows on each shard from tt_expert_hidden_slice.
void stripe_tensor_to_dram(TtSimApi &api, WeightTensor &tensor, DramCursor &cursor, TtMeshConfig mesh,
                           uint64_t block_bytes, uint32_t blocks, uint32_t items, const uint32_t *bounds, bool rotate) {
    if (uint64_t(items) * blocks * block_bytes != tensor.size || bounds[0] != 0 || bounds[mesh.shard_count] != blocks) {
        throw std::runtime_error("striped weight size does not match its block geometry: " + tensor.name);
    }
    const uint32_t shards = uint32_t(mesh.shard_count);
    const uint32_t peers = uint32_t(mesh.local_shard_count());
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        if (bounds[shard + 1] <= bounds[shard] || bounds[shard + 1] > blocks) {
            throw std::runtime_error("striped weight has invalid shard boundaries: " + tensor.name);
        }
        const uint32_t count = bounds[shard + 1] - bounds[shard];
        const uint32_t stripe_blocks =
            rotate ? tt_expert_hidden_slice(items, uint32_t(shard), shards, peers).offset : items * count;
        const uint32_t channel = shard_dram_channel(shard);
        const DramRegion region =
            alloc_dram_region_in_channel(cursor, channel, uint64_t(stripe_blocks) * block_bytes, 64);

        if (region.offset + region.size > uint64_t(UINT32_MAX)) {
            throw std::runtime_error("striped tensor offset exceeds firmware address range: " + tensor.name);
        }
        for (uint32_t item = 0; item < items; ++item) {
            TtExpertSlice slice = {bounds[shard], count, item * count};
            if (rotate) {
                slice = tt_expert_hidden_slice(item, uint32_t(shard), shards, peers);
            }
            write_dram_bytes(api, region.channel, region.offset + uint64_t(slice.offset) * block_bytes,
                             tensor.data + (uint64_t(item) * blocks + slice.first) * block_bytes,
                             uint64_t(slice.count) * block_bytes);
        }
        tensor.stripe_channel[shard] = region.channel;
        tensor.stripe_offset[shard] = region.offset;
    }
    tensor.dram_striped = true;
    tensor.dram_loaded = true;
}

void preload_weight_stripes(TtSimApi &api, WeightTensor &tensor, DramCursor &cursor, TtMeshConfig mesh,
                            StripeKind kind) {
    const bool expert = kind == StripeKind::expert;
    const bool residual = kind == StripeKind::attention_output || (expert && is_expert_down_weight(tensor));
    const uint32_t columns = kind == StripeKind::attention_output ? TT_GPT_OSS_QUERY_WIDTH : TT_GPT_OSS_DIM;
    const uint32_t blocks = kind == StripeKind::logits ? TT_LOGITS_ROW_BLOCKS
                            : kind == StripeKind::qkv
                                ? (tensor.name.ends_with("attn_q.weight") ? TT_QUERY_ROW_BLOCKS : TT_KV_ROW_BLOCKS)
                                : TT_DIM_ROW_BLOCKS;
    const uint64_t block_bytes =
        expert ? TT_BFP8_STRIP_BYTES : uint64_t(columns / TT_MVMUL_TILE_DIM) * TT_MVMUL_BF16_A_TILE_BYTES;
    uint32_t items = 1;
    if (expert) {
        validate_bfp_tensor_strip_geometry(tensor);
        items = uint32_t(tensor.shape[2]);
    } else if (tensor.format != weight_format_bf16_tensix || tensor.shape.size() != 2 || tensor.shape[0] != columns ||
               tensor.shape[1] != uint64_t(blocks) * TT_MVMUL_TILE_DIM) {
        throw std::runtime_error("striped weight has unsupported silicon geometry: " + tensor.name);
    }
    std::array<uint32_t, TT_MAX_GLOBAL_SHARDS + 1> bounds;
    for (uint32_t shard = 0; shard <= mesh.shard_count; ++shard) {
        const uint32_t shards = uint32_t(mesh.shard_count);
        bounds[shard] = residual                     ? tt_residual_block_bound(shard, shards)
                        : expert                     ? tt_hidden_block_bound(shard, shards)
                        : kind == StripeKind::logits ? tt_logits_block_bound(shard, shards)
                                                     : tt_attention_block_bound(blocks, shard, shards);
    }
    stripe_tensor_to_dram(api, tensor, cursor, mesh, block_bytes, blocks, items, bounds.data(), expert && !residual);
}

void preload_weights_to_dram(TtSimApi &api, DeviceWeights &weights, DramCursor &cursor, TtMeshConfig mesh) {
    uint64_t total = 0;
    const auto begin = std::chrono::steady_clock::now();
    find_idle_tiles(api, mesh);

    for (WeightTensor &tensor : weights.tensors()) {
        if (!is_router_weight(tensor)) {
            continue;
        }
        preload_router_weight(api, tensor, cursor, mesh);
        total += uint64_t(tensor.size) *
                 (weights.expert_count() == TT_GPT_OSS_120B_EXPERTS ? mesh.chip_count() : mesh.shard_count);
    }
    // Preserve placement order while sharing the stripe loader across tensor classes.
    for (StripeKind kind : {StripeKind::expert, StripeKind::logits, StripeKind::attention_output, StripeKind::qkv}) {
        for (WeightTensor &tensor : weights.tensors()) {
            if (stripe_kind(tensor) != kind) {
                continue;
            }
            weights.with_payload(tensor, [&] { preload_weight_stripes(api, tensor, cursor, mesh, kind); });
            total += tensor.size;
        }
    }
    for (WeightTensor &tensor : weights.tensors()) {
        if (!should_widen_to_f32(tensor)) {
            continue;
        }
        widen_tensor_to_f32_dram(api, tensor, cursor, mesh);
        total += tensor.size * 2 * mesh.chip_count();
    }
    for (WeightTensor &tensor : weights.tensors()) {
        if (!should_preload_tensor(tensor)) {
            continue;
        }
        if (tensor.dram_loaded) {
            continue;
        }
        if (tensor.name == "token_embd.weight") {
            if (mesh.chip_count() > 1) {
                continue;
            }
            preload_embedding_stripes(api, tensor, cursor, mesh);
            total += tensor.size;
            continue;
        }
        validate_bfp_tensor_strip_geometry(tensor);
        weights.with_payload(tensor,
                             [&] { preload_tensor_per_chip(api, tensor, cursor, mesh, tensor.data, tensor.size); });
        total += tensor.size * mesh.chip_count();
    }

    // These records provide placement metadata only; never load their BF16 payloads.
    for (WeightTensor &tensor : weights.tensors()) {
        if (!is_fp32_bias(tensor)) {
            continue;
        }
        const CpuTensor *source = weights.hf().f32_tensor(tensor.name);
        if (tensor.format != weight_format_bf16_linear || tensor.shape.size() != 1 || !source ||
            source->type != tensor_f32 || source->shape != tensor.shape ||
            tensor.size != tensor.shape[0] * sizeof(uint16_t)) {
            throw std::runtime_error("FP32 bias has unsupported geometry: " + tensor.name);
        }
        const uint64_t bytes = tensor.shape[0] * sizeof(float);
        preload_tensor_per_chip(api, tensor, cursor, mesh, source->data, bytes);
        total += bytes * mesh.chip_count();
    }

    const auto end = std::chrono::steady_clock::now();
    cursor.load_seconds = std::chrono::duration<double>(end - begin).count();
    cursor.loaded_gib = double(total) / (1024.0 * 1024.0 * 1024.0);
    for (uint64_t offset : cursor.offset) {
        if (offset != 0) {
            ++cursor.loaded_channels;
        }
    }
}

float bf16_to_fp32(uint16_t value) {
    return std::bit_cast<float>(uint32_t(value) << 16);
}

uint32_t proxy_denormals_as_zeros(uint32_t value) {
    if ((value & 0x7FFFFFFFu) < 0x800000u) {
        value &= 0x80000000u;
    }
    return value;
}

uint32_t sfpu_mul_bh(uint32_t a, uint32_t b) {
    a = proxy_denormals_as_zeros(a);
    b = proxy_denormals_as_zeros(b);
    uint32_t ret = std::bit_cast<uint32_t>(std::bit_cast<float>(a) * std::bit_cast<float>(b));
    if ((ret & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC00000u;
    }
    ret = proxy_denormals_as_zeros(ret);
    const uint32_t a_exp = (a >> 23) & 255u;
    const uint32_t b_exp = (b >> 23) & 255u;
    if (!(ret & 0x7FFFFFFFu) && !(a_exp && b_exp && ((a_exp + b_exp) >= 127u))) {
        ret = 0;
    }
    return ret;
}

uint32_t sfpu_add_bh(uint32_t a, uint32_t b) {
    a = proxy_denormals_as_zeros(a);
    b = proxy_denormals_as_zeros(b);
    const uint32_t ret = std::bit_cast<uint32_t>(std::bit_cast<float>(a) + std::bit_cast<float>(b));
    if ((ret & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC00000u;
    }
    return proxy_denormals_as_zeros(ret);
}

uint32_t sfpu_mad_bh(uint32_t a, uint32_t b, uint32_t c) {
    const uint32_t a_exp = (a >> 23) & 255u;
    const uint32_t b_exp = (b >> 23) & 255u;
    const uint32_t c_exp = (c >> 23) & 255u;
    const uint32_t product_sign = (a ^ b) & 0x80000000u;
    const uint32_t c_sign = c & 0x80000000u;
    const int32_t product_exp = int32_t(a_exp + b_exp) - 127;

    if ((a_exp == 255u) || (b_exp == 255u) || (c_exp == 255u) || (product_exp >= 255)) {
        const bool invalid_product = ((a & 0x7FFFFFFFu) > 0x7F800000u) || ((b & 0x7FFFFFFFu) > 0x7F800000u) ||
                                     ((a_exp == 255u) && !b_exp) || ((b_exp == 255u) && !a_exp);
        const bool product_inf = (a_exp == 255u) || (b_exp == 255u);
        if (invalid_product || ((c & 0x7FFFFFFFu) > 0x7F800000u) ||
            ((c_exp == 255u) && product_inf && (c_sign != product_sign))) {
            return 0x7FC00000u;
        }
        return (c_exp == 255u) ? c : (product_sign | 0x7F800000u);
    }

    uint32_t product_man = 0;
    if (!a_exp || !b_exp || (product_exp < 0)) {
        return c_exp ? c : c_sign & product_sign;
    } else {
        const uint64_t product = uint64_t((a & 0x7FFFFFu) | 0x800000u) * ((b & 0x7FFFFFu) | 0x800000u);
        product_man = uint32_t(product >> 20) | ((product & 0xFFFFFu) != 0);
    }

    uint32_t c_man = c_exp ? ((c & 0x7FFFFFu) | 0x800000u) << 3 : 0;
    int32_t aligned_exp = product_exp;
    if (product_exp < int32_t(c_exp)) {
        const uint32_t shift = c_exp - uint32_t(product_exp);
        const uint32_t original = product_man;
        product_man = (shift < 28u) ? (product_man >> shift) : 0;
        if (product_man) {
            product_man |= ((product_man << shift) != original);
        }
        aligned_exp = int32_t(c_exp);
    } else if (product_exp > int32_t(c_exp)) {
        const uint32_t shift = uint32_t(product_exp) - c_exp;
        const uint32_t original = c_man;
        c_man = (shift < 27u) ? (c_man >> shift) : 0;
        if (c_man) {
            c_man |= ((c_man << shift) != original);
        }
    }

    const int32_t sum =
        (product_sign ? -int32_t(product_man) : int32_t(product_man)) + (c_sign ? -int32_t(c_man) : int32_t(c_man));
    if (sum == 0) {
        return product_sign & c_sign;
    }

    const uint64_t result64 = std::bit_cast<uint64_t>(double(sum)) + ((uint64_t(aligned_exp) - 153u) << 52);
    const uint32_t ret = std::bit_cast<uint32_t>(float(std::bit_cast<double>(result64)));
    return (ret & 0x7F800000u) ? ret : (ret & 0x80000000u);
}

uint32_t sfpu_min_bits(uint32_t a, uint32_t b) {
    const int32_t aa = (a & 0x80000000u) ? int32_t(a ^ 0x7FFFFFFFu) : int32_t(a);
    const int32_t bb = (b & 0x80000000u) ? int32_t(b ^ 0x7FFFFFFFu) : int32_t(b);
    return aa <= bb ? a : b;
}

uint32_t sfpu_max_bits(uint32_t a, uint32_t b) {
    const int32_t aa = (a & 0x80000000u) ? int32_t(a ^ 0x7FFFFFFFu) : int32_t(a);
    const int32_t bb = (b & 0x80000000u) ? int32_t(b ^ 0x7FFFFFFFu) : int32_t(b);
    return aa >= bb ? a : b;
}

uint32_t sfpu_arecip_bits(uint32_t x) {
    static constexpr uint8_t lut[128] = {
        127, 125, 123, 121, 119, 117, 116, 114, 112, 110, 109, 107, 105, 104, 102, 100, 99, 97, 96, 94, 93, 91,
        90,  88,  87,  85,  84,  83,  81,  80,  79,  77,  76,  75,  74,  72,  71,  70,  69, 68, 66, 65, 64, 63,
        62,  61,  60,  59,  58,  57,  56,  55,  54,  53,  52,  51,  50,  49,  48,  47,  46, 45, 44, 43, 42, 41,
        40,  40,  39,  38,  37,  36,  35,  35,  34,  33,  32,  31,  31,  30,  29,  28,  28, 27, 26, 25, 25, 24,
        23,  23,  22,  21,  21,  20,  19,  19,  18,  17,  17,  16,  15,  15,  14,  14,  13, 12, 12, 11, 11, 10,
        9,   9,   8,   8,   7,   7,   6,   5,   5,   4,   4,   3,   3,   2,   2,   1,   1,  0,
    };

    const uint32_t sign = x & 0x80000000u;
    x &= 0x7FFFFFFFu;
    if (x < 0x800000u) {
        return sign | 0x7F800000u;
    }
    if (x < 0x7E800000u) {
        return sign | ((253u - (x >> 23)) << 23) | (uint32_t(lut[(x >> 16) & 0x7Fu]) << 16);
    }
    return sign;
}

float exp_negative_sfpu(float score, float maximum);

uint16_t device_swiglu_sfpu_bf16(float gate, float up) {
    uint32_t x = uint32_t(fp32_to_bf16(gate)) << 16;
    uint32_t y = uint32_t(fp32_to_bf16(up)) << 16;

    y = sfpu_min_bits(y, 0x40E00000u);
    y = sfpu_max_bits(y, 0xC0E00000u);
    y = sfpu_add_bh(0x3F800000u, y);

    x = sfpu_min_bits(x, 0x40E00000u);
    const uint32_t z = sfpu_mul_bh(x, 0x3FD9DB23u);
    const uint32_t e = std::bit_cast<uint32_t>(exp_negative_sfpu(std::bit_cast<float>(z | 0x80000000u), 0));
    const uint32_t denominator = sfpu_add_bh(0x3F800000u, e);
    uint32_t reciprocal = sfpu_arecip_bits(denominator);
    reciprocal = sfpu_mul_bh(reciprocal, sfpu_mad_bh(denominator ^ 0x80000000u, reciprocal, 0x40000000u));
    uint32_t sigmoid = (x & 0x80000000u) ? sfpu_mul_bh(e, reciprocal) : reciprocal;
    sigmoid = sfpu_mul_bh(x, sigmoid);
    sigmoid = sfpu_mul_bh(sigmoid, y);

    sigmoid = proxy_denormals_as_zeros(sigmoid);
    // SFPSTOCHRND FP32->BF16, nearest ties away; exceptional values are normalized.
    const uint32_t exponent = (sigmoid >> 23) & 255u;
    if (!exponent) {
        return 0;
    }
    if (exponent == 255u) {
        return uint16_t((sigmoid >> 16) & 0xFF80u);
    }
    return uint16_t((sigmoid + 0x8000u) >> 16);
}

float device_swiglu_sfpu_value(float gate, float up) {
    return bf16_to_fp32(device_swiglu_sfpu_bf16(gate, up));
}

TtSimApi load_ttsim(const char *path) {
    TtSimApi api;
    api.handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!api.handle) {
        throw std::runtime_error("cannot dlopen libttsim: " + std::string(dlerror()));
    }
    try {
        load_symbol(api, api.init, "libttsim_init");
        load_symbol(api, api.exit, "libttsim_exit");
        load_symbol(api, api.pci_config_rd32, "libttsim_pci_config_rd32");
        load_symbol(api, api.pci_mem_rd_bytes, "libttsim_pci_mem_rd_bytes");
        load_symbol(api, api.pci_mem_wr_bytes, "libttsim_pci_mem_wr_bytes");
        load_symbol(api, api.set_pci_dma_mem_callbacks, "libttsim_set_pci_dma_mem_callbacks");
        load_symbol(api, api.clock, "libttsim_clock");
        api.set_pci_dma_mem_callbacks(ttsim_dma_rd_bytes, ttsim_dma_wr_bytes);
        return api;
    } catch (...) {
        dlclose(api.handle);
        throw;
    }
}

void cleanup_silicon_device(SiliconDevice &device) {
    if (device.resource2_wc.map) {
        munmap(device.resource2_wc.map, device.resource2_wc.size);
        device.resource2_wc.map = nullptr;
    }
    if (device.resource0_uc.map) {
        munmap(device.resource0_uc.map, device.resource0_uc.size);
        device.resource0_uc.map = nullptr;
    }
    close_device_fd(device.fd);
    device.fd = -1;
}

void assign_silicon_mapping(SiliconDevice &device, const tenstorrent_mapping &mapping) {
    if (mapping.mapping_id == TENSTORRENT_MAPPING_RESOURCE0_UC) {
        device.resource0_uc.id = mapping.mapping_id;
        device.resource0_uc.base = mapping.mapping_base;
        device.resource0_uc.size = mapping.mapping_size;
    } else if (mapping.mapping_id == TENSTORRENT_MAPPING_RESOURCE2_WC) {
        device.resource2_wc.id = mapping.mapping_id;
        device.resource2_wc.base = mapping.mapping_base;
        device.resource2_wc.size = mapping.mapping_size;
    }
}

void mmap_silicon_mapping(SiliconDevice &device, SiliconMapping &mapping, const char *name) {
    if (mapping.id == TENSTORRENT_MAPPING_UNUSED) {
        throw std::runtime_error(std::string("missing KMD mapping ") + name);
    }
    void *p = mmap(nullptr, mapping.size, PROT_READ | PROT_WRITE, MAP_SHARED, device.fd, mapping.base);
    if (p == MAP_FAILED) {
        throw std::runtime_error("cannot mmap KMD mapping " + std::string(name) + ": " + std::strerror(errno));
    }
    mapping.map = (uint8_t *)p;
}

void raise_silicon_power(int fd) {
    tenstorrent_power_state power_state{};

    power_state.argsz = sizeof(power_state);
    power_state.validity = TT_POWER_VALIDITY(4, 0);
    power_state.power_flags = TT_POWER_FLAG_MAX_AI_CLK | TT_POWER_FLAG_MRISC_PHY_WAKEUP | TT_POWER_FLAG_TENSIX_ENABLE |
                              TT_POWER_FLAG_L2CPU_ENABLE;
    if (ioctl(fd, TENSTORRENT_IOCTL_SET_POWER_STATE, &power_state) != 0) {
        throw std::runtime_error("SET_POWER_STATE ioctl failed: " + std::string(std::strerror(errno)));
    }
}

SiliconDevice open_silicon_device(uint32_t id) {
    const std::string device_path = "/dev/tenstorrent/" + std::to_string(id);
    SiliconDevice device;
    device.fd = open(device_path.c_str(), O_RDWR | O_CLOEXEC | O_APPEND | O_EXCL | O_NONBLOCK);
    if (device.fd < 0) {
        if (errno == EAGAIN || errno == EBUSY) {
            throw std::runtime_error(device_path + " is busy; stop the other device user and retry");
        }
        throw std::runtime_error("cannot open " + device_path + ": " + std::strerror(errno));
    }
    try {
        // Older KMDs ignore O_EXCL. A second, ordinary nonblocking open must be rejected.
        const int probe = open(device_path.c_str(), O_RDWR | O_CLOEXEC | O_APPEND | O_NONBLOCK);
        if (probe >= 0) {
            close(probe);
            throw std::runtime_error("KMD does not enforce exclusive device ownership; update the driver");
        }
        if (errno != EAGAIN && errno != EBUSY) {
            throw std::runtime_error("cannot verify exclusive ownership of " + device_path + ": " +
                                     std::strerror(errno));
        }
        tenstorrent_get_driver_info driver_info{};
        driver_info.in.output_size_bytes = sizeof(driver_info.out);
        if (ioctl(device.fd, TENSTORRENT_IOCTL_GET_DRIVER_INFO, &driver_info) != 0) {
            const int saved_errno = errno;
            throw std::runtime_error("GET_DRIVER_INFO ioctl failed: " + std::string(std::strerror(saved_errno)));
        }
        tenstorrent_get_device_info device_info{};
        device_info.in.output_size_bytes = sizeof(device_info.out);
        if (ioctl(device.fd, TENSTORRENT_IOCTL_GET_DEVICE_INFO, &device_info) != 0) {
            const int saved_errno = errno;
            throw std::runtime_error("GET_DEVICE_INFO ioctl failed: " + std::string(std::strerror(saved_errno)));
        }
        if (device_info.out.vendor_id != 0x1e52) {
            throw std::runtime_error("unsupported PCI vendor id");
        }
        if (device_info.out.device_id != 0xb140) {
            throw std::runtime_error("unsupported PCI device id; only Blackhole is supported by --device");
        }

        raise_silicon_power(device.fd);

        constexpr uint32_t mapping_count = 8;
        alignas(tenstorrent_mapping) unsigned char
            mapping_storage[sizeof(tenstorrent_query_mappings_in) + mapping_count * sizeof(tenstorrent_mapping)] = {};
        tenstorrent_query_mappings *query = (tenstorrent_query_mappings *)mapping_storage;
        tenstorrent_mapping *mappings =
            (tenstorrent_mapping *)(mapping_storage + sizeof(tenstorrent_query_mappings_in));
        query->in.output_mapping_count = mapping_count;
        if (ioctl(device.fd, TENSTORRENT_IOCTL_QUERY_MAPPINGS, query) != 0) {
            const int saved_errno = errno;
            throw std::runtime_error("QUERY_MAPPINGS ioctl failed: " + std::string(std::strerror(saved_errno)));
        }

        for (uint32_t i = 0; i < mapping_count; ++i) {
            const tenstorrent_mapping &mapping = mappings[i];
            if (mapping.mapping_id == TENSTORRENT_MAPPING_UNUSED) {
                continue;
            }
            assign_silicon_mapping(device, mapping);
        }

        mmap_silicon_mapping(device, device.resource0_uc, "resource0_uc");
        mmap_silicon_mapping(device, device.resource2_wc, "resource2_wc");
        return device;
    } catch (...) {
        cleanup_silicon_device(device);
        throw;
    }
}

void arm_shard0_reset_on_close() {
    tenstorrent_set_noc_cleanup cleanup = {};

    cleanup.argsz = sizeof(cleanup);
    cleanup.enabled = 1;
    cleanup.addr = soft_reset_addr;
    cleanup.data = all_riscv_reset_bits;
    for (size_t chip = 0; chip < current_runtime->chip_count; ++chip) {
        const uint32_t coord = worker_coord(chip, 0);
        cleanup.x = uint8_t(coord & 63u);
        cleanup.y = uint8_t(coord >> 6);
        if (ioctl(current_runtime->devices[chip].fd, TENSTORRENT_IOCTL_SET_NOC_CLEANUP, &cleanup) < 0) {
            std::fprintf(stderr, "warning: could not arm shard 0 reset on close for chip %zu: %s\n", chip,
                         std::strerror(errno));
        }
    }
}

TtSimApi make_silicon_api() {
    TtSimApi api;
    api.pci_mem_rd_bytes = silicon_pci_mem_rd_bytes;
    api.pci_mem_wr_bytes = silicon_pci_mem_wr_bytes;
    api.clock = silicon_clock;
    return api;
}

void stop_brisc_firmware(TtSimApi &api, TtMeshConfig mesh);

void close_tt_firmware_runtime(TtFirmwareRuntime &runtime) {
    if (runtime.backend == TtFirmwareBackend::sim) {
        if (runtime.sim_initialized) {
            runtime.api.exit();
            runtime.sim_initialized = false;
        }
        if (runtime.api.handle) {
            dlclose(runtime.api.handle);
            runtime.api.handle = nullptr;
        }
    } else {
        for (SiliconDevice &device : runtime.devices) {
            cleanup_silicon_device(device);
        }
    }
    if (current_runtime == &runtime) {
        current_runtime = nullptr;
    }
}

std::vector<uint32_t> silicon_device_ids() {
    DIR *directory = opendir("/dev/tenstorrent");
    if (!directory) {
        throw std::runtime_error("cannot enumerate /dev/tenstorrent: " + std::string(std::strerror(errno)));
    }
    std::vector<uint32_t> ids;
    try {
        for (;;) {
            errno = 0;
            const dirent *entry = readdir(directory);
            if (!entry) {
                if (errno) {
                    throw std::runtime_error("cannot read /dev/tenstorrent: " + std::string(std::strerror(errno)));
                }
                break;
            }
            const char *end = entry->d_name + std::strlen(entry->d_name);
            uint32_t id;
            const auto result = std::from_chars(entry->d_name, end, id);
            if (result.ec == std::errc{} && result.ptr == end) {
                ids.push_back(id);
            }
        }
    } catch (...) {
        closedir(directory);
        throw;
    }
    closedir(directory);
    std::sort(ids.begin(), ids.end());
    return ids;
}

void discover_sim_chips(TtFirmwareRuntime &runtime, size_t required) {
    const auto config = runtime.api.pci_config_rd32;
    for (uint32_t bdf = 0; bdf < 0x10000u && runtime.chip_count < required; bdf += 8) {
        if (config(bdf, 0) != 0xb1401e52u) {
            continue;
        }
        const auto bar = [&](uint32_t offset) {
            return (uint64_t(config(bdf, offset + 4)) << 32) | (config(bdf, offset) & ~0xFu);
        };
        runtime.bars[runtime.chip_count++] = {bar(0x10), bar(0x20)};
    }
    if (runtime.chip_count != required) {
        throw std::runtime_error("simulator exposes " + std::to_string(runtime.chip_count) + " Blackhole chips, need " +
                                 std::to_string(required));
    }
}

void require_direct_dma_range(uint64_t address, uint64_t bytes) {
    // BH's low PCIe NoC window passes the DMA address directly to the host IOMMU.
    constexpr uint64_t limit = 1ull << 58;
    if (!bytes || address >= limit || bytes > limit - address) {
        throw std::runtime_error("DMA mapping exceeds the Blackhole direct PCIe window");
    }
}

void map_peer_bars(TtFirmwareRuntime &runtime) {
    for (size_t src = 0; src < runtime.chip_count; ++src) {
        for (size_t dst = 0; dst < runtime.chip_count; ++dst) {
            if (src == dst) {
                continue;
            }
            uint64_t address = runtime.bars[dst].bar0;
            if (runtime.backend == TtFirmwareBackend::silicon) {
                tenstorrent_map_peer_bar peer{};
                peer.in.peer_fd = uint32_t(runtime.devices[dst].fd);
                peer.in.peer_bar_index = 0;
                peer.in.peer_bar_length = uint32_t(peer_bar_bytes);
                if (ioctl(runtime.devices[src].fd, TENSTORRENT_IOCTL_MAP_PEER_BAR, &peer) < 0) {
                    throw std::runtime_error("MAP_PEER_BAR " + std::to_string(src) + " -> " + std::to_string(dst) +
                                             " failed: " + std::strerror(errno));
                }
                // KMD owns this mapping until the source device fd is closed.
                address = peer.out.dma_address;
            }
            require_direct_dma_range(address, peer_bar_bytes);
            runtime.peer_bars[src][dst] = address;
        }
    }
}

void open_tt_firmware_runtime(TtFirmwareRuntime &runtime, TtFirmwareBackend backend, const char *sim_path,
                              TtMeshConfig mesh) {
    runtime.backend = backend;
    try {
        if (backend == TtFirmwareBackend::sim) {
            if (!sim_path) {
                throw std::runtime_error("--sim requires a libttsim path");
            }
            runtime.api = load_ttsim(sim_path);
            runtime.api.init();
            runtime.sim_initialized = true;
            discover_sim_chips(runtime, mesh.chip_count());
        } else {
            const auto ids = silicon_device_ids();
            if (ids.size() < mesh.chip_count()) {
                throw std::runtime_error("found " + std::to_string(ids.size()) + " TT devices, need " +
                                         std::to_string(mesh.chip_count()));
            }
            for (size_t chip = 0; chip < mesh.chip_count(); ++chip) {
                runtime.devices[chip] = open_silicon_device(ids[chip]);
                runtime.device_ids[chip] = ids[chip];
                // Synthetic host addresses, matching libttsim's per-device 64-GiB stride.
                const uint64_t base = uint64_t(chip) << 36;
                runtime.bars[chip] = {base + bar0_base, base + bar4_base};
                ++runtime.chip_count;
            }
            runtime.api = make_silicon_api();
        }
        current_runtime = &runtime;
        configure_tile_windows(runtime.api, mesh);
        configure_worker_placement(runtime.api, mesh);
        configure_dram_windows(runtime.api, mesh);
        map_peer_bars(runtime);
    } catch (...) {
        close_tt_firmware_runtime(runtime);
        throw;
    }
}

void abort_tt_firmware_runtime(TtFirmwareRuntime &runtime, TtMeshConfig mesh) {
    stop_brisc_firmware(runtime.api, mesh);
    close_tt_firmware_runtime(runtime);
}

uint16_t pack_dst_bf16_proxy(uint32_t dst_internal) {
    uint32_t value = dst_decode_fp32_proxy(dst_internal);
    if ((value & 0x7FFFFFFFu) > 0x7F800000u) {
        value = (value & 0x80000000u) | 0x7F800000u;
    }
    value = (value + 0x8000u) >> 16;
    if ((value & 0x7FFFu) < 0x80u) {
        value = 0;
    }
    return uint16_t(value);
}

uint32_t pack_l1_acc_fp32_proxy(uint32_t l1_value, uint32_t packed_value) {
    l1_value = proxy_denormals_as_zeros(l1_value);
    packed_value = proxy_denormals_as_zeros(packed_value);

    uint32_t result = std::bit_cast<uint32_t>(std::bit_cast<float>(l1_value) + std::bit_cast<float>(packed_value));
    if ((result & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC00000u;
    }
    return proxy_denormals_as_zeros(result);
}

uint16_t pack_l1_acc_bf16_proxy(uint16_t l1_value, uint16_t packed_value) {
    if (((l1_value == 0x7F80u) && (packed_value == 0xFF80u)) || ((l1_value == 0xFF80u) && (packed_value == 0x7F80u))) {
        return 0x7FC0u;
    }
    if ((l1_value & 0x7FFFu) < 0x80u) {
        l1_value = uint16_t(l1_value & 0x8000u);
    }
    if ((packed_value & 0x7FFFu) < 0x80u) {
        packed_value = uint16_t(packed_value & 0x8000u);
    }

    double l1_float = double(bf16_to_fp32(l1_value));
    if ((l1_value & 0x7FFFu) > 0x7F80u) {
        l1_float = std::bit_cast<double>((uint64_t(l1_value & 0x8000u) << 48) | ((0x7FFull << 52) - 1));
    }

    double packed_float = double(bf16_to_fp32(packed_value));
    if ((packed_value & 0x7FFFu) > 0x7F80u) {
        packed_float =
            std::bit_cast<double>((uint64_t(packed_value & 0x8000u) << 48) | (uint64_t(255 - 127 + 1023) << 52) |
                                  (uint64_t(packed_value & 0x7Fu) << (52 - 7)));
    }

    const uint64_t result64 = std::bit_cast<uint64_t>(l1_float + packed_float);
    const uint16_t sign = uint16_t(result64 >> 48) & 0x8000u;
    const int32_t exponent = int32_t((result64 >> 52) & 0x7FFu) - 1023 + 127;
    const uint64_t mantissa = result64 & ((1ull << 52) - 1);
    if (exponent <= 0) {
        return sign;
    }
    if (exponent >= 255) {
        return uint16_t(sign | 0x7F80u);
    }
    return uint16_t(sign | uint16_t((uint32_t(exponent) << 7) +
                                    ((mantissa + (1ull << (51 - 7)) - 1 + ((mantissa >> (52 - 7)) & 1)) >> (52 - 7))));
}

uint32_t src_from_bf16_proxy(uint16_t value) {
    return uint32_t(value) << 3;
}

void validate_firmware_model(const DeviceWeights &weights, TtMeshConfig mesh) {
    validate_mesh_config(mesh);
    const uint64_t layers = weights.layer_count();
    const uint64_t experts = weights.expert_count();
    const bool small = layers == TT_GPT_OSS_20B_LAYERS && experts == TT_GPT_OSS_20B_EXPERTS;
    const bool large = layers == TT_GPT_OSS_120B_LAYERS && experts == TT_GPT_OSS_120B_EXPERTS;
    if (!small && !large) {
        throw std::runtime_error("TT firmware requires gpt-oss-20b or gpt-oss-120b");
    }
    if (large && mesh.chip_count() == 1) {
        throw std::runtime_error("120b requires --chips 4");
    }
}

double seconds_since(std::chrono::steady_clock::time_point begin, std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double>(end - begin).count();
}

// A checkpoint record's values widened to F32.
const CpuTensor &require_f32_tensor(const DeviceWeights &file, const char *name,
                                    std::initializer_list<uint64_t> shape) {
    const CpuTensor *tensor = file.hf().f32_tensor(name);
    if (!tensor) {
        throw std::runtime_error("missing sim tensor " + std::string(name));
    }
    if (tensor->shape.size() != shape.size()) {
        throw std::runtime_error("wrong sim tensor rank " + std::string(name));
    }
    size_t i = 0;
    for (uint64_t expected : shape) {
        if (tensor->shape[i++] != expected) {
            throw std::runtime_error("wrong sim tensor shape " + std::string(name));
        }
    }
    return *tensor;
}

const WeightTensor &require_tensor(const DeviceWeights &file, const char *name, uint32_t format,
                                   std::initializer_list<uint64_t> shape) {
    const WeightTensor &tensor = file.tensor(name);
    if (tensor.format != format) {
        throw std::runtime_error("wrong weight tensor format " + std::string(name));
    }
    if (tensor.shape.size() != shape.size()) {
        throw std::runtime_error("wrong weight tensor rank " + std::string(name));
    }
    size_t i = 0;
    for (uint64_t expected : shape) {
        if (tensor.shape[i++] != expected) {
            throw std::runtime_error("wrong weight tensor shape " + std::string(name));
        }
    }
    return tensor;
}

float bf16_linear_value(const WeightTensor &tensor, size_t index) {
    const uint16_t *values = (const uint16_t *)tensor.data;
    return bf16_to_fp32(values[index]);
}

uint16_t bf16_linear_bits(const WeightTensor &tensor, size_t index) {
    const uint16_t *values = (const uint16_t *)tensor.data;
    return values[index];
}

uint32_t brisc_fma_bits(uint32_t a, uint32_t b, uint32_t c) {
    return sfpu_mad_bh(a, b, c);
}

float brisc_fma_value(float a, float b, float c) {
    const uint32_t result =
        brisc_fma_bits(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b), std::bit_cast<uint32_t>(c));
    return std::bit_cast<float>(result);
}

float sfpu_add_value(float a, float b) {
    return std::bit_cast<float>(sfpu_add_bh(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b)));
}

float sfpu_mul_value(float a, float b) {
    return std::bit_cast<float>(sfpu_mul_bh(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b)));
}

float sfpu_mad_value(float a, float b, float c) {
    return std::bit_cast<float>(
        sfpu_mad_bh(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b), std::bit_cast<uint32_t>(c)));
}

float pack_sfpu_bf16_value(float value) {
    return bf16_to_fp32(pack_dst_bf16_proxy(dst_encode_fp32_proxy(std::bit_cast<uint32_t>(value))));
}

float brisc_add_value(float a, float b) {
    return brisc_fma_value(a, 1.0f, b);
}

float brisc_max_value(float a, float b) {
    // Match ttsim's fp32_min_max: one NaN loses, two produce canonical NaN, +0 beats -0.
    const uint32_t ab = std::bit_cast<uint32_t>(a);
    const uint32_t bb = std::bit_cast<uint32_t>(b);
    if ((ab & 0x7fffffffu) > 0x7f800000u) {
        return (bb & 0x7fffffffu) > 0x7f800000u ? std::bit_cast<float>(0x7fc00000u) : b;
    }
    if ((bb & 0x7fffffffu) > 0x7f800000u) {
        return a;
    }
    if (a == b) {
        return std::bit_cast<float>(ab & bb);
    }
    return a > b ? a : b;
}

float brisc_sub_value(float a, float b) {
    return brisc_fma_value(a, 1.0f, std::bit_cast<float>(std::bit_cast<uint32_t>(b) ^ 0x80000000u));
}

float brisc_mul_value(float a, float b) {
    const uint32_t zero = (std::bit_cast<uint32_t>(a) ^ std::bit_cast<uint32_t>(b)) & 0x80000000u;
    const uint32_t result = brisc_fma_bits(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b), zero);
    return std::bit_cast<float>(result);
}

float brisc_fnmsub_value(float a, float b, float c) {
    const uint32_t neg_a = std::bit_cast<uint32_t>(a) ^ 0x80000000u;
    const uint32_t result = brisc_fma_bits(neg_a, std::bit_cast<uint32_t>(b), std::bit_cast<uint32_t>(c));
    return std::bit_cast<float>(result);
}

float brisc_rsqrt_approx_value(float x) {
    float y = std::bit_cast<float>(0x5F3759DFu - (std::bit_cast<uint32_t>(x) >> 1u));

    for (size_t i = 0; i < 3; ++i) {
        const float half_x = brisc_mul_value(-0.5f, x);
        const float yy = brisc_mul_value(y, y);
        const float correction = brisc_fma_value(half_x, yy, 1.5f);

        y = brisc_mul_value(y, correction);
    }
    return y;
}

// A residual add: one FP32 value packed with L1 accumulation onto another.
float proxy_add_residual_value(float a, float b) {
    return std::bit_cast<float>(pack_l1_acc_fp32_proxy(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b)));
}

void load_token_embedding_bf16(const WeightTensor &tensor, size_t row, float *output) {
    const uint16_t *values = (const uint16_t *)tensor.data + row * TT_GPT_OSS_DIM;
    for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
        output[i] = bf16_to_fp32(values[i]);
    }
}

float proxy_rms_partial(const float *input, size_t first_index, size_t count) {
    std::array<float, 32> first = {};
    std::array<float, 32> second = {};
    std::array<float, 32> lanes = {};

    for (size_t base = first_index; base < first_index + count; base += TT_RMS_PARTIALS) {
        for (size_t row = 0; row < 4; ++row) {
            for (size_t column = 0; column < 8; ++column) {
                const size_t lane = row * 8 + column;
                const size_t i = base + row * 16 + column * 2;
                const float low = i < first_index + count ? input[i] : 0.0f;
                const float high = i + 1 < first_index + count ? input[i + 1] : 0.0f;

                first[lane] = sfpu_mad_value(low, low, first[lane]);
                second[lane] = sfpu_mad_value(high, high, second[lane]);
            }
        }
    }
    for (size_t lane = 0; lane < 32; ++lane) {
        lanes[lane] = sfpu_add_value(second[lane], first[lane]);
    }
    for (size_t column = 0; column < 8; ++column) {
        float total = lanes[column];

        for (size_t row = 1; row < 4; ++row) {
            total = sfpu_add_value(lanes[row * 8 + column], total);
        }
        for (size_t row = 0; row < 4; ++row) {
            lanes[row * 8 + column] = total;
        }
    }
    for (size_t shift : {size_t(1), size_t(2), size_t(4)}) {
        std::array<float, 32> rotated = lanes;

        for (size_t lane = 0; lane < 32; ++lane) {
            const size_t base = lane & ~size_t(7);

            rotated[lane] = lanes[base + ((lane - shift) & 7)];
        }
        for (size_t lane = 0; lane < 32; ++lane) {
            lanes[lane] = sfpu_add_value(rotated[lane], lanes[lane]);
        }
    }
    return lanes[0];
}

void proxy_rms_norm_bf16(const float *input, const WeightTensor &weights, float *output, size_t shards = 1) {
    float sum = 0.0f;
    for (size_t shard = 0; shard < shards; ++shard) {
        const size_t first = tt_residual_block_bound(uint32_t(shard), uint32_t(shards)) * TT_MVMUL_TILE_DIM;
        const size_t end = tt_residual_block_bound(uint32_t(shard + 1), uint32_t(shards)) * TT_MVMUL_TILE_DIM;
        sum = brisc_add_value(sum, proxy_rms_partial(input, first, end - first));
    }
    const float variance = brisc_fma_value(sum, 1.0f / float(TT_GPT_OSS_DIM), 1.0e-5f);
    const float scale = brisc_rsqrt_approx_value(variance);

    for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
        const float value = sfpu_mul_value(input[i], scale);
        const float scaled = sfpu_mul_value(value, bf16_linear_value(weights, i));
        const uint32_t encoded = dst_encode_fp32_proxy(std::bit_cast<uint32_t>(scaled));

        output[i] = bf16_to_fp32(pack_dst_bf16_proxy(encoded));
    }
}

// Writes through one window (relaxed, no static VC) can land out of order: the PCIe tile sends them on dynamic NoC
// VCs, and a packet can change VC at every router. A read through the window is answered only after the writes
// before it have landed, as exchange_across_chips relies on for peer windows.
void flush_window_writes(TtSimApi &api, uint64_t window_addr) {
    read_u32(api, window_addr);
}

void flush_tile_l1_writes(TtSimApi &api, size_t shard) {
    flush_window_writes(api, tile_l1_addr(shard, TT_L1_GO_ADDR));
}

void flush_dram_writes(TtSimApi &api, TtMeshConfig mesh) {
    for (size_t channel = 0; channel < mesh.chip_count() * bh_dram_channels; ++channel) {
        flush_window_writes(api, dram_addr(channel, 0));
    }
}

const BriscImage &brisc_image(TtMeshConfig mesh, uint32_t experts) {
    for (const BriscImage &image : brisc_images) {
        if (image.shards == mesh.shard_count && image.experts == experts) {
            return image;
        }
    }
    throw std::runtime_error("no BRISC image for this model on " + std::to_string(mesh.shard_count) + " tiles");
}

void start_brisc_firmware(TtSimApi &api, TtMeshConfig mesh, uint32_t experts) {
    const BriscImage &image = brisc_image(mesh, experts);
    flush_dram_writes(api, mesh);
    // The shards' tiles, then (32 shards) their helpers', helper by helper.
    const size_t shards = mesh.shard_count;
    const auto l1 = [&](size_t tile, uint32_t addr) {
        return tile < shards ? tile_l1_addr(tile, addr) : partner_l1_addr(tile % shards, addr, tile / shards - 1);
    };
    const auto reset = [&](size_t tile) {
        return tile < shards ? tile_reg_addr(tile, soft_reset_addr)
                             : partner_reg_addr(tile % shards, soft_reset_addr, tile / shards - 1);
    };
    const size_t tiles = (1 + helper_count()) * shards;
    for (size_t tile = 0; tile < tiles; ++tile) {
        write_u32(api, l1(tile, TT_L1_SENTINEL_ADDR), 0);
        write_u32(api, l1(tile, TT_L1_GO_ADDR), 0);
        write_u32(api, reset(tile), all_riscv_reset_bits);
        // Land the reset before the image overwrites code a BRISC left running may be executing.
        flush_window_writes(api, reset(tile));
        const uint32_t counters[TT_MAX_SHARDS] = {};
        api.pci_mem_wr_bytes(l1(tile, TT_L1_ALLGATHER_ARRIVE_ADDR), counters, sizeof(counters));
        api.pci_mem_wr_bytes(l1(tile, TT_L1_ALLGATHER_TARGET_ADDR), counters, sizeof(counters));
        const uint32_t helper_words[2 + TT_HELPER_TASK_WORDS] = {};
        api.pci_mem_wr_bytes(l1(tile, TT_L1_HELPER_SEQUENCE_ADDR), helper_words, sizeof(helper_words));
        const uint32_t prefill_words[TT_PREFILL_TASK_WORDS + TT_MAX_HELPERS] = {};
        api.pci_mem_wr_bytes(l1(tile, TT_L1_PREFILL_TASK_ADDR), prefill_words, sizeof(prefill_words));
        const uint32_t chain_words[6] = {};
        api.pci_mem_wr_bytes(l1(tile, TT_L1_CHAIN_ARRIVED_ADDR), chain_words, sizeof(chain_words));
        constexpr uint32_t scratch_end = TT_L1_ARC_FW_SCRATCH_ADDR + TT_L1_ARC_FW_SCRATCH_SIZE;
        api.pci_mem_wr_bytes(l1(tile, 0), image.bytes, TT_L1_ARC_FW_SCRATCH_ADDR);
        api.pci_mem_wr_bytes(l1(tile, scratch_end), image.bytes + scratch_end, image.size - scratch_end);
    }
    for (size_t tile = 0; tile < tiles; ++tile) {
        flush_window_writes(api, l1(tile, TT_L1_GO_ADDR));
        write_u32(api, reset(tile), all_riscv_reset_bits & ~brisc_soft_reset_bit);
    }
}

void stop_brisc_firmware(TtSimApi &api, TtMeshConfig mesh) {
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        write_u32(api, tile_reg_addr(shard, soft_reset_addr), all_riscv_reset_bits);
        for (size_t helper = 0; helper < helper_count(); ++helper) {
            write_u32(api, partner_reg_addr(shard, soft_reset_addr, helper), all_riscv_reset_bits);
        }
    }
}

void issue_brisc_command(TtSimApi &api, TtMeshConfig mesh, size_t max_iterations, double max_wall_seconds) {
    const auto begin = std::chrono::steady_clock::now();

    write_u32(api, tile_l1_addr(0, TT_L1_SENTINEL_ADDR), 0);
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        flush_tile_l1_writes(api, shard);
    }
    for (size_t shard = mesh.shard_count; shard-- > 0;) {
        write_u32(api, tile_l1_addr(shard, TT_L1_GO_ADDR), 1);
    }

    for (size_t i = 0; i < max_iterations; ++i) {
        api.clock(100);
        const uint32_t result = read_u32(api, tile_l1_addr(0, TT_L1_SENTINEL_ADDR));
        if (result == TT_SENTINEL_TOKEN) {
            return;
        }
        if ((result & 0xFFF00000u) == 0xBAD00000u) {
            break;
        }
        // A shard that refused (an exchange that doesn't match its own: mesh.rs, exchange_finish) stops there.
        bool refused = false;
        for (size_t shard = 1; i % 1024u == 1023u && shard < mesh.shard_count && !refused; ++shard) {
            refused = (read_u32(api, tile_l1_addr(shard, TT_L1_SENTINEL_ADDR)) & 0xFFF00000u) == 0xBAD00000u;
        }
        if (refused) {
            break;
        }
        if (max_wall_seconds > 0.0) {
            const auto now = std::chrono::steady_clock::now();
            const double elapsed = std::chrono::duration<double>(now - begin).count();

            if (elapsed > max_wall_seconds) {
                break;
            }
        }
    }

    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        const uint32_t result = read_u32(api, tile_l1_addr(shard, TT_L1_SENTINEL_ADDR));
        std::fprintf(stderr, "BRISC shard %zu: sentinel 0x%08x, GO %u\n", shard, result,
                     read_u32(api, tile_l1_addr(shard, TT_L1_GO_ADDR)));
        for (size_t peer = 0; peer < mesh.local_shard_count(); ++peer) {
            const uint32_t offset = uint32_t(peer * sizeof(uint32_t));

            std::fprintf(stderr, "  sender %zu: arrivals %u, target %u\n", peer,
                         read_u32(api, tile_l1_addr(shard, TT_L1_ALLGATHER_ARRIVE_ADDR + offset)),
                         read_u32(api, tile_l1_addr(shard, TT_L1_ALLGATHER_TARGET_ADDR + offset)));
        }
    }
    throw std::runtime_error("BRISC command did not finish");
}

void make_proxy_b_values(const float *input, size_t k_tiles, uint32_t *b_values) {
    for (size_t k = 0; k < k_tiles; ++k) {
        for (size_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
            b_values[k * TT_MVMUL_TILE_DIM + i] = src_from_bf16_proxy(fp32_to_bf16(input[k * TT_MVMUL_TILE_DIM + i]));
        }
    }
}

void proxy_tensix_matvec_block_bf16_dst(const uint8_t *tiles, const uint32_t *b_value_rows, size_t k_tiles,
                                        uint32_t *dst_internal) {
    uint32_t chains[2][TT_MVMUL_TILE_DIM] = {};

    if (k_tiles % 4) {
        throw std::runtime_error("incomplete BF16 unpack group");
    }
    tt_matvec_bf16(tiles, b_value_rows, k_tiles, chains);
    for (size_t row = 0; row < TT_MVMUL_TILE_DIM; ++row) {
        dst_internal[row] = dst_encode_fp32_proxy(
            sfpu_add_bh(dst_decode_fp32_proxy(chains[0][row]), dst_decode_fp32_proxy(chains[1][row])));
    }
}

void proxy_tensix_matvec_block_bf16(const uint8_t *tiles, const uint32_t *b_value_rows, size_t k_tiles,
                                    uint16_t *output) {
    uint32_t dst_internal[TT_MVMUL_TILE_DIM] = {};

    proxy_tensix_matvec_block_bf16_dst(tiles, b_value_rows, k_tiles, dst_internal);
    for (size_t row = 0; row < TT_MVMUL_TILE_DIM; ++row) {
        output[row] = pack_dst_bf16_proxy(dst_internal[row]);
    }
}

void proxy_tensix_matvec_block_bf16_f32(const uint8_t *tiles, const uint32_t *b_value_rows, size_t k_tiles,
                                        uint32_t *output) {
    uint32_t dst_internal[TT_MVMUL_TILE_DIM] = {};

    proxy_tensix_matvec_block_bf16_dst(tiles, b_value_rows, k_tiles, dst_internal);
    for (size_t row = 0; row < TT_MVMUL_TILE_DIM; ++row) {
        output[row] = dst_decode_fp32_proxy(dst_internal[row]);
    }
}

void proxy_tensix_matvec_block_bfp8_strip(const uint8_t *strip, const uint32_t *b_value_rows, uint16_t *output) {
    uint32_t chains[2][TT_MVMUL_TILE_DIM] = {};
    tt_matvec_bfp8(strip, b_value_rows, chains);

    for (size_t row = 0; row < TT_MVMUL_TILE_DIM; ++row) {
        const uint32_t dst_internal = dst_encode_fp32_proxy(
            sfpu_add_bh(dst_decode_fp32_proxy(chains[0][row]), dst_decode_fp32_proxy(chains[1][row])));
        output[row] = pack_dst_bf16_proxy(dst_internal);
    }
}

// FP32 outputs, plus an FP32 bias by packer L1 accumulation (none: the outputs as packed).
void proxy_bf16_matvec_f32(const WeightTensor &weight, const CpuTensor *bias, const float *input, uint32_t *b_values,
                           float *output) {
    const size_t columns = size_t(weight.shape[0]);
    const size_t rows = size_t(weight.shape[1]);
    if (columns > proxy_b_values_count) {
        throw std::runtime_error("device proxy BF16 matvec source width exceeds scratch size");
    }
    const size_t k_tiles = columns / TT_MVMUL_TILE_DIM;
    const size_t block_bytes = k_tiles * TT_MVMUL_BF16_A_TILE_BYTES;
    uint32_t block_output[TT_MVMUL_TILE_DIM];
    const float *bias_values = bias ? (const float *)bias->data : nullptr;

    make_proxy_b_values(input, k_tiles, b_values);
    for (size_t row_base = 0; row_base < rows; row_base += TT_MVMUL_TILE_DIM) {
        const uint8_t *block = (const uint8_t *)weight.data + (row_base / TT_MVMUL_TILE_DIM) * block_bytes;

        proxy_tensix_matvec_block_bf16_f32(block, b_values, k_tiles, block_output);
        for (size_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
            uint32_t value = block_output[i];
            if (bias_values) {
                value = pack_l1_acc_fp32_proxy(std::bit_cast<uint32_t>(bias_values[row_base + i]), value);
            }
            output[row_base + i] = std::bit_cast<float>(value);
        }
    }
}

void proxy_bf16_matvec(const WeightTensor &weight, const WeightTensor *bias, const float *input, uint32_t *b_values,
                       float *output) {
    const size_t columns = size_t(weight.shape[0]);
    const size_t rows = size_t(weight.shape[1]);
    if (columns > proxy_b_values_count) {
        throw std::runtime_error("device proxy BF16 matvec source width exceeds scratch size");
    }
    const size_t k_tiles = columns / TT_MVMUL_TILE_DIM;
    const size_t block_bytes = k_tiles * TT_MVMUL_BF16_A_TILE_BYTES;
    uint16_t block_output[TT_MVMUL_TILE_DIM];

    make_proxy_b_values(input, k_tiles, b_values);
    for (size_t row_base = 0; row_base < rows; row_base += TT_MVMUL_TILE_DIM) {
        const uint8_t *block = (const uint8_t *)weight.data + (row_base / TT_MVMUL_TILE_DIM) * block_bytes;

        proxy_tensix_matvec_block_bf16(block, b_values, k_tiles, block_output);
        for (size_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
            uint16_t value = block_output[i];
            if (bias) {
                value = pack_l1_acc_bf16_proxy(bf16_linear_bits(*bias, row_base + i), value);
            }
            output[row_base + i] = bf16_to_fp32(value);
        }
    }
}

void proxy_bfp8_matvec_bf16_2880(const WeightTensor &weight, const WeightTensor &bias, const float *input,
                                 size_t expert, uint32_t *b_values, uint16_t *output) {
    constexpr size_t block_bytes = TT_BFP8_STRIP_BYTES;
    const uint8_t *strips = expert_strips(weight, expert);
    uint16_t block_output[TT_MVMUL_TILE_DIM];

    make_proxy_b_values(input, TT_MVMUL_K_TILES, b_values);
    for (size_t row_base = 0; row_base < TT_GPT_OSS_DIM; row_base += TT_MVMUL_TILE_DIM) {
        const uint8_t *block = strips + (row_base / TT_MVMUL_TILE_DIM) * block_bytes;

        proxy_tensix_matvec_block_bfp8_strip(block, b_values, block_output);
        for (size_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
            const uint16_t bias_value = bf16_linear_bits(bias, expert * TT_GPT_OSS_DIM + row_base + i);

            output[row_base + i] = pack_l1_acc_bf16_proxy(bias_value, block_output[i]);
        }
    }
}

// proxy_bfp8_matvec_bf16_2880 with its outputs widened to FP32.
void proxy_bfp8_matvec_2880(const WeightTensor &weight, const WeightTensor &bias, const float *input, size_t expert,
                            uint32_t *b_values, float *output) {
    std::array<uint16_t, TT_GPT_OSS_DIM> bits;
    proxy_bfp8_matvec_bf16_2880(weight, bias, input, expert, b_values, bits.data());
    for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
        output[i] = bf16_to_fp32(bits[i]);
    }
}

void proxy_moe_reduce_down4(const uint16_t *down4, const std::array<float, 4> &scales, float *output) {
    for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
        uint32_t accum = 0;
        for (size_t selected = 0; selected < 4; ++selected) {
            const float value = bf16_to_fp32(down4[selected * TT_GPT_OSS_DIM + i]);
            const uint32_t scale_bits = std::bit_cast<uint32_t>(scales[selected]);
            const uint32_t value_bits = std::bit_cast<uint32_t>(value);
            accum = selected ? sfpu_mad_bh(value_bits, scale_bits, accum) : sfpu_mul_bh(value_bits, scale_bits);
        }
        output[i] = std::bit_cast<float>(accum);
    }
}

void proxy_swiglu(const float *gate, const float *up, float *output) {
    for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
        output[i] = device_swiglu_sfpu_value(gate[i], up[i]);
    }
}

void put_dram_ref(uint32_t *desc, size_t ref_index, uint32_t channel, uint64_t offset, size_t shard) {
    if (offset > UINT32_MAX) {
        throw std::runtime_error("DRAM reference offset does not fit in firmware mailbox");
    }
    desc[ref_index * 2] = dram_coord(channel, shard);
    desc[ref_index * 2 + 1] = uint32_t(offset);
}

void put_tensor_ref(uint32_t *desc, size_t ref_index, const WeightTensor &tensor, size_t shard) {
    if (!tensor.dram_loaded) {
        throw std::runtime_error("weight tensor is not loaded in device DRAM: " + tensor.name);
    }
    if (tensor.l1_coord[shard / TtMeshConfig::tiles_per_chip]) {
        desc[ref_index * 2] = tensor.l1_coord[shard / TtMeshConfig::tiles_per_chip];
        desc[ref_index * 2 + 1] = tensor.l1_addr[shard / TtMeshConfig::tiles_per_chip];
    } else if (tensor.dram_striped) {
        put_dram_ref(desc, ref_index, tensor.stripe_channel[shard], tensor.stripe_offset[shard], shard);
    } else {
        const DramRegion &region = tensor.chip_regions[shard / TtMeshConfig::tiles_per_chip];
        put_dram_ref(desc, ref_index, region.channel, region.offset, shard);
    }
}

void write_tensor_ref(TtSimApi &api, size_t shard, uint32_t coord_addr, uint32_t src_addr, const WeightTensor &tensor) {
    uint32_t ref[2];
    put_tensor_ref(ref, 0, tensor, shard);
    write_u32(api, tile_l1_addr(shard, coord_addr), ref[0]);
    write_u32(api, tile_l1_addr(shard, src_addr), ref[1]);
}

void put_region_ref(uint32_t *desc, size_t ref_index, const DramRegion &region, size_t shard) {
    put_dram_ref(desc, ref_index, region.channel, region.offset, shard);
}

struct SimLayer {
    const WeightTensor *attention_norm = nullptr;
    const WeightTensor *post_attention_norm = nullptr;
    const WeightTensor *query_weight = nullptr;
    const WeightTensor *query_bias = nullptr;
    const CpuTensor *query_bias_f32 = nullptr;
    const WeightTensor *key_weight = nullptr;
    const WeightTensor *key_bias = nullptr;
    const CpuTensor *key_bias_f32 = nullptr;
    const WeightTensor *value_weight = nullptr;
    const WeightTensor *value_bias = nullptr;
    const WeightTensor *attention_output_weight = nullptr;
    const WeightTensor *attention_output_bias = nullptr;
    const CpuTensor *attention_output_bias_f32 = nullptr;
    const WeightTensor *attention_sinks = nullptr;
    const WeightTensor *router_weight = nullptr;
    const WeightTensor *router_bias = nullptr;
    const CpuTensor *router_bias_f32 = nullptr;
    const WeightTensor *gate_weight = nullptr;
    const WeightTensor *gate_bias = nullptr;
    const WeightTensor *up_weight = nullptr;
    const WeightTensor *up_bias = nullptr;
    const WeightTensor *down_weight = nullptr;
    const WeightTensor *down_bias = nullptr;
    // Each shard's KV cache piece (keys, then values kv_cache_value_offset bytes on); a layer's cache has
    // kv_cache_pieces of them, one per shard of a KV head group, or one that the group's shards share.
    std::array<DramRegion, TT_MAX_GLOBAL_SHARDS> kv_cache_dram;
    uint64_t kv_cache_value_offset = 0;
    uint32_t kv_cache_pieces = 1;
    std::vector<float> key_cache;
    std::vector<float> value_cache;
};

struct HostProfile {
    std::array<uint64_t, TT_PROFILE_STAGES> device = {};
    double stage = 0;
    double command = 0;
    double argmax = 0;
    size_t tokens = 0;
    size_t logits_tokens = 0;
};

struct SimModelState {
    HostProfile profile;
    HostProfile prefill_profile;
    const WeightTensor *embeddings = nullptr;
    const WeightTensor *output_norm = nullptr;
    const WeightTensor *output = nullptr;
    std::vector<SimLayer> layers;
    std::vector<float> rope_cosines;
    std::vector<float> rope_sines;
    // Each chip's RoPE tables (write_rope_tables) for every position, which the firmware reads by position.
    std::array<DramRegion, TtMeshConfig::max_chips> rope_dram;
    // Each shard's prefill staging (TT_L1_PREFILL_STAGE_COORD_ADDR).
    std::array<DramRegion, TT_MAX_GLOBAL_SHARDS> prefill_stage_dram;
    std::vector<float> x;
    std::vector<float> normalized;
    std::vector<float> query;
    std::vector<float> key;
    std::vector<float> value;
    std::vector<float> attended;
    std::vector<float> projected;
    std::vector<float> residual;
    std::vector<float> router;
    std::vector<float> gate;
    std::vector<float> up;
    std::vector<float> hidden;
    std::vector<uint16_t> down4;
    std::vector<float> moe_output;
    std::vector<float> logits;
    std::vector<float> logits_storage;
    float *device_logits = nullptr;
    size_t norm_shards = 1;
    // Full-attention layers' cache pieces (attention_pass's quarters): 4 at 32 tiles, else 1.
    size_t attention_pieces = 1;
    // Decode tokens at 32 tiles split each quarter with the shard's helper (prefill commands don't).
    bool attention_halves = false;
    // Prefill commands may split each quarter's positions into spans over the shard's group of tiles
    // (proxy_attention): the group's tiles (0: no spans) and the count of the token's batch's last token.
    size_t attention_tiles = 0;
    size_t attention_split_count = 0;
    std::array<uint64_t, TtMeshConfig::max_chips> logits_noc_address = {};
    std::array<uint64_t, TtMeshConfig::max_chips> embedding_noc_address = {};
    std::vector<std::byte> embedding_storage;
    std::vector<float> attention_scores;
    std::array<uint32_t, proxy_b_values_count> proxy_b_values = {};
    std::vector<size_t> expert_indices;
    std::array<float, 4> expert_weights = {};
};

void proxy_forward_token(SimModelState &state, int32_t token, size_t position, size_t layer_limit);
double proxy_finish_logits(SimModelState &state);

uint64_t pin_host_buffer(size_t chip, void *buffer, uint64_t bytes) {
    tenstorrent_pin_pages pin{};
    pin.in.output_size_bytes = sizeof(pin.out);
    pin.in.virtual_address = uint64_t(uintptr_t(buffer));
    pin.in.size = bytes;
    if (ioctl(current_runtime->devices[chip].fd, TENSTORRENT_IOCTL_PIN_PAGES, &pin) < 0) {
        throw std::runtime_error("cannot pin host buffer for NOC DMA: " + std::string(std::strerror(errno)));
    }
    require_direct_dma_range(pin.out.physical_address, bytes);
    return pin.out.physical_address;
}

void enable_host_dma(SimModelState &state, TtMeshConfig mesh) {
    const bool is_silicon = current_runtime->backend == TtFirmwareBackend::silicon;
    const uint64_t logits_bytes = align_u64(TT_GPT_OSS_VOCAB * sizeof(float), 4096);
    std::byte *embedding = nullptr;
    const uint64_t embedding_bytes = align_u64(state.embeddings->size, 4096);
    if (is_silicon) {
        arm_shard0_reset_on_close();
    }
    if (mesh.chip_count() > 1) {
        if (is_silicon) {
            state.embedding_storage.resize(embedding_bytes + 4096);
            embedding = (std::byte *)align_u64(uint64_t(uintptr_t(state.embedding_storage.data())), 4096);
            std::memcpy(embedding, state.embeddings->data, state.embeddings->size);
        } else {
            embedding = (std::byte *)state.embeddings->data;
        }
    }
    if (!is_silicon) {
        current_runtime->sim_embedding = embedding;
        current_runtime->sim_embedding_bytes = embedding ? state.embeddings->size : 0;
        current_runtime->sim_logits = (std::byte *)state.device_logits;
    }
    for (size_t chip = 0; chip < mesh.chip_count(); ++chip) {
        state.logits_noc_address[chip] =
            is_silicon ? pin_host_buffer(chip, state.device_logits, logits_bytes) : sim_logits_noc_base;
        if (embedding) {
            state.embedding_noc_address[chip] =
                is_silicon ? pin_host_buffer(chip, embedding, embedding_bytes) : sim_embedding_noc_base;
        }
    }
}

void write_logits_ref(TtSimApi &api, size_t shard, const SimModelState &state) {
    const uint64_t address = state.logits_noc_address[shard / TtMeshConfig::tiles_per_chip];
    write_u32(api, tile_l1_addr(shard, TT_L1_TOKEN_LOGITS_COORD_ADDR), pcie_tile_coord);
    write_u32(api, tile_l1_addr(shard, TT_L1_TOKEN_LOGITS_SRC_ADDR), uint32_t(address));
    write_u32(api, tile_l1_addr(shard, TT_L1_TOKEN_LOGITS_MID_ADDR), uint32_t(address >> 32));
}

void write_token_config(TtSimApi &api, TtMeshConfig mesh, const SimModelState &state, size_t layer_count) {
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        for (size_t stripe = 0; mesh.chip_count() == 1 && stripe < mesh.shard_count; ++stripe) {
            const uint32_t addr = TT_L1_EMBEDDING_STRIPE_ADDR + uint32_t(stripe * 8u);

            write_u32(api, tile_l1_addr(shard, addr), dram_coord(state.embeddings->stripe_channel[stripe], shard));
            write_u32(api, tile_l1_addr(shard, addr + 4u), uint32_t(state.embeddings->stripe_offset[stripe]));
        }
        const uint64_t embedding = state.embedding_noc_address[shard / TtMeshConfig::tiles_per_chip];
        write_u32(api, tile_l1_addr(shard, TT_L1_EMBEDDING_DMA_ADDR), uint32_t(embedding));
        write_u32(api, tile_l1_addr(shard, TT_L1_EMBEDDING_DMA_ADDR + 4), uint32_t(embedding >> 32));
        write_tensor_ref(api, shard, TT_L1_TOKEN_OUTPUT_NORM_COORD_ADDR, TT_L1_TOKEN_OUTPUT_NORM_SRC_ADDR,
                         *state.output_norm);
        write_tensor_ref(api, shard, TT_L1_TOKEN_OUTPUT_WEIGHT_COORD_ADDR, TT_L1_TOKEN_OUTPUT_WEIGHT_SRC_ADDR,
                         *state.output);
        write_logits_ref(api, shard, state);
        const DramRegion &rope = state.rope_dram[shard / TtMeshConfig::tiles_per_chip];
        write_u32(api, tile_l1_addr(shard, TT_L1_ROPE_COORD_ADDR), dram_coord(rope.channel, shard));
        write_u32(api, tile_l1_addr(shard, TT_L1_ROPE_SRC_ADDR), uint32_t(rope.offset));
        const DramRegion &stage = state.prefill_stage_dram[shard];
        write_u32(api, tile_l1_addr(shard, TT_L1_PREFILL_STAGE_COORD_ADDR), dram_coord(stage.channel, shard));
        write_u32(api, tile_l1_addr(shard, TT_L1_PREFILL_STAGE_SRC_ADDR), uint32_t(stage.offset));
        write_u32(api, tile_l1_addr(shard, TT_L1_LAYER_COUNT_ADDR), uint32_t(layer_count));
        write_u32(api, tile_l1_addr(shard, TT_L1_COMMAND_ADDR), TT_COMMAND_TOKEN);
    }
}

// The firmware's RoPE tables for one position: cosines twice, then the sines negated for the first half.
void write_rope_tables(const SimModelState &state, size_t position, float *cosines, float *sines) {
    const float *position_cosines = state.rope_cosines.data() + position * (TT_GPT_OSS_HEAD_SIZE / 2);
    const float *position_sines = state.rope_sines.data() + position * (TT_GPT_OSS_HEAD_SIZE / 2);

    for (size_t i = 0; i < TT_GPT_OSS_HEAD_SIZE / 2; ++i) {
        cosines[i] = position_cosines[i];
        cosines[i + TT_GPT_OSS_HEAD_SIZE / 2] = position_cosines[i];
        sines[i] = -position_sines[i];
        sines[i + TT_GPT_OSS_HEAD_SIZE / 2] = position_sines[i];
    }
}

// Every position's tables (as many as the state has positions) in DRAM on each chip, read by the firmware.
void preload_rope_tables(TtSimApi &api, DramCursor &cursor, SimModelState &state, TtMeshConfig mesh) {
    const size_t positions = state.rope_cosines.size() / (TT_GPT_OSS_HEAD_SIZE / 2);
    std::vector<float> tables(positions * TT_PREFILL_ROPE_BYTES / sizeof(float));
    for (size_t position = 0; position < positions; ++position) {
        float *table = tables.data() + position * TT_PREFILL_ROPE_BYTES / sizeof(float);
        write_rope_tables(state, position, table, table + TT_ROPE_TABLE_ENTRIES);
    }
    for (size_t chip = 0; chip < mesh.chip_count(); ++chip) {
        state.rope_dram[chip] = alloc_dram_region(cursor, positions * TT_PREFILL_ROPE_BYTES, 64, chip);
        write_dram_bytes(api, state.rope_dram[chip].channel, state.rope_dram[chip].offset,
                         (const std::byte *)tables.data(), positions * TT_PREFILL_ROPE_BYTES);
    }
}

// Each shard's prefill staging, on its own channel: a full command's norm outputs, down projection slices and
// residual slots.
void allocate_prefill_staging(DramCursor &cursor, SimModelState &state, TtMeshConfig mesh) {
    const uint32_t shards = uint32_t(mesh.shard_count);
    const uint64_t bytes =
        uint64_t(TT_PREFILL_MAX_TOKENS) * (TT_GPT_OSS_DIM * 2u + 4u * tt_prefill_layout(shards).down_bytes +
                                           tt_residual_blocks_max(shards) * TT_MVMUL_TILE_DIM * sizeof(float));
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        state.prefill_stage_dram[shard] = alloc_dram_region_in_channel(cursor, shard_dram_channel(shard), bytes, 64);
    }
}

void add_device_profile(TtSimApi &api, HostProfile &profile) {
    std::array<uint32_t, TT_PROFILE_STAGES> cycles;
    api.pci_mem_rd_bytes(tile_l1_addr(0, TT_L1_PROFILE_STAGE_ADDR), cycles.data(), sizeof(cycles));
    for (size_t i = 0; i < cycles.size(); ++i) {
        profile.device[i] += cycles[i];
    }
}

// A silicon command's host timeout for count rows from position on, about 4x the slowest measured (20b on one chip:
// 1.37 ms a row plus 0.145 us a row per position, 41 s for 2,048 rows at the end of a 131,072-position context), so
// a stuck command ends in seconds.
double silicon_command_seconds(size_t count, size_t position) {
    return 2.0 + double(count) * (0.006 + 6e-7 * double(position + count));
}

std::chrono::steady_clock::time_point profile_time() {
    return profiling_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
}

// Runs the command the shards' L1 words describe, count rows from position on through layer_count layers, timed into
// profile from stage_begin (when the host started writing them).
void run_device_command(TtSimApi &api, TtMeshConfig mesh, HostProfile &profile,
                        std::chrono::steady_clock::time_point stage_begin, size_t count, size_t position,
                        size_t layer_count) {
    const auto command_begin = profile_time();
    const bool silicon = current_runtime->backend == TtFirmwareBackend::silicon;
    issue_brisc_command(api, mesh, size_t(400000000u) * (layer_count * count + 1u),
                        silicon ? silicon_command_seconds(count, position) : 0.0);
    const auto command_end = profile_time();
    if (profiling_enabled) {
        profile.stage += seconds_since(stage_begin, command_begin);
        profile.command += seconds_since(command_begin, command_end);
        profile.tokens += count;
        add_device_profile(api, profile);
    }
}

// A prompt token (prefill) counts in the prefill profile.
void device_token(TtSimApi &api, TtMeshConfig mesh, SimModelState &state, int32_t token, size_t position,
                  size_t layer_count, bool compute_logits, bool prefill = false) {
    const auto stage_begin = profile_time();

    if (layer_count > TT_GPT_OSS_MAX_LAYERS || layer_count > state.layers.size()) {
        throw std::runtime_error("layer count is too large");
    }
    // Flags, token and position are adjacent words: one write a shard (on silicon each write call costs ~0.1 us).
    static_assert(TT_L1_TOKEN_INDEX_ADDR == TT_L1_TOKEN_FLAGS_ADDR + 4 &&
                  TT_L1_LAYER_POSITION_ADDR == TT_L1_TOKEN_FLAGS_ADDR + 8);
    const uint32_t flags = compute_logits ? TT_TOKEN_FLAG_LOGITS : 0u;
    const uint32_t words[3] = {flags, uint32_t(token), uint32_t(position)};
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        api.pci_mem_wr_bytes(tile_l1_addr(shard, TT_L1_TOKEN_FLAGS_ADDR), words, sizeof(words));
    }
    run_device_command(api, mesh, prefill ? state.prefill_profile : state.profile, stage_begin, 1, position,
                       layer_count);
}

// Prompt tokens from `position` on in one command, layer by layer; logits for the last one if asked.
void device_prefill(TtSimApi &api, TtMeshConfig mesh, SimModelState &state, const int32_t *tokens, size_t count,
                    size_t position, size_t layer_count, bool compute_logits) {
    const auto stage_begin = profile_time();
    std::array<uint32_t, TT_PREFILL_MAX_TOKENS> token_words = {};

    if (layer_count > TT_GPT_OSS_MAX_LAYERS || layer_count > state.layers.size()) {
        throw std::runtime_error("layer count is too large");
    }
    if (count == 0 || count > TT_PREFILL_MAX_TOKENS) {
        throw std::runtime_error("prefill command token count out of range");
    }
    for (size_t i = 0; i < count; ++i) {
        token_words[i] = uint32_t(tokens[i]);
    }
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        api.pci_mem_wr_bytes(tile_l1_addr(shard, TT_PREFILL_TOKENS_L1_ADDR), token_words.data(),
                             uint32_t(count * sizeof(uint32_t)));
        write_u32(api, tile_l1_addr(shard, TT_L1_PREFILL_COUNT_ADDR), uint32_t(count));
        write_u32(api, tile_l1_addr(shard, TT_L1_LAYER_POSITION_ADDR), uint32_t(position));
        write_u32(api, tile_l1_addr(shard, TT_L1_TOKEN_FLAGS_ADDR), compute_logits ? TT_TOKEN_FLAG_LOGITS : 0u);
        write_u32(api, tile_l1_addr(shard, TT_L1_COMMAND_ADDR), TT_COMMAND_PREFILL);
    }
    run_device_command(api, mesh, state.prefill_profile, stage_begin, count, position, layer_count);
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        write_u32(api, tile_l1_addr(shard, TT_L1_COMMAND_ADDR), TT_COMMAND_TOKEN);
    }
}

// The next token from the device's FP32 logits, the one first_argmax picks; timed into profile.
int32_t device_argmax(SimModelState &state, HostProfile &profile) {
    const auto begin = profile_time();
    const int32_t token = int32_t(first_argmax(state.device_logits, TT_GPT_OSS_VOCAB));
    if (profiling_enabled) {
        profile.argmax += seconds_since(begin, std::chrono::steady_clock::now());
        ++profile.logits_tokens;
    }
    return token;
}

void report_profile(const char *label, const HostProfile &profile) {
    if (!profile.tokens) {
        return;
    }
    static const char *const names[TT_PROFILE_STAGES] = {"embedding", "rms norm",  "q/k/v",     "rope",    "kv cache",
                                                         "attention", "o project", "router",    "experts", "swiglu",
                                                         "residual",  "logits",    "completion"};
    uint64_t total = 0;
    for (uint64_t cycles : profile.device) {
        total += cycles;
    }
    std::fprintf(stderr, "%s profile: %zu tokens, shard 0 BRISC timeline (includes waits and overlap)\n", label,
                 profile.tokens);
    for (size_t i = 0; i < profile.device.size(); ++i) {
        std::fprintf(stderr, "  %-10s %12.0f cycles/token  %5.1f%%\n", names[i],
                     double(profile.device[i]) / double(profile.tokens),
                     total ? 100.0 * double(profile.device[i]) / double(total) : 0.0);
    }
    std::fprintf(stderr, "  total      %12.0f cycles/token\n", double(total) / double(profile.tokens));
    std::fprintf(stderr, "host: setup %.3f ms/token, command %.3f ms/token",
                 profile.stage * 1000 / double(profile.tokens), profile.command * 1000 / double(profile.tokens));
    if (profile.logits_tokens) {
        std::fprintf(stderr, ", argmax %.3f ms/logits token (%zu tokens)",
                     profile.argmax * 1000 / double(profile.logits_tokens), profile.logits_tokens);
    }
    std::fputc('\n', stderr);
}

void proxy_apply_rope_sfpu(const float *cosines, const float *sines, float *vector, size_t heads, size_t position) {
    const float *position_cosines = cosines + position * (TT_GPT_OSS_HEAD_SIZE / 2);
    const float *position_sines = sines + position * (TT_GPT_OSS_HEAD_SIZE / 2);

    for (size_t head = 0; head < heads; ++head) {
        float *values = vector + head * TT_GPT_OSS_HEAD_SIZE;
        for (size_t pair = 0; pair < TT_GPT_OSS_HEAD_SIZE / 2; ++pair) {
            const float cosine = position_cosines[pair];
            const float sine = position_sines[pair];
            const float x = values[pair];
            const float y = values[pair + TT_GPT_OSS_HEAD_SIZE / 2];
            const float x_cos = sfpu_mul_value(x, cosine);
            const float y_cos = sfpu_mul_value(y, cosine);

            values[pair] = pack_sfpu_bf16_value(sfpu_mad_value(-y, sine, x_cos));
            values[pair + TT_GPT_OSS_HEAD_SIZE / 2] = pack_sfpu_bf16_value(sfpu_mad_value(x, sine, y_cos));
        }
    }
}

void attention_window(size_t layer_index, size_t position, size_t *first, size_t *count) {
    constexpr size_t sliding_window = TT_GPT_OSS_SLIDING_WINDOW;

    *first = layer_index % 2 == 0 && position + 1 > sliding_window ? position + 1 - sliding_window : 0;
    *count = position + 1 - *first;
}

float attention_exp_approx(float x) {
    constexpr float inv_ln2 = 1.4426950408889634f;
    constexpr float ln2 = 0.6931471805599453f;

    if (x <= -20.0f) {
        return 0.0f;
    }
    if (x >= 0.0f) {
        x = 0.0f;
    }

    int n = int(std::nearbyint(brisc_mul_value(x, inv_ln2)));
    const float r = brisc_sub_value(x, brisc_mul_value(float(n), ln2));
    const float r2 = brisc_mul_value(r, r);
    const float poly1 = brisc_add_value(r, 1.0f);
    const float r3 = brisc_mul_value(r, r2);
    const float poly2 = brisc_fma_value(r2, 0.5f, poly1);
    const float r4 = brisc_mul_value(r2, r2);
    const float poly3 = brisc_fma_value(r3, 0.1666666716f, poly2);
    const float r5 = brisc_mul_value(r, r4);
    const float poly4 = brisc_fma_value(r4, 0.0416666679f, poly3);
    const float poly5 = brisc_fma_value(r5, 0.0083333338f, poly4);

    if (n < -126) {
        return 0.0f;
    }

    const uint32_t scale_bits = uint32_t(n + 127) << 23;
    const float scale = std::bit_cast<float>(scale_bits);
    return brisc_mul_value(scale, poly5);
}

// Match exp_negative (SwiGLU): separate ADD/MUL instructions and fused polynomial terms.
float exp_negative_sfpu(float score, float maximum) {
    constexpr uint32_t one = 0x3F800000u;
    const uint32_t x = sfpu_add_bh(std::bit_cast<uint32_t>(score), std::bit_cast<uint32_t>(maximum) ^ 0x80000000u);
    const uint32_t bound = sfpu_add_bh(0x41A00000u, x);

    if (int32_t(bound - 1u) < 0) {
        return 0.0f;
    }

    const uint32_t t = sfpu_mul_bh(x, 0x3FB8AA3Bu);
    const uint32_t rounded = sfpu_add_bh(t, 0x4B400000u);
    const uint32_t n = sfpu_add_bh(rounded, 0x4B400000u ^ 0x80000000u);
    const uint32_t reduced = sfpu_mul_bh(n, 0x3F317218u);
    const uint32_t r = sfpu_add_bh(x, reduced ^ 0x80000000u);
    const uint32_t r2 = sfpu_mul_bh(r, r);
    uint32_t poly = sfpu_add_bh(r, one);

    poly = sfpu_mad_bh(r2, 0x3F000000u, poly);
    const uint32_t r3 = sfpu_mul_bh(r, r2);
    poly = sfpu_mad_bh(r3, 0x3E2AAAABu, poly);
    const uint32_t r4 = sfpu_mul_bh(r2, r2);
    poly = sfpu_mad_bh(r4, 0x3D2AAAABu, poly);
    const uint32_t r5 = sfpu_mul_bh(r, r4);
    poly = sfpu_mad_bh(r5, 0x3C088889u, poly);

    const uint32_t scale = ((rounded + 127u) & 0xFFu) << 23;
    return std::bit_cast<float>(sfpu_mul_bh(scale, poly));
}

// Match sfpu_attention_exp_half's exp_attention: max(x, -88), the range reduction, degree-3 Horner, exponent scale.
float attention_p_exp_sfpu(float score, float maximum) {
    const uint32_t difference =
        sfpu_add_bh(std::bit_cast<uint32_t>(score), std::bit_cast<uint32_t>(maximum) ^ 0x80000000u);
    const uint32_t x = sfpu_max_bits(difference, 0xC2B00000u);
    const uint32_t rounded = sfpu_add_bh(sfpu_mul_bh(x, 0x3FB8AA3Bu), 0x4B400000u);
    const uint32_t n = sfpu_add_bh(rounded, 0x4B400000u ^ 0x80000000u);
    const uint32_t r = sfpu_mad_bh(n ^ 0x80000000u, 0x3F317218u, x);
    uint32_t poly = sfpu_mad_bh(r, 0x3E2A97C9u, 0x3F010000u);

    poly = sfpu_mad_bh(poly, r, 0x3F800000u);
    poly = sfpu_mad_bh(poly, r, 0x3F800000u);
    const uint32_t scale = ((rounded + 127u) & 0xFFu) << 23;
    return std::bit_cast<float>(sfpu_mul_bh(scale, poly));
}

float attention_recip_approx(float x) {
    float y = std::bit_cast<float>(0x7EF311C3u - std::bit_cast<uint32_t>(x));

    y = brisc_mul_value(y, brisc_fnmsub_value(x, y, 2.0f));
    y = brisc_mul_value(y, brisc_fnmsub_value(x, y, 2.0f));
    y = brisc_mul_value(y, brisc_fnmsub_value(x, y, 2.0f));
    return y;
}

// The firmware's query as SrcB takes it (sfpu_rope scales the query by 1/8 before its BF16 rounding, which is the same
// as scaling the rounded value): BF16 scaled by 1/8, or a signed zero for an exponent of 3 or less, where the scaled
// value would be subnormal.
uint16_t proxy_attention_scale_query(uint16_t x) {
    return (x & 0x7F80u) > 0x0180u ? uint16_t(x - 0x0180u) : uint16_t(x & 0x8000u);
}

// Cache row r's position: the ring of a full sliding window holds position p at row p % window.
size_t proxy_attention_row_position(size_t layer_index, size_t first, size_t row) {
    return layer_index % 2 == 0 ? first + ((row - first) & (TT_GPT_OSS_SLIDING_WINDOW - 1)) : row;
}

// The number of quarter `quarter`'s rows among cache rows 0..count-1 (attention_quarter_rows).
size_t proxy_attention_quarter_rows(size_t count, size_t quarter, size_t quarters) {
    constexpr size_t run = TT_KV_SPREAD_BLOCKS * TT_ATTENTION_BLOCK_TOKENS;
    const size_t rest = count % (run * quarters);

    return count / (run * quarters) * run + std::min(run, rest - std::min(rest, quarter * run));
}

// The rows of a quarter's first half when a decode shard's helper takes the second (attention_first_half_rows): all
// of them up to helper_runs() runs, else the first ceil(runs / 2) runs.
size_t proxy_attention_first_half_rows(size_t rows) {
    constexpr size_t run = TT_KV_SPREAD_BLOCKS * TT_ATTENTION_BLOCK_TOKENS;

    return rows <= helper_runs() * run ? rows : (rows + 2 * run - 1) / (2 * run) * run;
}

// The firmware's attention (attention_pass): a token attends cache rows 0..count-1 in blocks of 16, with an online
// softmax over chunks of TT_ATTENTION_SCORE_CHUNK_TOKENS rows. Scores on the Matrix Unit: per block, fidelity phases
// 0..3, each over the four 16-dimension tiles, BF16 keys (SrcA) against BF16 queries scaled by 1/8 (SrcB), in an FP32
// Dst. Per chunk, the running maximum takes in the chunk's scores; the denominator and the output are scaled by
// exp(old - new) (all on the SFPU); P on the SFPU; each head's 16 column sums of P accumulate over the chunk's blocks
// in block order, then add to the denominator in column order (all on the SFPU). P.V on the Matrix
// Unit: per block, phases 0 and 1 of the BF16 V (SrcA) against P packed to BF16 (SrcB), in an FP32 Dst. At the end
// the output times the reciprocal on the SFPU, packed to BF16. The sink starts the maximum and the denominator.
// A full-attention layer whose cache is spread over `pieces` pieces (32 tiles) attends a quarter of the rows per piece,
// piece q's rows being those in runs of TT_KV_SPREAD_BLOCKS blocks dealt to the pieces in turn, each quarter with its
// own online softmax (every quarter's maximum starts at the sink, only quarter 0's denominator has the sink's term).
// The quarters holding any of the rows then combine: the maximum over them, each one's correction exp(its maximum -
// maximum), the denominator as the corrected denominators fused in quarter order from zero (on BRISC), and the output
// as each quarter's times its correction (SFPU), added in quarter order by packer FP32 L1 accumulation.
// With `halves` (a decode token at 32 tiles, whose shards have helpers) each quarter of more than 8 runs is two parts,
// its first ceil(runs / 2) runs and the rest (proxy_attention_first_half_rows), each with its own online softmax (only
// part 0's denominator has the sink's term), combined over the used parts in part order as above.
// With `group_tiles` (a prefill command's token, a shard's group of tiles; split_count the count of its batch's last
// token) a quarter (the whole cache on one chip) whose last-token rows hold enough runs (attention_spans) is that many
// parts of whole runs (attention_span_first), each with its own online softmax (only part 0's denominator has the
// sink's term). On one chip the spans holding any rows combine as the quarters do above. Across chips a quarter's spans
// holding any rows, when there are more than one, combine the same way but without normalizing (the maximum,
// denominator and FP32 output are the quarter's), and the quarters then combine as above.
void proxy_attention(const SimLayer &layer, size_t layer_index, size_t position, const float *query, float *scores,
                     float *output, size_t pieces, bool halves, size_t group_tiles, size_t split_count) {
    constexpr size_t group = TT_GPT_OSS_QUERY_HEADS / TT_GPT_OSS_KV_HEADS;
    constexpr size_t block_tokens = TT_ATTENTION_BLOCK_TOKENS;
    constexpr size_t tiles = TT_GPT_OSS_HEAD_SIZE / TT_MVMUL_TILE_DIM;
    constexpr size_t run = TT_KV_SPREAD_BLOCKS * TT_ATTENTION_BLOCK_TOKENS;
    constexpr uint32_t lowest = 0xFF7FFFFFu; // -FLT_MAX, the score of a position past the last
    size_t first;
    size_t count;

    attention_window(layer_index, position, &first, &count);
    const size_t quarters = layer_index % 2 == 0 ? 1 : pieces;
    const size_t half_shift = quarters > 1 && halves ? 1 : 0;
    // Each quarter's parts (part quarter x TT_ATTENTION_SPANS_MAX + k): its spans, its halves, or itself.
    constexpr size_t per_quarter = TT_ATTENTION_SPANS_MAX;
    static_assert(TT_ATTENTION_SPANS_MAX >= 2);
    size_t quarter_spans[TT_KV_MAX_PIECES];
    for (size_t quarter = 0; quarter < quarters; ++quarter) {
        const uint32_t split_rows = uint32_t(proxy_attention_quarter_rows(split_count, quarter, quarters));
        quarter_spans[quarter] = layer_index % 2 != 0 && group_tiles
                                     ? tt_attention_spans(split_rows, uint32_t(group_tiles))
                                     : size_t(1) << half_shift;
    }
    const size_t parts = quarters * per_quarter;
    for (size_t kv_head = 0; kv_head < TT_GPT_OSS_KV_HEADS; ++kv_head) {
        const size_t head_base = kv_head * group;
        uint32_t query_src[group][TT_GPT_OSS_HEAD_SIZE];
        constexpr size_t max_parts = TT_KV_MAX_PIECES * TT_ATTENTION_SPANS_MAX;
        float quarter_maximum[max_parts][group];
        float quarter_denominator[max_parts][group];
        alignas(64) uint32_t quarter_dst[max_parts][group][TT_GPT_OSS_HEAD_SIZE] = {};
        size_t part_rows[max_parts];
        // Head `head` of `used` parts combined in part order into the first, unnormalized (attention_combine_slots):
        // the maximum, each part's correction, the fused denominator, the output by FP32 L1 accumulation.
        auto combine = [&](const size_t *part, size_t used, size_t head) {
            float m = -std::numeric_limits<float>::max();
            float correction[max_parts];
            float d = 0.0f;

            for (size_t k = 0; k < used; ++k) {
                m = brisc_max_value(m, quarter_maximum[part[k]][head]);
            }
            for (size_t k = 0; k < used; ++k) {
                correction[k] = attention_exp_approx(quarter_maximum[part[k]][head] - m);
                d = brisc_fma_value(quarter_denominator[part[k]][head], correction[k], d);
            }
            for (size_t dim = 0; dim < TT_GPT_OSS_HEAD_SIZE; ++dim) {
                uint32_t sum = std::bit_cast<uint32_t>(
                    sfpu_mul_value(std::bit_cast<float>(quarter_dst[part[0]][head][dim]), correction[0]));
                for (size_t k = 1; k < used; ++k) {
                    sum = pack_l1_acc_fp32_proxy(
                        sum, std::bit_cast<uint32_t>(
                                 sfpu_mul_value(std::bit_cast<float>(quarter_dst[part[k]][head][dim]), correction[k])));
                }
                quarter_dst[part[0]][head][dim] = sum;
            }
            quarter_maximum[part[0]][head] = m;
            quarter_denominator[part[0]][head] = d;
        };

        for (size_t local_head = 0; local_head < group; ++local_head) {
            for (size_t dim = 0; dim < TT_GPT_OSS_HEAD_SIZE; ++dim) {
                const uint16_t q = fp32_to_bf16(query[(head_base + local_head) * TT_GPT_OSS_HEAD_SIZE + dim]);
                query_src[local_head][dim] = uint32_t(proxy_attention_scale_query(q)) << 3;
            }
        }
        for (size_t part = 0; part < parts; ++part) {
            const size_t quarter = part / per_quarter;
            const size_t sub = part % per_quarter;
            const size_t spans = quarter_spans[quarter];
            if (sub >= spans) {
                part_rows[part] = 0;
                continue;
            }
            float *maximum = quarter_maximum[part];
            float *denominator = quarter_denominator[part];
            auto &head_dst = quarter_dst[part];
            const size_t quarter_rows = proxy_attention_quarter_rows(count, quarter, quarters);
            size_t skip = 0;
            size_t rows = quarter_rows;
            if (spans > 1 && !half_shift) {
                const size_t split_rows = proxy_attention_quarter_rows(split_count, quarter, quarters);
                const size_t span_first = tt_attention_span_first(uint32_t(split_rows), uint32_t(sub), uint32_t(spans));
                const size_t span_end =
                    tt_attention_span_first(uint32_t(split_rows), uint32_t(sub + 1), uint32_t(spans));
                skip = span_first;
                rows = quarter_rows > span_first ? std::min(quarter_rows, span_end) - span_first : 0;
            } else if (half_shift) {
                const size_t first_half = proxy_attention_first_half_rows(quarter_rows);
                skip = sub ? first_half : 0;
                rows = (sub ? quarter_rows : first_half) - skip;
            }
            // The quarter's row r is cache row (r / run * quarters + quarter) * run + r % run; the part's row r is the
            // quarter's skip + r.
            auto cache_row = [&](size_t row) {
                return ((skip + row) / run * quarters + quarter) * run + (skip + row) % run;
            };

            part_rows[part] = rows;
            for (size_t local_head = 0; local_head < group; ++local_head) {
                maximum[local_head] = bf16_linear_value(*layer.attention_sinks, head_base + local_head);
                denominator[local_head] = part == 0 ? 1.0f : 0.0f; // the sink's own term, exp(0)
            }
            for (size_t chunk = 0; chunk < rows; chunk += TT_ATTENTION_SCORE_CHUNK_TOKENS) {
                const size_t tokens = std::min(rows - chunk, size_t(TT_ATTENTION_SCORE_CHUNK_TOKENS));
                const size_t blocks = (tokens + block_tokens - 1) / block_tokens;
                float chunk_maximum[group];

                std::copy(maximum, maximum + group, chunk_maximum);
                for (size_t block = 0; block < blocks; ++block) {
                    const size_t valid = std::min(block_tokens, tokens - block * block_tokens);
                    alignas(64) uint32_t key_src[tiles][TT_MVMUL_TILE_DIM][block_tokens] = {};

                    for (size_t lane = 0; lane < valid; ++lane) {
                        const size_t token = proxy_attention_row_position(
                            layer_index, first, cache_row(chunk + block * block_tokens + lane));
                        const float *key =
                            layer.key_cache.data() + (token * TT_GPT_OSS_KV_HEADS + kv_head) * TT_GPT_OSS_HEAD_SIZE;
                        for (size_t dim = 0; dim < TT_GPT_OSS_HEAD_SIZE; ++dim) {
                            key_src[dim / TT_MVMUL_TILE_DIM][dim % TT_MVMUL_TILE_DIM][lane] =
                                uint32_t(fp32_to_bf16(key[dim])) << 3;
                        }
                    }
                    for (size_t local_head = 0; local_head < group; ++local_head) {
                        alignas(64) uint32_t dst[block_tokens] = {};

                        for (uint32_t phase = 0; phase < 4; ++phase) {
                            for (size_t tile = 0; tile < tiles; ++tile) {
                                tt_mvmul_row_phase(key_src[tile], &query_src[local_head][tile * TT_MVMUL_TILE_DIM],
                                                   phase, dst);
                            }
                        }
                        for (size_t lane = 0; lane < valid; ++lane) {
                            const float score = std::bit_cast<float>(dst[lane]);

                            scores[(block * block_tokens + lane) * group + local_head] = score;
                            chunk_maximum[local_head] = brisc_max_value(chunk_maximum[local_head], score);
                        }
                    }
                }

                for (size_t local_head = 0; local_head < group; ++local_head) {
                    const float alpha = exp_negative_sfpu(maximum[local_head], chunk_maximum[local_head]);
                    const float masked = attention_p_exp_sfpu(std::bit_cast<float>(lowest), chunk_maximum[local_head]);
                    auto weight = [&](size_t token) {
                        return token < tokens ? scores[token * group + local_head] : masked;
                    };
                    float columns[block_tokens];

                    maximum[local_head] = chunk_maximum[local_head];
                    denominator[local_head] = sfpu_mul_value(denominator[local_head], alpha);
                    for (size_t token = 0; token < tokens; ++token) {
                        float &score = scores[token * group + local_head];
                        score = attention_p_exp_sfpu(score, maximum[local_head]);
                    }
                    for (size_t column = 0; column < block_tokens; ++column) {
                        columns[column] = 0.0f;
                        for (size_t block = 0; block < blocks; ++block) {
                            columns[column] = sfpu_add_value(columns[column], weight(block * block_tokens + column));
                        }
                    }
                    for (size_t column = 0; column < block_tokens; ++column) {
                        denominator[local_head] = sfpu_add_value(denominator[local_head], columns[column]);
                    }
                    if (chunk != 0) {
                        for (size_t dim = 0; dim < TT_GPT_OSS_HEAD_SIZE; ++dim) {
                            head_dst[local_head][dim] = std::bit_cast<uint32_t>(
                                sfpu_mul_value(std::bit_cast<float>(head_dst[local_head][dim]), alpha));
                        }
                    }
                }

                for (size_t block = 0; block < blocks; ++block) {
                    const size_t valid = std::min(block_tokens, tokens - block * block_tokens);
                    alignas(64) uint32_t value_src[tiles][block_tokens][TT_MVMUL_TILE_DIM] = {};

                    for (size_t lane = 0; lane < valid; ++lane) {
                        const size_t token = proxy_attention_row_position(
                            layer_index, first, cache_row(chunk + block * block_tokens + lane));
                        const float *value =
                            layer.value_cache.data() + (token * TT_GPT_OSS_KV_HEADS + kv_head) * TT_GPT_OSS_HEAD_SIZE;
                        for (size_t dim = 0; dim < TT_GPT_OSS_HEAD_SIZE; ++dim) {
                            value_src[dim / TT_MVMUL_TILE_DIM][lane][dim % TT_MVMUL_TILE_DIM] =
                                uint32_t(fp32_to_bf16(value[dim])) << 3;
                        }
                    }
                    for (size_t local_head = 0; local_head < group; ++local_head) {
                        uint32_t weight_src[block_tokens] = {};

                        for (size_t lane = 0; lane < valid; ++lane) {
                            const float weight =
                                pack_sfpu_bf16_value(scores[(block * block_tokens + lane) * group + local_head]);
                            weight_src[lane] = (std::bit_cast<uint32_t>(weight) >> 16) << 3;
                        }
                        for (size_t tile = 0; tile < tiles; ++tile) {
                            for (uint32_t phase = 0; phase < 2; ++phase) {
                                tt_mvmul_row_phase(value_src[tile], weight_src, phase,
                                                   &head_dst[local_head][tile * TT_MVMUL_TILE_DIM]);
                            }
                        }
                    }
                }
            }
        }
        // The parts the last combine takes, in part order: with spans across chips each quarter's (its spans
        // combined first where more than one holds rows), otherwise every part holding rows.
        const bool spanned = !half_shift && quarter_spans[0] > 1;
        size_t final_part[max_parts];
        size_t final_used = 0;
        for (size_t quarter = 0; quarter < quarters; ++quarter) {
            const size_t base = quarter * per_quarter;
            if (!half_shift && quarters > 1) {
                size_t span_part[TT_ATTENTION_SPANS_MAX];
                size_t used = 1;
                for (size_t sub = 0; sub < quarter_spans[quarter]; ++sub) {
                    span_part[sub] = base + sub;
                    used = part_rows[base + sub] ? sub + 1 : used;
                }
                for (size_t local_head = 0; used > 1 && local_head < group; ++local_head) {
                    combine(span_part, used, local_head);
                }
                if (part_rows[base]) {
                    final_part[final_used++] = base;
                }
                continue;
            }
            for (size_t sub = 0; sub < quarter_spans[quarter]; ++sub) {
                if (part_rows[base + sub]) {
                    final_part[final_used++] = base + sub;
                }
            }
        }
        for (size_t local_head = 0; local_head < group; ++local_head) {
            const size_t query_base = (head_base + local_head) * TT_GPT_OSS_HEAD_SIZE;
            float head_output[TT_GPT_OSS_HEAD_SIZE];

            if (quarters > 1 || spanned) {
                combine(final_part, final_used, local_head); // into part 0, which always holds rows
            }
            const float denominator = quarter_denominator[0][local_head];
            for (size_t dim = 0; dim < TT_GPT_OSS_HEAD_SIZE; ++dim) {
                head_output[dim] = std::bit_cast<float>(quarter_dst[0][local_head][dim]);
            }
            const float reciprocal = attention_recip_approx(denominator);

            for (size_t dim = 0; dim < TT_GPT_OSS_HEAD_SIZE; ++dim) {
                output[query_base + dim] = pack_sfpu_bf16_value(sfpu_mul_value(head_output[dim], reciprocal));
            }
        }
    }
}

void proxy_select_top4(const std::vector<float> &router, std::vector<size_t> &indices, std::array<float, 4> &weights) {
    float exp_weights[4];
    // Mirror the SFPSWAP network, including its sign-dependent handling of equal values.
    // Each entry represents a paired value/index lane; transpose exchanges register/subvector axes.
    struct Entry {
        uint32_t value;
        size_t index;
    };
    Entry reg[4][4][8];
    for (size_t r = 0; r < 4; ++r) {
        for (size_t s = 0; s < 4; ++s) {
            for (size_t c = 0; c < 8; ++c) {
                const size_t i = (r / 2) * 64 + (r & 1) + 16 * s + 2 * c;
                reg[r][s][c] = {i < router.size() ? std::bit_cast<uint32_t>(router[i]) : 0u, i};
            }
        }
    }
    const auto swap = [&](size_t a, size_t b, unsigned mode) {
        for (size_t s = 0; s < 4; ++s) {
            const bool a_max = mode == 1 || (mode == 2 ? s < 2 : (s & 1) == 0);
            for (size_t c = 0; c < 8; ++c) {
                const uint32_t av = reg[a][s][c].value;
                const uint32_t bv = reg[b][s][c].value;
                const int32_t ak = int32_t(av ^ (uint32_t(int32_t(av) >> 30) >> 1));
                const int32_t bk = int32_t(bv ^ (uint32_t(int32_t(bv) >> 30) >> 1));
                const bool smaller = ak < bk || (av == bv && (av >> 31));
                if (smaller == a_max) {
                    std::swap(reg[a][s][c], reg[b][s][c]);
                }
            }
        }
    };
    const auto transpose = [&] {
        for (size_t r = 0; r < 4; ++r) {
            for (size_t s = r + 1; s < 4; ++s) {
                for (size_t c = 0; c < 8; ++c) {
                    std::swap(reg[r][s][c], reg[s][r][c]);
                }
            }
        }
    };
    const auto merge4 = [&](unsigned mode) {
        swap(0, 2, mode);
        swap(1, 3, mode);
        swap(0, 1, mode);
        swap(2, 3, mode);
    };
    if (router.size() == 128) {
        swap(0, 1, 3);
        swap(2, 3, 3);
        swap(0, 2, 3);
        swap(1, 3, 3);
        swap(1, 2, 3);
        transpose();
        swap(0, 1, 1);
        swap(2, 3, 1);
        transpose();
        merge4(2);
        transpose();
        swap(0, 2, 1);
        transpose();
        merge4(1);
    } else {
        swap(0, 1, 3);
        transpose();
        swap(0, 1, 1);
        transpose();
        swap(0, 1, 1);
    }
    const auto candidate = [&](size_t c, size_t rank) {
        return router.size() == 128 ? reg[rank][0][c] : reg[rank & 1][rank / 2][c];
    };
    size_t position[8] = {};
    for (size_t i = 0; i < 4; ++i) {
        size_t best = 0;
        for (size_t c = 1; c < 8; ++c) {
            if (std::bit_cast<float>(candidate(c, position[c]).value) >
                std::bit_cast<float>(candidate(best, position[best]).value)) {
                best = c;
            }
        }
        indices[i] = candidate(best, position[best]++).index;
    }
    const float maximum = router[indices[0]];

    float weight_sum = 0.0f;
    for (size_t i = 0; i < 4; ++i) {
        exp_weights[i] = attention_exp_approx(brisc_sub_value(router[indices[i]], maximum));
        weight_sum = brisc_add_value(weight_sum, exp_weights[i]);
    }
    const float reciprocal = attention_recip_approx(weight_sum);
    for (size_t i = 0; i < 4; ++i) {
        weights[i] = brisc_mul_value(exp_weights[i], reciprocal);
    }
}

void init_sim_state(const DeviceWeights &weights, size_t token_count, SimModelState &state, bool host_kv_cache = true) {
    const size_t experts = weights.expert_count();
    state.layers.resize(weights.layer_count());
    state.expert_indices.resize(experts);
    constexpr float rope_base = 150000.0f;
    constexpr float rope_scale = 1.0f / 32.0f;
    constexpr size_t rope_original_context = 4096;
    constexpr float rope_beta_fast = 32.0f;
    constexpr float rope_beta_slow = 1.0f;

    state.embeddings =
        &require_tensor(weights, "token_embd.weight", weight_format_bf16_linear, {TT_GPT_OSS_DIM, TT_GPT_OSS_VOCAB});
    state.output_norm = &require_tensor(weights, "output_norm.weight", weight_format_bf16_linear, {TT_GPT_OSS_DIM});
    state.output =
        &require_tensor(weights, "output.weight", weight_format_bf16_tensix, {TT_GPT_OSS_DIM, TT_GPT_OSS_VOCAB});

    const float corr = float(TT_GPT_OSS_HEAD_SIZE) *
                       std::log(float(rope_original_context) / (rope_beta_fast * 2.0f * std::numbers::pi_v<float>)) /
                       (2.0f * std::log(rope_base));
    const float corr_slow =
        float(TT_GPT_OSS_HEAD_SIZE) *
        std::log(float(rope_original_context) / (rope_beta_slow * 2.0f * std::numbers::pi_v<float>)) /
        (2.0f * std::log(rope_base));
    const float magnitude = 1.0f + 0.1f * std::log(1.0f / rope_scale);
    // Not rounded to whole dimensions, as in GptOssModel: rope_scaling.truncate is false in the checkpoints.
    const float low = std::max(0.0f, corr);
    const float high = std::min(float(TT_GPT_OSS_HEAD_SIZE - 1), corr_slow);
    state.rope_cosines.resize(token_count * (TT_GPT_OSS_HEAD_SIZE / 2));
    state.rope_sines.resize(token_count * (TT_GPT_OSS_HEAD_SIZE / 2));
    for (size_t pair = 0; pair < TT_GPT_OSS_HEAD_SIZE / 2; ++pair) {
        const size_t dimension = pair * 2;
        const float theta_extrap = std::pow(rope_base, -float(dimension) / float(TT_GPT_OSS_HEAD_SIZE));
        const float y = (float(pair) - low) / std::max(0.001f, high - low);
        const float ramp = 1.0f - std::clamp(y, 0.0f, 1.0f);
        const float frequency = rope_scale * theta_extrap * (1.0f - ramp) + theta_extrap * ramp;

        for (size_t position = 0; position < token_count; ++position) {
            const float theta = float(position) * frequency;
            state.rope_cosines[position * (TT_GPT_OSS_HEAD_SIZE / 2) + pair] = std::cos(theta) * magnitude;
            state.rope_sines[position * (TT_GPT_OSS_HEAD_SIZE / 2) + pair] = std::sin(theta) * magnitude;
        }
    }

    for (size_t i = 0; i < state.layers.size(); ++i) {
        const std::string prefix = "blk." + std::to_string(i) + ".";
        SimLayer &layer = state.layers[i];
        layer.attention_norm = &require_tensor(weights, (prefix + "attn_norm.weight").c_str(),
                                               weight_format_bf16_linear, {TT_GPT_OSS_DIM});
        layer.post_attention_norm = &require_tensor(weights, (prefix + "post_attention_norm.weight").c_str(),
                                                    weight_format_bf16_linear, {TT_GPT_OSS_DIM});
        layer.query_weight = &require_tensor(weights, (prefix + "attn_q.weight").c_str(), weight_format_bf16_tensix,
                                             {TT_GPT_OSS_DIM, gpt_oss_query_width});
        layer.query_bias_f32 = &require_f32_tensor(weights, (prefix + "attn_q.bias").c_str(), {gpt_oss_query_width});
        layer.query_bias = &require_tensor(weights, (prefix + "attn_q.bias").c_str(), weight_format_bf16_linear,
                                           {gpt_oss_query_width});
        layer.key_weight = &require_tensor(weights, (prefix + "attn_k.weight").c_str(), weight_format_bf16_tensix,
                                           {TT_GPT_OSS_DIM, gpt_oss_kv_width});
        layer.key_bias_f32 = &require_f32_tensor(weights, (prefix + "attn_k.bias").c_str(), {gpt_oss_kv_width});
        layer.key_bias =
            &require_tensor(weights, (prefix + "attn_k.bias").c_str(), weight_format_bf16_linear, {gpt_oss_kv_width});
        layer.value_weight = &require_tensor(weights, (prefix + "attn_v.weight").c_str(), weight_format_bf16_tensix,
                                             {TT_GPT_OSS_DIM, gpt_oss_kv_width});
        layer.value_bias =
            &require_tensor(weights, (prefix + "attn_v.bias").c_str(), weight_format_bf16_linear, {gpt_oss_kv_width});
        layer.attention_output_weight =
            &require_tensor(weights, (prefix + "attn_output.weight").c_str(), weight_format_bf16_tensix,
                            {gpt_oss_query_width, TT_GPT_OSS_DIM});
        layer.attention_output_bias_f32 =
            &require_f32_tensor(weights, (prefix + "attn_output.bias").c_str(), {TT_GPT_OSS_DIM});
        layer.attention_output_bias = &require_tensor(weights, (prefix + "attn_output.bias").c_str(),
                                                      weight_format_bf16_linear, {TT_GPT_OSS_DIM});
        layer.attention_sinks = &require_tensor(weights, (prefix + "attn_sinks.weight").c_str(),
                                                weight_format_bf16_linear, {TT_GPT_OSS_QUERY_HEADS});
        layer.router_weight = &require_tensor(weights, (prefix + "ffn_gate_inp.weight").c_str(),
                                              weight_format_bf16_tensix, {TT_GPT_OSS_DIM, experts});
        layer.router_bias_f32 = &require_f32_tensor(weights, (prefix + "ffn_gate_inp.bias").c_str(), {experts});
        layer.router_bias =
            &require_tensor(weights, (prefix + "ffn_gate_inp.bias").c_str(), weight_format_bf16_linear, {experts});
        layer.gate_weight = &require_tensor(weights, (prefix + "ffn_gate_exps.weight.bfp8").c_str(),
                                            weight_format_bfp8_strip, {TT_GPT_OSS_DIM, TT_GPT_OSS_DIM, experts});
        layer.gate_bias = &require_tensor(weights, (prefix + "ffn_gate_exps.bias").c_str(), weight_format_bf16_linear,
                                          {TT_GPT_OSS_DIM, experts});
        layer.up_weight = &require_tensor(weights, (prefix + "ffn_up_exps.weight.bfp8").c_str(),
                                          weight_format_bfp8_strip, {TT_GPT_OSS_DIM, TT_GPT_OSS_DIM, experts});
        layer.up_bias = &require_tensor(weights, (prefix + "ffn_up_exps.bias").c_str(), weight_format_bf16_linear,
                                        {TT_GPT_OSS_DIM, experts});
        layer.down_weight = &require_tensor(weights, (prefix + "ffn_down_exps.weight.bfp8").c_str(),
                                            weight_format_bfp8_strip, {TT_GPT_OSS_DIM, TT_GPT_OSS_DIM, experts});
        layer.down_bias = &require_tensor(weights, (prefix + "ffn_down_exps.bias").c_str(), weight_format_bf16_linear,
                                          {TT_GPT_OSS_DIM, experts});
        if (host_kv_cache) {
            layer.key_cache.resize(token_count * gpt_oss_kv_width);
            layer.value_cache.resize(token_count * gpt_oss_kv_width);
        }
    }

    state.x.resize(TT_GPT_OSS_DIM);
    state.normalized.resize(TT_GPT_OSS_DIM);
    state.query.resize(gpt_oss_query_width);
    state.key.resize(gpt_oss_kv_width);
    state.value.resize(gpt_oss_kv_width);
    state.attended.resize(gpt_oss_query_width);
    state.projected.resize(TT_GPT_OSS_DIM);
    state.residual.resize(TT_GPT_OSS_DIM);
    state.router.resize(experts);
    state.gate.resize(TT_GPT_OSS_DIM);
    state.up.resize(TT_GPT_OSS_DIM);
    state.hidden.resize(TT_GPT_OSS_DIM);
    state.down4.resize(4 * TT_GPT_OSS_DIM);
    state.moe_output.resize(TT_GPT_OSS_DIM);
    state.logits.resize(TT_GPT_OSS_VOCAB);
    /* Cover both the aligned start and the page-rounded pinning range. */
    state.logits_storage.resize((align_u64(TT_GPT_OSS_VOCAB * sizeof(float), 4096) + 4096) / sizeof(float));
    state.device_logits = (float *)align_u64(uint64_t(uintptr_t(state.logits_storage.data())), 4096);
    if (host_kv_cache) {
        state.attention_scores.resize(token_count * (TT_GPT_OSS_QUERY_HEADS / TT_GPT_OSS_KV_HEADS));
    }
}

void allocate_sim_kv_cache(DramCursor &cursor, SimModelState &state, size_t token_capacity, size_t layer_limit,
                           TtMeshConfig mesh) {
    static_assert(TT_MAX_GLOBAL_SHARDS % TT_GPT_OSS_KV_HEADS == 0);
    static_assert(TtMeshConfig::tiles_per_chip % (TT_MAX_GLOBAL_SHARDS / TT_GPT_OSS_KV_HEADS) == 0);
    static_assert(TT_MAX_GLOBAL_SHARDS / TT_GPT_OSS_KV_HEADS <= TT_KV_MAX_PIECES);
    const size_t shards_per_head = std::max(size_t(1), mesh.shard_count / TT_GPT_OSS_KV_HEADS);
    for (size_t i = 0; i < layer_limit; ++i) {
        SimLayer &layer = state.layers[i];
        // Sliding-window layers keep only their window, as a ring indexed by position modulo the window. Full-attention
        // layers keep every position, spread over the KV head group's channels (a piece on each) when it has several.
        const bool sliding = i % 2 == 0;
        const size_t layer_tokens =
            sliding ? std::min(token_capacity, size_t(TT_GPT_OSS_SLIDING_WINDOW)) : token_capacity;
        const size_t pieces = sliding ? 1 : shards_per_head;
        // Whole blocks of TT_ATTENTION_BLOCK_TOKENS rows: the firmware reads and writes the cache by block, dealing
        // them to the pieces TT_KV_SPREAD_BLOCKS at a time.
        const uint64_t blocks = align_u64(layer_tokens, TT_ATTENTION_BLOCK_TOKENS) / TT_ATTENTION_BLOCK_TOKENS;
        const uint64_t piece_blocks = align_u64(blocks, pieces * TT_KV_SPREAD_BLOCKS) / pieces;
        const uint64_t cache_bytes = piece_blocks * TT_ATTENTION_KEY_BLOCK_BYTES;

        layer.kv_cache_pieces = uint32_t(pieces);
        layer.kv_cache_value_offset = cache_bytes;
        for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
            const size_t owner = shard / shards_per_head * shards_per_head;

            // At 32 shards, four chip-local peers share one complete KV head: a sliding layer's ring is the first
            // one's, a full layer has a piece on each one's channel.
            if (pieces == 1 && shard != owner) {
                layer.kv_cache_dram[shard] = layer.kv_cache_dram[owner];
            } else {
                layer.kv_cache_dram[shard] =
                    alloc_dram_region_in_channel(cursor, shard_dram_channel(shard), 2 * cache_bytes, 64);
            }
        }
    }
}

void fill_layer_descriptor(uint32_t *desc, const SimLayer &layer, size_t shard) {
    put_tensor_ref(desc, TT_LAYER_REF_ATTENTION_NORM, *layer.attention_norm, shard);
    put_tensor_ref(desc, TT_LAYER_REF_POST_ATTENTION_NORM, *layer.post_attention_norm, shard);
    put_tensor_ref(desc, TT_LAYER_REF_QUERY_WEIGHT, *layer.query_weight, shard);
    put_tensor_ref(desc, TT_LAYER_REF_QUERY_BIAS, *layer.query_bias, shard);
    put_tensor_ref(desc, TT_LAYER_REF_KEY_WEIGHT, *layer.key_weight, shard);
    put_tensor_ref(desc, TT_LAYER_REF_KEY_BIAS, *layer.key_bias, shard);
    put_tensor_ref(desc, TT_LAYER_REF_VALUE_WEIGHT, *layer.value_weight, shard);
    put_tensor_ref(desc, TT_LAYER_REF_VALUE_BIAS, *layer.value_bias, shard);
    put_tensor_ref(desc, TT_LAYER_REF_ATTENTION_OUTPUT_WEIGHT, *layer.attention_output_weight, shard);
    put_tensor_ref(desc, TT_LAYER_REF_ATTENTION_OUTPUT_BIAS, *layer.attention_output_bias, shard);
    put_tensor_ref(desc, TT_LAYER_REF_ATTENTION_SINKS, *layer.attention_sinks, shard);
    put_tensor_ref(desc, TT_LAYER_REF_ROUTER_WEIGHT, *layer.router_weight, shard);
    put_tensor_ref(desc, TT_LAYER_REF_ROUTER_BIAS, *layer.router_bias, shard);
    put_tensor_ref(desc, TT_LAYER_REF_GATE_WEIGHT, *layer.gate_weight, shard);
    put_tensor_ref(desc, TT_LAYER_REF_GATE_BIAS, *layer.gate_bias, shard);
    put_tensor_ref(desc, TT_LAYER_REF_UP_WEIGHT, *layer.up_weight, shard);
    put_tensor_ref(desc, TT_LAYER_REF_UP_BIAS, *layer.up_bias, shard);
    put_tensor_ref(desc, TT_LAYER_REF_DOWN_WEIGHT, *layer.down_weight, shard);
    put_tensor_ref(desc, TT_LAYER_REF_DOWN_BIAS, *layer.down_bias, shard);
    const size_t group_first = shard / layer.kv_cache_pieces * layer.kv_cache_pieces;
    for (size_t piece = 0; piece < layer.kv_cache_pieces; ++piece) {
        put_region_ref(desc, TT_LAYER_REF_ATTENTION_CACHE + piece, layer.kv_cache_dram[group_first + piece], shard);
    }
    if (layer.kv_cache_value_offset > UINT32_MAX) {
        throw std::runtime_error("KV cache piece does not fit in firmware mailbox");
    }
    desc[TT_LAYER_WORD_CACHE_VALUE_OFFSET] = uint32_t(layer.kv_cache_value_offset);
    desc[TT_LAYER_WORD_CACHE_PIECES] = layer.kv_cache_pieces;
}

void write_layer_descriptors_to_l1(TtSimApi &api, TtMeshConfig mesh, SimModelState &state, size_t layer_limit) {
    if (layer_limit > TT_GPT_OSS_MAX_LAYERS || layer_limit > state.layers.size()) {
        throw std::runtime_error("firmware layer descriptor count is too large");
    }
    std::array<uint32_t, TT_LAYER_DESC_WORDS * TT_GPT_OSS_MAX_LAYERS> descriptors = {};
    const uint32_t descriptor_bytes = uint32_t(layer_limit * TT_LAYER_DESC_BYTES);

    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        for (size_t i = 0; i < layer_limit; ++i) {
            fill_layer_descriptor(descriptors.data() + i * TT_LAYER_DESC_WORDS, state.layers[i], shard);
        }
        api.pci_mem_wr_bytes(tile_l1_addr(shard, TT_LAYER_DESC_L1_ADDR), descriptors.data(), descriptor_bytes);
        for (size_t helper = 0; helper < helper_count(); ++helper) {
            // The helpers on the shard's row reach the shard's DRAM through the same endpoints.
            api.pci_mem_wr_bytes(partner_l1_addr(shard, TT_LAYER_DESC_L1_ADDR, helper), descriptors.data(),
                                 descriptor_bytes);
        }
    }
}

struct CompareMetrics {
    double rms_b = 0.0;
    double rms_error = 0.0;
    double relative_rms_error = 0.0;
    double cosine = 0.0;
    float max_abs_error = 0.0f;
    size_t max_index = 0;
};

CompareMetrics compare_vectors(const float *a, const float *b, size_t count) {
    CompareMetrics metrics;
    double sum_a2 = 0.0;
    double sum_b2 = 0.0;
    double sum_error2 = 0.0;
    double dot_ab = 0.0;

    for (size_t i = 0; i < count; ++i) {
        const double av = double(a[i]);
        const double bv = double(b[i]);
        const double error = av - bv;
        const float abs_error = std::fabs(a[i] - b[i]);
        sum_a2 += av * av;
        sum_b2 += bv * bv;
        sum_error2 += error * error;
        dot_ab += av * bv;
        if (abs_error > metrics.max_abs_error) {
            metrics.max_abs_error = abs_error;
            metrics.max_index = i;
        }
    }

    metrics.rms_b = std::sqrt(sum_b2 / double(count));
    metrics.rms_error = std::sqrt(sum_error2 / double(count));
    metrics.relative_rms_error = metrics.rms_error / std::max(1.0e-30, metrics.rms_b);
    metrics.cosine = dot_ab / std::sqrt(std::max(1.0e-30, sum_a2 * sum_b2));
    return metrics;
}

void require_exact_match(const char *label, const float *sim, const float *proxy, size_t count, size_t position,
                         size_t layer_index) {
    for (size_t i = 0; i < count; ++i) {
        if (std::bit_cast<uint32_t>(sim[i]) != std::bit_cast<uint32_t>(proxy[i])) {
            const CompareMetrics metrics = compare_vectors(sim, proxy, count);
            char message[256];

            std::snprintf(message, sizeof(message),
                          "sim/device-proxy mismatch at token %zu layer %zu %s: first %zu sim %.9g proxy %.9g "
                          "rel RMS %.6g max abs %.6g at %zu",
                          position, layer_index, label, i, double(sim[i]), double(proxy[i]), metrics.relative_rms_error,
                          double(metrics.max_abs_error), metrics.max_index);
            throw std::runtime_error(message);
        }
    }
}

// Whether --check compares the final residual (require_exact_residual): the KV cache, and the logits where decode needs
// them, are what --check holds the device to; the residual is a convenience, checked while it is cheap and the device
// keeps it. TTLAB_CHECK_RESIDUAL=0 turns it off for a build or design that doesn't (a design that never keeps it
// changes the default here).
bool check_residual() {
    static const bool check = [] {
        const char *v = std::getenv("TTLAB_CHECK_RESIDUAL");
        if (v && std::strcmp(v, "0") != 0 && std::strcmp(v, "1") != 0) {
            throw std::runtime_error("TTLAB_CHECK_RESIDUAL must be 0 or 1");
        }
        return !v || *v == '1';
    }();
    return check;
}

// The device's FP32 residual after the last layer (each shard's owned slice, in L1 when a command that computes logits
// ends) against the proxy's. The logits see it only through the output norm's BF16 rounding, so a small error in it,
// on any chip, shows here first, or only here.
void require_exact_residual(TtSimApi &api, TtMeshConfig mesh, const float *proxy, size_t position, size_t layer_index) {
    std::array<float, TT_GPT_OSS_DIM> device;
    const uint32_t shards = uint32_t(mesh.shard_count);
    for (uint32_t shard = 0; shard < shards; ++shard) {
        const uint32_t first = tt_residual_block_bound(shard, shards) * TT_MVMUL_TILE_DIM;
        const uint32_t end = tt_residual_block_bound(shard + 1u, shards) * TT_MVMUL_TILE_DIM;
        api.pci_mem_rd_bytes(tile_l1_addr(shard, TT_MOE_RESIDUAL_L1_ADDR + first * uint32_t(sizeof(float))),
                             device.data() + first, (end - first) * uint32_t(sizeof(float)));
    }
    require_exact_match("residual", device.data(), proxy, TT_GPT_OSS_DIM, position, layer_index);
}

// Every layer's KV cache rows for positions first..end-1, read back from device DRAM, against the proxy's keys and
// values as attention reads them (BF16). A row is in its KV head's cache: its block (TT_ATTENTION_BLOCK_TOKENS rows) in
// piece block / TT_KV_SPREAD_BLOCKS % pieces, each block four faces of 16 dimensions by the block's rows, values
// kv_cache_value_offset bytes after the keys; a sliding layer's row is the position modulo the window, so it holds
// only the last window's positions. A command's rows are read a face run at a time.
void require_exact_kv_cache(TtSimApi &api, TtMeshConfig mesh, const SimModelState &device, const SimModelState &proxy,
                            size_t first, size_t end, size_t layer_limit) {
    constexpr size_t window = TT_GPT_OSS_SLIDING_WINDOW;
    constexpr size_t block_tokens = TT_ATTENTION_BLOCK_TOKENS;
    constexpr size_t faces = TT_GPT_OSS_HEAD_SIZE / TT_MVMUL_TILE_DIM;
    constexpr size_t slice_bytes = TT_MVMUL_TILE_DIM * sizeof(uint16_t);
    const size_t shards_per_head = std::max(size_t(1), mesh.shard_count / TT_GPT_OSS_KV_HEADS);
    std::array<uint16_t, block_tokens * TT_MVMUL_TILE_DIM> rows;

    for (size_t i = 0; i < layer_limit; ++i) {
        const SimLayer &layer = device.layers[i];
        const SimLayer &expected = proxy.layers[i];
        const bool sliding = i % 2 == 0;
        const size_t pieces = layer.kv_cache_pieces;
        for (size_t position = sliding && end > window ? std::max(first, end - window) : first; position < end;) {
            const size_t row = sliding ? position % window : position;
            const size_t count = std::min(end - position, block_tokens - row % block_tokens);
            const size_t block = row / block_tokens;
            const size_t piece = pieces == 1 ? 0 : block / TT_KV_SPREAD_BLOCKS % pieces;
            const size_t piece_block = pieces == 1 ? block
                                                   : block / (TT_KV_SPREAD_BLOCKS * pieces) * TT_KV_SPREAD_BLOCKS +
                                                         block % TT_KV_SPREAD_BLOCKS;
            for (size_t head = 0; head < TT_GPT_OSS_KV_HEADS; ++head) {
                const DramRegion &region = layer.kv_cache_dram[head * shards_per_head + piece];
                for (size_t values = 0; values < 2; ++values) {
                    const uint64_t block_offset = region.offset + (values ? layer.kv_cache_value_offset : 0) +
                                                  piece_block * TT_ATTENTION_KEY_BLOCK_BYTES +
                                                  row % block_tokens * slice_bytes;
                    const float *cache = values ? expected.value_cache.data() : expected.key_cache.data();
                    for (size_t face = 0; face < faces; ++face) {
                        api.pci_mem_rd_bytes(
                            dram_addr(region.channel, block_offset + face * TT_ATTENTION_KEY_FACE_BYTES), rows.data(),
                            uint32_t(count * slice_bytes));
                        for (size_t r = 0; r < count; ++r) {
                            for (size_t lane = 0; lane < TT_MVMUL_TILE_DIM; ++lane) {
                                const size_t dim = face * TT_MVMUL_TILE_DIM + lane;
                                const uint16_t want = fp32_to_bf16(
                                    cache[((position + r) * TT_GPT_OSS_KV_HEADS + head) * TT_GPT_OSS_HEAD_SIZE + dim]);
                                const uint16_t got = rows[r * TT_MVMUL_TILE_DIM + lane];
                                if (got != want) {
                                    char message[256];
                                    std::snprintf(message, sizeof(message),
                                                  "sim/device-proxy mismatch at token %zu layer %zu KV head %zu %s "
                                                  "dimension %zu: sim 0x%04x proxy 0x%04x",
                                                  position + r, i, head, values ? "value" : "key", dim, unsigned(got),
                                                  unsigned(want));
                                    throw std::runtime_error(message);
                                }
                            }
                        }
                    }
                }
            }
            position += count;
        }
    }
}

void copy_fd(int from, int to) {
    std::array<char, 65536> buffer;
    lseek(from, 0, SEEK_SET);
    for (;;) {
        const ssize_t got = read(from, buffer.data(), buffer.size());
        if (got <= 0) {
            break;
        }
        for (ssize_t done = 0; done < got;) {
            const ssize_t put = write(to, buffer.data() + done, size_t(got - done));
            if (put <= 0) {
                return;
            }
            done += put;
        }
    }
}

// Called once the weights are loaded. With one prompt, returns 0. With several, forks a child per prompt, at most
// `jobs` at a time, and returns the prompt's index in each child. The parent waits for every child, prints each one's
// output in prompt order (children write to it directly when jobs is 1), and exits: 0 if every child did, 1 if not.
size_t fork_prompts(size_t count, size_t jobs) {
    if (count == 1) {
        return 0;
    }
    std::vector<pid_t> pids(count);
    std::vector<int> outputs(2 * count, -1);
    std::vector<int> statuses(count, -1);
    const pid_t parent = getpid();
    size_t started = 0;
    size_t running = 0;
    size_t printed = 0;
    size_t failed = 0;
    std::fflush(nullptr);
    while (printed < count) {
        while (running < jobs && started < count) {
            if (jobs > 1) {
                outputs[2 * started] = memfd_create("stdout", 0);
                outputs[2 * started + 1] = memfd_create("stderr", 0);
                if (outputs[2 * started] < 0 || outputs[2 * started + 1] < 0) {
                    throw std::runtime_error("memfd_create failed: " + std::string(std::strerror(errno)));
                }
            }
            const pid_t pid = fork();
            if (pid < 0) {
                throw std::runtime_error("fork failed: " + std::string(std::strerror(errno)));
            }
            if (pid == 0) {
                prctl(PR_SET_PDEATHSIG, SIGKILL);
                if (getppid() != parent) {
                    _exit(1);
                }
                if (jobs > 1) {
                    dup2(outputs[2 * started], STDOUT_FILENO);
                    dup2(outputs[2 * started + 1], STDERR_FILENO);
                }
                return started;
            }
            pids[started++] = pid;
            ++running;
        }
        int status = 0;
        const pid_t pid = waitpid(-1, &status, 0);
        if (pid < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error("waitpid failed: " + std::string(std::strerror(errno)));
        }
        const size_t index = size_t(std::find(pids.begin(), pids.begin() + started, pid) - pids.begin());
        if (index == started) {
            continue;
        }
        statuses[index] = status;
        --running;
        for (; printed < started && statuses[printed] >= 0; ++printed) {
            if (jobs > 1) {
                copy_fd(outputs[2 * printed], STDOUT_FILENO);
                copy_fd(outputs[2 * printed + 1], STDERR_FILENO);
                close(outputs[2 * printed]);
                close(outputs[2 * printed + 1]);
            }
            const int done = statuses[printed];
            if (WIFEXITED(done) && WEXITSTATUS(done) == 0) {
                continue;
            }
            ++failed;
            if (WIFSIGNALED(done)) {
                std::fprintf(stderr, "error: prompt %zu: killed by signal %d\n", printed + 1, WTERMSIG(done));
            } else {
                std::fprintf(stderr, "error: prompt %zu: exit status %d\n", printed + 1, WEXITSTATUS(done));
            }
        }
    }
    if (failed) {
        std::fprintf(stderr, "error: %zu of %zu prompts failed\n", failed, count);
    }
    std::fflush(nullptr);
    _exit(failed ? 1 : 0);
}

// The device ready to generate over capacity positions through layer_count layers: the KV cache and tables in DRAM,
// the firmware started.
void start_generation(TtSimApi &api, DeviceWeights &weights, DramCursor &dram_cursor, SimModelState &state,
                      size_t capacity, TtMeshConfig mesh, size_t layer_count) {
    init_sim_state(weights, capacity, state, false);
    allocate_sim_kv_cache(dram_cursor, state, capacity, layer_count, mesh);
    preload_rope_tables(api, dram_cursor, state, mesh);
    allocate_prefill_staging(dram_cursor, state, mesh);
    write_layer_descriptors_to_l1(api, mesh, state, layer_count);
    report_dram_usage(dram_cursor);
    enable_host_dma(state, mesh);
    write_token_config(api, mesh, state, layer_count);
    start_brisc_firmware(api, mesh, uint32_t(weights.expert_count()));
}

void run_firmware_proxy_check(TtFirmwareBackend backend, const char *sim_path, const TtModelFiles &model,
                              const std::vector<TtPrompt> &prompts, size_t layer_limit, TtMeshConfig mesh,
                              size_t prefill_chunk, size_t jobs) {
    for (const TtPrompt &prompt : prompts) {
        if (prompt.generation_limit == 0) {
            throw std::runtime_error("TT firmware check needs at least one token command");
        }
    }
    DeviceWeights weights(model);
    if (layer_limit == 0) {
        layer_limit = weights.layer_count();
    }
    if (layer_limit > weights.layer_count()) {
        throw std::runtime_error("--debug-layers is too large");
    }
    validate_firmware_model(weights, mesh);

    TtFirmwareRuntime runtime;
    open_tt_firmware_runtime(runtime, backend, sim_path, mesh);
    try {
        write_mesh_config_to_l1(runtime.api, mesh);

        DramCursor dram_cursor(mesh);
        preload_weights_to_dram(runtime.api, weights, dram_cursor, mesh);

        const TtPrompt &prompt = prompts[fork_prompts(prompts.size(), jobs)];
        const int32_t *prompt_tokens = prompt.tokens.data();
        const size_t prompt_count = prompt.tokens.size();
        const size_t generation_limit = prompt.generation_limit;
        const size_t token_capacity = prompt_count + generation_limit;
        SimModelState state;
        start_generation(runtime.api, weights, dram_cursor, state, token_capacity, mesh, layer_limit);
        SimModelState proxy_state;
        init_sim_state(weights, token_capacity, proxy_state);
        proxy_state.norm_shards = mesh.chip_count() > 1 ? 1 : mesh.local_shard_count();
        proxy_state.attention_pieces = std::max(size_t(1), mesh.shard_count / TT_GPT_OSS_KV_HEADS);

        double total_command_seconds = 0.0;
        double total_proxy_logits_seconds = 0.0;
        double total_kv_seconds = 0.0;
        int32_t current_token = 0;
        const char *label = backend == TtFirmwareBackend::silicon ? "silicon" : "sim";
        size_t checked = 0;

        // The prompt in prefill commands of prefill_chunk tokens (1: token commands), as inference issues them: each
        // command's KV cache rows are checked, and only the last computes logits, which are checked; then the checked
        // decode below continues from there, checking each token's KV cache rows and logits.
        for (size_t first = 0; first < prompt_count;) {
            const size_t count = std::min(prefill_chunk, prompt_count - first);
            const bool last = first + count == prompt_count;
            const auto command_begin = std::chrono::steady_clock::now();
            if (prefill_chunk == 1) {
                device_token(runtime.api, mesh, state, prompt_tokens[first], first, layer_limit, last, true);
            } else {
                device_prefill(runtime.api, mesh, state, prompt_tokens + first, count, first, layer_limit, last);
            }
            const auto command_end = std::chrono::steady_clock::now();
            proxy_state.attention_halves = prefill_chunk == 1 && mesh_has_partners(mesh);
            // A prefill command's batches of TT_MVMUL_ROWS_MAX tokens split their positions over each shard's group.
            proxy_state.attention_tiles = prefill_chunk == 1 ? 0 : 1 + helper_count();
            for (size_t i = 0; i < count; ++i) {
                proxy_state.attention_split_count =
                    first + std::min(count, (i / TT_MVMUL_ROWS_MAX + 1) * TT_MVMUL_ROWS_MAX);
                proxy_forward_token(proxy_state, prompt_tokens[first + i], first + i, layer_limit);
            }
            const auto kv_begin = std::chrono::steady_clock::now();
            require_exact_kv_cache(runtime.api, mesh, state, proxy_state, first, first + count, layer_limit);
            total_kv_seconds += seconds_since(kv_begin, std::chrono::steady_clock::now());
            first += count;
            std::cout << label << ' ' << layer_limit << "-layer prefill to position " << first << '/' << prompt_count
                      << " command " << seconds_since(command_begin, command_end) << " s, KV cache exact\n";
            if (first == prompt_count) {
                total_proxy_logits_seconds += proxy_finish_logits(proxy_state);
                if (check_residual()) {
                    require_exact_residual(runtime.api, mesh, proxy_state.x.data(), first - 1, layer_limit);
                }
                require_exact_match("logits", state.device_logits, proxy_state.logits.data(), TT_GPT_OSS_VOCAB,
                                    first - 1, layer_limit);
                ++checked;
                std::cout << (check_residual() ? "  residual and logits exact\n" : "  logits exact\n");
            }
        }
        current_token = int32_t(first_argmax(state.device_logits, TT_GPT_OSS_VOCAB));
        for (size_t i = 0; i < generation_limit; ++i) {
            const size_t position = prompt_count + i;
            const auto command_begin = std::chrono::steady_clock::now();

            device_token(runtime.api, mesh, state, current_token, position, layer_limit, true);
            const auto command_end = std::chrono::steady_clock::now();
            const double command_seconds = seconds_since(command_begin, command_end);
            std::cout << label << ' ' << layer_limit << "-layer token " << (i + 1u) << '/' << generation_limit
                      << " command " << command_seconds << " s, next token " << current_token << '\n';

            proxy_state.attention_halves = mesh_has_partners(mesh);
            proxy_state.attention_tiles = 0;
            proxy_forward_token(proxy_state, current_token, position, layer_limit);
            const auto kv_begin = std::chrono::steady_clock::now();
            require_exact_kv_cache(runtime.api, mesh, state, proxy_state, position, position + 1, layer_limit);
            total_kv_seconds += seconds_since(kv_begin, std::chrono::steady_clock::now());
            const double proxy_logits_seconds = proxy_finish_logits(proxy_state);
            if (check_residual()) {
                require_exact_residual(runtime.api, mesh, proxy_state.x.data(), position, layer_limit);
            }

            require_exact_match("logits", state.device_logits, proxy_state.logits.data(), TT_GPT_OSS_VOCAB, position,
                                layer_limit);
            current_token = int32_t(first_argmax(state.device_logits, TT_GPT_OSS_VOCAB));
            total_command_seconds += command_seconds;
            total_proxy_logits_seconds += proxy_logits_seconds;
            ++checked;
            std::cout << (check_residual() ? "  KV cache, residual and logits exact\n"
                                           : "  KV cache and logits exact\n");
        }
        stop_brisc_firmware(runtime.api, mesh);
        std::cout << label << " logits exact match: " << checked << " tokens, " << TT_GPT_OSS_VOCAB << " values each\n";
        std::cout << label << " token commands total " << total_command_seconds << " s, avg "
                  << (total_command_seconds / double(generation_limit)) << " s/token\n";
        std::cout << "proxy logits total " << total_proxy_logits_seconds << " s\n";
        std::cout << label << " KV cache check total " << total_kv_seconds << " s\n";
        report_profile("prefill", state.prefill_profile);
        report_profile("decode", state.profile);
        close_tt_firmware_runtime(runtime);
    } catch (...) {
        abort_tt_firmware_runtime(runtime, mesh);
        throw;
    }
}

void proxy_moe(const SimLayer &layer, SimModelState &state, const float *input, float *output) {
    proxy_bf16_matvec_f32(*layer.router_weight, layer.router_bias_f32, input, state.proxy_b_values.data(),
                          state.router.data());
    proxy_select_top4(state.router, state.expert_indices, state.expert_weights);

    std::fill(output, output + TT_GPT_OSS_DIM, 0.0f);
    for (size_t selected = 0; selected < 4; ++selected) {
        const size_t expert = state.expert_indices[selected];
        proxy_bfp8_matvec_2880(*layer.gate_weight, *layer.gate_bias, input, expert, state.proxy_b_values.data(),
                               state.gate.data());
        proxy_bfp8_matvec_2880(*layer.up_weight, *layer.up_bias, input, expert, state.proxy_b_values.data(),
                               state.up.data());
        proxy_swiglu(state.gate.data(), state.up.data(), state.hidden.data());
        proxy_bfp8_matvec_bf16_2880(*layer.down_weight, *layer.down_bias, state.hidden.data(), expert,
                                    state.proxy_b_values.data(), state.down4.data() + selected * TT_GPT_OSS_DIM);
    }
    proxy_moe_reduce_down4(state.down4.data(), state.expert_weights, output);
}

// The attention half of layer i for one token, as the firmware computes it: the attention norm (left in
// state.normalized), Q/K/V, RoPE, the cache rows, attention, the output projection and the residual (state.residual).
void proxy_attention_layer(SimModelState &state, size_t i, size_t position) {
    SimLayer &layer = state.layers[i];

    proxy_rms_norm_bf16(state.x.data(), *layer.attention_norm, state.normalized.data(), state.norm_shards);
    proxy_bf16_matvec_f32(*layer.query_weight, layer.query_bias_f32, state.normalized.data(),
                          state.proxy_b_values.data(), state.query.data());
    proxy_bf16_matvec_f32(*layer.key_weight, layer.key_bias_f32, state.normalized.data(), state.proxy_b_values.data(),
                          state.key.data());
    proxy_bf16_matvec(*layer.value_weight, layer.value_bias, state.normalized.data(), state.proxy_b_values.data(),
                      state.value.data());
    proxy_apply_rope_sfpu(state.rope_cosines.data(), state.rope_sines.data(), state.query.data(),
                          TT_GPT_OSS_QUERY_HEADS, position);
    proxy_apply_rope_sfpu(state.rope_cosines.data(), state.rope_sines.data(), state.key.data(), TT_GPT_OSS_KV_HEADS,
                          position);
    std::memcpy(layer.key_cache.data() + position * gpt_oss_kv_width, state.key.data(),
                gpt_oss_kv_width * sizeof(float));
    std::memcpy(layer.value_cache.data() + position * gpt_oss_kv_width, state.value.data(),
                gpt_oss_kv_width * sizeof(float));
    proxy_attention(layer, i, position, state.query.data(), state.attention_scores.data(), state.attended.data(),
                    state.attention_pieces, state.attention_halves, state.attention_tiles, state.attention_split_count);
    proxy_bf16_matvec_f32(*layer.attention_output_weight, layer.attention_output_bias_f32, state.attended.data(),
                          state.proxy_b_values.data(), state.projected.data());
    for (size_t j = 0; j < TT_GPT_OSS_DIM; ++j) {
        state.residual[j] = proxy_add_residual_value(state.x[j], state.projected[j]);
    }
}

void proxy_forward_token(SimModelState &state, int32_t token, size_t position, size_t layer_limit) {
    if (token < 0 || size_t(token) >= TT_GPT_OSS_VOCAB) {
        throw std::runtime_error("device proxy token is out of range");
    }
    load_token_embedding_bf16(*state.embeddings, size_t(token), state.x.data());

    for (size_t i = 0; i < layer_limit; ++i) {
        const SimLayer &layer = state.layers[i];

        proxy_attention_layer(state, i, position);
        proxy_rms_norm_bf16(state.residual.data(), *layer.post_attention_norm, state.normalized.data(),
                            state.norm_shards);
        proxy_moe(layer, state, state.normalized.data(), state.moe_output.data());
        for (size_t j = 0; j < TT_GPT_OSS_DIM; ++j) {
            state.x[j] = proxy_add_residual_value(state.moe_output[j], state.residual[j]);
        }
    }
}

std::vector<size_t> top_indices(const float *values, size_t count, size_t top_count) {
    std::vector<size_t> indices(count);
    for (size_t i = 0; i < count; ++i) {
        indices[i] = i;
    }
    std::partial_sort(indices.begin(), indices.begin() + long(top_count), indices.end(),
                      [&](size_t a, size_t b) { return values[a] > values[b]; });
    indices.resize(top_count);
    return indices;
}

size_t rank_of(const float *values, size_t count, size_t token) {
    size_t rank = 1;
    const float target = values[token];
    for (size_t i = 0; i < count; ++i) {
        if (values[i] > target) {
            ++rank;
        }
    }
    return rank;
}

size_t top_overlap(const std::vector<size_t> &a, const std::vector<size_t> &b, size_t count) {
    size_t result = 0;
    for (size_t i = 0; i < count; ++i) {
        for (size_t j = 0; j < count; ++j) {
            if (a[i] == b[j]) {
                ++result;
            }
        }
    }
    return result;
}

double softmax_kl_on_union(const float *p_logits, const float *q_logits, const std::vector<size_t> &p_top,
                           const std::vector<size_t> &q_top, size_t count) {
    std::vector<size_t> tokens;
    tokens.reserve(count * 2);
    for (size_t i = 0; i < count; ++i) {
        tokens.push_back(p_top[i]);
        bool seen = false;
        for (size_t j = 0; j < tokens.size(); ++j) {
            if (tokens[j] == q_top[i]) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            tokens.push_back(q_top[i]);
        }
    }

    float p_max = -std::numeric_limits<float>::infinity();
    float q_max = -std::numeric_limits<float>::infinity();
    for (size_t token : tokens) {
        p_max = std::max(p_max, p_logits[token]);
        q_max = std::max(q_max, q_logits[token]);
    }
    double p_sum = 0.0;
    double q_sum = 0.0;
    for (size_t token : tokens) {
        p_sum += std::exp(double(p_logits[token] - p_max));
        q_sum += std::exp(double(q_logits[token] - q_max));
    }

    double kl = 0.0;
    for (size_t token : tokens) {
        const double p = std::exp(double(p_logits[token] - p_max)) / p_sum;
        const double q = std::exp(double(q_logits[token] - q_max)) / q_sum;
        kl += p * std::log(p / std::max(q, 1.0e-300));
    }
    return kl;
}

void print_logit_diagnostics(const char *a_label, const float *a_logits, const char *b_label, const float *b_logits,
                             size_t count) {
    constexpr size_t top_count = 20;
    const std::vector<size_t> a_top = top_indices(a_logits, count, top_count);
    const std::vector<size_t> b_top = top_indices(b_logits, count, top_count);
    const size_t a_best = a_top[0];
    const size_t b_best = b_top[0];
    const CompareMetrics metrics = compare_vectors(a_logits, b_logits, count);

    double a_mean = 0.0;
    double b_mean = 0.0;
    for (size_t i = 0; i < count; ++i) {
        a_mean += a_logits[i];
        b_mean += b_logits[i];
    }
    a_mean /= double(count);
    b_mean /= double(count);

    double centered_dot = 0.0;
    double centered_a2 = 0.0;
    double centered_b2 = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double a = double(a_logits[i]) - a_mean;
        const double b = double(b_logits[i]) - b_mean;
        centered_dot += a * b;
        centered_a2 += a * a;
        centered_b2 += b * b;
    }
    const double pearson = centered_dot / std::sqrt(std::max(1.0e-30, centered_a2 * centered_b2));

    std::printf("logit distribution: cosine %.6f, pearson %.6f, rel RMS %.6g, RMS error %.6g, max abs %.6g at %zu\n",
                metrics.cosine, pearson, metrics.relative_rms_error, metrics.rms_error, double(metrics.max_abs_error),
                metrics.max_index);
    std::printf("top overlap: @5 %zu/5, @10 %zu/10, @20 %zu/20\n", top_overlap(a_top, b_top, 5),
                top_overlap(a_top, b_top, 10), top_overlap(a_top, b_top, 20));
    std::printf("reciprocal ranks: %s top token %zu is %s rank %zu; %s top token %zu is %s rank %zu\n", b_label, b_best,
                a_label, rank_of(a_logits, count, b_best), a_label, a_best, b_label, rank_of(b_logits, count, a_best));
    std::printf("KL on top-20 union: %s||%s %.6g, %s||%s %.6g\n", b_label, a_label,
                softmax_kl_on_union(b_logits, a_logits, b_top, a_top, top_count), a_label, b_label,
                softmax_kl_on_union(a_logits, b_logits, a_top, b_top, top_count));
    std::printf("top 10 logits:\n");
    for (size_t i = 0; i < 10; ++i) {
        std::printf("  rank %2zu: %s token %6zu logit %9.5g | %s token %6zu logit %9.5g\n", i, b_label, b_top[i],
                    double(b_logits[b_top[i]]), a_label, a_top[i], double(a_logits[a_top[i]]));
    }
}

double proxy_finish_logits(SimModelState &state) {
    const auto begin = std::chrono::steady_clock::now();
    proxy_rms_norm_bf16(state.x.data(), *state.output_norm, state.normalized.data(), state.norm_shards);
    proxy_bf16_matvec_f32(*state.output, nullptr, state.normalized.data(), state.proxy_b_values.data(),
                          state.logits.data());
    const auto end = std::chrono::steady_clock::now();
    return seconds_since(begin, end);
}

// 0 asks for the most tokens a prefill command takes.
size_t resolve_prefill_chunk(size_t prefill_chunk) {
    if (prefill_chunk > TT_PREFILL_MAX_TOKENS) {
        throw std::runtime_error("--prefill-chunk is larger than a prefill command takes");
    }
    return prefill_chunk ? prefill_chunk : TT_PREFILL_MAX_TOKENS;
}

// count tokens at positions from `position` on, in prefill commands of prefill_chunk tokens (token commands for 1);
// the last one's logits into state.device_logits if asked.
void prefill_tokens(TtSimApi &api, TtMeshConfig mesh, SimModelState &state, const int32_t *tokens, size_t count,
                    size_t position, size_t layer_count, size_t prefill_chunk, bool compute_logits) {
    for (size_t done = 0; done < count;) {
        const size_t piece = std::min(prefill_chunk, count - done);
        const bool logits = compute_logits && done + piece == count;
        if (prefill_chunk == 1) {
            device_token(api, mesh, state, tokens[done], position + done, layer_count, logits, true);
        } else {
            device_prefill(api, mesh, state, tokens + done, piece, position + done, layer_count, logits);
        }
        done += piece;
    }
}

void run_firmware_generation(TtSimApi &api, DeviceWeights &weights, DramCursor &dram_cursor, const Tokenizer &tokenizer,
                             const std::string &formatted_prompt, const int32_t *prompt_tokens, size_t prompt_count,
                             size_t generation_limit, TtMeshConfig mesh, size_t prefill_chunk) {
    const size_t layer_count = weights.layer_count();
    SimModelState state;
    start_generation(api, weights, dram_cursor, state, prompt_count + generation_limit, mesh, layer_count);

    const auto prefill_begin = std::chrono::steady_clock::now();
    prefill_tokens(api, mesh, state, prompt_tokens, prompt_count, 0, layer_count, prefill_chunk, true);
    const double prefill_seconds = seconds_since(prefill_begin, std::chrono::steady_clock::now());
    print_generation(tokenizer, formatted_prompt, prompt_count, generation_limit, weights.eos_token_id(),
                     prefill_seconds, device_argmax(state, state.prefill_profile), [&](int32_t token, size_t position) {
                         device_token(api, mesh, state, token, position, layer_count, true);
                         return device_argmax(state, state.profile);
                     });
    stop_brisc_firmware(api, mesh);
    report_profile("prefill", state.prefill_profile);
    report_profile("decode", state.profile);
}

} // namespace

void tt_enable_profiling() {
    profiling_enabled = true;
}

void run_tt_firmware_inference(TtFirmwareBackend backend, const char *sim_path, const TtModelFiles &model,
                               const Tokenizer &tokenizer, const std::vector<TtPrompt> &prompts, TtMeshConfig mesh,
                               size_t prefill_chunk, size_t jobs) {
    for (const TtPrompt &prompt : prompts) {
        if (prompt.tokens.empty()) {
            throw std::runtime_error("TT firmware inference needs at least one prompt token");
        }
    }
    prefill_chunk = resolve_prefill_chunk(prefill_chunk);
    DeviceWeights weights(model);
    validate_firmware_model(weights, mesh);

    TtFirmwareRuntime runtime;
    open_tt_firmware_runtime(runtime, backend, sim_path, mesh);
    try {
        write_mesh_config_to_l1(runtime.api, mesh);
        DramCursor dram_cursor(mesh);
        preload_weights_to_dram(runtime.api, weights, dram_cursor, mesh);

        const TtPrompt &prompt = prompts[fork_prompts(prompts.size(), jobs)];
        run_firmware_generation(runtime.api, weights, dram_cursor, tokenizer, prompt.formatted, prompt.tokens.data(),
                                prompt.tokens.size(), prompt.generation_limit, mesh, prefill_chunk);
        close_tt_firmware_runtime(runtime);
    } catch (...) {
        abort_tt_firmware_runtime(runtime, mesh);
        throw;
    }
}

namespace {

// serve's engine on the simulator or silicon: the weights loaded once, one context of `context` positions held on the
// device between requests.
class TtServeEngine : public ServeEngine {
  public:
    TtServeEngine(TtFirmwareBackend backend, const char *sim_path, const TtModelFiles &model, TtMeshConfig mesh,
                  size_t context, size_t prefill_chunk)
        : weights_(model), mesh_(mesh), context_(context), prefill_chunk_(resolve_prefill_chunk(prefill_chunk)),
          dram_cursor_(mesh) {
        validate_firmware_model(weights_, mesh_);
        open_tt_firmware_runtime(runtime_, backend, sim_path, mesh_);
        try {
            write_mesh_config_to_l1(runtime_.api, mesh_);
            preload_weights_to_dram(runtime_.api, weights_, dram_cursor_, mesh_);
            start_generation(runtime_.api, weights_, dram_cursor_, state_, context_, mesh_, weights_.layer_count());
        } catch (...) {
            abort_tt_firmware_runtime(runtime_, mesh_);
            throw;
        }
    }
    ~TtServeEngine() override {
        stop_brisc_firmware(runtime_.api, mesh_);
        close_tt_firmware_runtime(runtime_);
    }

    size_t context() const override {
        return context_;
    }
    size_t vocabulary() const override {
        return TT_GPT_OSS_VOCAB;
    }
    size_t prefill_tokens_per_call() const override {
        return prefill_chunk_;
    }
    size_t resume_point(size_t common, size_t held) const override {
        // A sliding-window layer keeps the last window of positions in a ring indexed by position modulo the window,
        // and a position attends to the window - 1 before it. Positions held - window to held - 1 are in the ring, so
        // continuing at p needs p - (window - 1) >= held - window (or nothing overwritten yet).
        constexpr size_t window = TT_GPT_OSS_SLIDING_WINDOW;
        return held <= window || common + 1 >= held ? common : 0;
    }
    const float *prefill(const int32_t *tokens, size_t count, size_t position, bool logits) override {
        check(count, position);
        prefill_tokens(runtime_.api, mesh_, state_, tokens, count, position, weights_.layer_count(), prefill_chunk_,
                       logits);
        return logits ? state_.device_logits : nullptr;
    }
    const float *decode(int32_t token, size_t position) override {
        check(1, position);
        device_token(runtime_.api, mesh_, state_, token, position, weights_.layer_count(), true);
        return state_.device_logits;
    }

  private:
    void check(size_t count, size_t position) const {
        if (count == 0 || position + count > context_) {
            throw std::runtime_error("positions past the context");
        }
    }

    DeviceWeights weights_;
    TtMeshConfig mesh_;
    size_t context_;
    size_t prefill_chunk_;
    TtFirmwareRuntime runtime_;
    DramCursor dram_cursor_;
    SimModelState state_;
};

} // namespace

std::unique_ptr<ServeEngine> make_tt_serve_engine(TtFirmwareBackend backend, const char *sim_path,
                                                  const TtModelFiles &model, TtMeshConfig mesh, size_t context,
                                                  size_t prefill_chunk) {
    return std::make_unique<TtServeEngine>(backend, sim_path, model, mesh, context, prefill_chunk);
}

void run_tt_firmware_proxy_check(TtFirmwareBackend backend, const char *sim_path, const TtModelFiles &model,
                                 const std::vector<TtPrompt> &prompts, size_t layer_limit, TtMeshConfig mesh,
                                 size_t prefill_chunk, size_t jobs) {
    run_firmware_proxy_check(backend, sim_path, model, prompts, layer_limit, mesh, resolve_prefill_chunk(prefill_chunk),
                             jobs);
}

// KL(reference || proxy) of the two logit vectors' softmaxes over the whole vocabulary, in nats.
double logits_kl(const float *reference, const float *proxy, size_t count) {
    const double r_max = *std::max_element(reference, reference + count);
    const double p_max = *std::max_element(proxy, proxy + count);
    double r_sum = 0.0;
    double p_sum = 0.0;
    for (size_t i = 0; i < count; ++i) {
        r_sum += std::exp(double(reference[i]) - r_max);
        p_sum += std::exp(double(proxy[i]) - p_max);
    }
    const double r_log = r_max + std::log(r_sum);
    const double p_log = p_max + std::log(p_sum);
    double kl = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double r = double(reference[i]) - r_log;
        kl += std::exp(r) * (r - (double(proxy[i]) - p_log));
    }
    return std::max(0.0, kl);
}

// The device proxy against the CPU reference (GptOssModel), the one reference: the proxy has the device's arithmetic
// (BF16 and BFP8 tensors, Tensix and SFPU rounding) and the reference the checkpoint's, so they are compared as
// next-token distributions at every prompt token, not bit for bit.
void run_device_proxy_check(const TtModelFiles &model, const int32_t *prompt_tokens, size_t prompt_count,
                            size_t layer_limit) {
    if (prompt_count == 0) {
        throw std::runtime_error("device proxy check needs at least one prompt token");
    }
    DeviceWeights weights(model);
    if (layer_limit == 0 || layer_limit > weights.layer_count()) {
        layer_limit = weights.layer_count();
    }

    SimModelState proxy_state;
    init_sim_state(weights, prompt_count, proxy_state);
    GptOssModel reference(weights.hf(), prompt_count, {}, 1);
    reference.limit_layers(layer_limit);

    double kl_sum = 0.0;
    double kl_max = 0.0;
    size_t kl_max_position = 0;
    double rel_rms_sum = 0.0;
    size_t top_matches = 0;
    const float *reference_logits = nullptr;
    const auto begin = std::chrono::steady_clock::now();
    for (size_t position = 0; position < prompt_count; ++position) {
        const auto token_begin = std::chrono::steady_clock::now();
        proxy_forward_token(proxy_state, prompt_tokens[position], position, layer_limit);
        proxy_finish_logits(proxy_state);
        reference_logits = reference.forward(prompt_tokens[position], position);
        const float *proxy_logits = proxy_state.logits.data();
        const double kl = logits_kl(reference_logits, proxy_logits, TT_GPT_OSS_VOCAB);
        const bool same =
            first_argmax(reference_logits, TT_GPT_OSS_VOCAB) == first_argmax(proxy_logits, TT_GPT_OSS_VOCAB);
        const CompareMetrics metrics = compare_vectors(proxy_logits, reference_logits, TT_GPT_OSS_VOCAB);
        std::printf("device proxy check token %zu/%zu: %.3f s, KL %.3g, top token %s, logit rel RMS %.4g\n",
                    position + 1, prompt_count, seconds_since(token_begin, std::chrono::steady_clock::now()), kl,
                    same ? "same" : "differs", metrics.relative_rms_error);
        kl_sum += kl;
        if (kl > kl_max) {
            kl_max = kl;
            kl_max_position = position;
        }
        rel_rms_sum += metrics.relative_rms_error;
        top_matches += same;
    }
    const auto end = std::chrono::steady_clock::now();

    std::printf("device proxy check complete: %zu tokens, layers %zu/%zu, %.3f s, %.3f s/token\n", prompt_count,
                layer_limit, weights.layer_count(), seconds_since(begin, end),
                seconds_since(begin, end) / double(prompt_count));
    std::printf("against the CPU reference: mean KL %.6g, max %.6g at token %zu; top token same at %zu/%zu; mean "
                "logit rel RMS %.6g\n",
                kl_sum / double(prompt_count), kl_max, kl_max_position + 1, top_matches, prompt_count,
                rel_rms_sum / double(prompt_count));
    std::printf("last token:\n");
    print_logit_diagnostics("device proxy", proxy_state.logits.data(), "CPU", reference_logits, TT_GPT_OSS_VOCAB);
}

void print_generation(const Tokenizer &tokenizer, const std::string &formatted_prompt, size_t prompt_count,
                      size_t generation_limit, int32_t eos, double prefill_seconds, int32_t next,
                      const std::function<int32_t(int32_t, size_t)> &step) {
    std::array<char, 8192> decoded;
    size_t decoded_tokens = 0;
    size_t decode_evaluations = 0;
    double decode_seconds = 0.0;
    std::cout << formatted_prompt << std::flush;
    for (size_t i = 0; i < generation_limit && next != eos; ++i) {
        ++decoded_tokens;
        const size_t decoded_size = tokenizer.decode_to(next, decoded.data(), decoded.size());
        std::fwrite(decoded.data(), 1, decoded_size, stdout);
        std::fflush(stdout);
        if (i + 1 < generation_limit) {
            const auto decode_begin = std::chrono::steady_clock::now();
            next = step(next, prompt_count + i);
            decode_seconds += seconds_since(decode_begin, std::chrono::steady_clock::now());
            ++decode_evaluations;
        }
    }
    std::fputc('\n', stdout);
    std::fflush(stdout);
    std::fprintf(stderr, "prefill: %zu tokens, %.3f s, %.3f t/s\n", prompt_count, prefill_seconds,
                 double(prompt_count) / prefill_seconds);
    std::fprintf(stderr, "generated: %zu tokens\n", decoded_tokens);
    if (decode_evaluations > 0) {
        std::fprintf(stderr, "decode: %zu evals, %.3f s, %.3f t/s\n", decode_evaluations, decode_seconds,
                     double(decode_evaluations) / decode_seconds);
    } else {
        std::fprintf(stderr, "decode: 0 evals, 0.000 s, n/a t/s\n");
    }
}

void run_device_proxy_generation(const TtModelFiles &model, const Tokenizer &tokenizer,
                                 const std::string &formatted_prompt, const int32_t *prompt_tokens, size_t prompt_count,
                                 size_t generation_limit) {
    if (prompt_count == 0) {
        throw std::runtime_error("device proxy needs at least one prompt token");
    }
    DeviceWeights weights(model);
    const size_t layer_count = weights.layer_count();

    const size_t token_capacity = prompt_count + generation_limit;
    SimModelState state;
    init_sim_state(weights, token_capacity, state);

    const auto prefill_begin = std::chrono::steady_clock::now();
    for (size_t position = 0; position < prompt_count; ++position) {
        proxy_forward_token(state, prompt_tokens[position], position, layer_count);
    }
    proxy_finish_logits(state);
    const double prefill_seconds = seconds_since(prefill_begin, std::chrono::steady_clock::now());
    const auto top = [&] { return int32_t(first_argmax(state.logits.data(), state.logits.size())); };
    print_generation(tokenizer, formatted_prompt, prompt_count, generation_limit, weights.eos_token_id(),
                     prefill_seconds, top(), [&](int32_t token, size_t position) {
                         proxy_forward_token(state, token, position, layer_count);
                         proxy_finish_logits(state);
                         return top();
                     });
}
