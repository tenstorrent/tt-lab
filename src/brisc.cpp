// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ckernel_ops.h"
#include "constants.h"
#include "fw.h"
#include "tensix.h"
#include "typestate.h"
#include <bit>
#include <stdint.h>

#include "kernels_sfpu.inc"

// Each image is built for one mapping (rules.py), with its shard and expert counts as constants.
#define MESH_SHARD_COUNT uint32_t(TT_FW_SHARDS)
#define MESH_PEER_COUNT uint32_t(TT_FW_SHARDS < TT_MAX_SHARDS ? TT_FW_SHARDS : TT_MAX_SHARDS)
#define MODEL_EXPERT_COUNT uint32_t(TT_FW_EXPERTS)

// This tile's index among all shards, and among its chip's peers (the same at one chip); a peer's NoC coordinate.
static uint32_t mesh_shard_index() {
    return PHYS_RD32(TT_L1_SHARD_INDEX_ADDR);
}

static uint32_t mesh_peer_index() {
    return PHYS_RD32(TT_L1_PEER_INDEX_ADDR);
}

static uint32_t mesh_peer_coord(uint32_t peer) {
    return PHYS_RD32(TT_L1_SHARD_COORD_ADDR + peer * sizeof(uint32_t));
}

static constexpr uint32_t squares_replay = 0u;
static constexpr uint32_t scale_weight_replay = squares_replay + sfpu_squares_body_instruction_count;
static_assert(scale_weight_replay + sfpu_scale_weight_body_instruction_count <= 32u);

#define NOC_READ_CMD_BUF 0u
#define NOC_WRITE_CMD_BUF 1u
#define NOC_ATOMIC_CMD_BUF 2u
// NoC 1's command buffer for local peer writes (peer_write); NoC 1 reads nothing.
#define NOC1_PEER_CMD_BUF 0u

static_assert(TT_ROPE_COS_L1_ADDR % 64u == 0 && TT_ROPE_SIN_L1_ADDR % 64u == 0,
              "unpacker RoPE table bases must be 64-byte aligned");
// Private residual additions can pack a full trailing group; no peer writes these buffers.
static_assert(TT_MOE_OUT_L1_ADDR + (TT_GPT_OSS_DIM + 63u) * sizeof(float) <= TT_MOE_RESIDUAL_L1_ADDR);
static_assert(TT_MOE_RESIDUAL_L1_ADDR + (TT_GPT_OSS_DIM + 63u) * sizeof(float) <= TT_MOE_PROJECTED_L1_ADDR);
static_assert(TT_MOE_PROJECTED_L1_ADDR + (TT_GPT_OSS_DIM + 63u) * sizeof(float) <= TT_RMS_WEIGHT_L1_ADDR);
static_assert(TT_GPT_OSS_DIM % 64u == 0u && TT_GPT_OSS_QUERY_WIDTH % 64u == 0u);
static_assert(TT_SWIGLU_GATE_L1_ADDR + TT_SWIGLU_EXPERT_BYTES <= TT_SWIGLU_UP_L1_ADDR,
              "SWIGLU gate buffer overlaps up buffer");
static_assert(TT_SWIGLU_UP_L1_ADDR + TT_SWIGLU_EXPERT_BYTES <= TT_SWIGLU_OUT_L1_ADDR,
              "SWIGLU up buffer overlaps output buffer");
static_assert(TT_SWIGLU_OUT_L1_ADDR + TT_SWIGLU_OUTPUT_BYTES <= TT_BFP8_STAGE_L1_ADDR,
              "SWIGLU output buffer overlaps matvec stage");
// SrcB is contiguous BF16; O has the widest input vector.
static_assert(TT_MVMUL_B_L1_ADDR + TT_GPT_OSS_QUERY_WIDTH * sizeof(uint16_t) <= TT_L1_SENTINEL_ADDR,
              "matvec B operand overlaps the L1 control block");
static_assert(TT_MOE_HIDDEN_L1_ADDR + 4u * TT_SWIGLU_OUTPUT_BYTES <= TT_BF16_MVMUL_OUT_L1_ADDR,
              "gathered SwiGLU outputs overlap the matvec output buffer");
static_assert(TT_BFP8_STAGE_L1_ADDR + 3u * TT_BFP8_STRIP_BYTES <= TT_ATTENTION_QUERY_F32_L1_ADDR,
              "matvec stage overlaps attention scratch");
static_assert(TT_BF16_STAGE_L1_ADDR + 3u * TT_GPT_OSS_QUERY_WIDTH * 32u <= TT_ATTENTION_QUERY_F32_L1_ADDR,
              "BF16 matvec stage overlaps attention scratch");
static_assert(TT_ATTENTION_QUERY_F32_L1_ADDR + TT_GPT_OSS_QUERY_WIDTH * sizeof(float) <= TT_ATTENTION_QUERY_L1_ADDR,
              "FP32 query overlaps BF16 query");
static_assert(TT_MOE_DOWN4_L1_ADDR + 4u * TT_MOE_DOWN4_EXPERT_BYTES <= TT_ATTENTION_SINK_L1_ADDR,
              "MOE down4 buffer overlaps attention scratch");

static void cfg(uint32_t reg, uint32_t value) {
    PHYS_WR32(TENSIX_CFG_BASE + reg * sizeof(uint32_t), value);
}

static inline void pack_config(bool read_32b, bool fp32_out, bool l1_accumulate) {
    cfg(18, read_32b ? 1u : 0u);
    cfg(70, fp32_out ? 0x00000001u : 0x00000551u);
    cfg(71, l1_accumulate ? 0x00080000u : 0u);
}

static inline void pack_source_y_stride(uint32_t bytes) {
    // Address units follow the intermediate format, independently of 32-bit Dst reads. X stride stays zero.
    // Kernels leave source Y/carry zero; only packs using nonzero Y need to set this stride.
    cfg(12u, bytes << 16);
}

static inline void math_pack_config(DataFormat src_a, DataFormat src_b, DataFormat pack_intermediate, bool fpu_fp32) {
    // SFPU loads/stores specify their format explicitly; leave the default-format bit clear.
    cfg(1, (uint32_t(src_a) << 17) | (uint32_t(src_b) << 21) | (uint32_t(pack_intermediate) << 25) |
               (uint32_t(fpu_fp32) << 29));
}

static inline void unpack0_config(DataFormat format, uint32_t x_dim, uint32_t y_dim, uint32_t z_dim, bool transpose,
                                  bool unpack_to_dst) {
    cfg(64, (x_dim << 16) | 0x10u | uint32_t(format)); // uncompressed
    cfg(65, (z_dim << 16) | y_dim);
    cfg(72, uint32_t(format) | (uint32_t(transpose) << 8) | (uint32_t(unpack_to_dst) << 11));
    cfg(73, unpack_to_dst ? 0x11u : 0x03u);
    TTI_SETC16(5u, unpack_to_dst ? 0u : 4u); // SRCA_SET_SetOvrdWithAddr
}

static inline void unpack1_descriptor(DataFormat format, uint32_t x_dim) {
    cfg(112, (x_dim << 16) | 0x10u | uint32_t(format)); // uncompressed
}

static inline void unpack0_destination(uint32_t tile_x_dim) {
    cfg(86, (tile_x_dim << 16) | tile_x_dim);
}

struct DramRef {
    uint32_t coord;
    uint32_t addr;
};

// NoC 0's registers, or NoC 1's (`noc` 1): an expert pass's exchange post and the local gathers' northward writes.
static void noc_wr(uint32_t offset, uint32_t value, uint32_t noc = 0u) {
    PHYS_WR32(NOC0_BASE + noc * NOC_INSTANCE_OFFSET + offset, value);
}

static uint32_t noc_rd(uint32_t offset, uint32_t noc = 0u) {
    return PHYS_RD32(NOC0_BASE + noc * NOC_INSTANCE_OFFSET + offset);
}

// This tile's NoC coordinate.
static uint32_t noc_own_coord() {
    return noc_rd(NOC_ID_LOGICAL) & 0xFFFu;
}

static uint32_t noc_cmd_offset(uint32_t cmd_buf, uint32_t reg) {
    return cmd_buf * NOC_CMD_BUF_OFFSET + reg;
}

// Charge elapsed cycles on each tile's BRISC timeline, without draining asynchronous work.
static uint32_t wall_clock() {
    return PHYS_RD32(0xFFB121F0u); // WALL_CLOCK_0, AICLK cycles
}

// Stage cycles for --profile, in a PROFILE=1 build only: elsewhere these compile to nothing.
static void profile_begin() {
    if constexpr (!TT_PROFILE) {
        return;
    }
    for (uint32_t stage = 0; stage < TT_PROFILE_STAGES; ++stage) {
        PHYS_WR32(TT_L1_PROFILE_STAGE_ADDR + stage * sizeof(uint32_t), 0u);
    }
    PHYS_WR32(TT_L1_PROFILE_MARK_ADDR, wall_clock());
}

static void profile_stage(uint32_t stage) {
    if constexpr (!TT_PROFILE) {
        return;
    }
    const uint32_t now = wall_clock();
    const uint32_t slot = TT_L1_PROFILE_STAGE_ADDR + stage * sizeof(uint32_t);
    PHYS_WR32(slot, PHYS_RD32(slot) + (now - PHYS_RD32(TT_L1_PROFILE_MARK_ADDR)));
    PHYS_WR32(TT_L1_PROFILE_MARK_ADDR, now);
}

static void set_dma_reg(uint32_t value) {
    tensix_instruction(TT_OP_SETDMAREG(0, value & 0xFFFF, 0, 0));
    tensix_instruction(TT_OP_SETDMAREG(0, value >> 16, 0, 1));
}

static void wait_tensix(uint32_t wait_mask) {
    // GPR63 is reserved for completion; address construction uses GPR0.
    volatile uint32_t *done = (volatile uint32_t *)(TENSIX_REGFILE_BASE + 63u * sizeof(uint32_t));
    *done = 0u;
    // Consume the readback before issuing SETDMAREG: FENCE alone does not drain a BRISC store.
    while (*done) {
    }
    TTI_STALLWAIT(STALL_THCON, wait_mask);
    TTI_SETDMAREG(0u, 1u, 0u, 126u);
    while (!*done) {
    }
}

// Waits on a counter word in this tile's L1 that one poster (another tile, or another chip's courier) writes through
// the NoC. l1_wait_reached is the usual one: the count reaches `target` or is already past it, so the poster may run
// ahead. l1_wait_equal is for a word whose poster can't move it past `value` before the wait sees it.
// tools/collectives.py models each with the wait of the same name and checks that an exact one can't be missed.
static void l1_wait_reached(uint32_t addr, uint32_t target) {
    while (int32_t(PHYS_RD32(addr) - target) < 0) {
        FENCE();
    }
}

static void l1_wait_equal(uint32_t addr, uint32_t value) {
    while (PHYS_RD32(addr) != value) {
        FENCE();
    }
}

static void noc_wait_cmd_accepted(uint32_t cmd_buf) {
    while (noc_rd(noc_cmd_offset(cmd_buf, NOC_CMD_CTRL))) {
    }
}

// A command still in its command FIFO isn't counted yet, and CMD_CTRL doesn't show it.
static void noc_wait_cmd_fifos_empty(uint32_t noc = 0u) {
    while (noc_rd(NOC_CMD_BUF_AVAIL, noc) != 0x10101010u) { // 16 free entries in each command buffer's FIFO
    }
}

// A trigger into a full command FIFO is dropped.
static void noc_trigger(uint32_t cmd_buf, uint32_t noc = 0u) {
    while (!((noc_rd(NOC_CMD_BUF_AVAIL, noc) >> (8u * cmd_buf)) & 0xFFu)) {
    }
    noc_wr(noc_cmd_offset(cmd_buf, NOC_CMD_CTRL), 1u, noc);
}

static void noc_wait_outstanding_id(uint32_t id, uint32_t noc = 0u) {
    noc_wait_cmd_fifos_empty(noc);
    while (noc_rd(NOC_COUNTER_BASE + (NOC_MST_REQS_OUTSTANDING_ID0 + id) * sizeof(uint32_t), noc) & 0xFFu) {
    }
}

static void noc_wait_outstanding_id0() {
    noc_wait_outstanding_id(noc_id::blocking);
}

// The cross-chip exchanges' posts (exchange_send) go on this transaction ID, which nothing else waits on.
static constexpr uint32_t exchange_payload_id = noc_id::exchange;

static float bf16_to_f32(uint16_t value) {
    return std::bit_cast<float>(uint32_t(value) << 16);
}

static void noc_read_to_l1_async_id(uint32_t id, uint32_t src_coord, uint32_t src_addr, uint32_t dst_addr,
                                    uint32_t size) {
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_LO), src_addr);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_HI), src_coord);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_RET_ADDR_LO), dst_addr);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_PACKET_TAG), id << 10);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_AT_LEN_BE), size);
    noc_trigger(NOC_READ_CMD_BUF);
}

static void noc_read_to_l1_async(uint32_t src_coord, uint32_t src_addr, uint32_t dst_addr, uint32_t size) {
    noc_read_to_l1_async_id(noc_id::blocking, src_coord, src_addr, dst_addr, size);
}

// Completion only; scalar consumers must flush the noncoherent D$ before reading L1.
static void noc_read_to_l1(uint32_t src_coord, uint32_t src_addr, uint32_t dst_addr, uint32_t size) {
    noc_read_to_l1_async(src_coord, src_addr, dst_addr, size);
    noc_wait_outstanding_id0();
}

template<bool Queued = false>
static void noc_write_from_l1_async(uint32_t dst_coord, uint32_t dst_addr, uint32_t src_addr, uint32_t size) {
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_TARG_ADDR_LO), src_addr);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_LO), dst_addr);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_HI), dst_coord);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_AT_LEN_BE), size);
    noc_trigger(NOC_WRITE_CMD_BUF);
    if constexpr (!Queued) {
        noc_wait_cmd_accepted(NOC_WRITE_CMD_BUF);
    }
}

static void noc_write_from_l1(uint32_t dst_coord, uint32_t dst_addr, uint32_t src_addr, uint32_t size) {
    noc_write_from_l1_async(dst_coord, dst_addr, src_addr, size);
    noc_wait_outstanding_id0();
}

// Direct BH DMA addresses work for both pinned host memory and peer BAR mappings.
// Restore MID after command acceptance; subsequent local writes assume it is zero.
// Callers may issue a batch, then wait before reusing its source buffers or signalling completion.
static void noc_write_from_l1_wide_async(uint32_t dst_coord, uint64_t dst_addr, uint32_t src_addr, uint32_t size) {
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_MID), uint32_t(dst_addr >> 32));
    noc_write_from_l1_async(dst_coord, uint32_t(dst_addr), src_addr, size);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_MID), 0u);
}

static int32_t f32_to_i32_rtne(float value) {
    int32_t result;
    __asm__ volatile("fcvt.w.s %0, %1, dyn" : "=r"(result) : "f"(value));
    return result;
}

static inline void set_base_cfg(L1Base base, uint32_t l1_addr) {
    cfg(uint32_t(base), l1_addr / 16u - 1u);
}

static inline void set_base_cfg_pipelined(L1Base base, uint32_t l1_addr) {
    set_dma_reg(l1_addr / 16u - 1u);
    tensix_instruction(TT_OP_WRCFG(0, 0, uint32_t(base)));
}

static void set_pack_output_base_pipelined(uint32_t output_addr) {
    // Finish the previous pack before changing its configuration or reusing Dst.
    // Blocking ThCon holds the following SETDMAREG and all later instructions.
    TTI_STALLWAIT(STALL_THCON, WAIT_PACK);
    set_base_cfg_pipelined(L1Base::Pack, output_addr);
}

// Pack 1..4 consecutive rows within one four-row group, then reset source Y.
static inline void pack_output_rows(uint32_t rows) {
    const uint32_t mask = (1u << rows) - 1u;
    tensix_instruction(pacr({.addr_mod = 2u, .rows = mask, .last = true}));
}

// Pack consecutive four-row groups of Dst to consecutive L1 rows (pack AddrMod1 steps source Y four rows; AddrMod2's
// Last ends the pack and resets it), then (unless `wait` is false) wait for the packer.
static inline void pack_row_groups(uint32_t groups, bool wait = true) {
    for (uint32_t group = 1u; group < groups; ++group) {
        TTI(pacr({.addr_mod = 1u}));
    }
    TTI(pacr({.addr_mod = 2u, .last = true}));
    if (wait) {
        wait_tensix(WAIT_PACK);
    }
}

template<uint32_t reg> static inline void load_bits32_to_lreg(uint32_t value) {
    static_assert(reg < 8u);
    tensix_instruction(TT_OP_SFPLOADI(reg, 8u, value >> 16));
    tensix_instruction(pack_u16(value, TT_OP_SFPLOADI(reg, 10u, 0u) >> 16));
}

template<uint32_t elements> static inline void unpack_bf16_to_srca_bounds() {
    static_assert(elements == 64u || elements == 128u || elements == 256u || elements == 512u);
    TTI_SETADCXX(1u, elements - 1u, 0u);
}

static inline void unpack_bf16_to_srca_block(uint32_t block) {
    static_assert(TT_SWIGLU_TILE_BYTES == 16u * 16u * sizeof(uint16_t));
    tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, block));
    TTI(unpacr({.flip_src = true}));
}

static void swiglu_setup() {
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::BF16, false);
    pack_config(false, false, false);

    unpack0_config(DataFormat::BF16, 16u, 16u, 0u, false, false);
}

static void setup_bf16_unpack0() {
    unpack0_config(DataFormat::BF16, 16u, 16u, 0u, false, false);
    unpack0_destination(16u);
}

// SwiGLU is elementwise over the intermediate dimension, so a shard runs it on its own slice
// with no gather. Boundary groups compute stale values outside the shard's slice;
// the packer writes only the rows owned by this shard, block b's at output_base + b * row_bytes (unless row_bytes is
// 32, the caller sets cfg 14, the packer's destination Y stride, to it).
// Prefill's gate (and up, as far after it) may sit elsewhere in their arrays and hold two rows' values, rows 0..3 of
// each tile the first's and rows 4..7 the second's; with `quarters` 2 the second's output goes 32 bytes after the
// first's (the next slot of a token group).
static void swiglu_blocks(uint32_t output_base, uint32_t first_block, uint32_t block_count,
                          uint32_t gate_base = TT_SWIGLU_GATE_L1_ADDR, uint32_t quarters = 1u,
                          uint32_t row_bytes = 32u) {
    constexpr uint32_t up_z = (TT_SWIGLU_UP_L1_ADDR - TT_SWIGLU_GATE_L1_ADDR) / TT_SWIGLU_TILE_BYTES;
    static_assert((TT_SWIGLU_UP_L1_ADDR - TT_SWIGLU_GATE_L1_ADDR) % TT_SWIGLU_TILE_BYTES == 0u);
    static_assert(up_z + TT_MOE_BLOCKS <= 256u);
    const uint32_t end_block = first_block + block_count;

    swiglu_setup();
    pack_source_y_stride(32u);
    set_base_cfg(L1Base::Unpack0, gate_base);
    unpack_bf16_to_srca_bounds<256u>();
    TTI_SETADC(1u, 1u, 1u, 0u); // both arrays unpack to SrcA row 0
    for (uint32_t group = first_block / 4u; group * 4u < end_block; ++group) {
        const uint32_t group_first = group * 4u;
        const uint32_t owned_first = group_first > first_block ? group_first : first_block;
        const uint32_t owned_end = group_first + 4u < end_block ? group_first + 4u : end_block;
        const uint32_t rows = owned_end - owned_first;

        const uint32_t output = output_base + owned_first * row_bytes;
        set_pack_output_base_pipelined(output);
        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, owned_first - group_first));
        TTI_ZEROACC(1u, 0u, 0u, 0u, 0u); // clear 16 Dst rows
        // Keep gate above up/output in Dst; the exponential needs all eight LRegs.
        unpack_bf16_to_srca_block(group);
        unpack_bf16_to_srca_block(up_z + group);
        TTI_MOVA2D(0u, 0u, 0u, 2u, 16u);
        TTI_CLEARDVALID(1u, 0u);

        TTI_MOVA2D(0u, 0u, 0u, 2u, 0u);
        TTI_CLEARDVALID(1u, 0u);
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        sfpu_swiglu_body<0u>();
        sfpu_swiglu_body<2u>();
        if (quarters > 1u) {
            sfpu_swiglu_body<4u>();
            sfpu_swiglu_body<6u>();
        }
        TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
        for (uint32_t q = 0; q < quarters; ++q) {
            if (q) {
                set_pack_output_base_pipelined(output + 32u);
                tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, 4u + owned_first - group_first));
            }
            if (row_bytes == 32u) {
                pack_output_rows(rows); // contiguous: one PACR
                continue;
            }
            TTI_SETADC(4u, 1u, 1u, 0u); // L1 row 0
            for (uint32_t row = 0; row < rows; ++row) {
                TTI(pacr({.addr_mod = 3u, .rows = 1u, .last = true})); // pack AddrMod3: next Dst row, next L1 row
            }
        }
    }
    TTI_SETADC(1u, 0u, 2u, 0u); // restore source Z before subsequent kernels
    TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 10u);
    wait_tensix(WAIT_PACK);
}

static void moe_reduce_expert(const uint32_t *scale_bits, uint32_t expert, uint32_t block) {
    if (expert + 1u < 4u) {
        unpack_bf16_to_srca_block((expert + 1u) * TT_MOE_BLOCKS + block);
    }
    if (expert != 0u) {
        TTI_STALLWAIT(STALL_MATH, WAIT_SFPU); // MOVA2D overwrites the Dst rows the last expert's SFPU loads read
    }
    TTI_MOVA2D(0u, 0u, 0u, 2u, 0u);
    TTI_CLEARDVALID(1u, 0u);
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    if (expert == 0u) {
        sfpu_moe_reduce_first_body(scale_bits[expert]);
    } else {
        sfpu_moe_reduce_next_body(scale_bits[expert]);
    }
}

// The four experts' down outputs, weighted, added onto the owned blocks of the FP32 residual at `residual` (the
// address of its element 0) by the packer's FP32 L1 accumulation.
static void moe_reduce_blocks(const uint32_t *scale_bits, uint32_t first_block, uint32_t block_count,
                              uint32_t residual) {
    static_assert(TT_MOE_DOWN4_EXPERT_BYTES == TT_MOE_BLOCKS * TT_SWIGLU_TILE_BYTES);
    static_assert(4u * TT_MOE_BLOCKS <= 256u);
    const uint32_t end = first_block + block_count;
    setup_bf16_unpack0();
    set_base_cfg(L1Base::Unpack0, TT_MOE_DOWN4_L1_ADDR);
    unpack_bf16_to_srca_bounds<256u>();
    TTI_SETADC(1u, 1u, 1u, 0u); // all four arrays unpack to SrcA row 0
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::FP32, true);
    pack_config(true, true, true);
    pack_source_y_stride(64u);
    for (uint32_t group = first_block / 4u; group * 4u < end; ++group) {
        const uint32_t first = group * 4u > first_block ? group * 4u : first_block;
        const uint32_t last = group * 4u + 4u < end ? group * 4u + 4u : end;
        const uint32_t rows = last - first;
        set_pack_output_base_pipelined(residual + first * TT_MVMUL_TILE_DIM * sizeof(float));
        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, first - group * 4u));
        TTI_ZEROACC(1u, 0u, 0u, 0u, 0u);
        unpack_bf16_to_srca_block(group); // prime expert 0; the loop unpacks one bank ahead
        for (uint32_t expert = 0; expert < 4u; ++expert) {
            moe_reduce_expert(scale_bits, expert, group);
        }
        sfpu_moe_reduce_store_body();
        TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
        pack_output_rows(rows);
    }
    TTI_SETADC(1u, 0u, 2u, 0u); // restore source Z before subsequent kernels
    wait_tensix(WAIT_PACK);
}

template<DataFormat output> static inline void setup_f32_sfpu() {
    static_assert(output == DataFormat::FP32 || output == DataFormat::BF16);
    math_pack_config(DataFormat::BF16, DataFormat::BF16, output, true);
    pack_config(true, output == DataFormat::FP32, false);

    unpack0_config(DataFormat::FP32, 64u, 1u, 0u, false, true);
    unpack0_destination(64u);
}

static inline void unpack_f32_to_dst_block(uint32_t block, uint32_t dst_row) {
    tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, block));
    tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, dst_row * 4u));
    TTI(unpacr({}));
}

static void add_f32_range(uint32_t dst_addr, uint32_t src_addr, uint32_t elements) {
    // Keep each unpack within the FP32 input address-generator limit.
    static_assert((TT_GPT_OSS_DIM + 63u) / 64u * 4u <= 256u);
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::FP32, true);
    pack_config(true, true, true);
    unpack0_config(DataFormat::FP32, 64u, 1u, 0u, false, true);
    unpack0_destination(64u);
    set_base_cfg(L1Base::Unpack0, src_addr);
    set_base_cfg(L1Base::Pack, dst_addr);
    pack_source_y_stride(64u);
    const uint32_t blocks = (elements + 63u) / 64u;
    // FP32 unpack input addresses are limited to 8192 bytes, including XEnd.
    const uint32_t first_blocks = blocks < 32u ? blocks : 32u;
    tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, first_blocks * 64u - 1u));
    unpack_f32_to_dst_block(0u, 0u);
    if (blocks > 32u) {
        tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, (blocks - 32u) * 64u - 1u));
        unpack_f32_to_dst_block(32u, 128u);
    }
    TTI_STALLWAIT(STALL_PACK, WAIT_UNPACK0);
    for (uint32_t block = 1u; block < blocks; ++block) {
        TTI(pacr({.addr_mod = 1u}));
    }
    // Another tile may already be gathering into the unowned portion of this buffer.
    pack_output_rows(((elements - 1u) % 64u) / 16u + 1u);
    wait_tensix(WAIT_PACK);
    TTI_SETADC(1u, 0u, 2u, 0u); // restore source Z before subsequent kernels
}

static uint32_t residual_first(uint32_t shard, uint32_t shard_count) {
    return tt_residual_block_bound(shard, shard_count) * TT_MVMUL_TILE_DIM;
}

static uint32_t residual_elements(uint32_t shard, uint32_t shard_count) {
    return (tt_residual_block_bound(shard + 1u, shard_count) - tt_residual_block_bound(shard, shard_count)) *
           TT_MVMUL_TILE_DIM;
}

// The shard's owned slice of the residual-length vector at src_base, added into the one at dst_base.
static void add_residual_slice(uint32_t dst_base, uint32_t src_base) {
    const uint32_t offset = residual_first(mesh_shard_index(), MESH_SHARD_COUNT) * sizeof(float);

    add_f32_range(dst_base + offset, src_base + offset, residual_elements(mesh_shard_index(), MESH_SHARD_COUNT));
}

// Run once, before the first command, from the matvec input's L1 (brisc.ld), so it takes no image room.
[[gnu::noinline, gnu::section(".once")]] static void hw_init() {
    cfg(2, 0x00000000u);
    cfg(20, 0x00000000u);
    cfg(24, 0x0000FFFFu);
    cfg(28, 0x00000100u);
    cfg(50, 0x00000100u); // unpack0: add destination counters to the context base
    cfg(56, 0x00100000u);
    cfg(59, 0x00000100u); // unpack1: destination Z stride, in bytes
    cfg(84, 0x00400040u); // unpack0 contexts: compensate for the four-row destination offset
    unpack1_descriptor(DataFormat::BF16, 4u * TT_MVMUL_B_STRIDE_BYTES / sizeof(uint16_t));
    cfg(113, 0x00000008u);
    cfg(120, 0x00000005u);
    cfg(121, 0x00000003u);

    // Firmware-wide SFPU constants: LReg11/12 = +/-7, LReg13/14 = log2(e)/ln(2).
    TTI_SFPLOADI(0u, 0u, 0x40E0u);
    TTI_SFPCONFIG(0u, 11u, 0u);
    TTI_SFPLOADI(0u, 0u, 0xC0E0u);
    TTI_SFPCONFIG(0u, 12u, 0u);
    load_bits32_to_lreg<0u>(0x3FB8AA3Bu);
    TTI_SFPCONFIG(0u, 13u, 0u);
    load_bits32_to_lreg<0u>(0x3F317218u);
    TTI_SFPCONFIG(0u, 14u, 0u);

    const uint32_t my_coord = noc_own_coord();

    noc_wr(0x100u, noc_rd(0x100u) | (1u << 16)); // NIU_CFG_0: enable command FIFOs.
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_MID), 0u);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_RET_ADDR_MID), 0u);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_RET_ADDR_HI), my_coord);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_PACKET_TAG), 0u);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_CTRL), NOC_CTRL_RD_NONPOSTED);

    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_TARG_ADDR_MID), 0u);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_TARG_ADDR_HI), my_coord);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_MID), 0u);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_PACKET_TAG), 0u);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_CTRL), NOC_CTRL_WR_NONPOSTED);

    // NoC 1's write buffer: only an expert pass's exchange post (exchange_send), on transaction ID 6.
    noc_wr(0x100u, noc_rd(0x100u, 1u) | (1u << 16), 1u);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_TARG_ADDR_MID), 0u, 1u);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_TARG_ADDR_HI), noc_rd(NOC_ID_LOGICAL, 1u) & 0xFFFu, 1u);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_PACKET_TAG), exchange_payload_id << 10, 1u);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_CTRL), NOC_CTRL_WR_NONPOSTED, 1u);
    // And its peer buffer (peer_write, on ID 0), used across chips only.
    if (MESH_SHARD_COUNT > MESH_PEER_COUNT) {
        noc_wr(noc_cmd_offset(NOC1_PEER_CMD_BUF, NOC_TARG_ADDR_MID), 0u, 1u);
        noc_wr(noc_cmd_offset(NOC1_PEER_CMD_BUF, NOC_TARG_ADDR_HI), noc_rd(NOC_ID_LOGICAL, 1u) & 0xFFFu, 1u);
        noc_wr(noc_cmd_offset(NOC1_PEER_CMD_BUF, NOC_RET_ADDR_MID), 0u, 1u);
        noc_wr(noc_cmd_offset(NOC1_PEER_CMD_BUF, NOC_PACKET_TAG), 0u, 1u);
        noc_wr(noc_cmd_offset(NOC1_PEER_CMD_BUF, NOC_CTRL), NOC_CTRL_WR_NONPOSTED, 1u);
    }

    noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_TARG_ADDR_MID), 0u);
    noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_RET_ADDR_LO), TT_L1_ATOMIC_RESULT_ADDR);
    noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_RET_ADDR_MID), 0u);
    noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_RET_ADDR_HI), my_coord);
    noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_PACKET_TAG), 0u);
    noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_CTRL), NOC_CTRL_AT_POSTED);
    noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_AT_DATA), 1);
    const uint32_t arrival = TT_L1_ALLGATHER_ARRIVE_ADDR + mesh_peer_index() * sizeof(uint32_t);
    noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_TARG_ADDR_LO), arrival);
    noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_AT_LEN_BE), NOC_AT_INCR_GET | ((arrival >> 2) & 3u));

    noc_wr(NOC_COUNTER_CLEAR, 0xFFFFu);

    TTI_ZEROSRC(0u, 0u, 1u, 3u);     // zero all banks of SrcA and SrcB
    TTI_ZEROACC(3u, 0u, 0u, 0u, 0u); // set zero flags for all Dst rows
    set_addr_mod<0u, AddrMod{}>();
    set_addr_mod<1u, AddrMod{.dst_incr = 4u}>();
    set_addr_mod<2u, AddrMod{.srca_incr = 16u, .srcb_incr = 1u}>();
    set_addr_mod<3u, AddrMod{.srca_incr = 16u, .srcb_incr = 8u}>();
    set_addr_mod<4u, AddrMod{.srca_clear = true, .srcb_clear = true, .fidelity_incr = 1u}>();
    set_addr_mod<5u, AddrMod{.srca_incr = 16u}>();
    set_addr_mod<6u, AddrMod{.srca_clear = true, .srcb_clear = true, .dst_incr = 8u, .fidelity_clear = true}>();
    set_addr_mod<7u, AddrMod{.srca_clear = true, .srcb_clear = true, .fidelity_clear = true}>();
    set_pack_addr_mod<0u, PackAddrMod{}>();
    set_pack_addr_mod<1u, PackAddrMod{.ysrc_incr = 4u}>();
    set_pack_addr_mod<2u, PackAddrMod{.ysrc_clear = true}>();
    set_pack_addr_mod<3u, PackAddrMod{.ysrc_incr = 1u, .ydst_incr = 1u}>();
    TTI_SETADCXX(2u, 63u, 0u);       // all unpack1 operations use X bounds 0..63
    TTI_SETADCXX(4u, 15u, 0u);       // all packs use X bounds 0..15

    // Resident replay bodies; record without executing or touching LRegs/Dst.
    TTI_REPLAY(squares_replay, sfpu_squares_body_instruction_count, 0u, 1u);
    sfpu_squares_body();
    TTI_REPLAY(scale_weight_replay, sfpu_scale_weight_body_instruction_count, 0u, 1u);
    sfpu_scale_weight_body();
}

static void mvmul_bfp8_setup() {
    math_pack_config(DataFormat::BFP8, DataFormat::BF16, DataFormat::BF16, true);
    pack_config(true, false, true);

    unpack0_config(DataFormat::BFP8, 16u, 16u, 180u, true, false);
    unpack0_destination(16u);
}

template<DataFormat output> static inline void mvmul_bf16_setup(bool l1_accumulate) {
    static_assert(output == DataFormat::FP32 || output == DataFormat::BF16);
    math_pack_config(DataFormat::BF16, DataFormat::BF16, output, true);
    pack_config(true, output == DataFormat::FP32, l1_accumulate);

    unpack0_config(DataFormat::BF16, 16u, 16u, 180u, false, false);
    unpack0_destination(16u);
}

// `bytes` from `offset` bytes into `weight` (a weight strip, or a run of KV cache blocks) to L1 at `stage`, read
// under NOC ID `id` in commands of at most TT_NOC_MAX_BULK_BYTES.
[[gnu::always_inline]] static inline void mvmul_read_strip(DramRef weight, uint32_t offset, uint32_t bytes,
                                                           uint32_t stage, uint32_t id) {
    for (uint32_t done = 0; done < bytes; done += TT_NOC_MAX_BULK_BYTES) {
        const uint32_t remaining = bytes - done;
        const uint32_t count = remaining < TT_NOC_MAX_BULK_BYTES ? remaining : TT_NOC_MAX_BULK_BYTES;
        noc_read_to_l1_async_id(id, weight.coord, weight.addr + offset + done, stage + done, count);
    }
}

static void mvmul_unpack64() {
    TTI(unpacr({.flip_src = true}));
    // UNPACR's source-Z increment is only two bits.
    TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
    TTI(unpacr({.unpacker = 1u, .ch0_y = 1u, .flip_src = true}));
}

[[gnu::always_inline]] static inline void mvmul_math64(DataFormat weights) {
    // SrcA rows 0/16/32/48 and SrcB rows 0/1/2/3. Dst bases 0/8 have disjoint replicas.
    TTI_MVMUL(0u, 1u, 2u, 0u);
    TTI_MVMUL(0u, 1u, 2u, 8u);
    TTI_MVMUL(0u, 1u, 2u, 0u);
    if (weights == DataFormat::BFP8) {
        TTI_MVMUL(3u, 1u, 7u, 8u);
    } else {
        TTI_MVMUL(0u, 1u, 4u, 8u); // rewind A/B and advance to the low SrcA fidelity phase
        TTI_MVMUL(0u, 1u, 2u, 0u);
        TTI_MVMUL(0u, 1u, 2u, 8u);
        TTI_MVMUL(0u, 1u, 2u, 0u);
        TTI_MVMUL(3u, 1u, 7u, 8u);
    }
}

static void mvmul_setup_counters(uint32_t b_base) {
    set_base_cfg(L1Base::Unpack1, b_base);
    TTI_SETADCXX(1u, 1023u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
}

static void mvmul_reset_state() {
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 10u); // reset Y on both unpackers and packer, preserving X bounds
    TTI_SETADCZW(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
}

static void mvmul_block(DataFormat weights, uint32_t stage, uint32_t output, uint32_t k_tiles) {
    set_base_cfg(L1Base::Pack, output);
    set_base_cfg(L1Base::Unpack0, stage);
    TTI_ZEROACC(1u, 0u, 0u, 0u, 0u);
    TTI_ZEROACC(1u, 0u, 0u, 0u, 1u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);

    mvmul_unpack64();
    for (uint32_t k = 4u; k < k_tiles; k += 4u) {
        mvmul_unpack64();
        mvmul_math64(weights);
    }
    mvmul_math64(weights);

    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    sfpu_mvmul_fold_body();
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    TTI(pacr({.rows = 1u, .last = true}));
    // Complete consumption before the host RISC reuses a staging buffer or changes configuration.
    wait_tensix(WAIT_PACK);
}

// Weight strips read ahead of their matvec, during the matvec before it: up to two, the first in staging buffer
// `buffer` and the second in the buffer after it, under NOC IDs 2 and 3 so that waits on IDs 0 and 1 in between
// don't wait for them. A bias read issued with ID 2 before them completes with the first.
struct StripsAhead {
    uint32_t buffer;
    uint32_t count;
};

// The next matvec's weight (same format and width), for mvmul_blocks_dram to start reading into its staging buffers
// as they come free after its own last strip read.
struct NextStrips {
    DramRef weight;
    uint32_t blocks;
};

static StripsAhead mvmul_blocks_dram(DataFormat weights, DramRef weight, uint32_t output_base, uint32_t columns,
                                     uint32_t first_block, uint32_t block_count, uint32_t b_base,
                                     uint32_t output_block_bytes, StripsAhead ahead, const NextStrips *next) {
    const uint32_t bytes = weights == DataFormat::BFP8 ? TT_BFP8_STRIP_BYTES : columns * 32u;
    const uint32_t stage_base = weights == DataFormat::BFP8 ? TT_BFP8_STAGE_L1_ADDR : TT_BF16_STAGE_L1_ADDR;
    uint32_t buffer = ahead.buffer;
    StripsAhead after = {0u, 0u};
    mvmul_setup_counters(b_base);
    // Two strips can be outstanding; the third buffer belongs exclusively to compute.
    for (uint32_t block = ahead.count; block < 2u && block < block_count; ++block) {
        const uint32_t slot = buffer + block < 3u ? buffer + block : buffer + block - 3u;
        mvmul_read_strip(weight, block * bytes, bytes, stage_base + slot * bytes, noc_id::blocking + block);
    }
    for (uint32_t block = 0; block < block_count; ++block) {
        const uint32_t id = noc_id::blocking + (block & 1u);
        // First ID 0 also completes the bias prefetch (and ID 2 a bias read ahead with the strips).
        if (block < ahead.count) {
            noc_wait_outstanding_id(noc_id::ahead + block);
        }
        if (block >= ahead.count || block == 0u) {
            noc_wait_outstanding_id(block < ahead.count ? noc_id::blocking : id);
        }
        uint32_t spare = buffer + 2u;
        if (spare >= 3u) {
            spare -= 3u;
        }
        if (block + 2u < block_count) {
            mvmul_read_strip(weight, (block + 2u) * bytes, bytes, stage_base + spare * bytes, id);
        } else if (next && after.count < next->blocks && after.count < 2u) {
            if (!after.count) {
                after.buffer = spare;
            }
            mvmul_read_strip(next->weight, after.count * bytes, bytes, stage_base + spare * bytes,
                             noc_id::ahead + after.count);
            ++after.count;
        }
        const uint32_t row = first_block + block;
        const uint32_t output = weights == DataFormat::BFP8
                                    ? output_base + (row / 4u) * TT_SWIGLU_TILE_BYTES + (row & 3u) * 32u
                                    : output_base + block * output_block_bytes;
        mvmul_block(weights, stage_base + buffer * bytes, output, columns / TT_MVMUL_TILE_DIM);
        if (++buffer == 3u) {
            buffer = 0u;
        }
    }
    mvmul_reset_state();
    return after;
}

// A BFP8 matvec's bias, into the output tiles its packer accumulates onto (four contiguous blocks a tile, tiles
// tile_bytes apart).
static void mvmul_bfp8_bias_read(DramRef bias, uint32_t output_base, uint32_t first_block, uint32_t block_count,
                                 uint32_t id, uint32_t tile_bytes = TT_SWIGLU_TILE_BYTES) {
    const uint32_t end_block = first_block + block_count;
    for (uint32_t block = first_block; block < end_block;) {
        const uint32_t tile_end = (block / 4u + 1u) * 4u;
        const uint32_t run_end = tile_end < end_block ? tile_end : end_block;
        const uint32_t output = output_base + (block / 4u) * tile_bytes + (block & 3u) * 32u;
        noc_read_to_l1_async_id(id, bias.coord, bias.addr + block * 32u, output, (run_end - block) * 32u);
        block = run_end;
    }
}

// A BF16 matvec's first strips (columns wide), read into staging buffers 0 and 1 while the tile waits on something
// that doesn't use DRAM (a norm's gathers, attention's output gather).
static StripsAhead mvmul_bf16_read_ahead(const NextStrips &next, uint32_t columns) {
    StripsAhead ahead = {0u, 0u};
    for (; ahead.count < 2u && ahead.count < next.blocks; ++ahead.count) {
        mvmul_read_strip(next.weight, ahead.count * columns * 32u, columns * 32u,
                         TT_BF16_STAGE_L1_ADDR + ahead.count * columns * 32u, noc_id::ahead + ahead.count);
    }
    return ahead;
}

// The LM head: BF16 weights, FP32 outputs (the logits go to the host as FP32).
static StripsAhead mvmul_bf16_fp32_dram(DramRef weight, uint32_t columns, uint32_t row_blocks, StripsAhead ahead,
                                        const NextStrips *next) {
    mvmul_bf16_setup<DataFormat::FP32>(false);
    return mvmul_blocks_dram(DataFormat::BF16, weight, TT_BF16_MVMUL_OUT_L1_ADDR, columns, 0u, row_blocks,
                             TT_MVMUL_B_L1_ADDR, TT_MVMUL_TILE_DIM * sizeof(float), ahead, next);
}

template<DataFormat output> static uint32_t mvmul_bf16_bias_bytes(uint32_t row_blocks) {
    static_assert(output == DataFormat::FP32 || output == DataFormat::BF16);
    return row_blocks * TT_MVMUL_TILE_DIM * (output == DataFormat::FP32 ? sizeof(float) : sizeof(uint16_t));
}

// With strips read ahead, the caller read the bias before them, under ID 2.
template<DataFormat output>
static StripsAhead mvmul_bf16_bias_dram(DramRef weight, DramRef bias, uint32_t columns, uint32_t row_blocks,
                                        uint32_t output_base, uint32_t b_base, StripsAhead ahead = {0u, 0u},
                                        const NextStrips *next = nullptr) {
    mvmul_bf16_setup<output>(true);
    if (!ahead.count) {
        // The first weight chunk waits on ID 0, also completing this bias read before packing.
        noc_read_to_l1_async(bias.coord, bias.addr, output_base, mvmul_bf16_bias_bytes<output>(row_blocks));
    }
    return mvmul_blocks_dram(DataFormat::BF16, weight, output_base, columns, 0u, row_blocks, b_base,
                             TT_MVMUL_TILE_DIM * (output == DataFormat::FP32 ? sizeof(float) : sizeof(uint16_t)), ahead,
                             next);
}

template<DataFormat output>
static void mvmul_bf16_bias_read_ahead(DramRef bias, uint32_t row_blocks, uint32_t output_base) {
    noc_read_to_l1_async_id(noc_id::ahead, bias.coord, bias.addr, output_base,
                            mvmul_bf16_bias_bytes<output>(row_blocks));
}

// Token groups: one weight strip against up to TT_MVMUL_ROWS_MAX tokens' inputs, eight a group. A group's inputs
// are BF16 rows interleaved by token: row k of slot s at k * TT_MVMUL_GROUP_ROW_BYTES + s * 32, so that four K rows
// of all eight tokens unpack into one SrcB bank and each MVMUL multiplies eight tokens at once (the single-row
// kernels above multiply one, broadcast). Group g is at input_base + g * columns * TT_MVMUL_GROUP_ROW_BYTES / 16;
// token t writes where the single-row kernels would, from output_base[t]. Each token's products, their order and
// the replica fold are the single-row kernel's, so its outputs are bit-identical to running it alone. A slot past
// `count` holds stale values, which only its own (never packed) outputs read.
struct MvmulGroups {
    uint32_t count;
    uint32_t input_base;
    const uint32_t *output_base;
    uint32_t bfp8_tile_bytes; // BFP8 weights: four output blocks a tile this far apart (128: contiguous)
};

// The bytes between consecutive tokens' outputs when they are evenly spaced (and fit the packer's destination Y
// stride), else 0. A token's output is then packed one L1 row on from the one before, with no base change between.
static uint32_t mvmul_groups_output_stride(const MvmulGroups &tokens) {
    const uint32_t stride = tokens.count > 1u ? tokens.output_base[1] - tokens.output_base[0] : 16u;
    if (stride == 0u || stride >= 0x10000u || stride % 16u != 0u) {
        return 0u;
    }
    for (uint32_t token = 2; token < tokens.count; ++token) {
        if (tokens.output_base[token] - tokens.output_base[token - 1u] != stride) {
            return 0u;
        }
    }
    return stride;
}

static uint32_t mvmul_group_dst(uint32_t token) {
    return (token / 8u) * 16u + token % 8u;
}

static void mvmul_groups_setup(uint32_t input_base, uint32_t columns, uint32_t pack_row_bytes) {
    // An unpack takes four K rows of a group.
    constexpr uint32_t unpack_datums = 4u * 8u * TT_MVMUL_TILE_DIM;
    set_base_cfg(L1Base::Unpack1, input_base);
    unpack1_descriptor(DataFormat::BF16, unpack_datums);
    cfg(113, columns / 64u); // unpack1 Y steps an unpack's K rows of a group (64 values), Z one group
    pack_source_y_stride(pack_row_bytes);
    TTI_SETADCXX(1u, 1023u, 0u);
    TTI_SETADCXX(2u, unpack_datums - 1u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
}

static void mvmul_groups_restore() {
    mvmul_reset_state();
    TTI_SETADCXX(2u, 63u, 0u);
    wait_tensix(WAIT_PACK);
    unpack1_descriptor(DataFormat::BF16, 4u * TT_MVMUL_B_STRIDE_BYTES / sizeof(uint16_t));
    cfg(113, 0x00000008u);
}

static void mvmul_groups_unpack_weights() {
    TTI(unpacr({.flip_src = true}));
    TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
}

// Every group's four K rows into one SrcB bank (group 1 at rows 32-63: mvmul_groups_dram's destination Z stride),
// then the bank to the Matrix Unit; Y steps to the next four K rows and both Zs back to group 0.
static void mvmul_groups_unpack_tokens(uint32_t groups) {
    if (groups == 2u) {
        TTI(unpacr({.unpacker = 1u, .ch0_z = 1u, .ch1_z = 1u}));
        TTI(unpacr({.unpacker = 1u, .ch0_y = 1u, .flip_src = true}));
        TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 5u);
    } else {
        TTI(unpacr({.unpacker = 1u, .ch0_y = 1u, .flip_src = true}));
        TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 1u);
    }
}

// One group, two K steps' four K rows into one SrcB bank (the first to rows 0-31, the second to rows 32-63:
// mvmul_groups_dram's destination Z stride), then the bank to the Matrix Unit.
static void mvmul_groups_unpack_token_pair() {
    TTI(unpacr({.unpacker = 1u, .ch0_y = 1u, .ch1_z = 1u}));
    TTI(unpacr({.unpacker = 1u, .ch0_y = 1u, .flip_src = true}));
    TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 5u);
}

// Three or four groups, pair `pair` (groups 2 * pair and the next) into one SrcB bank as mvmul_groups_unpack_tokens
// puts two, one bank a pair: the source Z steps a group; after the first pair the destination Z goes back to the bank's
// first half, and after the second, Y to the next four K rows and both Zs back to group 0.
template<uint32_t pair, bool both> [[gnu::always_inline]] static inline void mvmul_groups_unpack_pair() {
    if constexpr (both) {
        TTI(unpacr({.unpacker = 1u, .ch0_z = 1u, .ch1_z = 1u}));
    }
    if constexpr (pair == 1u) {
        TTI(unpacr({.unpacker = 1u, .ch0_y = 1u, .flip_src = true}));
        TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 5u);
    } else {
        TTI(unpacr({.unpacker = 1u, .ch0_z = 1u, .flip_src = true}));
        TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 4u);
    }
}

// One group: SrcA rows 0/16/32/48 against SrcB rows 0/8/16/24 (the group's four K rows), Dst replicas as above in
// rows 0-15.
static void mvmul_groups_math64(DataFormat weights) {
    for (uint32_t phase = weights == DataFormat::BF16 ? 2u : 1u; phase--;) {
        TTI_MVMUL(0u, 0u, 3u, 0u);
        TTI_MVMUL(0u, 0u, 3u, 8u);
        TTI_MVMUL(0u, 0u, 3u, 0u);
        if (phase) {
            TTI_MVMUL(0u, 0u, 4u, 8u); // rewind A/B, low SrcA fidelity phase
        }
    }
    TTI_MVMUL(3u, 0u, 7u, 8u);
}

// The first of two K steps from one SrcB bank (BFP8): as mvmul_groups_math64, but its last MVMUL hands over only
// SrcA and steps SrcB on to the second step's rows (AddrMod 5, borrowed for the kernel: SrcA cleared, SrcB +8).
static void mvmul_groups_math64_first() {
    TTI_MVMUL(0u, 0u, 3u, 0u);
    TTI_MVMUL(0u, 0u, 3u, 8u);
    TTI_MVMUL(0u, 0u, 3u, 0u);
    TTI_MVMUL(1u, 0u, 5u, 8u);
}

// Two groups from one SrcB bank, their MVMULs interleaved over four Dst row sets: group 0's (Dst 0/8) step SrcB on
// to group 1's same K row (AddrMod 0, borrowed for the kernel: SrcB +32), group 1's (Dst 16/24) to the next SrcA rows
// and group 0's next K row (AddrMod 5: SrcA +16, SrcB +40, wrapping). Each Dst row gets one group's products in the
// same order.
static void mvmul_groups_math_pair(DataFormat weights) {
    for (uint32_t phase = weights == DataFormat::BF16 ? 2u : 1u; phase--;) {
        TTI_MVMUL(0u, 0u, 0u, 0u);
        TTI_MVMUL(0u, 0u, 5u, 16u);
        TTI_MVMUL(0u, 0u, 0u, 8u);
        TTI_MVMUL(0u, 0u, 5u, 24u);
        TTI_MVMUL(0u, 0u, 0u, 0u);
        TTI_MVMUL(0u, 0u, 5u, 16u);
        TTI_MVMUL(0u, 0u, 0u, 8u);
        if (phase) {
            TTI_MVMUL(0u, 0u, 4u, 24u); // rewind A/B, low SrcA fidelity phase
        }
    }
    TTI_MVMUL(3u, 0u, 7u, 24u);
}

// Three or four groups, pair `pair`'s MVMULs as mvmul_groups_math_pair's (or a lone second pair group's as
// mvmul_groups_math64's) into its own four Dst row sets from row 32 * pair; the second pair releases SrcA as well as
// its SrcB bank.
template<uint32_t pair, bool both>
[[gnu::always_inline]] static inline void mvmul_groups_math_pairs(DataFormat weights) {
    constexpr uint32_t dst = 32u * pair;
    constexpr uint32_t last = both ? dst + 24u : dst + 8u;
    for (uint32_t phase = weights == DataFormat::BF16 ? 2u : 1u; phase--;) {
        if constexpr (both) {
            TTI_MVMUL(0u, 0u, 0u, dst);
            TTI_MVMUL(0u, 0u, 5u, dst + 16u);
            TTI_MVMUL(0u, 0u, 0u, dst + 8u);
            TTI_MVMUL(0u, 0u, 5u, dst + 24u);
            TTI_MVMUL(0u, 0u, 0u, dst);
            TTI_MVMUL(0u, 0u, 5u, dst + 16u);
            TTI_MVMUL(0u, 0u, 0u, dst + 8u);
        } else {
            TTI_MVMUL(0u, 0u, 3u, dst);
            TTI_MVMUL(0u, 0u, 3u, dst + 8u);
            TTI_MVMUL(0u, 0u, 3u, dst);
        }
        if (phase) {
            TTI_MVMUL(0u, 0u, 4u, last); // rewind A/B, next fidelity phase
        }
    }
    TTI_MVMUL(pair == 1u ? 3u : 2u, 0u, 7u, last);
}

// Three or four groups: the second pair's unpack goes ahead of the first pair's MVMULs (one SrcB bank each), the
// next K step's weights (the other SrcA bank) and first pair ahead of the second pair's.
template<bool four> static void mvmul_groups_pairs(DataFormat weights, uint32_t k_tiles) {
    mvmul_groups_unpack_weights();
    mvmul_groups_unpack_pair<0u, true>();
    for (uint32_t k = 0; k < k_tiles; k += 4u) {
        mvmul_groups_unpack_pair<1u, four>();
        mvmul_groups_math_pairs<0u, true>(weights);
        if (k + 4u < k_tiles) {
            mvmul_groups_unpack_weights();
            mvmul_groups_unpack_pair<0u, true>();
        }
        mvmul_groups_math_pairs<1u, four>(weights);
    }
}

[[gnu::noinline]] static void mvmul_groups_block(DataFormat weights, uint32_t stage, uint32_t k_tiles,
                                                 const MvmulGroups &tokens, uint32_t output_offset, bool strided,
                                                 bool step_pairs) {
    const uint32_t groups = (tokens.count + 7u) / 8u;
    set_base_cfg(L1Base::Unpack0, stage);
    for (uint32_t block = 0; block < 2u * groups; ++block) {
        tensix_instruction(TT_OP_ZEROACC(1u, 0u, 0u, 0u, block));
    }
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 5u);

    if (step_pairs) {
        // The first K step alone in a SrcB bank, then two a bank with their tokens unpacked two steps ahead: a bank
        // changes hands every other step, so the token unpacks run back to back instead of each waiting for the
        // MVMULs of the step before to release its bank.
        mvmul_groups_unpack_weights();
        mvmul_groups_unpack_tokens(1u);
        mvmul_groups_unpack_token_pair();
        mvmul_groups_unpack_weights();
        mvmul_groups_math64(weights);
        for (uint32_t k = 4u; k + 8u < k_tiles; k += 8u) {
            mvmul_groups_unpack_weights();
            mvmul_groups_unpack_token_pair();
            mvmul_groups_math64_first();
            mvmul_groups_unpack_weights();
            mvmul_groups_math64(weights);
        }
        mvmul_groups_unpack_weights();
        mvmul_groups_math64_first();
        mvmul_groups_math64(weights);
    } else if (groups == 4u) {
        mvmul_groups_pairs<true>(weights, k_tiles);
    } else if (groups == 3u) {
        mvmul_groups_pairs<false>(weights, k_tiles);
    } else {
        mvmul_groups_unpack_weights();
        mvmul_groups_unpack_tokens(groups);
        for (uint32_t k = 0; k < k_tiles; k += 4u) {
            if (k + 4u < k_tiles) {
                mvmul_groups_unpack_weights();
                mvmul_groups_unpack_tokens(groups);
            }
            if (groups == 2u) {
                mvmul_groups_math_pair(weights);
            } else {
                mvmul_groups_math64(weights);
            }
        }
    }

    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    for (uint32_t token = 0; token < tokens.count; token += 4u) {
        sfpu_mvmul_fold_rows_body(mvmul_group_dst(token));
    }
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    if (strided) {
        // One base for the block; pack AddrMod3 steps to the next Dst row and the next token's L1 row.
        set_pack_output_base_pipelined(tokens.output_base[0] + output_offset);
        TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 10u);
        for (uint32_t token = 0; token < tokens.count; ++token) {
            if (token && token % 8u == 0u) {
                tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, mvmul_group_dst(token))); // the next group's rows
            }
            TTI(pacr({.addr_mod = 3u, .rows = 1u, .last = true}));
        }
        TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 10u);
    } else {
        for (uint32_t token = 0; token < tokens.count; ++token) {
            set_pack_output_base_pipelined(tokens.output_base[token] + output_offset);
            tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, mvmul_group_dst(token)));
            pack_output_rows(1u);
        }
    }
    // Complete consumption before the host RISC reuses a staging buffer or changes configuration.
    wait_tensix(WAIT_PACK);
}

// Strip chains (prefill expert passes on three or more tiles of a shard's group): with strip_chain
// set, mvmul_groups_dram's BFP8 strips come from the tile before in the chain (TT_L1_CHAIN_UP_ADDR; the shard reads
// them from DRAM) and, unless strip_chain_last, go on to the tile after (TT_L1_CHAIN_DOWN_ADDR). Each link counts
// the strips it carried (strip_chain_up here, strip_chain_down at the tile before): its strip n goes into the
// receiver's buffer n % 3. A strip is sent on once the tile after has consumed the strip three before
// (TT_L1_CHAIN_CONSUMED_ADDR); its arrival count (TT_L1_CHAIN_ARRIVED_ADDR there) follows once the write is acked
// (NOC ID 0; the shard's chained strip reads use IDs 2 and 3, so these waits don't wait for them), after this tile's
// own use of it.
static bool strip_chain;
static bool strip_chain_last;
static uint32_t strip_chain_up;
static uint32_t strip_chain_down;

// A word to the next or previous tile of the chain, from its own source word, once this tile's writes are acked.
static void strip_chain_signal(uint32_t coord, uint32_t addr, uint32_t src, uint32_t value) {
    noc_wait_outstanding_id0();
    PHYS_WR32(src, value);
    while (PHYS_RD32(src) != value) {
    }
    noc_write_from_l1_async(coord, addr, src, sizeof(uint32_t));
}

static void mvmul_groups_dram(DataFormat weights, DramRef weight, uint32_t columns, uint32_t first_block,
                              uint32_t block_count, const MvmulGroups &tokens, uint32_t output_block_bytes) {
    const uint32_t bytes = weights == DataFormat::BFP8 ? TT_BFP8_STRIP_BYTES : columns * 32u;
    const uint32_t stage_base = weights == DataFormat::BFP8 ? TT_BFP8_STAGE_L1_ADDR : TT_BF16_STAGE_L1_ADDR;
    const bool chain = weights == DataFormat::BFP8 && strip_chain;
    const uint32_t up = chain ? PHYS_RD32(TT_L1_CHAIN_UP_ADDR) : 0u;
    const uint32_t down = chain && !strip_chain_last ? PHYS_RD32(TT_L1_CHAIN_DOWN_ADDR) : 0u;
    const uint32_t first_up = strip_chain_up;
    const uint32_t first_down = strip_chain_down;
    uint32_t buffer = up ? first_up % 3u : 0u;
    const uint32_t stride = mvmul_groups_output_stride(tokens);
    // One group of BFP8 weights at an odd number of K steps over one: two steps a SrcB bank (mvmul_groups_block).
    const uint32_t k_tiles = columns / TT_MVMUL_TILE_DIM;
    const bool step_pairs = weights == DataFormat::BFP8 && tokens.count <= 8u && k_tiles % 8u == 4u && k_tiles > 4u;
    mvmul_groups_setup(tokens.input_base, columns, output_block_bytes);
    cfg(14, stride << 16); // packer destination Y stride
    if (tokens.count > 8u) {
        cfg(59, 0x00000400u); // unpack1 destination Z stride: 32 rows, the second group's half of the bank
        set_addr_mod<0u, AddrMod{.srcb_incr = 32u}>();
        set_addr_mod<5u, AddrMod{.srca_incr = 16u, .srcb_incr = 40u}>();
    } else if (step_pairs) {
        cfg(59, 0x00000400u); // unpack1 destination Z stride: 32 rows, the second K step's half of the bank
        set_addr_mod<5u, AddrMod{.srca_clear = true, .srcb_incr = 8u, .fidelity_clear = true}>();
    }
    // A chain's shard reads its strips under NOC IDs 2 and 3, so the chain's waits for its writes (ID 0) don't wait
    // for them; the bias reads (ID 0) are waited for before the first strip, as ID 0's first wait does otherwise.
    const uint32_t read_ids = down ? noc_id::ahead : noc_id::blocking;
    for (uint32_t block = 0; !up && block < 2u && block < block_count; ++block) {
        const uint32_t slot = buffer + block < 3u ? buffer + block : buffer + block - 3u;
        mvmul_read_strip(weight, block * bytes, bytes, stage_base + slot * bytes, read_ids + block);
    }
    for (uint32_t block = 0; block < block_count; ++block) {
        const uint32_t id = read_ids + (block & 1u);
        const uint32_t strip = first_up + block;
        const uint32_t sent = first_down + block;
        if (up) {
            l1_wait_reached(TT_L1_CHAIN_ARRIVED_ADDR, strip + 1u);
        } else {
            noc_wait_outstanding_id(id);
        }
        if (chain && block == 0u) {
            noc_wait_outstanding_id0();
        }
        uint32_t spare = buffer + 2u;
        if (spare >= 3u) {
            spare -= 3u;
        }
        if (down) {
            l1_wait_reached(TT_L1_CHAIN_CONSUMED_ADDR, sent - 2u);
            const uint32_t src = stage_base + buffer * bytes;
            const uint32_t dst = stage_base + sent % 3u * bytes;
            for (uint32_t done = 0; done < bytes; done += TT_NOC_MAX_BULK_BYTES) {
                noc_write_from_l1_async(down, dst + done, src + done,
                                        bytes - done < TT_NOC_MAX_BULK_BYTES ? bytes - done : TT_NOC_MAX_BULK_BYTES);
            }
        }
        if (!up && block + 2u < block_count) {
            mvmul_read_strip(weight, (block + 2u) * bytes, bytes, stage_base + spare * bytes, id);
        }
        const uint32_t row = first_block + block;
        const uint32_t output = weights == DataFormat::BFP8 ? (row / 4u) * tokens.bfp8_tile_bytes + (row & 3u) * 32u
                                                            : block * output_block_bytes;
        mvmul_groups_block(weights, stage_base + buffer * bytes, k_tiles, tokens, output, stride != 0u, step_pairs);
        if (down) {
            strip_chain_signal(down, TT_L1_CHAIN_ARRIVED_ADDR, TT_L1_CHAIN_ARRIVED_SRC_ADDR, sent + 1u);
        }
        if (up) {
            strip_chain_signal(up, TT_L1_CHAIN_CONSUMED_ADDR, TT_L1_CHAIN_CONSUMED_SRC_ADDR, strip + 1u);
        }
        if (++buffer == 3u) {
            buffer = 0u;
        }
    }
    if (up) {
        strip_chain_up = first_up + block_count;
    }
    if (down) {
        strip_chain_down = first_down + block_count;
    }
    mvmul_groups_restore();
    cfg(14, 0u);
    if (tokens.count > 8u) {
        cfg(59, 0x00000100u);
        set_addr_mod<0u, AddrMod{}>();
        set_addr_mod<5u, AddrMod{.srca_incr = 16u}>();
    } else if (step_pairs) {
        cfg(59, 0x00000100u);
        set_addr_mod<5u, AddrMod{.srca_incr = 16u}>();
    }
}

// Puts a BF16 vector of `rows` 16-value rows (at most 256) into slot `slot` of a token group (layout above), through
// Dst: an unpack of the whole vector, then one pack per row, each starting a new L1 row.
static void group_store_slot(uint32_t src, uint32_t rows, uint32_t group_base, uint32_t slot) {
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::BF16, false);
    pack_config(false, false, false);
    unpack0_config(DataFormat::BF16, 64u, 1u, 0u, false, true);
    unpack0_destination(64u);
    set_base_cfg(L1Base::Unpack0, src);
    set_base_cfg(L1Base::Pack, group_base + slot * 32u);
    pack_source_y_stride(32u);
    cfg(14, TT_MVMUL_GROUP_ROW_BYTES << 16); // packer destination Y stride: one group row
    tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, rows * TT_MVMUL_TILE_DIM - 1u));
    TTI_SETADC(1u, 0u, 2u, 0u);
    TTI_SETADC(1u, 1u, 1u, 0u);
    TTI(unpacr({}));
    TTI_STALLWAIT(STALL_PACK, WAIT_UNPACK0);
    for (uint32_t row = 0; row < rows; ++row) {
        TTI(pacr({.addr_mod = 3u, .rows = 1u, .last = true})); // pack AddrMod3: next Dst row, next L1 row
    }
    TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 10u);
    wait_tensix(WAIT_PACK);
    cfg(14, 0u);
    unpack0_destination(16u); // as the matvecs leave it, which SwiGLU's unpacks rely on
    TTI_SETADCXX(1u, 63u, 0u);
}

// Rows first...first + count - 1 of `slots` BF16 vectors (src[s]) into slots 0... of a token group (layout above), the
// pack continuing at its current L1 row: each vector into Dst in 8-row chunks, slot s of chunk c at Dst row c * 64 +
// (s / 4) * 32 + (s % 4) * 8, then per group row two PACRs that each read that row of four slots, their read
// interfaces 8 Dst rows apart.
static void group_gather_rows(const uint32_t *src, uint32_t slots, uint32_t first, uint32_t count) {
    constexpr uint32_t chunk_rows = 64u;
    const uint32_t chunks = (count + 7u) / 8u;
    TTI_STALLWAIT(STALL_UNPACK, WAIT_PACK); // the previous rows' packs have read Dst
    for (uint32_t s = 0; s < slots; ++s) {
        // Each vector from its own base (the source ADCs count 256-byte units in 8 bits), once the previous one's
        // unpacks are done with it.
        TTI_STALLWAIT(STALL_THCON, WAIT_UNPACK0);
        set_base_cfg_pipelined(L1Base::Unpack0, src[s] + first * 32u);
        TTI_SETADC(1u, 0u, 1u, 0u);
        tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, 2u * ((s / 4u) * 32u + (s % 4u) * 8u)));
        TTI_SETADC(1u, 1u, 2u, 0u);
        for (uint32_t c = 0; c < chunks; ++c) {
            TTI(unpacr({.ch0_y = 1u, .ch1_z = 1u})); // source Y +1 chunk, destination Z +1
        }
    }
    TTI_STALLWAIT(STALL_PACK, WAIT_UNPACK0);
    for (uint32_t c = 0; c < chunks; ++c) {
        const uint32_t n = count - c * 8u < 8u ? count - c * 8u : 8u;
        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, c * chunk_rows));
        for (uint32_t j = 0; j < n; ++j) {
            // The row's first four slots, then (Dst rows 32 on) its last four, one group row.
            TTI(pacr({.strided = true, .rows = 15u}));
            tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, c * chunk_rows + 32u + j));
            TTI(pacr({.addr_mod = 3u, .strided = true, .rows = 15u, .last = true}));
            tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, c * chunk_rows + j + 1u));
        }
    }
}

// Puts `slots` (2 or more) BF16 vectors of `columns` values (TT_GPT_OSS_DIM by default), src[s], into slots 0... of a
// token group at group_base, all at once (group_gather_rows), up to 96 rows at a time (Dst holds 768 rows of them). A
// slot past `slots` gets stale Dst rows, which only its own (unused) outputs read.
static void group_store_gather(const uint32_t *src, uint32_t slots, uint32_t group_base,
                               uint32_t columns = TT_GPT_OSS_DIM) {
    const uint32_t rows = columns / TT_MVMUL_TILE_DIM;
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::BF16, false);
    pack_config(false, false, false);
    unpack0_config(DataFormat::BF16, 128u, 1u, 0u, false, true);
    unpack0_destination(128u);
    set_base_cfg(L1Base::Pack, group_base);
    pack_source_y_stride(32u);
    cfg(14, TT_MVMUL_GROUP_ROW_BYTES << 16); // packer destination Y stride: one group row
    cfg(57, 64u * 32u);                      // unpack0 destination Z stride: one chunk of Dst rows
    TTI_SETADCXX(1u, 127u, 0u);
    TTI_SETADC(4u, 1u, 1u, 0u);
    for (uint32_t first = 0; first < rows; first += 96u) {
        group_gather_rows(src, slots, first, rows - first < 96u ? rows - first : 96u);
    }
    TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 10u);
    TTI_SETADC(1u, 0u, 1u, 0u);
    TTI_SETADC(1u, 1u, 2u, 0u);
    TTI_SETADC(1u, 1u, 1u, 0u);
    wait_tensix(WAIT_PACK);
    cfg(14, 0u);
    cfg(57, 0u);
    unpack0_destination(16u); // as the matvecs leave it, which SwiGLU's unpacks rely on
    TTI_SETADCXX(1u, 63u, 0u);
}

static inline void unpack_f32_to_dst_blocks(uint32_t first_block, uint32_t blocks, uint32_t dst_row) {
    // Each unpack stays within the 8 KiB FP32 input X range.
    const uint32_t first_blocks = blocks < 32u ? blocks : 32u;
    tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, first_blocks * 64u - 1u));
    unpack_f32_to_dst_block(first_block, dst_row);
    if (blocks > 32u) {
        tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, (blocks - 32u) * 64u - 1u));
        unpack_f32_to_dst_block(first_block + 32u, dst_row + 128u);
    }
}

static void sfpu_sum_of_squares(uint32_t input_addr, uint32_t elements) {
    static_assert(TT_RMS_PARTIALS == 64u);
    static_assert((TT_GPT_OSS_DIM + 63u) / 64u <= 64u);
    setup_f32_sfpu<DataFormat::FP32>();
    set_base_cfg(L1Base::Unpack0, input_addr);
    set_base_cfg(L1Base::Pack, TT_RMS_PARTIAL_L1_ADDR);
    const uint32_t whole_blocks = elements / TT_RMS_PARTIALS;
    const uint32_t tail = elements % TT_RMS_PARTIALS;
    unpack_f32_to_dst_blocks(0u, (elements + 63u) / 64u, 0u);
    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
    sfpu_squares_zero_body();
    for (uint32_t block = 0; block < whole_blocks; ++block) {
        TTI_REPLAY(squares_replay, sfpu_squares_body_instruction_count, 0u, 0u);
    }
    if (tail) {
        // LReg15 is the even-column element index; both columns share this even-sized tail.
        tensix_instruction(TT_OP_SFPIADD((-tail) & 0xfffu, 15u, 6u, 5u));
        sfpu_squares_tail_body();
    }
    sfpu_squares_reduce_body();
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    TTI(pacr({.last = true}));
    wait_tensix(WAIT_PACK);
    TTI_SETADCXX(1u, 63u, 0u);
    TTI_SETADC(1u, 0u, 2u, 0u);
}

static void sfpu_scale_to_bf16(uint32_t input_addr, uint32_t weight_addr, uint32_t output_base, uint32_t scale_bits,
                               uint32_t elements) {
    static_assert((TT_RMS_WEIGHT_L1_ADDR - TT_MOE_RESIDUAL_L1_ADDR) % (64u * sizeof(float)) == 0u);
    static_assert((TT_RMS_WEIGHT_L1_ADDR - TT_MOE_OUT_L1_ADDR) % (64u * sizeof(float)) == 0u);
    static_assert(TT_MOE_OUT_L1_ADDR <= TT_MOE_RESIDUAL_L1_ADDR);
    static_assert((TT_RMS_WEIGHT_L1_ADDR - TT_MOE_OUT_L1_ADDR) / (64u * sizeof(float)) + (TT_GPT_OSS_DIM + 63u) / 64u <=
                  256u);
    static_assert((TT_GPT_OSS_DIM + 63u) / 64u <= 64u);            // each array fits in half of FP32 Dst
    static_assert(TT_DIM_ROW_BLOCKS / TT_MAX_GLOBAL_SHARDS >= 4u); // every shard owns at least 64 values
    const uint32_t weight_z = (weight_addr - input_addr) / (64u * sizeof(float));
    const uint32_t blocks = (elements + 63u) / 64u;
    setup_f32_sfpu<DataFormat::BF16>();
    set_base_cfg(L1Base::Unpack0, input_addr);
    set_base_cfg(L1Base::Pack, output_base);
    unpack_f32_to_dst_blocks(0u, blocks, 0u);
    unpack_f32_to_dst_blocks(weight_z, blocks, 256u);
    sfpu_scale_weight_setup(scale_bits);
    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
    for (uint32_t block = 0u; block < blocks; ++block) {
        TTI_REPLAY(scale_weight_replay, sfpu_scale_weight_body_instruction_count, 0u, 0u);
    }
    pack_source_y_stride(32u);
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    for (uint32_t block = 1u; block < blocks; ++block) {
        TTI(pacr({.addr_mod = 1u}));
    }
    pack_output_rows(((elements - 1u) % 64u) / 16u + 1u);
    wait_tensix(WAIT_PACK);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    TTI_SETADCXX(1u, 63u, 0u);
    TTI_SETADC(1u, 0u, 2u, 0u);
}

static float exp_approx(float x) {
    const float inv_ln2 = 1.4426950408889634f;
    const float ln2 = 0.6931471805599453f;

    if (x <= -20.0f) {
        return 0.0f;
    }
    if (x >= 0.0f) {
        x = 0.0f;
    }

    int n = f32_to_i32_rtne(x * inv_ln2);
    const float r = x - float(n) * ln2;
    const float r2 = r * r;
    const float r3 = r2 * r;
    const float r4 = r2 * r2;
    const float r5 = r4 * r;

    if (n < -126) {
        return 0.0f;
    }

    const uint32_t scale_bits = uint32_t(n + 127) << 23;
    const float scale = std::bit_cast<float>(scale_bits);
    return scale * (1.0f + r + 0.5f * r2 + 0.1666666716f * r3 + 0.0416666679f * r4 + 0.0083333338f * r5);
}

static float recip_approx(float x) {
    float y = std::bit_cast<float>(0x7EF311C3u - std::bit_cast<uint32_t>(x));

    y = y * (2.0f - x * y);
    y = y * (2.0f - x * y);
    y = y * (2.0f - x * y);
    return y;
}

static float rsqrt_approx(float x) {
    float y = std::bit_cast<float>(0x5F3759DFu - (std::bit_cast<uint32_t>(x) >> 1u));

    for (uint32_t i = 0; i < 3u; ++i) {
        const float half_x = -0.5f * x;
        const float yy = y * y;
        const float correction = __builtin_fmaf(half_x, yy, 1.5f);

        y = y * correction;
    }
    return y;
}

// Each sender always increments its own arrival slot on the destination tile.
// Batches contain at most seven commands, below the 16-entry FIFO capacity.
static_assert(TT_MAX_SHARDS - 1u <= 16u);
static void allgather_arrive(uint32_t dst_coord) {
    noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_TARG_ADDR_HI), dst_coord);
    noc_trigger(NOC_ATOMIC_CMD_BUF);
}

static void allgather_wait(uint32_t first, uint32_t count) {
    noc_wait_cmd_accepted(NOC_ATOMIC_CMD_BUF);
    const uint32_t self = mesh_peer_index();

    // Track senders separately: an early next arrival cannot stand in for a late peer.
    // Targets advance independently of observed arrivals and persist across tokens.
    for (uint32_t i = first; i < first + count; ++i) {
        if (i != self) {
            const uint32_t at = TT_L1_ALLGATHER_TARGET_ADDR + i * sizeof(uint32_t);
            const uint32_t target = PHYS_RD32(at) + 1u;

            PHYS_WR32(at, target);
            l1_wait_reached(TT_L1_ALLGATHER_ARRIVE_ADDR + i * sizeof(uint32_t), target);
        }
    }
}

// A write to a local peer, the shorter way round its column: NoC 0 runs south (wrapping at 12 rows), NoC 1 north (its
// command buffer NOC1_PEER_CMD_BUF, ID 0), for a gather among all of them (`all`) during a prefill command across chips
// (peer_north); peer_writes_wait covers both. Decode, one chip and the K/V groups' sends keep NoC 0: none gained on
// silicon (decode lost ~1%, the K/V sends ~0.8% of a prefill token).
static bool peer_north;

[[gnu::noinline]] static bool peer_write_north(uint32_t coord, uint32_t addr, uint32_t size) {
    int32_t dy = int32_t(coord >> 6) - int32_t((noc_rd(NOC_ID_LOGICAL) & 0xFFFu) >> 6);
    if (dy < 0) {
        dy += 12;
    }
    if (dy <= 6) {
        return false;
    }
    noc_wr(noc_cmd_offset(NOC1_PEER_CMD_BUF, NOC_TARG_ADDR_LO), addr, 1u);
    noc_wr(noc_cmd_offset(NOC1_PEER_CMD_BUF, NOC_RET_ADDR_LO), addr, 1u);
    noc_wr(noc_cmd_offset(NOC1_PEER_CMD_BUF, NOC_RET_ADDR_HI), coord, 1u);
    noc_wr(noc_cmd_offset(NOC1_PEER_CMD_BUF, NOC_AT_LEN_BE), size, 1u);
    noc_trigger(NOC1_PEER_CMD_BUF, 1u);
    return true;
}

static void peer_write(uint32_t coord, uint32_t addr, uint32_t size, bool all) {
    if (MESH_SHARD_COUNT == MESH_PEER_COUNT || !peer_north || !all || !peer_write_north(coord, addr, size)) {
        noc_write_from_l1_async<true>(coord, addr, addr, size);
    }
}

[[gnu::noinline]] static void peer_writes_wait_north() {
    while (noc_rd(noc_cmd_offset(NOC1_PEER_CMD_BUF, NOC_CMD_CTRL), 1u) ||
           (noc_rd(NOC_CMD_BUF_AVAIL, 1u) & 0xFFu) != 0x10u) {
    }
    while (noc_rd(NOC_COUNTER_BASE + (NOC_MST_REQS_OUTSTANDING_ID0 + noc_id::blocking) * sizeof(uint32_t), 1u) &
           0xFFu) {
    }
}

static void peer_writes_wait() {
    noc_wait_cmd_accepted(NOC_WRITE_CMD_BUF);
    noc_wait_outstanding_id0();
    if (MESH_SHARD_COUNT > MESH_PEER_COUNT && peer_north) {
        peer_writes_wait_north();
    }
}

// A range to the other peers first...first + count - 1, without waiting; peer_writes_wait covers it.
static void allgather_group_send(uint32_t base, uint32_t offset, uint32_t bytes, uint32_t first, uint32_t count) {
    const uint32_t self = mesh_peer_index();
    for (uint32_t peer = first; peer < first + count; ++peer) {
        for (uint32_t done = 0; done < bytes && peer != self; done += TT_NOC_MAX_BULK_BYTES) {
            const uint32_t at = base + offset + done;
            const uint32_t rest = bytes - done;

            peer_write(mesh_peer_coord(peer), at, rest < TT_NOC_MAX_BULK_BYTES ? rest : TT_NOC_MAX_BULK_BYTES,
                       count == MESH_PEER_COUNT);
        }
    }
}

// This shard's range (if any) to peers first...first + count - 1, then a barrier among them: every local peer, or
// the four shards of a shared KV head. Out of line, as its wrappers below are, to keep the image small.
[[gnu::noinline]] static void allgather_group_range(uint32_t base, uint32_t offset, uint32_t bytes, uint32_t first,
                                                    uint32_t count) {
    if (bytes) {
        allgather_group_send(base, offset, bytes, first, count);
        peer_writes_wait();
    }
    const uint32_t self = mesh_peer_index();
    for (uint32_t peer = first; peer < first + count; ++peer) {
        if (peer != self) {
            allgather_arrive(mesh_peer_coord(peer));
        }
    }
    allgather_wait(first, count);
}

[[gnu::noinline]] static void allgather_barrier() {
    allgather_group_range(0u, 0u, 0u, 0u, MESH_PEER_COUNT);
}

[[gnu::noinline]] static void allgather_range(uint32_t base, uint32_t offset, uint32_t bytes) {
    allgather_group_range(base, offset, bytes, 0u, MESH_PEER_COUNT);
}

// The pieces go to local peers 0...targets - 1 (all by default); the barrier is among all of them.
static void allgather_strided(uint32_t base, uint32_t stride, uint32_t pieces, const uint32_t *offset,
                              const uint32_t *bytes, uint32_t targets = MESH_PEER_COUNT) {
    const uint32_t self = mesh_peer_index();

    for (uint32_t i = 0u; i < targets; ++i) {
        if (i != self) {
            const uint32_t coord = mesh_peer_coord(i);

            for (uint32_t piece = 0; piece < pieces; ++piece) {
                const uint32_t at = base + piece * stride + offset[piece];

                peer_write(coord, at, bytes[piece], targets == MESH_PEER_COUNT);
            }
        }
    }
    peer_writes_wait();
    allgather_barrier();
}

// All local peers enter after gathering this chip's contribution. Each courier owns one
// incoming staging buffer. Ready releases that buffer, not the live computation buffer.
// Each chip's pieces * bytes must fit TT_PCIE_STAGE_BYTES; spans must be disjoint and
// identically described by every peer on a chip. All chips use the same stride and pieces, staged one after another.
// With `owners`, an incoming piece p goes to local peer p % 8 only (at base + p / 8 * stride), not to every peer.
// Peer BAR windows must use Default mode: the read-back fences payload completion before notification.
// An exchange in two halves, with other work between that touches neither the exchange nor the pieces' bytes: a
// courier posts the chip's pieces and their span (NOC ID 6, which nothing else waits on) and doesn't wait for them;
// exchange_finish publishes them once they've drained, waits for the other chip's, fans them out and ends with the
// barrier.
// Prefill's expert passes use their own stage (`stage`), and send each piece to its owner tile on every peer
// (ExchangeOwners) instead of the peer. Their posts go on NoC 1 (`noc`), queued: the PCIe tile takes a post only as
// fast as its link drains, so on NoC 0 the next pass's writes would wait behind it.
struct ExchangeOwners {
    uint32_t column[TT_PREFILL_PASS_GROUPS_MAX]; // the piece's owner tile's column on every peer (0: the peer itself)
    uint32_t base[TT_PREFILL_PASS_GROUPS_MAX];   // where the piece goes there
};

// The span's top byte says which exchange it is: an expert pass's expert (exchange_tag, set by its caller), 0 for any
// other, 0xFF for one that sends nothing. Every chip must run the same exchanges in the same order; a courier whose
// own exchange differs from the span it receives (a chip that routed differently, or one an exchange ahead) stops
// with a 0xBAD sentinel instead of fanning out another exchange's pieces.
static uint32_t exchange_tag;
static_assert(MODEL_EXPERT_COUNT < 0xFFu);

// NoC 1's queued write of the post (its write buffer holds the tag and the source coordinate).
static void exchange_post_noc1(uint32_t dst_coord, uint64_t dst_addr, uint32_t src_addr, uint32_t size) {
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_TARG_ADDR_LO), src_addr, 1u);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_LO), uint32_t(dst_addr), 1u);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_MID), uint32_t(dst_addr >> 32), 1u);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_HI), dst_coord, 1u);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_AT_LEN_BE), size, 1u);
    noc_trigger(NOC_WRITE_CMD_BUF, 1u);
}

static void exchange_send(uint32_t base, uint32_t offset, uint32_t bytes, uint32_t stride, uint32_t pieces,
                          uint32_t stage = TT_PCIE_STAGE_ADDR, uint32_t noc = 0u) {
    const uint32_t chips = MESH_SHARD_COUNT / MESH_PEER_COUNT;
    if (chips == 1u) {
        return;
    }
    auto &state = *(volatile TtPcieExchange *)TT_PCIE_EXCHANGE_ADDR;
    const uint32_t seq = state.sequence + 1u;
    state.sequence = seq;
    if (mesh_peer_index() + 1u < chips) {
        const uint64_t send = (uint64_t(state.send_hi) << 32) | state.send_lo;
        l1_wait_reached(TT_PCIE_EXCHANGE_ADDR + offsetof(TtPcieExchange, ready), seq - 1u);
        const uint32_t tag = bytes ? exchange_tag : 0xFFu;
        state.tag = tag;
        state.out_offset = offset;
        state.out_bytes = tag << 24 | bytes;
        FENCE_L1();
        const uint64_t span = send + TT_PCIE_EXCHANGE_ADDR + offsetof(TtPcieExchange, in_offset);
        const uint32_t out = TT_PCIE_EXCHANGE_ADDR + offsetof(TtPcieExchange, out_offset);
        if (noc) {
            for (uint32_t piece = 0; bytes && piece < pieces; ++piece) {
                exchange_post_noc1(state.coord, send + stage + piece * bytes, base + piece * stride + offset, bytes);
            }
            exchange_post_noc1(state.coord, span, out, 8u);
            return;
        }
        noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_PACKET_TAG), exchange_payload_id << 10);
        for (uint32_t piece = 0; bytes && piece < pieces; ++piece) {
            noc_write_from_l1_wide_async(state.coord, send + stage + piece * bytes, base + piece * stride + offset,
                                         bytes);
        }
        noc_write_from_l1_wide_async(state.coord, span, out, 8u);
        noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_PACKET_TAG), 0u);
    }
}

static void exchange_finish(uint32_t base, uint32_t stride, uint32_t pieces, bool owners = false,
                            uint32_t stage = TT_PCIE_STAGE_ADDR, const ExchangeOwners *tiles = nullptr,
                            uint32_t noc = 0u) {
    const uint32_t peers = MESH_PEER_COUNT;
    const uint32_t chips = MESH_SHARD_COUNT / peers;
    if (chips == 1u) {
        return;
    }
    auto &state = *(volatile TtPcieExchange *)TT_PCIE_EXCHANGE_ADDR;
    const uint32_t seq = state.sequence;
    const bool courier = mesh_peer_index() + 1u < chips;
    if (courier) {
        const uint64_t send = (uint64_t(state.send_hi) << 32) | state.send_lo;
        // Drain payload and span before publishing the sequence to the same PCIe peer.
        noc_wait_outstanding_id(exchange_payload_id, noc);
        const uint64_t fence = send + TT_PCIE_EXCHANGE_ADDR + offsetof(TtPcieExchange, in_offset);
        noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_MID), uint32_t(fence >> 32));
        noc_read_to_l1(state.coord, uint32_t(fence), TT_PCIE_EXCHANGE_ADDR + offsetof(TtPcieExchange, out_offset),
                       sizeof(uint32_t));
        noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_MID), 0u);
        state.out_sequence = seq;
        FENCE_L1();
        noc_write_from_l1_wide_async(state.coord, send + TT_PCIE_EXCHANGE_ADDR + offsetof(TtPcieExchange, in_sequence),
                                     TT_PCIE_EXCHANGE_ADDR + offsetof(TtPcieExchange, out_sequence), 4u);
        l1_wait_reached(TT_PCIE_EXCHANGE_ADDR + offsetof(TtPcieExchange, in_sequence), seq);
        FENCE();
        const uint32_t in_offset = state.in_offset;
        const uint32_t in_bytes = state.in_bytes & 0xFFFFFFu;
        if (state.in_bytes >> 24 != state.tag) {
            PHYS_WR32(TT_L1_SENTINEL_ADDR, 0xBADE0000u | (state.in_bytes >> 24) << 8 | state.tag);
            for (;;) {
            }
        }
        if (in_bytes) {
            for (uint32_t peer = 0; peer < peers; ++peer) {
                const uint32_t coord = mesh_peer_coord(peer);
                for (uint32_t piece = 0; piece < pieces; ++piece) {
                    if (tiles) {
                        const uint32_t column = tiles->column[piece];
                        noc_write_from_l1_async(column ? (coord & ~63u) | column : coord,
                                                tiles->base[piece] + in_offset, stage + piece * in_bytes, in_bytes);
                    } else if (!owners || piece % peers == peer) {
                        noc_write_from_l1_async(coord, base + (owners ? piece / peers : piece) * stride + in_offset,
                                                stage + piece * in_bytes, in_bytes);
                    }
                }
            }
        }
        noc_wait_outstanding_id0();
        const uint64_t source = (uint64_t(state.source_hi) << 32) | state.source_lo;
        state.out_ready = seq;
        FENCE_L1();
        noc_write_from_l1_wide_async(state.coord, source + TT_PCIE_EXCHANGE_ADDR + offsetof(TtPcieExchange, ready),
                                     TT_PCIE_EXCHANGE_ADDR + offsetof(TtPcieExchange, out_ready), 4u);
    }
    // All remote contributions are visible before any peer leaves. Ready delivery overlaps
    // this barrier, but its source word must be drained before the next exchange can reuse it.
    allgather_barrier();
    if (courier) {
        noc_wait_outstanding_id0();
    }
}

static void exchange_across_chips(uint32_t base, uint32_t offset, uint32_t bytes, uint32_t stride, uint32_t pieces) {
    exchange_send(base, offset, bytes, stride, pieces);
    exchange_finish(base, stride, pieces);
}

// Back-to-back norms (prefill's) alternate scalar_addr between two arrays: a peer can be one norm ahead, not two.
// `next`, a BF16 matvec over the normalized vector, gets its first strips read during the norm's gathers.
// `gathered`: across chips, the caller has gathered the input already.
// Its buffers by role: decode's are fixed (attention_norm_regions and the others above), prefill's per row
// (prefill_norm_*). The input is an earlier stage's result.
struct NormInput {};
struct NormWeight {};
struct NormScalars {};
struct NormOutput {};

// Decode's fixed buffers, stage by stage: each list holds the buffers live together during its stage (one whose bytes
// a stage reads, writes or keeps for a later one), so a list may not hold two buffers that share L1 at different
// times. Sizes are this image's (MESH_SHARD_COUNT). Through a whole token: the layer descriptors, the residual (with
// the trailing group a residual addition packs), the position's RoPE tables and the PCIe stage peers' exchanges arrive
// in.
static constexpr l1::Region layer_descs = {TT_LAYER_DESC_L1_ADDR, (TT_GPT_OSS_MAX_LAYERS * TT_LAYER_DESC_BYTES), 16u};
static constexpr l1::Region residual = {TT_MOE_RESIDUAL_L1_ADDR, (TT_GPT_OSS_DIM + 63u) * sizeof(float), 16u};
static constexpr l1::Region rope_tables = {TT_ROPE_COS_L1_ADDR, TT_PREFILL_ROPE_BYTES, 64u};
static constexpr l1::Region pcie_stage = {TT_PCIE_STAGE_ADDR, TT_PCIE_STAGE_BYTES + sizeof(TtPcieExchange), 16u};
// A norm's own: the weights, the scalars (two sets), the BF16 output (the next matvec's input) and the SFPU partials.
static constexpr l1::Region norm_weight = {TT_RMS_WEIGHT_L1_ADDR, TT_GPT_OSS_DIM * sizeof(float), 16u};
static constexpr l1::Region norm_scalars = {TT_RMS_SCALAR_L1_ADDR, 2u * TT_MAX_SHARDS * sizeof(float), 16u};
static constexpr l1::Region norm_output = {TT_MVMUL_B_L1_ADDR, TT_GPT_OSS_DIM * sizeof(uint16_t), 16u};
static constexpr l1::Region norm_partials = {TT_RMS_PARTIAL_L1_ADDR, TT_RMS_PARTIALS * sizeof(float), 16u};
// A BF16 matvec's strips in flight: `columns` wide, up to three.
constexpr l1::Region bf16_strips(uint32_t columns, uint32_t strips) {
    return {TT_BF16_STAGE_L1_ADDR, strips * columns * 32u, 16u};
}
static constexpr uint32_t decode_q_bytes = TT_QUERY_ROW_BLOCKS / MESH_SHARD_COUNT * TT_MVMUL_TILE_DIM * sizeof(float);
static constexpr uint32_t decode_group_query_bytes = TT_GPT_OSS_QUERY_GROUP * TT_GPT_OSS_HEAD_SIZE * sizeof(uint16_t);
// With a spread cache (32 shards), each part's eight rows' save, two halves a quarter; otherwise none.
static constexpr uint32_t decode_save_bytes =
    MESH_SHARD_COUNT > TT_GPT_OSS_KV_HEADS ? 2u * (TT_KV_MAX_PIECES * TT_ATTENTION_PARTIAL_BYTES) : 0u;

// The token's embedding row (BF16), widened into the residual.
static constexpr l1::Region embedding_regions[] = {
    layer_descs, residual, rope_tables, pcie_stage, {TT_RMS_WEIGHT_L1_ADDR, TT_GPT_OSS_DIM * sizeof(uint16_t), 16u},
};
// The attention norm, with Q's, K's and V's biases and Q's first two strips read meanwhile.
static constexpr l1::Region attention_norm_regions[] = {
    layer_descs,
    residual,
    rope_tables,
    pcie_stage,
    norm_weight,
    norm_scalars,
    norm_output,
    norm_partials,
    {TT_ATTENTION_QUERY_F32_L1_ADDR, decode_q_bytes, 16u},
    {TT_ATTENTION_KEY_F32_L1_ADDR, TT_GPT_OSS_HEAD_SIZE * sizeof(float), 16u},
    {TT_ATTENTION_VALUE_L1_ADDR, TT_GPT_OSS_HEAD_SIZE * sizeof(uint16_t), 16u},
    bf16_strips(TT_GPT_OSS_DIM, 2u),
};
// Q, K and V (FP32 Q and K, BF16 V; with a spread cache the KV head group's pieces gathered), roped into the BF16
// query and key.
static constexpr l1::Region attention_inputs_regions[] = {
    layer_descs,
    residual,
    rope_tables,
    pcie_stage,
    norm_output,
    bf16_strips(TT_GPT_OSS_DIM, 3u),
    {TT_ATTENTION_QUERY_F32_L1_ADDR, decode_q_bytes, 16u},
    {TT_ATTENTION_QUERY_L1_ADDR, decode_group_query_bytes, 16u},
    {TT_ATTENTION_KEY_F32_L1_ADDR, TT_GPT_OSS_HEAD_SIZE * sizeof(float), 16u},
    {TT_ATTENTION_KEY_L1_ADDR, TT_GPT_OSS_HEAD_SIZE * sizeof(uint16_t), 16u},
    {TT_ATTENTION_VALUE_L1_ADDR, TT_GPT_OSS_HEAD_SIZE * sizeof(uint16_t), 16u},
};
// An attention pass's own (decode's and prefill's): the sinks, a chunk's keys and values, the scores' packed blocks,
// their softmax weights, the scores and the statistics pattern.
static constexpr l1::Region attention_sinks = {TT_ATTENTION_SINK_L1_ADDR, TT_GPT_OSS_QUERY_HEADS * sizeof(uint16_t),
                                               16u};
static constexpr l1::Region key_chunk = {TT_ATTENTION_KEY_CHUNK_L1_ADDR,
                                         (TT_ATTENTION_SCORE_CHUNK_TOKENS * TT_ATTENTION_CACHE_ROW_BYTES), 16u};
static constexpr l1::Region value_chunk = {TT_ATTENTION_VALUE_CHUNK_L1_ADDR,
                                           (TT_ATTENTION_SCORE_CHUNK_TOKENS * TT_ATTENTION_CACHE_ROW_BYTES), 16u};
static constexpr l1::Region attention_dot = {TT_ATTENTION_DOT_L1_ADDR,
                                             TT_GPT_OSS_QUERY_GROUP * TT_ATTENTION_BLOCK_TOKENS * sizeof(float), 16u};
static constexpr l1::Region attention_p = {
    TT_ATTENTION_P_L1_ADDR, TT_ATTENTION_SCORE_CHUNK_TOKENS * TT_GPT_OSS_QUERY_GROUP * sizeof(uint16_t), 16u};
static constexpr l1::Region attention_scores = {
    TT_ATTENTION_SCORE_L1_ADDR, TT_ATTENTION_SCORE_CHUNK_TOKENS * TT_GPT_OSS_QUERY_GROUP * sizeof(float), 16u};
static constexpr l1::Region attention_stats = {TT_ATTENTION_STATS_L1_ADDR,
                                               TT_ATTENTION_ROWS_MAX * TT_ATTENTION_BLOCK_TOKENS * sizeof(float), 16u};
// A token's attention pass: its query faces, the sinks, a chunk's keys and values, the scores and their softmax, the
// statistics, the saves (spread caches) and the gathered output.
static constexpr l1::Region attention_regions[] = {
    layer_descs,
    residual,
    rope_tables,
    pcie_stage,
    {TT_ATTENTION_QUERY_L1_ADDR, decode_group_query_bytes, 16u},
    {TT_ATTENTION_QUERY_FACE_L1_ADDR, TT_ATTENTION_QUERY_FACE_BYTES, 16u},
    attention_sinks,
    key_chunk,
    value_chunk,
    attention_dot,
    attention_p,
    attention_scores,
    attention_stats,
    {TT_ATTENTION_OUTPUT_SAVE_L1_ADDR, decode_save_bytes, 16u},
    {TT_ATTENTION_OUT_L1_ADDR, TT_GPT_OSS_QUERY_WIDTH * sizeof(uint16_t), 16u},
};
// The output gather with the projection's bias and first strips read meanwhile, then the projection.
static constexpr l1::Region output_projection_regions[] = {
    layer_descs,
    residual,
    rope_tables,
    pcie_stage,
    {TT_ATTENTION_OUT_L1_ADDR, TT_GPT_OSS_QUERY_WIDTH * sizeof(uint16_t), 16u},
    {TT_MOE_PROJECTED_L1_ADDR, (TT_GPT_OSS_DIM + 63u) * sizeof(float), 16u},
    bf16_strips(TT_GPT_OSS_QUERY_WIDTH, 3u),
};
// The post-attention norm, with the router's bias and first strips read meanwhile, then the router.
static constexpr l1::Region router_regions[] = {
    layer_descs,
    residual,
    rope_tables,
    pcie_stage,
    norm_weight,
    norm_scalars,
    norm_output,
    norm_partials,
    {TT_BF16_MVMUL_OUT_L1_ADDR, MODEL_EXPERT_COUNT * sizeof(float), 16u},
    bf16_strips(TT_GPT_OSS_DIM, 3u),
};
// The experts: each one's gate and up (the down biases already in their outputs), SwiGLU into the hidden vectors, the
// down projections.
static constexpr l1::Region expert_regions[] = {
    layer_descs,
    residual,
    rope_tables,
    pcie_stage,
    norm_output,
    {TT_SWIGLU_GATE_L1_ADDR, TT_SWIGLU_EXPERT_BYTES, 16u},
    {TT_SWIGLU_UP_L1_ADDR, TT_SWIGLU_EXPERT_BYTES, 16u},
    {TT_BFP8_STAGE_L1_ADDR, 3u * TT_BFP8_STRIP_BYTES, 16u},
    {TT_MOE_HIDDEN_L1_ADDR, 4u * TT_SWIGLU_OUTPUT_BYTES, 16u},
    {TT_MOE_DOWN4_L1_ADDR, 4u * TT_MOE_DOWN4_EXPERT_BYTES, 16u},
};
// The output norm and the LM head, a chunk of logits at a time.
static constexpr l1::Region final_logits_regions[] = {
    layer_descs,
    residual,
    pcie_stage,
    norm_weight,
    norm_scalars,
    norm_output,
    norm_partials,
    {TT_BF16_MVMUL_OUT_L1_ADDR, TT_SWIGLU_GATE_L1_ADDR - TT_BF16_MVMUL_OUT_L1_ADDR, 16u},
    bf16_strips(TT_GPT_OSS_DIM, 3u),
};
// bad_region() gives the first misaligned or overlapping region's position (from 1) in its list.
static_assert(l1::bad_region(embedding_regions) == 0u);
static_assert(l1::bad_region(attention_norm_regions) == 0u);
static_assert(l1::bad_region(attention_inputs_regions) == 0u);
static_assert(l1::bad_region(attention_regions) == 0u);
static_assert(l1::bad_region(output_projection_regions) == 0u);
static_assert(l1::bad_region(router_regions) == 0u);
static_assert(l1::bad_region(expert_regions) == 0u);
static_assert(l1::bad_region(final_logits_regions) == 0u);

static StripsAhead rms_norm_to_bf16_vector(volatile float *input_addr, DramRef weight_ref, uint32_t output_base,
                                           uint32_t scalar_addr, const NextStrips *next, bool gathered = false,
                                           uint32_t weight_addr = TT_RMS_WEIGHT_L1_ADDR) {
    auto input = l1::ready(l1::Buf<NormInput, float>{(uint32_t)input_addr});
    const l1::Buf<NormWeight, float> weight_l1 = {weight_addr};
    const l1::Buf<NormScalars, float> scalars = {scalar_addr};
    const l1::Buf<NormOutput, uint16_t> output = {output_base};
    const l1::Dram<float> weight = {weight_ref.coord, weight_ref.addr};
    const uint32_t shard = mesh_shard_index();
    const uint32_t shard_count = MESH_SHARD_COUNT;
    const uint32_t peers = MESH_PEER_COUNT;
    const uint32_t local = mesh_peer_index();
    const bool multichip = shard_count > peers;
    // Across chips, gather input once and normalize redundantly to avoid a second exchange.
    // Within one chip, sharded normalization is cheaper than gathering the FP32 input.
    const uint32_t first = multichip ? 0u : residual_first(local, peers);
    const uint32_t elements = multichip ? TT_GPT_OSS_DIM : residual_elements(local, peers);
    static_assert(TT_GPT_OSS_DIM * sizeof(float) <= TT_PCIE_STAGE_BYTES);
    // Keep the weight read out of the gather's ID 0 completion waits.
    auto weight_read = noc_read_to_l1_async_id<noc_id::second>(weight.slice(first), weight_l1.slice(first, elements));
    const StripsAhead ahead = next ? mvmul_bf16_read_ahead(*next, TT_GPT_OSS_DIM) : StripsAhead{0u, 0u};
    if (multichip && !gathered) {
        const uint32_t owned_first = residual_first(shard, shard_count);
        const uint32_t owned_elements = residual_elements(shard, shard_count);
        const uint32_t chip_first = shard - local;
        const uint32_t chip_begin = residual_first(chip_first, shard_count);
        const uint32_t chip_end = residual_first(chip_first + peers, shard_count);
        allgather_range(input.slice(owned_first, owned_elements));
        exchange_across_chips(input.slice(chip_begin, chip_end - chip_begin));
    }
    const auto partials = sfpu_sum_of_squares(input.slice(first, elements));
    float sum = view(partials)[0];
    if (!multichip) {
        const auto mine = publish(store(scalars, local, sum));
        const l1::View<NormScalars, float> all = view(allgather_range(mine));
        sum = 0.0f;
        for (uint32_t i = 0; i < peers; ++i) {
            sum += all[i];
        }
    }
    const float mean = sum * (1.0f / float(TT_GPT_OSS_DIM));
    const float scale = rsqrt_approx(mean + 1.0e-5f);

    const auto weight_in = noc_wait_outstanding_id(weight_read);
    const auto out = sfpu_scale_to_bf16(input.slice(first, elements), weight_in, output.slice(first, elements), scale);
    if (!multichip) {
        allgather_range(out);
    }
    return ahead;
}

template<uint32_t a, uint32_t b, uint32_t mode> static inline void router_swap() {
    TTI_SFPSWAP(0u, a, b, mode);
    TTI_SFPNOP; // Two cycles with an explicit NOP, three with the automatic stall.
}

template<uint32_t mode> static inline void router_merge4() {
    router_swap<0u, 2u, mode>();
    router_swap<1u, 3u, mode>();
    router_swap<0u, 1u, mode>();
    router_swap<2u, 3u, mode>();
}

template<uint32_t experts> static void router_top4_sfpu(uint32_t *expert_index, float *selected) {
    static_assert(experts == 32u || experts == 128u);
    setup_f32_sfpu<DataFormat::FP32>();
    set_base_cfg(L1Base::Unpack0, TT_BF16_MVMUL_OUT_L1_ADDR);
    set_base_cfg(L1Base::Pack, TT_SWIGLU_GATE_L1_ADDR);
    TTI_SETADCXX(1u, experts - 1u, 0u);
    unpack_f32_to_dst_block(0u, 0u);
    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
    TTI_SFPLOAD(0u, 3u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 2u);
    if constexpr (experts == 128u) {
        TTI_SFPLOAD(2u, 3u, 0u, 4u);
        TTI_SFPLOAD(3u, 3u, 0u, 6u);
    }
    TTI_SFPIADD(0u, 15u, 4u, 5u);
    TTI_SFPIADD(1u, 4u, 5u, 5u);
    if constexpr (experts == 128u) {
        TTI_SFPIADD(64u, 4u, 6u, 5u);
        TTI_SFPIADD(65u, 4u, 7u, 5u);
    }
    TTI_SFPCONFIG(4u, 15u, 1u); // Paired value/index swaps; no ordinary index writes until disabled.
    if constexpr (experts == 128u) {
        // Retain and sort four of each sixteen inputs per column; discarded values cannot be top four.
        router_swap<0u, 1u, 3u>();
        router_swap<2u, 3u, 3u>();
        router_swap<0u, 2u, 3u>();
        router_swap<1u, 3u, 3u>();
        router_swap<1u, 2u, 3u>();
        TTI_SFPTRANSP(0u, 0u, 0u, 0u);
        router_swap<0u, 1u, 1u>();
        router_swap<2u, 3u, 1u>();
        TTI_SFPTRANSP(0u, 0u, 0u, 0u);
        router_merge4<2u>();
        TTI_SFPTRANSP(0u, 0u, 0u, 0u);
        router_swap<0u, 2u, 1u>();
        TTI_SFPTRANSP(0u, 0u, 0u, 0u);
        router_merge4<1u>();
        TTI_SFPTRANSP(0u, 0u, 0u, 0u); // Consolidate 32 candidates into LReg0/4.
    } else {
        router_swap<0u, 1u, 3u>();
        TTI_SFPTRANSP(0u, 0u, 0u, 0u);
        router_swap<0u, 1u, 1u>();
        TTI_SFPTRANSP(0u, 0u, 0u, 0u);
        router_swap<0u, 1u, 1u>();
    }
    TTI_SFPCONFIG(0u, 15u, 1u);
    // INT32 stores preserve raw bits (including small integer indices); FP32 packing is an identity.
    TTI_SFPSTORE(0u, 4u, 0u, 0u);
    if constexpr (experts == 128u) {
        TTI_SFPSTORE(4u, 4u, 0u, 2u);
    } else {
        TTI_SFPSTORE(1u, 4u, 0u, 2u);
        TTI_SFPSTORE(4u, 4u, 0u, 4u);
        TTI_SFPSTORE(5u, 4u, 0u, 6u);
    }
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    if constexpr (experts == 128u) {
        TTI(pacr({.last = true}));
    } else {
        // Pack only the valid halves, with values followed by indices.
        pack_source_y_stride(64u);
        TTI(pacr({.addr_mod = 1u, .rows = 3u}));
        TTI(pacr({.addr_mod = 2u, .rows = 3u, .last = true}));
    }
    wait_tensix(WAIT_PACK);
    TTI_SETADCXX(1u, 63u, 0u);
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();

    // Merge eight sorted four-element lists, replenishing only the winning head.
    volatile float *out = (volatile float *)TT_SWIGLU_GATE_L1_ADDR;
    float head[8];
    uint32_t position[8];
#pragma GCC unroll 8
    for (uint32_t c = 0; c < 8u; ++c) {
        position[c] = 2u * c;
        head[c] = out[position[c]];
    }
    for (uint32_t rank = 0; rank < 4u; ++rank) {
        uint32_t best = 0u;
        float value = head[0];
#pragma GCC unroll 8
        for (uint32_t c = 1u; c < 8u; ++c) {
            if (head[c] > value) {
                value = head[c];
                best = c;
            }
        }
        const uint32_t pos = position[best];
        selected[rank] = value;
        expert_index[rank] = std::bit_cast<uint32_t>(out[pos + (experts == 128u ? 1u : 32u)]);
        if (rank != 3u) {
            position[best] += experts == 128u ? 16u : (pos & 1u) ? 15u : 1u;
            head[best] = out[position[best]];
        }
    }
}

static void moe_top4(uint32_t experts, uint32_t *expert_index, uint32_t *scale_bits) {
    float selected[4];
    if (experts == 128u) {
        router_top4_sfpu<128u>(expert_index, selected);
    } else {
        router_top4_sfpu<32u>(expert_index, selected);
    }
    float weights[4];
    float weight_sum = 0.0f;
    for (uint32_t i = 0; i < 4u; ++i) {
        weights[i] = exp_approx(selected[i] - selected[0]);
        weight_sum += weights[i];
    }
    const float reciprocal = recip_approx(weight_sum);
    for (uint32_t i = 0; i < 4u; ++i) {
        scale_bits[i] = std::bit_cast<uint32_t>(weights[i] * reciprocal);
    }
}

static DramRef desc_dram_ref(volatile uint32_t *desc, uint32_t ref_index) {
    DramRef ref;

    ref.coord = desc[ref_index * 2u];
    ref.addr = desc[ref_index * 2u + 1u];
    return ref;
}

// Each expert matvec reads the next one's first strips while it computes its last (gate, up, the next expert's gate;
// the last up the first down, across SwiGLU and the hidden gather), so DRAM doesn't idle between them.
static StripsAhead moe_hidden(volatile uint32_t *desc, const uint32_t *expert_index, uint32_t shard,
                              uint32_t shard_count) {
    DramRef gate_weight = desc_dram_ref(desc, TT_LAYER_REF_GATE_WEIGHT);
    DramRef gate_bias = desc_dram_ref(desc, TT_LAYER_REF_GATE_BIAS);
    DramRef up_weight = desc_dram_ref(desc, TT_LAYER_REF_UP_WEIGHT);
    DramRef up_bias = desc_dram_ref(desc, TT_LAYER_REF_UP_BIAS);
    DramRef down_weight = desc_dram_ref(desc, TT_LAYER_REF_DOWN_WEIGHT);
    DramRef down_bias = desc_dram_ref(desc, TT_LAYER_REF_DOWN_BIAS);
    const uint32_t peers = MESH_PEER_COUNT;
    const uint32_t down_first = tt_residual_block_bound(shard, shard_count);
    const uint32_t down_count = tt_residual_block_bound(shard + 1u, shard_count) - down_first;
    TtExpertSlice slice[4];
    uint32_t gather_offset[4];
    uint32_t gather_bytes[4];
    StripsAhead ahead = {0u, 0u};

    for (uint32_t i = 0; i < 4u; ++i) {
        slice[i] = tt_expert_hidden_slice(expert_index[i], shard, shard_count, peers);
        gather_offset[i] = slice[i].first * TT_MVMUL_TILE_DIM * sizeof(uint16_t);
        gather_bytes[i] = slice[i].count * TT_MVMUL_TILE_DIM * sizeof(uint16_t);
    }

    // Every down bias goes in its own expert's output now (the last layer's reduction has read them); the first up
    // matvec's first strip wait (ID 2) completes them.
    for (uint32_t i = 0; i < 4u; ++i) {
        DramRef bias = down_bias;
        bias.addr += expert_index[i] * TT_GPT_OSS_DIM * sizeof(uint16_t);
        mvmul_bfp8_bias_read(bias, TT_MOE_DOWN4_L1_ADDR + i * TT_MOE_DOWN4_EXPERT_BYTES, down_first, down_count,
                             noc_id::ahead);
    }
    for (uint32_t selected = 0; selected < 4u; ++selected) {
        const uint32_t first_block = slice[selected].first;
        const uint32_t block_count = slice[selected].count;
        const uint32_t weight_offset = slice[selected].offset * TT_BFP8_STRIP_BYTES;
        const uint32_t bias_offset = expert_index[selected] * TT_GPT_OSS_DIM * sizeof(uint16_t);
        DramRef gate = gate_weight;
        DramRef bias = gate_bias;
        DramRef up_bias_ref = up_bias;
        NextStrips next = {up_weight, block_count};

        gate.addr += weight_offset;
        bias.addr += bias_offset;
        next.weight.addr += weight_offset;
        up_bias_ref.addr += bias_offset;
        mvmul_bfp8_setup();
        // The previous expert's SwiGLU has read the gate array, so its bias goes in now, behind any strips read ahead.
        mvmul_bfp8_bias_read(bias, TT_SWIGLU_GATE_L1_ADDR, first_block, block_count, noc_id::blocking);
        // Up's bias completes with its first strip read ahead (ID 2).
        mvmul_bfp8_bias_read(up_bias_ref, TT_SWIGLU_UP_L1_ADDR, first_block, block_count, noc_id::ahead);
        ahead = mvmul_blocks_dram(DataFormat::BFP8, gate, TT_SWIGLU_GATE_L1_ADDR, TT_GPT_OSS_DIM, first_block,
                                  block_count, TT_MVMUL_B_L1_ADDR, 32u, ahead, &next);
        const DramRef up = next.weight;
        if (selected < 3u) {
            next.weight = gate_weight;
            next.weight.addr += slice[selected + 1u].offset * TT_BFP8_STRIP_BYTES;
            next.blocks = slice[selected + 1u].count;
        } else {
            next.weight = down_weight;
            next.weight.addr += expert_index[0] * down_count * TT_BFP8_STRIP_BYTES;
            next.blocks = down_count;
        }
        ahead = mvmul_blocks_dram(DataFormat::BFP8, up, TT_SWIGLU_UP_L1_ADDR, TT_GPT_OSS_DIM, first_block, block_count,
                                  TT_MVMUL_B_L1_ADDR, 32u, ahead, &next);
        profile_stage(TT_PROFILE_EXPERT);
        swiglu_blocks(TT_MOE_HIDDEN_L1_ADDR + selected * TT_SWIGLU_OUTPUT_BYTES, first_block, block_count);
        profile_stage(TT_PROFILE_SWIGLU);
    }
    allgather_strided(TT_MOE_HIDDEN_L1_ADDR, TT_SWIGLU_OUTPUT_BYTES, 4u, gather_offset, gather_bytes);
    const uint32_t chip_first = shard - shard % peers;
    const uint32_t begin = tt_hidden_block_bound(chip_first, shard_count);
    const uint32_t end = tt_hidden_block_bound(chip_first + peers, shard_count);
    exchange_across_chips(TT_MOE_HIDDEN_L1_ADDR, begin * TT_MVMUL_TILE_DIM * sizeof(uint16_t),
                          (end - begin) * TT_MVMUL_TILE_DIM * sizeof(uint16_t), TT_SWIGLU_OUTPUT_BYTES, 4u);
    return ahead;
}

static void moe_down(volatile uint32_t *desc, const uint32_t *expert_index, const uint32_t *scale_bits, uint32_t shard,
                     uint32_t shard_count, StripsAhead ahead) {
    DramRef down_weight = desc_dram_ref(desc, TT_LAYER_REF_DOWN_WEIGHT);
    const uint32_t first_block = tt_residual_block_bound(shard, shard_count);
    const uint32_t block_count = tt_residual_block_bound(shard + 1u, shard_count) - first_block;
    const uint32_t expert_stride = block_count * TT_BFP8_STRIP_BYTES;

    mvmul_bfp8_setup();
    for (uint32_t selected = 0; selected < 4u; ++selected) {
        DramRef weight = down_weight;
        NextStrips next = {down_weight, block_count};

        weight.addr += expert_index[selected] * expert_stride;
        if (selected < 3u) {
            next.weight.addr += expert_index[selected + 1u] * expert_stride;
        }
        ahead = mvmul_blocks_dram(DataFormat::BFP8, weight, TT_MOE_DOWN4_L1_ADDR + selected * TT_MOE_DOWN4_EXPERT_BYTES,
                                  TT_GPT_OSS_DIM, first_block, block_count,
                                  TT_MOE_HIDDEN_L1_ADDR + selected * TT_SWIGLU_OUTPUT_BYTES, 32u, ahead,
                                  selected < 3u ? &next : nullptr);
    }
    profile_stage(TT_PROFILE_EXPERT);
    moe_reduce_blocks(scale_bits, first_block, block_count, TT_MOE_RESIDUAL_L1_ADDR);
    profile_stage(TT_PROFILE_RESIDUAL);
}

// This shard's router rows: `rows` expert logits from byte `offset` of the logits array.
struct RouterSlice {
    uint32_t rows;
    uint32_t offset;
};

static RouterSlice router_slice() {
    const uint32_t experts = MODEL_EXPERT_COUNT;
    const uint32_t parts = tt_router_shards(experts, MESH_PEER_COUNT);
    const uint32_t rows = experts / parts;
    return {rows, (mesh_peer_index() % parts) * rows * uint32_t(sizeof(float))};
}

static void moe(DramRef post_norm, volatile uint32_t *desc) {
    const uint32_t shard = mesh_shard_index();
    const uint32_t shard_count = MESH_SHARD_COUNT;
    uint32_t expert_index[4];
    uint32_t scale_bits[4];

    add_residual_slice(TT_MOE_RESIDUAL_L1_ADDR, TT_MOE_PROJECTED_L1_ADDR);
    profile_stage(TT_PROFILE_RESIDUAL);
    // The router's bias and first strips are read during the norm.
    const DramRef router_weight = desc_dram_ref(desc, TT_LAYER_REF_ROUTER_WEIGHT);
    const RouterSlice slice = router_slice();
    DramRef bias = desc_dram_ref(desc, TT_LAYER_REF_ROUTER_BIAS);
    bias.addr += slice.offset;
    mvmul_bf16_bias_read_ahead<DataFormat::FP32>(bias, slice.rows / TT_MVMUL_TILE_DIM,
                                                 TT_BF16_MVMUL_OUT_L1_ADDR + slice.offset);
    const NextStrips router = {router_weight, slice.rows / TT_MVMUL_TILE_DIM};
    const StripsAhead router_ahead = rms_norm_to_bf16_vector((volatile float *)TT_MOE_RESIDUAL_L1_ADDR, post_norm,
                                                             TT_MVMUL_B_L1_ADDR, TT_RMS_SCALAR_L1_ADDR, &router);
    profile_stage(TT_PROFILE_NORM);
    mvmul_bf16_bias_dram<DataFormat::FP32>(router_weight, bias, TT_GPT_OSS_DIM, slice.rows / TT_MVMUL_TILE_DIM,
                                           TT_BF16_MVMUL_OUT_L1_ADDR + slice.offset, TT_MVMUL_B_L1_ADDR, router_ahead);
    if (slice.rows < MODEL_EXPERT_COUNT) {
        allgather_range(TT_BF16_MVMUL_OUT_L1_ADDR, slice.offset, slice.rows * sizeof(float));
        FENCE(); // Top-four selection reads logits written by chip-local peers.
    }
    moe_top4(MODEL_EXPERT_COUNT, expert_index, scale_bits);
    profile_stage(TT_PROFILE_ROUTER);
    const StripsAhead ahead = moe_hidden(desc, expert_index, shard, shard_count);
    moe_down(desc, expert_index, scale_bits, shard, shard_count, ahead);
}

// A full-attention layer's cache holds every position (mask all ones). A sliding-window layer's cache is a ring of
// TT_GPT_OSS_SLIDING_WINDOW rows: position p lives in row p & mask. Either way a token attends cache rows
// 0..count-1 in order: every position so far, or the whole ring once the window is full.
static constexpr uint32_t attention_full_cache_mask = ~0u;
static constexpr uint32_t attention_ring_cache_mask = TT_GPT_OSS_SLIDING_WINDOW - 1u;
static_assert((TT_GPT_OSS_SLIDING_WINDOW & attention_ring_cache_mask) == 0u);
static_assert(TT_GPT_OSS_SLIDING_WINDOW <= TT_ATTENTION_SCORE_CHUNK_TOKENS);
static_assert(TT_GPT_OSS_SLIDING_WINDOW % TT_ATTENTION_BLOCK_TOKENS == 0u);
static_assert(TT_ATTENTION_SCORE_CHUNK_TOKENS % TT_ATTENTION_BLOCK_TOKENS == 0u);

static constexpr uint32_t attention_key_tiles = TT_GPT_OSS_HEAD_SIZE / TT_MVMUL_TILE_DIM;
static constexpr uint32_t attention_chunk_blocks = TT_ATTENTION_SCORE_CHUNK_TOKENS / TT_ATTENTION_BLOCK_TOKENS;
// A block's scores in L1: one row of 16 positions per query head of the group.
static constexpr uint32_t attention_score_block_bytes = TT_ATTENTION_BLOCK_TOKENS * TT_ATTENTION_SCORE_STRIDE_BYTES;
static_assert(attention_key_tiles == 4u && TT_GPT_OSS_QUERY_GROUP == 8u);
// One block's FP32 values for eight rows (scores, or a statistics block).
static constexpr uint32_t attention_block_values = TT_GPT_OSS_QUERY_GROUP * TT_ATTENTION_BLOCK_TOKENS;
static_assert(attention_score_block_bytes == TT_GPT_OSS_QUERY_GROUP * TT_ATTENTION_BLOCK_TOKENS * sizeof(float));

static uint32_t attention_blocks(uint32_t tokens) {
    return (tokens + TT_ATTENTION_BLOCK_TOKENS - 1u) / TT_ATTENTION_BLOCK_TOKENS;
}

// Where a layer keeps its keys and values (TT_LAYER_REF_ATTENTION_CACHE): each piece holds its blocks' keys, then
// their values value_offset bytes on. Cache block b is in piece (b / TT_KV_SPREAD_BLOCKS) % pieces.
struct KvCache {
    DramRef piece[TT_KV_MAX_PIECES];
    uint32_t value_offset;
    uint32_t pieces;
};

static KvCache attention_cache(volatile uint32_t *desc) {
    KvCache cache;

    cache.pieces = desc[TT_LAYER_WORD_CACHE_PIECES];
    cache.value_offset = desc[TT_LAYER_WORD_CACHE_VALUE_OFFSET];
    for (uint32_t piece = 0; piece < cache.pieces; ++piece) {
        cache.piece[piece] = desc_dram_ref(desc, TT_LAYER_REF_ATTENTION_CACHE + piece);
    }
    return cache;
}

// The piece holding cache block `block`, the block's index within it, and how many blocks from there on are in
// consecutive blocks of the piece.
static uint32_t attention_cache_block(const KvCache &cache, uint32_t block, uint32_t *piece, uint32_t *run) {
    if (cache.pieces == 1u) {
        *piece = 0u;
        *run = ~0u;
        return block;
    }
    const uint32_t offset = block % TT_KV_SPREAD_BLOCKS;

    *piece = block / TT_KV_SPREAD_BLOCKS % cache.pieces;
    *run = TT_KV_SPREAD_BLOCKS - offset;
    return block / (TT_KV_SPREAD_BLOCKS * cache.pieces) * TT_KV_SPREAD_BLOCKS + offset;
}

// A spread cache's positions are attended a quarter at a time: quarter q is piece q's positions, in runs of
// attention_quarter_run. The number of quarter q's positions among positions 0..count-1 (all of them when the cache is
// one piece).
static constexpr uint32_t attention_quarter_run = TT_KV_SPREAD_BLOCKS * TT_ATTENTION_BLOCK_TOKENS;

static uint32_t attention_quarter_rows(uint32_t count, uint32_t quarter, uint32_t quarters) {
    if (quarters == 1u) {
        return count;
    }
    const uint32_t round = attention_quarter_run * quarters;
    const uint32_t rest = count % round;
    const uint32_t first = quarter * attention_quarter_run;
    const uint32_t tail = rest <= first ? 0u : rest - first;

    return count / round * attention_quarter_run + (tail < attention_quarter_run ? tail : attention_quarter_run);
}

// A decode shard's helper takes part of its quarter only past attention_helper_runs() runs (TT_L1_HELPER_RUNS_ADDR, 8
// by default: 512 positions; below that the hand-off and the larger combine cost more than the helper saves): then the
// shard attends the first ceil(runs / 2) runs of its quarter's `rows` positions and the helper the rest. The shard's
// half's positions.
static uint32_t attention_helper_runs() {
    return PHYS_RD32(TT_L1_HELPER_RUNS_ADDR);
}

static uint32_t attention_first_half_rows(uint32_t rows) {
    if (rows <= attention_helper_runs() * attention_quarter_run) {
        return rows;
    }
    return (rows + 2u * attention_quarter_run - 1u) / (2u * attention_quarter_run) * attention_quarter_run;
}

// Quarter `quarter`'s blocks first_block.. of the keys (values = 0) or values (values = cache.value_offset) to
// dst_addr, read under NOC ID `id` (the caller waits). A quarter's blocks are consecutive in its piece.
[[gnu::noinline]] static void attention_load_blocks(const KvCache &cache, uint32_t values, uint32_t quarter,
                                                    uint32_t first_block, uint32_t blocks, uint32_t dst_addr,
                                                    uint32_t id) {
    static_assert(attention_chunk_blocks < 128u);
    mvmul_read_strip(cache.piece[quarter], values + first_block * TT_ATTENTION_KEY_BLOCK_BYTES,
                     blocks * TT_ATTENTION_KEY_BLOCK_BYTES, dst_addr, id);
}

// attention_pass's rows go through the Matrix Unit eight at a time; each eight rows have their own query faces.
static uint32_t attention_faces(uint32_t row) {
    return TT_ATTENTION_QUERY_FACE_L1_ADDR + row / TT_GPT_OSS_QUERY_GROUP * TT_ATTENTION_QUERY_FACE_BYTES;
}

// SrcB of the scores: per 16 dimensions, eight queries (scaled by sfpu_rope), one row each; `heads` consecutive query
// heads go to rows `first`... Each 16-dimension slice is loaded whole before it is stored, so the loads overlap.
static void attention_stage_query_faces(const volatile uint16_t *query, uint32_t faces, uint32_t first,
                                        uint32_t heads) {
    const volatile uint32_t *source = (const volatile uint32_t *)query;
    volatile uint32_t *face = (volatile uint32_t *)faces;
    constexpr uint32_t row_pairs = TT_MVMUL_TILE_DIM / 2u;

    FENCE(); // BRISC reads queries the packer and NoC wrote.
    for (uint32_t head = 0; head < heads; ++head) {
        for (uint32_t tile = 0; tile < attention_key_tiles; ++tile) {
            const volatile uint32_t *slice = source + head * (TT_GPT_OSS_HEAD_SIZE / 2u) + tile * row_pairs;
            volatile uint32_t *row = face + (tile * TT_GPT_OSS_QUERY_GROUP + first + head) * row_pairs;
            uint32_t pairs[row_pairs];

#pragma GCC unroll 8
            for (uint32_t i = 0; i < row_pairs; ++i) {
                pairs[i] = slice[i];
            }
#pragma GCC unroll 8
            for (uint32_t i = 0; i < row_pairs; ++i) {
                row[i] = pairs[i];
            }
        }
    }
    FENCE_L1(); // The unpacker reads the staged queries.
}

// Dst rows of a chunk's scores for a second group of eight rows (the first's from row 0).
static constexpr uint32_t attention_pair_row = attention_chunk_blocks * TT_GPT_OSS_QUERY_GROUP;

// For one group of eight rows, or two (`groups`: the second's staged query faces right after the first's, so one
// unpack puts both in a SrcB bank, rows 0-31 and 32-63).
static void attention_scores_setup(uint32_t faces, uint32_t groups) {
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::FP32, true);
    pack_config(true, true, false);
    pack_source_y_stride(64u);
    unpack0_config(DataFormat::BF16, 16u, 16u, attention_chunk_blocks * attention_key_tiles, true, false);
    unpack0_destination(16u);
    unpack1_descriptor(DataFormat::BF16, groups * attention_key_tiles * TT_GPT_OSS_QUERY_GROUP * TT_MVMUL_TILE_DIM);
    set_base_cfg(L1Base::Unpack0, TT_ATTENTION_KEY_CHUNK_L1_ADDR);
    set_base_cfg(L1Base::Unpack1, faces);
    set_base_cfg(L1Base::Pack, TT_ATTENTION_SCORE_L1_ADDR);
    TTI_SETADCXX(1u, attention_key_tiles * TT_ATTENTION_KEY_FACE_BYTES / sizeof(uint16_t) - 1u, 0u);
    tensix_instruction(
        TT_OP_SETADCXX(2u, groups * attention_key_tiles * TT_GPT_OSS_QUERY_GROUP * TT_MVMUL_TILE_DIM - 1u, 0u));
}

// Puts back hw_init's unpacker 1 descriptor and X bounds, and the counters the SFPU passes use.
static void attention_matrix_end() {
    unpack1_descriptor(DataFormat::BF16, 4u * TT_MVMUL_B_STRIDE_BYTES / sizeof(uint16_t));
    TTI_SETADCXX(2u, 63u, 0u);
    mvmul_reset_state();
}

// One fidelity phase of a block's scores: per 16 dimensions (SrcA rows 16 apart, SrcB rows 8 apart; AddrMod 3), the
// block's 16 positions against the group's 8 queries, into the block's 8 Dst rows. The last MVMUL rewinds SrcA and
// SrcB and steps the phase (AddrMod 4) or, after phase 3, releases both banks, clears the phase and moves Dst on to
// the next block (AddrMod 6).
template<uint32_t phase> [[gnu::always_inline]] static inline void attention_scores_phase() {
    TTI_MVMUL(0u, 0u, 3u, 0u);
    TTI_MVMUL(0u, 0u, 3u, 0u);
    TTI_MVMUL(0u, 0u, 3u, 0u);
    if constexpr (phase < 3u) {
        TTI_MVMUL(0u, 0u, 4u, 0u);
    } else {
        TTI_MVMUL(3u, 0u, 6u, 0u);
    }
}

// The same phase for two groups from one SrcB bank, their MVMULs alternating over two Dst row sets so each waits less
// for its own last write: the first group's (Dst 8 b) step SrcB on to the second's same 16 dimensions (AddrMod 0,
// borrowed: SrcB +32), the second's (Dst attention_pair_row + 8 b) to the next SrcA rows and the first's next 16
// dimensions (AddrMod 5, borrowed: SrcA +16, SrcB +40, wrapping). Each Dst row gets one group's products in the same
// order as attention_scores_phase.
template<uint32_t phase> [[gnu::always_inline]] static inline void attention_scores_phase_pair() {
    constexpr uint32_t second = attention_pair_row;
    TTI_MVMUL(0u, 0u, 0u, 0u);
    TTI_MVMUL(0u, 0u, 5u, second);
    TTI_MVMUL(0u, 0u, 0u, 0u);
    TTI_MVMUL(0u, 0u, 5u, second);
    TTI_MVMUL(0u, 0u, 0u, 0u);
    TTI_MVMUL(0u, 0u, 5u, second);
    TTI_MVMUL(0u, 0u, 0u, 0u);
    if constexpr (phase < 3u) {
        TTI_MVMUL(0u, 0u, 4u, second);
    } else {
        TTI_MVMUL(3u, 0u, 6u, second);
    }
}

// Scores of a chunk's blocks into Dst rows 8 b (head) .. for one group, or for two (`pair`: the second's from
// attention_pair_row, each block's keys unpacked once for both); four phases make every BF16 x BF16 product exact.
template<bool pair> static void attention_scores_chunk(uint32_t blocks) {
    wait_tensix(WAIT_SFPU); // the previous chunk's SFPU work is done with Dst and the counters
    mvmul_reset_state();
    // Clear only the score rows, 16 at a time: the running output rows hold earlier chunks' P.V.
    for (uint32_t face = 0; face * 16u < blocks * TT_GPT_OSS_QUERY_GROUP; ++face) {
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, face));
        if constexpr (pair) {
            tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, attention_pair_row / 16u + face));
        }
    }
    if constexpr (pair) {
        set_addr_mod<0u, AddrMod{.srcb_incr = 32u}>();
        set_addr_mod<5u, AddrMod{.srca_incr = 16u, .srcb_incr = 40u}>();
    }
    for (uint32_t block = 0; block < blocks; ++block) {
        TTI(unpacr({.flip_src = true}));
        TTI_INCADCZW(1u, 0u, 0u, 0u, attention_key_tiles);
        TTI(unpacr({.unpacker = 1u, .flip_src = true}));
        if constexpr (pair) {
            attention_scores_phase_pair<0u>();
            attention_scores_phase_pair<1u>();
            attention_scores_phase_pair<2u>();
            attention_scores_phase_pair<3u>();
        } else {
            attention_scores_phase<0u>();
            attention_scores_phase<1u>();
            attention_scores_phase<2u>();
            attention_scores_phase<3u>();
        }
    }
    if constexpr (pair) {
        set_addr_mod<0u, AddrMod{}>();
        set_addr_mod<5u, AddrMod{.srca_incr = 16u}>();
    }
}

// Once the Matrix Unit is done, the maxima take in the first `full_blocks` of a group's scores from Dst row `base`. A
// chunk with blocks past those (a pass's last) also goes to L1, one FP32 row of 16 positions per head, for
// attention_scores_partial; the others stay in Dst only. A second group's pack follows the first group's P.V, so it
// sets the packer up again.
static void attention_scores_maxima(uint32_t base, uint32_t full_blocks, uint32_t blocks) {
    if (full_blocks < blocks) {
        if (base != 0u) {
            math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::FP32, true);
            pack_config(true, true, false);
            pack_source_y_stride(64u);
            set_base_cfg(L1Base::Pack, TT_ATTENTION_SCORE_L1_ADDR);
            tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, base));
        }
        TTI_STALLWAIT(STALL_PACK, WAIT_FPU);
        pack_row_groups(blocks * TT_GPT_OSS_QUERY_GROUP / 4u);
    } else {
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u); // the Matrix Unit is done; Dst RWC back to row 0 for the SFPU
    for (uint32_t block = 0; block < full_blocks; ++block) {
        sfpu_attention_max_block(base + block * TT_GPT_OSS_QUERY_GROUP);
    }
}

// The chunk's blocks from `first_block` to `blocks` of the scores from Dst row `base`, past what the SFPU maxima took
// in: the positions past each row's `tokens` get the lowest score, so that softmax gives them P = 0, and the scores go
// back to Dst for the maxima.
// The packer's scores, which BRISC masks and the unpacker reads back.
struct AttentionScores {};

[[gnu::noinline]] static void attention_scores_partial(const uint32_t *tokens, uint32_t first_block, uint32_t blocks,
                                                       uint32_t base) {
    const auto scores = l1::write(l1::ready(l1::Buf<AttentionScores, float>{TT_ATTENTION_SCORE_L1_ADDR}));

    for (uint32_t block = first_block; block < blocks; ++block) {
        const auto block_scores = scores + block * TT_GPT_OSS_QUERY_GROUP * TT_ATTENTION_BLOCK_TOKENS;
        const uint32_t first = block * TT_ATTENTION_BLOCK_TOKENS;

        for (uint32_t row = 0; row < TT_GPT_OSS_QUERY_GROUP; ++row) {
            const uint32_t remaining = tokens[row] > first ? tokens[row] - first : 0u;
            const auto lanes = block_scores + row * TT_ATTENTION_BLOCK_TOKENS;

            for (uint32_t lane = remaining; lane < TT_ATTENTION_BLOCK_TOKENS; ++lane) {
                lanes[lane] = -__FLT_MAX__;
            }
        }
    }
    const auto masked = publish(scores);
    setup_f32_sfpu<DataFormat::FP32>();
    set_base_cfg(L1Base::Unpack0, masked);
    TTI_SETADCXX(1u, attention_block_values - 1u, 0u);
    for (uint32_t block = first_block; block < blocks; ++block) {
        unpack_f32_to_dst_block(2u * block, base + block * TT_GPT_OSS_QUERY_GROUP); // 64-value units
    }
    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
    for (uint32_t block = first_block; block < blocks; ++block) {
        sfpu_attention_max_block(base + block * TT_GPT_OSS_QUERY_GROUP);
    }
}

// Dst rows of the attention output, after two groups' scores: per 16 dimensions, one row per query head of the group.
static constexpr uint32_t attention_output_row = 2u * attention_pair_row;
// Dst rows of the softmax state (sfpu_attention_running) after the output: the maxima the exp reads, the
// corrections, the even columns' sums of P (sfpu_attention_sum_park), then each eight rows' statistics block (maxima
// and denominators) for the whole pass.
static constexpr uint32_t attention_maximum_row = attention_output_row + attention_key_tiles * TT_GPT_OSS_QUERY_GROUP;
static constexpr uint32_t attention_alpha_row = attention_maximum_row + TT_GPT_OSS_QUERY_GROUP;
static constexpr uint32_t attention_lanes_row = attention_alpha_row + TT_GPT_OSS_QUERY_GROUP;
static constexpr uint32_t attention_stats_row = attention_lanes_row + TT_GPT_OSS_QUERY_GROUP;
static_assert(attention_stats_row + TT_ATTENTION_ROWS_MAX <= 512u);

static void attention_values_setup() {
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::FP32, true);
    unpack0_config(DataFormat::BF16, 16u, 16u, attention_chunk_blocks * attention_key_tiles, false, false);
    unpack0_destination(16u);
    unpack1_descriptor(DataFormat::BF16, TT_GPT_OSS_QUERY_GROUP * TT_ATTENTION_BLOCK_TOKENS);
    set_base_cfg(L1Base::Unpack0, TT_ATTENTION_VALUE_CHUNK_L1_ADDR);
    set_base_cfg(L1Base::Unpack1, TT_ATTENTION_P_L1_ADDR);
    TTI_SETADCXX(1u, attention_key_tiles * TT_ATTENTION_KEY_FACE_BYTES / sizeof(uint16_t) - 1u, 0u);
    TTI_SETADCXX(2u, TT_GPT_OSS_QUERY_GROUP * TT_ATTENTION_BLOCK_TOKENS - 1u, 0u);
}

// One fidelity phase of a block's P.V: per 16 dimensions (SrcA rows 16 apart; AddrMod 5), the eight heads' weights
// in SrcB against the block's 16 positions of V, into that tile's 8 output rows. The last MVMUL rewinds SrcA and
// steps the phase (AddrMod 4) or, after phase 1, releases both banks and clears the phase (AddrMod 7).
template<uint32_t phase> [[gnu::always_inline]] static inline void attention_values_phase() {
    constexpr uint32_t row = attention_output_row;
    TTI_MVMUL(0u, 0u, 5u, row);
    TTI_MVMUL(0u, 0u, 5u, row + 8u);
    TTI_MVMUL(0u, 0u, 5u, row + 16u);
    if constexpr (phase == 0u) {
        TTI_MVMUL(0u, 0u, 4u, row + 24u);
    } else {
        TTI_MVMUL(3u, 0u, 7u, row + 24u);
    }
}

// P.V of a chunk's blocks into the output rows. Two phases take V's BF16 values exactly and P's top 7 bits.
static void attention_values_chunk(uint32_t blocks) {
    attention_values_setup();
    mvmul_reset_state();
    for (uint32_t block = 0; block < blocks; ++block) {
        TTI(unpacr({.flip_src = true}));
        TTI_INCADCZW(1u, 0u, 0u, 0u, attention_key_tiles);
        TTI(unpacr({.unpacker = 1u, .ch0_y = 1u, .flip_src = true}));
        attention_values_phase<0u>();
        attention_values_phase<1u>();
    }
}

// The running output times each head's correction exp(old maximum - new maximum), before a chunk's P.V adds to it.
[[gnu::noinline]] static void attention_rescale_output(const float *alpha) {
    constexpr uint32_t row = attention_output_row;
    const uint32_t a0 = std::bit_cast<uint32_t>(alpha[0]);
    const uint32_t a1 = std::bit_cast<uint32_t>(alpha[1]);
    const uint32_t a2 = std::bit_cast<uint32_t>(alpha[2]);
    const uint32_t a3 = std::bit_cast<uint32_t>(alpha[3]);
    const uint32_t a4 = std::bit_cast<uint32_t>(alpha[4]);
    const uint32_t a5 = std::bit_cast<uint32_t>(alpha[5]);
    const uint32_t a6 = std::bit_cast<uint32_t>(alpha[6]);
    const uint32_t a7 = std::bit_cast<uint32_t>(alpha[7]);

    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    sfpu_attention_rescale_body<row>(a0, a1, a2, a3);
    sfpu_attention_rescale_body<row + 2u>(a0, a1, a2, a3);
    sfpu_attention_rescale_body<row + 4u>(a4, a5, a6, a7);
    sfpu_attention_rescale_body<row + 6u>(a4, a5, a6, a7);
}

// The running output times the corrections sfpu_attention_running left, before a chunk's P.V adds to it.
static void attention_rescale_running() {
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    sfpu_attention_rescale<attention_output_row, attention_alpha_row>();
    TTI_STALLWAIT(STALL_MATH, WAIT_SFPU); // the P.V's MVMULs accumulate into the rows the SFPU rescales
}

// Normalizes the output and turns its rows of four heads per tile into rows of four tiles per head (SFPTRANSP), so
// that each head's 64 dimensions are four consecutive rows from row 0; then packs `heads` from head_first as BF16.
static void attention_output(uint32_t output_base, const float *reciprocal, uint32_t heads, uint32_t head_first = 0u) {
    constexpr uint32_t row = attention_output_row;
    const uint32_t r0 = std::bit_cast<uint32_t>(reciprocal[0]);
    const uint32_t r1 = std::bit_cast<uint32_t>(reciprocal[1]);
    const uint32_t r2 = std::bit_cast<uint32_t>(reciprocal[2]);
    const uint32_t r3 = std::bit_cast<uint32_t>(reciprocal[3]);
    const uint32_t r4 = std::bit_cast<uint32_t>(reciprocal[4]);
    const uint32_t r5 = std::bit_cast<uint32_t>(reciprocal[5]);
    const uint32_t r6 = std::bit_cast<uint32_t>(reciprocal[6]);
    const uint32_t r7 = std::bit_cast<uint32_t>(reciprocal[7]);

    static_assert(TT_GPT_OSS_HEAD_SIZE == 64u);
    setup_f32_sfpu<DataFormat::BF16>();
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    sfpu_attention_output_body<row, 0u>(r0, r1, r2, r3);
    sfpu_attention_output_body<row + 2u, 2u>(r0, r1, r2, r3);
    sfpu_attention_output_body<row + 4u, 16u>(r4, r5, r6, r7);
    sfpu_attention_output_body<row + 6u, 18u>(r4, r5, r6, r7);
    set_base_cfg(L1Base::Pack, output_base);
    pack_source_y_stride(32u);
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, head_first * 4u));
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    pack_row_groups(heads);
}

static uint32_t attention_score_chunk_count(uint32_t start, uint32_t count) {
    const uint32_t remaining = count - start;

    if (remaining < TT_ATTENTION_SCORE_CHUNK_TOKENS) {
        return remaining;
    }
    return TT_ATTENTION_SCORE_CHUNK_TOKENS;
}

// Dst RWC on to a second group's scores (attention_pair_row) for the SFPU: an SFPLOAD whose AddrMod (2, borrowed and
// put back) steps it.
static void attention_rwc_second_group() {
    set_addr_mod<2u, AddrMod{.dst_incr = attention_pair_row}>();
    TTI_SFPLOAD(7u, 3u, 2u, 0u);
    set_addr_mod<2u, AddrMod{.srca_incr = 16u, .srcb_incr = 1u}>();
}

// One chunk's softmax for the eight rows whose statistics are at Dst row `stats` and whose scores start at row 0, or
// at attention_pair_row with `second`: the running maxima take in the chunk's (the SFPU maxima), the denominators and
// corrections follow (sfpu_attention_running), P = exp(score - maximum) in Dst with each column's sum of P joining the
// denominators in column order, and P packed as BF16 for P.V.
static void sfpu_attention_softmax(uint32_t stats, uint32_t tokens, bool second) {
    // Softmax borrows the SwiGLU clamp registers: the corrections' exp takes 1/6 from the first, then P's exp its cubic
    // coefficient, with its lower bound, -88, in the second.
    load_bits32_to_lreg<0u>(0x3E2AAAABu);
    TTI_SFPCONFIG(0u, 11u, 0u);
    TTI_SFPLOADI(0u, 0u, 0xC2B0u);
    TTI_SFPCONFIG(0u, 12u, 0u);
    const uint32_t blocks = attention_blocks(tokens);
    constexpr uint32_t block_rows = TT_GPT_OSS_QUERY_GROUP;
    const uint32_t base = second ? attention_pair_row : 0u;
    // exp_pair's maximum offset is relative to the RWC, which starts at the scores
    const uint32_t maximum_row = attention_maximum_row - base;
    sfpu_attention_running<attention_maximum_row, attention_alpha_row>(stats);
    load_bits32_to_lreg<0u>(0x3E2A97C9u);
    TTI_SFPCONFIG(0u, 11u, 0u);
    sfpu_attention_sum_start();
    // Rows base + 8 b + h hold head h; its maximum is row attention_maximum_row + h. The even columns, then the odd
    // ones, so each column's sum of P runs over the blocks in order (each call steps Dst RWC by eight rows).
    if (second) {
        attention_rwc_second_group();
    }
    for (uint32_t row = 0u; row < blocks * block_rows; row += block_rows) {
        sfpu_attention_exp_pair<0u, 1u>(maximum_row, row);
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u); // Dst RWC back to row 0
    sfpu_attention_sum_park(attention_lanes_row);
    if (second) {
        attention_rwc_second_group();
    }
    for (uint32_t row = 0u; row < blocks * block_rows; row += block_rows) {
        sfpu_attention_exp_pair<2u, 1u>(maximum_row, row);
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    sfpu_attention_sum_store<attention_lanes_row>(stats);
    // P as BF16 for P.V, once the SFPU is done (the configuration changes under it otherwise).
    wait_tensix(WAIT_SFPU);
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::BF16, true);
    pack_config(true, false, false);
    pack_source_y_stride(32u);
    set_base_cfg(L1Base::Pack, TT_ATTENTION_P_L1_ADDR);
    if (second) {
        TTI_SETADC(4u, 0u, 1u, attention_pair_row);
    }
    pack_row_groups(blocks * block_rows / 4u);
    TTI_SFPLOADI(0u, 0u, 0x40E0u);
    TTI_SFPCONFIG(0u, 11u, 0u);
    TTI_SFPLOADI(0u, 0u, 0xC0E0u);
    TTI_SFPCONFIG(0u, 12u, 0u);
    TTI_SETADCXX(1u, 63u, 0u);
}

// Queries (`query`) come out scaled by the scores' 1/sqrt(64), exactly, so staging them for the scores is a copy.
// RoPE of `rows` rows of `heads` heads, FP32 at src_base (a row src_stride bytes apart), into BF16 at dst_base
// (dst_stride apart), row r with the tables at table + r * TT_PREFILL_ROPE_BYTES (cosines, then sines). Each row after
// the first waits in the Tensix for the previous row's pack; BRISC waits for the last.
static void sfpu_rope(uint32_t src_base, uint32_t dst_base, uint32_t heads, bool query = false, uint32_t rows = 1u,
                      uint32_t table = TT_ROPE_COS_L1_ADDR, uint32_t src_stride = 0u, uint32_t dst_stride = 0u) {
    static_assert(TT_GPT_OSS_HEAD_SIZE == 64u);
    static_assert(TT_GPT_OSS_QUERY_HEADS <= 64u);
    static_assert(TT_GPT_OSS_KV_HEADS <= 64u);

    setup_f32_sfpu<DataFormat::BF16>();
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t cos = table + row * TT_PREFILL_ROPE_BYTES;
        if (row) {
            TTI_STALLWAIT(STALL_THCON, WAIT_PACK);
            set_base_cfg_pipelined(L1Base::Unpack0, cos);
        } else {
            set_base_cfg(L1Base::Unpack0, cos);
        }
        TTI_SETADCXX(1u, 63u, 0u);
        unpack_f32_to_dst_block(0u, 256u);
        set_base_cfg_pipelined(L1Base::Unpack0, cos + TT_PREFILL_ROPE_BYTES / 2u);
        unpack_f32_to_dst_block(0u, 260u);
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        sfpu_rope_coefficients_body();
        if (query) {
            sfpu_rope_query_scale_body();
        }
        // Keep coefficients in LRegs before reusing their Dst rows for swapped inputs.
        TTI_STALLWAIT(STALL_THCON, WAIT_SFPU);
        set_base_cfg_pipelined(L1Base::Unpack0, src_base + row * src_stride);
        if (row) {
            set_base_cfg_pipelined(L1Base::Pack, dst_base + row * dst_stride);
        } else {
            set_base_cfg(L1Base::Pack, dst_base);
        }
        unpack_f32_to_dst_blocks(0u, heads, 0u);
        // Originals occupy rows 0..255; the two half-unpacks construct rows 256..511.
        TTI_SETADCXX(1u, 63u, 32u);
        for (uint32_t head = 0; head < heads; ++head) {
            unpack_f32_to_dst_block(head, 256u + head * 4u);
        }
        TTI_SETADCXX(1u, 31u, 0u);
        for (uint32_t head = 0; head < heads; ++head) {
            unpack_f32_to_dst_block(head, 258u + head * 4u);
        }
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        for (uint32_t head = 0; head < heads; ++head) {
            sfpu_rope_body();
        }
        if (!row) {
            pack_source_y_stride(32u);
        }
        TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
        pack_row_groups(heads, row + 1u == rows);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        TTI_SETADCXX(1u, 63u, 0u);
        TTI_SETADC(1u, 0u, 2u, 0u);
    }
}

// A pass's running output (FP32, Dst rows from attention_output_row) to L1 between chunks while other rows' passes use
// Dst, and back. With a spread cache the save also holds eight rows' maxima and denominators.
static constexpr uint32_t attention_output_rows = attention_key_tiles * TT_GPT_OSS_QUERY_GROUP;
static constexpr uint32_t attention_partial_output_bytes = attention_output_rows * TT_MVMUL_TILE_DIM * sizeof(float);
static_assert(TT_ATTENTION_PARTIAL_BYTES ==
              attention_partial_output_bytes + 2u * TT_GPT_OSS_QUERY_GROUP * sizeof(float));

// Eight rows' save: row group `group`'s of `groups`, quarter `quarter`'s; a quarter's saves are consecutive.
static uint32_t attention_save_addr(uint32_t group, uint32_t quarter, uint32_t groups) {
    return TT_ATTENTION_OUTPUT_SAVE_L1_ADDR + (quarter * groups + group) * TT_ATTENTION_PARTIAL_BYTES;
}

[[gnu::noinline]] static void attention_save_output(uint32_t addr, bool accumulate = false) {
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::FP32, true);
    pack_config(true, true, accumulate);
    pack_source_y_stride(64u);
    set_base_cfg(L1Base::Pack, addr);
    TTI_SETADC(4u, 0u, 1u, attention_output_row);
    TTI_STALLWAIT(STALL_PACK, WAIT_FPU | WAIT_SFPU);
    pack_row_groups(attention_output_rows / 4u);
}

[[gnu::noinline]] static void attention_load_output(uint32_t addr) {
    setup_f32_sfpu<DataFormat::FP32>();
    set_base_cfg(L1Base::Unpack0, addr);
    TTI_SETADCXX(1u, attention_output_rows * TT_MVMUL_TILE_DIM - 1u, 0u);
    unpack_f32_to_dst_block(0u, attention_output_row);
    wait_tensix(WAIT_UNPACK0); // before the SFPU rescales the rows and P.V reconfigures the unpacker
}

// The pass's rows' softmax state into Dst (one statistics block per eight rows, attention_stats_row on): each row's
// maximum in the even columns and its denominator in the odd ones.
// A pass's statistics on their way through L1: the pattern BRISC writes for the unpacker (attention_stats_load), and
// the block the packer writes for BRISC (attention_stats_read).
struct AttentionPattern {};
struct AttentionPacked {};

[[gnu::noinline]] static void attention_stats_load(const float *maximum, const float *denominator, uint32_t groups) {
    const auto pattern = l1::write(l1::Buf<AttentionPattern, float>{TT_ATTENTION_STATS_L1_ADDR});

    for (uint32_t row = 0; row < groups * TT_GPT_OSS_QUERY_GROUP; ++row) {
        const float m = maximum[row];
        const float d = denominator[row];

#pragma GCC unroll 8
        for (uint32_t lane = 0; lane < TT_ATTENTION_BLOCK_TOKENS; lane += 2u) {
            pattern[row * TT_ATTENTION_BLOCK_TOKENS + lane] = m;
            pattern[row * TT_ATTENTION_BLOCK_TOKENS + lane + 1u] = d;
        }
    }
    const auto loaded = publish(pattern);
    setup_f32_sfpu<DataFormat::FP32>();
    set_base_cfg(L1Base::Unpack0, loaded);
    TTI_SETADCXX(1u, attention_block_values - 1u, 0u);
    for (uint32_t group = 0; group < groups; ++group) {
        unpack_f32_to_dst_block(2u * group, attention_stats_row + group * TT_GPT_OSS_QUERY_GROUP); // 64-value units
    }
    wait_tensix(WAIT_UNPACK0); // before the scores reconfigure the unpacker
}

// Eight rows' maxima and denominators from their statistics block at Dst row `stats`.
[[gnu::noinline]] static void attention_stats_read(uint32_t stats, float *maximum, float *denominator) {
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::FP32, true);
    pack_config(true, true, false);
    pack_source_y_stride(64u);
    set_base_cfg(L1Base::Pack, TT_ATTENTION_DOT_L1_ADDR);
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, stats));
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    pack_row_groups(2u);
    const auto packed = view(l1::ready(l1::Buf<AttentionPacked, float>{TT_ATTENTION_DOT_L1_ADDR}));
    for (uint32_t row = 0; row < TT_GPT_OSS_QUERY_GROUP; ++row) {
        maximum[row] = packed[row * TT_ATTENTION_BLOCK_TOKENS];
        denominator[row] = packed[row * TT_ATTENTION_BLOCK_TOKENS + 1u];
    }
}

// A quarter's result for eight rows: the output in Dst, then the rows' maxima and denominators. A peer's copy reads
// the stores next, so the last is read back: FENCE alone does not drain a BRISC store.
static void attention_store_partial(uint32_t addr, const float *maximum, const float *denominator) {
    volatile float *stats = (volatile float *)(addr + attention_partial_output_bytes);

    attention_save_output(addr);
    for (uint32_t row = 0; row < TT_GPT_OSS_QUERY_GROUP; ++row) {
        stats[row] = maximum[row];
        stats[TT_GPT_OSS_QUERY_GROUP + row] = denominator[row];
    }
    FENCE();
    const uint32_t last = std::bit_cast<uint32_t>(denominator[TT_GPT_OSS_QUERY_GROUP - 1u]);
    while (PHYS_RD32((uint32_t)&stats[2u * TT_GPT_OSS_QUERY_GROUP - 1u]) != last) {
    }
}

// A token's quarter results (row group `group` of `groups`: its eight heads, each quarter's from a shard of the KV
// head group) as one, for heads head_first..head_first + heads - 1: the maximum over the quarters that hold any of its
// `count` positions, each such quarter's correction exp(its maximum - maximum), and the denominator (on BRISC) and the
// output (each quarter's times its correction on the SFPU, then packer FP32 L1 accumulation into quarter 0's save) as
// the corrected ones added in quarter order. The heads are then normalized and packed to output_base. With `halves`,
// each quarter is in two halves, the shard's and its helper's (parts 2 quarter and 2 quarter + 1), combined in part
// order.
static void attention_combine(uint32_t group, uint32_t groups, uint32_t count, uint32_t quarters, uint32_t halves,
                              uint32_t head_first, uint32_t heads, uint32_t output_base) {
    float correction[2u * TT_KV_MAX_PIECES][TT_GPT_OSS_QUERY_GROUP];
    float reciprocal[TT_GPT_OSS_QUERY_GROUP];
    // Quarters fill a run of positions at a time, in order: quarter q holds any of the positions once count passes q
    // runs, and more than attention_helper_runs() runs (so its helper ran) once count passes attention_helper_runs() x
    // quarters + q runs.
    const uint32_t helper_runs = halves ? attention_helper_runs() : 0u;
    uint32_t save[2u * TT_KV_MAX_PIECES];
    uint32_t used = 0u;
    for (uint32_t part = 0; part < quarters << halves; ++part) {
        const uint32_t runs = (part >> halves) + (part & halves ? helper_runs * quarters : 0u);
        if (count > runs * attention_quarter_run) {
            save[used++] = attention_save_addr(group, part, groups);
        }
    }
    FENCE(); // BRISC reads the statistics.
    for (uint32_t head = 0; head < TT_GPT_OSS_QUERY_GROUP; ++head) {
        const bool owned = head >= head_first && head < head_first + heads;
        float maximum = -__FLT_MAX__;
        float denominator = 0.0f;

        for (uint32_t i = 0; i < used && owned; ++i) {
            const volatile float *stats = (const volatile float *)(save[i] + attention_partial_output_bytes);
            maximum = __builtin_fmaxf(maximum, stats[head]);
        }
        for (uint32_t i = 0; i < used; ++i) {
            const volatile float *stats = (const volatile float *)(save[i] + attention_partial_output_bytes);
            const float c = owned ? exp_approx(stats[head] - maximum) : 0.0f;

            correction[i][head] = c;
            denominator = __builtin_fmaf(stats[TT_GPT_OSS_QUERY_GROUP + head], c, denominator);
        }
        reciprocal[head] = owned ? recip_approx(denominator) : 0.0f;
    }
    for (uint32_t i = 0; i < used; ++i) {
        attention_load_output(save[i]);
        attention_rescale_output(correction[i]);
        attention_save_output(save[0], i != 0u);
    }
    attention_load_output(save[0]);
    attention_output(output_base, reciprocal, heads, head_first);
}

// Online softmax over chunks of TT_ATTENTION_SCORE_CHUNK_TOKENS positions: each chunk's scores, its maxima, then
// the running denominator and output scaled to the new maxima before the chunk's weights and P.V add to them, all
// on the Tensix (the softmax state stays in Dst for the pass). The sink starts the maximum and the denominator.
// The pass's rows are `tokens` consecutive positions with `heads` query heads each, all of one KV head (row r is
// token r / heads, query head sink_first + r % heads); the first token attends `first_count` cache rows, each next one
// a row more. Eight rows at a time, their queries staged by attention_stage_query_faces, go through the Matrix Unit;
// each chunk's keys and values are read once for all of them. Each token's output heads go to output_base.
// With a spread cache this attends only quarter `quarter` of the positions (attention_quarter_rows), whose maximum
// starts at the sink and whose denominator has the sink's term only for quarter 0, and leaves each eight rows' result
// (output, maxima and denominators) in their save for attention_combine.
// With `preloaded` the chunk's keys and values are already in L1 (one chunk), and `face_row` is the first row's
// staged query faces (attention_faces). With `half` (one token, a spread cache) this attends only the quarter's first
// half (1, the shard's) or second half (2, its helper's: attention_first_half_rows; `cache`'s piece then starts at the
// half's first block), and saves as part 2 quarter + half - 1; only part 0 has the sink's term. With `save_groups`
// (a prefill batch split between a shard and its partner) the saves are laid out for that many groups of eight rows,
// these rows' from face_row's group on.
static void attention_pass(const KvCache &cache, uint32_t sink_first, uint32_t heads, uint32_t tokens,
                           uint32_t first_count, uint32_t output_base, uint32_t quarter = 0u, uint32_t face_row = 0u,
                           bool preloaded = false, uint32_t half = 0u, uint32_t save_groups = 0u) {
    volatile uint16_t *sinks = (volatile uint16_t *)TT_ATTENTION_SINK_L1_ADDR;
    const uint32_t quarters = cache.pieces;
    // Only 32 shards spread a cache (with an image per mapping, the 8-shard image has no split code).
    const bool split = MESH_SHARD_COUNT > TT_GPT_OSS_KV_HEADS && quarters > 1u;
    const uint32_t total = tokens * heads;
    const uint32_t groups = (total + 7u) / 8u;
    const uint32_t save_first = save_groups ? face_row / TT_GPT_OSS_QUERY_GROUP : 0u;
    const uint32_t save_stride = save_groups ? save_groups : groups;
    // With one set of eight rows, the output stays in Dst from chunk to chunk.
    const bool resident = total <= TT_GPT_OSS_QUERY_GROUP;
    uint32_t count[TT_ATTENTION_ROWS_MAX];
    float maximum[TT_ATTENTION_ROWS_MAX];
    float denominator[TT_ATTENTION_ROWS_MAX];
    uint32_t remaining[TT_GPT_OSS_QUERY_GROUP];
    float reciprocal[TT_GPT_OSS_QUERY_GROUP];
    const uint32_t part = half ? 2u * quarter + half - 1u : quarter;
    // The shard's half's positions (whole runs); the helper's are the rest.
    const uint32_t first_half =
        half ? attention_first_half_rows(attention_quarter_rows(first_count, quarter, quarters)) : 0u;

    // Rows past the pass's get a maximum no score reaches, so their P is zero.
    for (uint32_t row = 0; row < (total + 7u) / 8u * 8u; ++row) {
        const bool used = row < total;
        const uint32_t positions = first_count + row / heads;
        uint32_t rows = split ? attention_quarter_rows(positions, quarter, quarters) : positions;
        if (half) {
            rows = half == 1u ? first_half : rows - first_half;
        }
        count[row] = used ? rows : 0u;
        maximum[row] = used ? bf16_to_f32(sinks[sink_first + row % heads]) : __FLT_MAX__;
        denominator[row] = used && part == 0u ? 1.0f : 0.0f; // the sink's own term, exp(0)
    }
    const uint32_t last_count = count[total - 1u];
    attention_stats_load(maximum, denominator, groups);
    for (uint32_t chunk = 0; chunk < last_count; chunk += TT_ATTENTION_SCORE_CHUNK_TOKENS) {
        const uint32_t chunk_blocks = attention_blocks(attention_score_chunk_count(chunk, last_count));
        bool loaded = preloaded;

        if (chunk != 0u) {
            // The previous chunk's P.V has read its weights and V before they're overwritten.
            wait_tensix(WAIT_FPU | WAIT_UNPACK0);
        }
        bool second = false; // this group's scores came with the previous group's, from attention_pair_row
        for (uint32_t first = 0; first < total; first += TT_GPT_OSS_QUERY_GROUP) {
            const uint32_t rows = total - first < TT_GPT_OSS_QUERY_GROUP ? total - first : TT_GPT_OSS_QUERY_GROUP;
            const uint32_t rows_count = count[first + rows - 1u];
            const uint32_t save = attention_save_addr(save_first + first / TT_GPT_OSS_QUERY_GROUP, part, save_stride);
            const uint32_t stats = attention_stats_row + first;
            float *row_maximum = maximum + first;
            float *row_denominator = denominator + first;

            if (rows_count <= chunk) {
                continue;
            }
            const uint32_t chunk_count = attention_score_chunk_count(chunk, rows_count);
            const uint32_t blocks = attention_blocks(chunk_count);

            for (uint32_t row = 0; row < TT_GPT_OSS_QUERY_GROUP; ++row) {
                remaining[row] = count[first + row] > chunk ? count[first + row] - chunk : 0u;
            }
            // With a next group (whose rows end later, so it has this chunk's positions too), both groups' scores at
            // once, over the next group's blocks.
            const bool pair = !second && first + TT_GPT_OSS_QUERY_GROUP < total;
            const uint32_t pair_last =
                first + 2u * TT_GPT_OSS_QUERY_GROUP < total ? first + 2u * TT_GPT_OSS_QUERY_GROUP : total;
            if (!second) {
                attention_scores_setup(attention_faces(face_row + first), pair ? 2u : 1u);
            }
            sfpu_attention_max_start();
            if (chunk == 0u) { // the output rows accumulate from zero
                tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, attention_output_row / 16u));
                tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, attention_output_row / 16u + 1u));
            }
            if (!loaded) {
                // V's read (ID 1) runs behind K's (ID 0) during the scores; the chunk-start wait freed its buffer.
                // After the first chunk, K's read was issued when the previous chunk's scores were done.
                if (chunk == 0u) {
                    attention_load_blocks(cache, 0u, quarter, 0u, chunk_blocks, TT_ATTENTION_KEY_CHUNK_L1_ADDR,
                                          noc_id::blocking);
                }
                attention_load_blocks(cache, cache.value_offset, quarter, chunk / TT_ATTENTION_BLOCK_TOKENS,
                                      chunk_blocks, TT_ATTENTION_VALUE_CHUNK_L1_ADDR, noc_id::second);
                noc_wait_outstanding_id0();
            }
            // Rows end in order, so the first row's full blocks are every row's.
            const uint32_t full_blocks =
                (remaining[0] < chunk_count ? remaining[0] : chunk_count) / TT_ATTENTION_BLOCK_TOKENS;
            if (pair) {
                attention_scores_chunk<true>(
                    attention_blocks(attention_score_chunk_count(chunk, count[pair_last - 1u])));
            } else if (!second) {
                attention_scores_chunk<false>(blocks);
            }
            const uint32_t base = second ? attention_pair_row : 0u;
            attention_scores_maxima(base, full_blocks, blocks);
            if (full_blocks < blocks) {
                attention_scores_partial(remaining, full_blocks, blocks, base);
            }
            const uint32_t next = chunk + TT_ATTENTION_SCORE_CHUNK_TOKENS;
            if (!second && (pair ? pair_last : first + TT_GPT_OSS_QUERY_GROUP) >= total && next < last_count) {
                // The chunk's last scores are done with its keys: the next chunk's (ID 0) arrive during the softmax
                // and P.V.
                wait_tensix(WAIT_UNPACK0);
                attention_load_blocks(cache, 0u, quarter, next / TT_ATTENTION_BLOCK_TOKENS,
                                      attention_blocks(attention_score_chunk_count(next, last_count)),
                                      TT_ATTENTION_KEY_CHUNK_L1_ADDR, noc_id::blocking);
            }
            sfpu_attention_softmax(stats, chunk_count, second);
            second = pair;
            if (chunk != 0u) {
                if (!resident) {
                    attention_load_output(save);
                }
                attention_rescale_running();
            }
            if (!loaded) {
                noc_wait_outstanding_id(noc_id::second);
                loaded = true;
            }
            attention_values_chunk(blocks);
            if (resident) {
                continue;
            }
            if (chunk + TT_ATTENTION_SCORE_CHUNK_TOKENS < rows_count) {
                attention_save_output(save);
                continue;
            }
            attention_stats_read(stats, row_maximum, row_denominator);
            if (split) {
                attention_store_partial(save, row_maximum, row_denominator);
                continue;
            }
            for (uint32_t row = 0; row < TT_GPT_OSS_QUERY_GROUP; ++row) {
                reciprocal[row] = row < rows ? recip_approx(row_denominator[row]) : 0.0f;
            }
            wait_tensix(WAIT_FPU | WAIT_UNPACK0); // the P.V is done with the unpackers before they're reconfigured
            attention_matrix_end();
            attention_output(output_base + first * TT_GPT_OSS_HEAD_SIZE * sizeof(uint16_t), reciprocal, rows);
        }
    }
    if (resident) {
        attention_stats_read(attention_stats_row, maximum, denominator);
    }
    if (split) {
        wait_tensix(WAIT_FPU | WAIT_UNPACK0); // the last P.V is done with the unpackers before they're reused
        attention_matrix_end();
        if (resident && last_count != 0u) {
            attention_store_partial(attention_save_addr(save_first, part, save_stride), maximum, denominator);
        }
    } else if (resident) {
        for (uint32_t row = 0; row < TT_GPT_OSS_QUERY_GROUP; ++row) {
            reciprocal[row] = row < total ? recip_approx(denominator[row]) : 0.0f;
        }
        wait_tensix(WAIT_FPU | WAIT_UNPACK0); // the last P.V is done with the unpackers before they're reconfigured
        attention_matrix_end();
        attention_output(output_base, reciprocal, total);
    }
}

static DramRef make_dram_ref(uint32_t coord_addr, uint32_t src_addr) {
    DramRef ref;

    ref.coord = PHYS_RD32(coord_addr);
    ref.addr = PHYS_RD32(src_addr);
    return ref;
}

// A K or V row goes into its block's four faces, one 16-dimension slice each, in the piece's keys (values = 0) or
// values (values = cache.value_offset). The caller waits for the writes (ID 0).
[[gnu::noinline]] static void write_cache_vector(DramRef piece, uint32_t values, uint32_t piece_block, uint32_t row,
                                                 uint32_t l1_base) {
    constexpr uint32_t slice_bytes = TT_MVMUL_TILE_DIM * sizeof(uint16_t);
    const uint32_t lane_offset = row % TT_ATTENTION_BLOCK_TOKENS * slice_bytes;
    const uint32_t block_addr = piece.addr + values + piece_block * TT_ATTENTION_KEY_BLOCK_BYTES;

    for (uint32_t tile = 0; tile < attention_key_tiles; ++tile) {
        noc_write_from_l1_async(piece.coord, block_addr + tile * TT_ATTENTION_KEY_FACE_BYTES + lane_offset,
                                l1_base + tile * slice_bytes, slice_bytes);
    }
}

// The output projection's bias and first strips, read during attention's output gather.
static StripsAhead attention_output_read_ahead(volatile uint32_t *desc, uint32_t shard, uint32_t shard_count) {
    const uint32_t first_block = tt_residual_block_bound(shard, shard_count);
    const uint32_t block_count = tt_residual_block_bound(shard + 1u, shard_count) - first_block;
    const uint32_t offset = first_block * TT_MVMUL_TILE_DIM * sizeof(float);
    DramRef bias = desc_dram_ref(desc, TT_LAYER_REF_ATTENTION_OUTPUT_BIAS);
    const NextStrips next = {desc_dram_ref(desc, TT_LAYER_REF_ATTENTION_OUTPUT_WEIGHT), block_count};

    bias.addr += offset;
    mvmul_bf16_bias_read_ahead<DataFormat::FP32>(bias, block_count, TT_MOE_PROJECTED_L1_ADDR + offset);
    return mvmul_bf16_read_ahead(next, TT_GPT_OSS_QUERY_WIDTH);
}

static void run_attention_output_projection(DramRef weight, DramRef bias, uint32_t shard, uint32_t shard_count,
                                            StripsAhead ahead) {
    const uint32_t first_block = tt_residual_block_bound(shard, shard_count);
    const uint32_t block_count = tt_residual_block_bound(shard + 1u, shard_count) - first_block;
    const uint32_t offset = first_block * TT_MVMUL_TILE_DIM * sizeof(float);

    bias.addr += offset;
    mvmul_bf16_bias_dram<DataFormat::FP32>(weight, bias, TT_GPT_OSS_QUERY_WIDTH, block_count,
                                           TT_MOE_PROJECTED_L1_ADDR + offset, TT_ATTENTION_OUT_L1_ADDR, ahead);
}

// This shard's part of attention: `query_heads` query heads from query_head_first (all of one KV head), and its piece
// of the kv_group shards that share that KV head, peers group_first...
struct AttentionShard {
    uint32_t shard;
    uint32_t shard_count;
    uint32_t q_start;
    uint32_t q_end;
    uint32_t kv_start;
    uint32_t kv_end;
    uint32_t query_head_first;
    uint32_t query_heads;
    uint32_t kv_group;
    uint32_t piece;
    uint32_t group_first;
};

static AttentionShard attention_shard() {
    AttentionShard a;
    a.shard = mesh_shard_index();
    a.shard_count = MESH_SHARD_COUNT;
    a.q_start = tt_attention_block_bound(TT_QUERY_ROW_BLOCKS, a.shard, a.shard_count);
    a.q_end = tt_attention_block_bound(TT_QUERY_ROW_BLOCKS, a.shard + 1u, a.shard_count);
    a.kv_start = tt_attention_block_bound(TT_KV_ROW_BLOCKS, a.shard, a.shard_count);
    a.kv_end = tt_attention_block_bound(TT_KV_ROW_BLOCKS, a.shard + 1u, a.shard_count);
    a.query_head_first = a.q_start * TT_MVMUL_TILE_DIM / TT_GPT_OSS_HEAD_SIZE;
    a.query_heads = (a.q_end - a.q_start) * TT_MVMUL_TILE_DIM / TT_GPT_OSS_HEAD_SIZE;
    a.kv_group = a.shard_count > TT_GPT_OSS_KV_HEADS ? a.shard_count / TT_GPT_OSS_KV_HEADS : 1u;
    a.piece = a.shard % a.kv_group;
    a.group_first = (mesh_peer_index() / a.kv_group) * a.kv_group;
    return a;
}

// A token's queries, roped at TT_ATTENTION_QUERY_L1_ADDR (this shard's heads, or the KV head group's, gathered, when
// the cache is spread over the group), and its key and value, gathered from the KV head group and roped, into the
// cache rows at `position`.
static void attention_inputs(volatile uint32_t *desc, uint32_t cache_mask, uint32_t position, const AttentionShard &a,
                             StripsAhead q_ahead) {
    const KvCache cache = attention_cache(desc);
    const uint32_t query_slice = a.query_heads * TT_GPT_OSS_HEAD_SIZE * sizeof(uint16_t);
    const uint32_t bf16_block_bytes = TT_MVMUL_TILE_DIM * sizeof(uint16_t);
    const uint32_t f32_block_bytes = TT_MVMUL_TILE_DIM * sizeof(float);
    DramRef q_weight = desc_dram_ref(desc, TT_LAYER_REF_QUERY_WEIGHT);
    DramRef q_bias = desc_dram_ref(desc, TT_LAYER_REF_QUERY_BIAS);
    DramRef k_weight = desc_dram_ref(desc, TT_LAYER_REF_KEY_WEIGHT);
    DramRef k_bias = desc_dram_ref(desc, TT_LAYER_REF_KEY_BIAS);
    DramRef v_weight = desc_dram_ref(desc, TT_LAYER_REF_VALUE_WEIGHT);
    DramRef v_bias = desc_dram_ref(desc, TT_LAYER_REF_VALUE_BIAS);

    q_bias.addr += a.q_start * f32_block_bytes;
    k_bias.addr += a.kv_start * f32_block_bytes;
    v_bias.addr += a.kv_start * bf16_block_bytes;

    // Q reads K's first strips as it finishes, and K V's (their biases were read with Q's: attention_norm).
    const NextStrips k_next = {k_weight, a.kv_end - a.kv_start};
    const NextStrips v_next = {v_weight, a.kv_end - a.kv_start};
    StripsAhead ahead = mvmul_bf16_bias_dram<DataFormat::FP32>(q_weight, q_bias, TT_GPT_OSS_DIM, a.q_end - a.q_start,
                                                               TT_ATTENTION_QUERY_F32_L1_ADDR, TT_MVMUL_B_L1_ADDR,
                                                               q_ahead, q_ahead.count ? &k_next : nullptr);
    profile_stage(TT_PROFILE_QKV);
    sfpu_rope(TT_ATTENTION_QUERY_F32_L1_ADDR, TT_ATTENTION_QUERY_L1_ADDR + a.piece * query_slice, a.query_heads, true);

    profile_stage(TT_PROFILE_ROPE);
    const uint32_t key_piece = TT_ATTENTION_KEY_F32_L1_ADDR + a.piece * TT_MVMUL_TILE_DIM * sizeof(float);
    const uint32_t value_piece = TT_ATTENTION_VALUE_L1_ADDR + a.piece * TT_MVMUL_TILE_DIM * sizeof(uint16_t);
    ahead = mvmul_bf16_bias_dram<DataFormat::FP32>(k_weight, k_bias, TT_GPT_OSS_DIM, a.kv_end - a.kv_start, key_piece,
                                                   TT_MVMUL_B_L1_ADDR, ahead, ahead.count ? &v_next : nullptr);
    profile_stage(TT_PROFILE_QKV);
    mvmul_bf16_bias_dram<DataFormat::BF16>(v_weight, v_bias, TT_GPT_OSS_DIM, a.kv_end - a.kv_start, value_piece,
                                           TT_MVMUL_B_L1_ADDR, ahead);

    profile_stage(TT_PROFILE_QKV);
    if (a.kv_group > 1u) {
        // The pieces, then one barrier.
        if (cache.pieces > 1u) {
            allgather_group_send(TT_ATTENTION_QUERY_L1_ADDR, a.piece * query_slice, query_slice, a.group_first,
                                 a.kv_group);
        }
        allgather_group_send(TT_ATTENTION_KEY_F32_L1_ADDR, a.piece * TT_MVMUL_TILE_DIM * sizeof(float),
                             TT_MVMUL_TILE_DIM * sizeof(float), a.group_first, a.kv_group);
        allgather_group_range(TT_ATTENTION_VALUE_L1_ADDR, a.piece * TT_MVMUL_TILE_DIM * sizeof(uint16_t),
                              TT_MVMUL_TILE_DIM * sizeof(uint16_t), a.group_first, a.kv_group);
    }
    sfpu_rope(TT_ATTENTION_KEY_F32_L1_ADDR, TT_ATTENTION_KEY_L1_ADDR, 1u);
    profile_stage(TT_PROFILE_ROPE);
    // The shard whose piece holds the row writes it (piece 0's when the cache is one piece).
    const uint32_t row = position & cache_mask;
    uint32_t piece;
    uint32_t run;
    const uint32_t piece_block = attention_cache_block(cache, row / TT_ATTENTION_BLOCK_TOKENS, &piece, &run);
    if (a.piece == piece) {
        // Every peer finished reading the row this overwrites (position - window) before the previous token's
        // attention output gather completed.
        write_cache_vector(cache.piece[piece], 0u, piece_block, row, TT_ATTENTION_KEY_L1_ADDR);
        write_cache_vector(cache.piece[piece], cache.value_offset, piece_block, row, TT_ATTENTION_VALUE_L1_ADDR);
        noc_wait_outstanding_id0();
    }
}

// The token's owned queries (with `spread`, all eight of the group's) into rows 0... of an attention pass, then the
// group barrier after which the token's cache row (written by one of the group) can be read, and a peer may gather the
// next token's queries, key and value into this shard's buffers.
static void attention_stage_token(const AttentionShard &a, bool spread) {
    const volatile uint16_t *query = (const volatile uint16_t *)TT_ATTENTION_QUERY_L1_ADDR;
    const uint32_t heads = spread ? TT_GPT_OSS_QUERY_GROUP : a.query_heads;
    const uint32_t head = spread ? 0u : a.query_head_first % TT_GPT_OSS_QUERY_GROUP;

    attention_stage_query_faces(query + head * TT_GPT_OSS_HEAD_SIZE, attention_faces(0u), 0u, heads);
    if (a.kv_group > 1u) {
        allgather_group_range(0u, 0u, 0u, a.group_first, a.kv_group);
    }
}

// The layer's attention sinks (BF16, one a query head), read while the queries, keys and values are computed; the
// stage that attends waits for the read it is handed.
struct AttentionSinks {};
using SinksRead = l1::Pending<noc_id::second, AttentionSinks, uint16_t>;

static SinksRead attention_sinks_read(volatile uint32_t *desc) {
    const DramRef sinks = desc_dram_ref(desc, TT_LAYER_REF_ATTENTION_SINKS);
    const l1::Buf<AttentionSinks, uint16_t> sinks_l1 = {TT_ATTENTION_SINK_L1_ADDR};

    return noc_read_to_l1_async_id<noc_id::second>(l1::Dram<uint16_t>{sinks.coord, sinks.addr},
                                                   sinks_l1.slice(0u, TT_GPT_OSS_QUERY_HEADS));
}

// A decode token's second half of this shard's quarter to its helper (attention_helper): the staged query faces and
// the task (the layer, the position count, the first sink), then the task's sequence number. The shard's group
// barrier after its cache row write came first, so the helper reads only finished rows. Returns the sequence number
// the helper reports back when its result is in this shard's save for part 2 quarter + 1.
static uint32_t attention_helper_start(volatile uint32_t *desc, uint32_t count, uint32_t sink_first) {
    volatile uint32_t *task = (volatile uint32_t *)TT_L1_HELPER_TASK_ADDR;
    const uint32_t helper = PHYS_RD32(TT_L1_PARTNER_COORD_ADDR);
    const uint32_t sequence = PHYS_RD32(TT_L1_HELPER_SEQUENCE_ADDR) + 1u;

    PHYS_WR32(TT_L1_HELPER_SEQUENCE_ADDR, sequence);
    task[0] = (uint32_t)desc;
    task[1] = count;
    task[2] = sink_first;
    task[3] = sequence;
    FENCE();
    // The NoC reads the stores: the last (after the staged faces') is read back.
    while (PHYS_RD32(TT_L1_HELPER_TASK_ADDR + 3u * sizeof(uint32_t)) != sequence) {
    }
    noc_write_from_l1_async(helper, attention_faces(0u), attention_faces(0u), TT_ATTENTION_QUERY_FACE_BYTES);
    noc_write_from_l1(helper, TT_L1_HELPER_TASK_ADDR, TT_L1_HELPER_TASK_ADDR, 3u * sizeof(uint32_t));
    noc_write_from_l1_async(helper, TT_L1_HELPER_TASK_ADDR + 3u * sizeof(uint32_t),
                            TT_L1_HELPER_TASK_ADDR + 3u * sizeof(uint32_t), sizeof(uint32_t));
    return sequence;
}

// The helper tiles a shard has (the partner is helper 0).
static uint32_t prefill_helpers() {
    return PHYS_RD32(TT_L1_HELPER_COUNT_ADDR);
}

// Each helper's last task's sequence number (on a shard).
static uint32_t prefill_helper_sequence[TT_MAX_HELPERS];

static uint32_t prefill_helper_done(uint32_t helper) {
    return TT_L1_PREFILL_PARTNER_DONE_ADDR + helper * sizeof(uint32_t);
}

// A prefill task's words, named for its poster and the helper alike: the sequence number (sent last), the kind (0 or
// 1 an expert pass's inputs or down projections, with flags from bit 8; 2 attention; 3 K and V; 4 attention's
// combines), the layer descriptor, then the kind's words, in order.
namespace prefill_word {
constexpr uint32_t sequence = 0u, kind = 1u, desc = 2u;
namespace attention { // kind 2
constexpr uint32_t tokens = 3u, first = 4u, first_count = 5u, sink_first = 6u, end = 7u;
} // namespace attention
namespace combine { // kind 4
constexpr uint32_t tokens = 3u, first = 4u, first_count = 5u, head_first = 6u, heads = 7u, output = 8u, end = 9u;
} // namespace combine
namespace kv { // kind 3; a DramRef in two words, coord then addr
constexpr uint32_t count = 3u, k_weight = 4u, k_bias = 6u, v_weight = 8u, v_bias = 10u, key = 12u, value = 13u;
} // namespace kv
namespace pass { // kinds 0 and 1; from `rows` on, row << 2 | rank of each of the task's rows
constexpr uint32_t expert = 3u, count = 4u, stage = 5u, stage_coord = 6u, stage_src = 7u, rows = 8u;
} // namespace pass
} // namespace prefill_word
static_assert(prefill_word::kv::value < TT_PREFILL_TASK_WORDS);

// Prefill tasks to this shard's helpers (prefill_partner_task), one at a time a helper: prefill_partner_words waits for
// the helper to finish its last and returns the task words to fill from 1 on; prefill_partner_send sends them and
// `bytes` at `addr` to the same address (the last word filled, word `last` = `value`, read back first: the NoC reads
// the stores, and FENCE alone does not drain a BRISC store), then the task's sequence number, which it returns;
// prefill_partner_wait waits for the helper to report it. The words are staged in this shard's own task block, free
// again once a send returns.
static volatile uint32_t *prefill_partner_words(uint32_t helper = 0u) {
    l1_wait_equal(prefill_helper_done(helper), prefill_helper_sequence[helper]);
    return (volatile uint32_t *)TT_L1_PREFILL_TASK_ADDR;
}

[[gnu::noinline]] static uint32_t prefill_partner_send(uint32_t last, uint32_t value, uint32_t addr = 0u,
                                                       uint32_t bytes = 0u, uint32_t helper = 0u) {
    volatile uint32_t *task = (volatile uint32_t *)TT_L1_PREFILL_TASK_ADDR;
    const uint32_t partner = PHYS_RD32(TT_L1_HELPER_COORD_ADDR + helper * sizeof(uint32_t));
    while (task[last] != value) {
    }
    for (uint32_t done = 0; done < bytes; done += TT_NOC_MAX_BULK_BYTES) {
        noc_write_from_l1_async(partner, addr + done, addr + done,
                                bytes - done < TT_NOC_MAX_BULK_BYTES ? bytes - done : TT_NOC_MAX_BULK_BYTES);
    }
    // The words (and bytes) land before the sequence number does.
    noc_write_from_l1(partner, TT_L1_PREFILL_TASK_ADDR + 4u, TT_L1_PREFILL_TASK_ADDR + 4u, last * sizeof(uint32_t));
    const uint32_t sequence = ++prefill_helper_sequence[helper];
    task[prefill_word::sequence] = sequence;
    while (task[prefill_word::sequence] != sequence) {
    }
    noc_write_from_l1(partner, TT_L1_PREFILL_TASK_ADDR, TT_L1_PREFILL_TASK_ADDR, sizeof(uint32_t));
    return sequence;
}

static void prefill_partner_wait(uint32_t sequence, uint32_t helper = 0u) {
    l1_wait_reached(prefill_helper_done(helper), sequence);
}

// A prefill batch's tokens first...end - 1 of a full-attention pass to helper `helper` of this shard
// (prefill_partner_attention): their staged query faces, then the task (kind 2: the layer, the batch's tokens, first,
// first_count, the first sink, end). The shard's group barrier after the batch's cache rows came first.
[[gnu::cold]] static uint32_t prefill_partner_attention_post(volatile uint32_t *desc, uint32_t tokens, uint32_t first,
                                                             uint32_t end, uint32_t first_count, uint32_t sink_first,
                                                             uint32_t helper) {
    volatile uint32_t *task = prefill_partner_words(helper);
    task[prefill_word::kind] = 2u;
    task[prefill_word::desc] = uint32_t(desc);
    task[prefill_word::attention::tokens] = tokens;
    task[prefill_word::attention::first] = first;
    task[prefill_word::attention::first_count] = first_count;
    task[prefill_word::attention::sink_first] = sink_first;
    task[prefill_word::attention::end] = end;
    return prefill_partner_send(prefill_word::attention::end, end, attention_faces(first * TT_GPT_OSS_QUERY_GROUP),
                                (end - first) * TT_ATTENTION_QUERY_FACE_BYTES, helper);
}

// On a helper: the task's tokens first...end - 1 for its shard's quarter (the shard's piece), their saves into the
// shard's at the batch's layout; on one chip (a whole KV head's cache) their outputs into the shard's prefill attention
// output.
[[gnu::cold]] static void prefill_partner_attention(const volatile uint32_t *task, uint32_t worker) {
    volatile uint32_t *desc = (volatile uint32_t *)task[prefill_word::desc];
    const uint32_t tokens = task[prefill_word::attention::tokens];
    const uint32_t kept = task[prefill_word::attention::first];
    const uint32_t end = task[prefill_word::attention::end];
    const uint32_t quarter = mesh_shard_index() % (MESH_SHARD_COUNT / TT_GPT_OSS_KV_HEADS);
    SinksRead sinks = attention_sinks_read(desc);
    noc_wait_outstanding_id(sinks);
    FENCE(); // BRISC reads the sinks in attention_pass.
    if (MESH_SHARD_COUNT <= TT_GPT_OSS_KV_HEADS) {
        const uint32_t row_bytes = TT_GPT_OSS_QUERY_GROUP * TT_GPT_OSS_HEAD_SIZE * sizeof(uint16_t);
        const uint32_t output = TT_PREFILL_ATTENTION_OUT_L1_ADDR + kept * row_bytes;
        attention_pass(attention_cache(desc), task[prefill_word::attention::sink_first], TT_GPT_OSS_QUERY_GROUP,
                       end - kept, task[prefill_word::attention::first_count] + kept, output, 0u,
                       kept * TT_GPT_OSS_QUERY_GROUP);
        noc_write_from_l1_async(worker, output, output, (end - kept) * row_bytes);
        return;
    }
    attention_pass(attention_cache(desc), task[prefill_word::attention::sink_first], TT_GPT_OSS_QUERY_GROUP, end - kept,
                   task[prefill_word::attention::first_count] + kept, 0u, quarter, kept * TT_GPT_OSS_QUERY_GROUP, false,
                   0u, tokens);
    const uint32_t save = attention_save_addr(kept, quarter, tokens);
    const uint32_t bytes = (end - kept) * TT_ATTENTION_PARTIAL_BYTES;
    for (uint32_t done = 0; done < bytes; done += TT_NOC_MAX_BULK_BYTES) {
        noc_write_from_l1_async(worker, save + done, save + done,
                                bytes - done < TT_NOC_MAX_BULK_BYTES ? bytes - done : TT_NOC_MAX_BULK_BYTES);
    }
}

// A prefill batch's tokens first...end - 1 of a full-attention pass to helper `helper` to combine (kind 4: the layer,
// the batch's tokens, first, first_count, the shard's heads, the output, end), once the KV head group's quarters are
// in the shard's saves; the same tokens the helper attended.
[[gnu::cold]] static uint32_t prefill_partner_combine_post(volatile uint32_t *desc, uint32_t tokens, uint32_t first,
                                                           uint32_t end, uint32_t first_count, uint32_t head_first,
                                                           uint32_t heads, uint32_t output, uint32_t helper) {
    volatile uint32_t *task = prefill_partner_words(helper);
    task[prefill_word::kind] = 4u;
    task[prefill_word::desc] = uint32_t(desc);
    task[prefill_word::combine::tokens] = tokens;
    task[prefill_word::combine::first] = first;
    task[prefill_word::combine::first_count] = first_count;
    task[prefill_word::combine::head_first] = head_first;
    task[prefill_word::combine::heads] = heads;
    task[prefill_word::combine::output] = output;
    task[prefill_word::combine::end] = end;
    return prefill_partner_send(prefill_word::combine::end, end, 0u, 0u, helper);
}

// On a helper: the task's tokens' saves of every quarter read from the shard's, combined (attention_combine, as the
// shard would) and their outputs (the shard's heads) written into the shard's.
[[gnu::cold]] static void prefill_partner_combine(const volatile uint32_t *task, uint32_t worker) {
    namespace c = prefill_word::combine;
    const uint32_t tokens = task[c::tokens];
    const uint32_t first = task[c::first];
    const uint32_t end = task[c::end];
    const uint32_t heads = task[c::heads];
    const uint32_t row_bytes = heads * TT_GPT_OSS_HEAD_SIZE * sizeof(uint16_t);
    const uint32_t quarters = attention_cache((volatile uint32_t *)task[prefill_word::desc]).pieces;
    // The quarters that hold any of the last token's positions (attention_combine's).
    const uint32_t last_count = task[c::first_count] + end - 1u;
    for (uint32_t quarter = 0; quarter < quarters && last_count > quarter * attention_quarter_run; ++quarter) {
        const uint32_t save = attention_save_addr(first, quarter, tokens);
        const uint32_t bytes = (end - first) * TT_ATTENTION_PARTIAL_BYTES;
        for (uint32_t done = 0; done < bytes; done += TT_NOC_MAX_BULK_BYTES) {
            noc_read_to_l1_async(worker, save + done, save + done,
                                 bytes - done < TT_NOC_MAX_BULK_BYTES ? bytes - done : TT_NOC_MAX_BULK_BYTES);
        }
    }
    noc_wait_outstanding_id0();
    for (uint32_t token = first; token < end; ++token) {
        attention_combine(token, tokens, task[c::first_count] + token, quarters, 0u, task[c::head_first], heads,
                          task[c::output] + token * row_bytes);
    }
    noc_write_from_l1_async(worker, task[c::output] + first * row_bytes, task[c::output] + first * row_bytes,
                            (end - first) * row_bytes);
}

// Attention for `tokens` positions from `first_count` - 1 whose keys and values are in the cache and queries staged
// (`sinks`: their read, waited for here); each token's output heads (this shard's slice) to output_base, a slice
// apart. With a spread cache this shard attends its piece's quarter of the positions for all eight of the group's
// heads, the group exchanges the quarters' results, and each shard combines them for its own heads. With `helped`
// (decode) the quarter's second half goes to this shard's helper, whose result the shard sends beside its own;
// otherwise (prefill) its helpers attend the batch's later tokens (an even split over the group, the shard first),
// whose results the shard sends with its own. On one chip (one piece) the helpers write their tokens' outputs.
static void attention_tokens(volatile uint32_t *desc, SinksRead &sinks, uint32_t tokens, uint32_t first_count,
                             uint32_t output_base, const AttentionShard &a, bool helped = false) {
    const KvCache cache = attention_cache(desc);
    const uint32_t tiles = helped ? 1u : 1u + prefill_helpers();
    const auto split = [&](uint32_t tile) { return (tile * tokens + tiles - 1u) / tiles; };
    const uint32_t kept = split(1u);
    uint32_t upper[TT_MAX_HELPERS];

    noc_wait_outstanding_id(sinks);
    FENCE(); // BRISC reads the sinks in attention_pass.
    profile_stage(TT_PROFILE_KVCACHE);
    if (MESH_SHARD_COUNT <= TT_GPT_OSS_KV_HEADS || cache.pieces == 1u) {
        // Across chips one piece is a decode token's sliding layer, which keeps its tokens.
        const uint32_t helpers = MESH_SHARD_COUNT <= TT_GPT_OSS_KV_HEADS ? tiles - 1u : 0u;
        for (uint32_t helper = 0; helper < helpers; ++helper) {
            const uint32_t first = split(1u + helper);
            const uint32_t end = split(2u + helper);
            upper[helper] = first < end ? prefill_partner_attention_post(desc, tokens, first, end, first_count,
                                                                         a.query_head_first, helper)
                                        : 0u;
        }
        attention_pass(cache, a.query_head_first, a.query_heads, helpers ? kept : tokens, first_count, output_base);
        for (uint32_t helper = 0; helper < helpers; ++helper) {
            prefill_partner_wait(upper[helper], helper);
        }
        return;
    }
    const uint32_t head_first = a.query_head_first % TT_GPT_OSS_QUERY_GROUP;
    const uint32_t sink_first = a.query_head_first - head_first;
    const uint32_t halves = helped ? 1u : 0u;
    // The helper runs once the quarter holds more than attention_helper_runs() runs (attention_first_half_rows).
    const bool helper =
        helped && first_count > (attention_helper_runs() * cache.pieces + a.piece) * attention_quarter_run;
    const uint32_t sequence = helper ? attention_helper_start(desc, first_count, sink_first) : 0u;
    for (uint32_t helper = 0; helper + 1u < tiles; ++helper) {
        const uint32_t first = split(1u + helper);
        const uint32_t end = split(2u + helper);
        upper[helper] = first < end
                            ? prefill_partner_attention_post(desc, tokens, first, end, first_count, sink_first, helper)
                            : 0u;
    }
    attention_pass(cache, sink_first, TT_GPT_OSS_QUERY_GROUP, kept, first_count, 0u, a.piece, 0u, false, halves,
                   tokens);
    if (helper) {
        l1_wait_equal(TT_L1_HELPER_DONE_ADDR, sequence);
    }
    for (uint32_t helper = 0; helper + 1u < tiles; ++helper) {
        prefill_partner_wait(upper[helper], helper);
    }
    // Each result is stored and read back before its arrival increments, and this shard combines only after every
    // arrival. A peer's next results can't come early: every peer first waits at an output gather for this shard's
    // outputs, each packed after the combine read the results. Nor can the helper's: its next task follows the next
    // combine.
    allgather_group_range(TT_ATTENTION_OUTPUT_SAVE_L1_ADDR, (a.piece << halves) * tokens * TT_ATTENTION_PARTIAL_BYTES,
                          (helper ? 2u : 1u) * tokens * TT_ATTENTION_PARTIAL_BYTES, a.group_first, a.kv_group);
    // Each helper combines the tokens it attended, this shard the rest.
    for (uint32_t helper = 0; helper + 1u < tiles; ++helper) {
        const uint32_t first = split(1u + helper);
        const uint32_t end = split(2u + helper);
        upper[helper] = first < end ? prefill_partner_combine_post(desc, tokens, first, end, first_count, head_first,
                                                                   a.query_heads, output_base, helper)
                                    : 0u;
    }
    for (uint32_t token = 0; token < kept; ++token) {
        const uint32_t output = output_base + token * a.query_heads * TT_GPT_OSS_HEAD_SIZE * sizeof(uint16_t);
        attention_combine(token, tokens, first_count + token, cache.pieces, halves, head_first, a.query_heads, output);
    }
    for (uint32_t helper = 0; helper + 1u < tiles; ++helper) {
        prefill_partner_wait(upper[helper], helper);
    }
}

// A helper tile's loop: each decode task from its shard (attention_helper_start, 32 shards) attends the second half of
// the shard's quarter, stores the result in the shard's save for part 2 quarter + 1, then reports the task's sequence
// number in the shard's TT_L1_HELPER_DONE_ADDR. A helper never joins the shards' barriers or exchanges.
static void prefill_partner_task(const volatile uint32_t *task);

[[noreturn, gnu::noinline]] static void attention_helper() {
    const volatile uint32_t *task = (const volatile uint32_t *)TT_L1_HELPER_TASK_ADDR;
    const uint32_t quarter = (mesh_shard_index() - TT_MAX_GLOBAL_SHARDS) % (MESH_SHARD_COUNT / TT_GPT_OSS_KV_HEADS);
    const uint32_t shard = PHYS_RD32(TT_L1_PARTNER_COORD_ADDR);
    const uint32_t save = attention_save_addr(0u, 2u * quarter + 1u, 1u);
    uint32_t done = 0u; // the host zeroed the task; a shard's first may already have arrived
    const volatile uint32_t *prefill_task = (const volatile uint32_t *)TT_L1_PREFILL_TASK_ADDR;
    uint32_t prefill_done = 0u; // likewise

    for (;;) {
        while (task[3] == done && prefill_task[prefill_word::sequence] == prefill_done) {
            FENCE();
        }
        if (prefill_task[prefill_word::sequence] != prefill_done) {
            prefill_done = prefill_task[prefill_word::sequence];
            FENCE(); // the task's other words arrived before its sequence number
            prefill_partner_task(prefill_task);
            continue;
        }
        done = task[3];
        FENCE(); // the task's other words and the query faces arrived before its sequence number
        volatile uint32_t *desc = (volatile uint32_t *)task[0];
        SinksRead sinks = attention_sinks_read(desc);
        noc_wait_outstanding_id(sinks);
        FENCE(); // BRISC reads the sinks in attention_pass.
        // The quarter's blocks from the helper's half on: the shard's half is whole runs, which are consecutive in
        // the quarter's piece.
        KvCache cache = attention_cache(desc);
        const uint32_t count = task[1];
        cache.piece[quarter].addr += attention_first_half_rows(attention_quarter_rows(count, quarter, cache.pieces)) /
                                     TT_ATTENTION_BLOCK_TOKENS * TT_ATTENTION_KEY_BLOCK_BYTES;
        attention_pass(cache, task[2], TT_GPT_OSS_QUERY_GROUP, 1u, count, 0u, quarter, 0u, false, 2u);
        noc_write_from_l1(shard, save, save, TT_ATTENTION_PARTIAL_BYTES);
        PHYS_WR32(TT_L1_HELPER_DONE_ADDR, done);
        FENCE();
        while (PHYS_RD32(TT_L1_HELPER_DONE_ADDR) != done) {
        }
        noc_write_from_l1(shard, TT_L1_HELPER_DONE_ADDR, TT_L1_HELPER_DONE_ADDR, sizeof(uint32_t));
    }
}

// The shard's slice of a token's attention output to every shard.
static void attention_gather_output(uint32_t output_base, const AttentionShard &a) {
    const uint32_t attended_slice = a.query_heads * TT_GPT_OSS_HEAD_SIZE * sizeof(uint16_t);
    const uint32_t peers = MESH_PEER_COUNT;
    const uint32_t chip_first = a.shard - a.shard % peers;

    allgather_range(output_base, a.shard * attended_slice, attended_slice);
    exchange_across_chips(output_base, chip_first * attended_slice, peers * attended_slice, 0u, 1u);
    profile_stage(TT_PROFILE_ATTENTION);
}

// Decode (no rows) reads the output projection's first strips during the output gather and returns them.
static StripsAhead attention_phase(volatile uint32_t *desc, uint32_t cache_mask, uint32_t position, uint32_t count,
                                   StripsAhead q_ahead) {
    const AttentionShard a = attention_shard();
    const uint32_t output_base = TT_ATTENTION_OUT_L1_ADDR;
    const uint32_t attended_slice = a.query_heads * TT_GPT_OSS_HEAD_SIZE * sizeof(uint16_t);

    SinksRead sinks = attention_sinks_read(desc);
    attention_inputs(desc, cache_mask, position, a, q_ahead);
    attention_stage_token(a, cache_mask == attention_full_cache_mask && a.kv_group > 1u);
    attention_tokens(desc, sinks, 1u, count, output_base + a.shard * attended_slice, a, true);
    const StripsAhead o_ahead = attention_output_read_ahead(desc, a.shard, a.shard_count);
    attention_gather_output(output_base, a);
    return o_ahead;
}

// The attention norm, reading Q's, K's and V's biases and Q's first strips meanwhile.
static StripsAhead attention_norm(volatile uint32_t *desc) {
    const AttentionShard a = attention_shard();
    DramRef q_bias = desc_dram_ref(desc, TT_LAYER_REF_QUERY_BIAS);
    DramRef k_bias = desc_dram_ref(desc, TT_LAYER_REF_KEY_BIAS);
    DramRef v_bias = desc_dram_ref(desc, TT_LAYER_REF_VALUE_BIAS);
    const NextStrips q = {desc_dram_ref(desc, TT_LAYER_REF_QUERY_WEIGHT), a.q_end - a.q_start};

    q_bias.addr += a.q_start * TT_MVMUL_TILE_DIM * sizeof(float);
    k_bias.addr += a.kv_start * TT_MVMUL_TILE_DIM * sizeof(float);
    v_bias.addr += a.kv_start * TT_MVMUL_TILE_DIM * sizeof(uint16_t);
    mvmul_bf16_bias_read_ahead<DataFormat::FP32>(q_bias, a.q_end - a.q_start, TT_ATTENTION_QUERY_F32_L1_ADDR);
    mvmul_bf16_bias_read_ahead<DataFormat::FP32>(
        k_bias, a.kv_end - a.kv_start, TT_ATTENTION_KEY_F32_L1_ADDR + a.piece * TT_MVMUL_TILE_DIM * sizeof(float));
    mvmul_bf16_bias_read_ahead<DataFormat::BF16>(
        v_bias, a.kv_end - a.kv_start, TT_ATTENTION_VALUE_L1_ADDR + a.piece * TT_MVMUL_TILE_DIM * sizeof(uint16_t));
    return rms_norm_to_bf16_vector((volatile float *)TT_MOE_RESIDUAL_L1_ADDR,
                                   desc_dram_ref(desc, TT_LAYER_REF_ATTENTION_NORM), TT_MVMUL_B_L1_ADDR,
                                   TT_RMS_SCALAR_L1_ADDR, &q);
}

static bool attention_is_sliding(uint32_t layer_index) {
    return (layer_index & 1u) == 0u;
}

static uint32_t attention_first_token(uint32_t layer_index, uint32_t position) {
    const uint32_t sliding_window = TT_GPT_OSS_SLIDING_WINDOW;
    uint32_t first = 0u;

    if (attention_is_sliding(layer_index) && position + 1u > sliding_window) {
        first = position + 1u - sliding_window;
    }
    return first;
}

static void layer(volatile uint32_t *desc, uint32_t cache_mask, uint32_t position, uint32_t attention_count) {
    DramRef post_norm = desc_dram_ref(desc, TT_LAYER_REF_POST_ATTENTION_NORM);
    DramRef o_weight = desc_dram_ref(desc, TT_LAYER_REF_ATTENTION_OUTPUT_WEIGHT);
    DramRef o_bias = desc_dram_ref(desc, TT_LAYER_REF_ATTENTION_OUTPUT_BIAS);
    const uint32_t shard = mesh_shard_index();
    const uint32_t shard_count = MESH_SHARD_COUNT;

    const StripsAhead q_ahead = attention_norm(desc);
    profile_stage(TT_PROFILE_NORM);
    const StripsAhead o_ahead = attention_phase(desc, cache_mask, position, attention_count, q_ahead);

    run_attention_output_projection(o_weight, o_bias, shard, shard_count, o_ahead);
    profile_stage(TT_PROFILE_PROJECT);
    moe(post_norm, desc);
}

static void layers(uint32_t position, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) {
        volatile uint32_t *desc = (volatile uint32_t *)(TT_LAYER_DESC_L1_ADDR + i * TT_LAYER_DESC_BYTES);
        const uint32_t attention_count = position + 1u - attention_first_token(i, position);
        const uint32_t cache_mask = attention_is_sliding(i) ? attention_ring_cache_mask : attention_full_cache_mask;

        layer(desc, cache_mask, position, attention_count);
    }
}

static void final_logits(uint32_t first_block, uint32_t block_count) {
    DramRef output_norm = make_dram_ref(TT_L1_TOKEN_OUTPUT_NORM_COORD_ADDR, TT_L1_TOKEN_OUTPUT_NORM_SRC_ADDR);
    DramRef output_weight = make_dram_ref(TT_L1_TOKEN_OUTPUT_WEIGHT_COORD_ADDR, TT_L1_TOKEN_OUTPUT_WEIGHT_SRC_ADDR);
    DramRef logits = make_dram_ref(TT_L1_TOKEN_LOGITS_COORD_ADDR, TT_L1_TOKEN_LOGITS_SRC_ADDR);
    const uint64_t logits_addr = (uint64_t(PHYS_RD32(TT_L1_TOKEN_LOGITS_MID_ADDR)) << 32) | logits.addr;
    const uint32_t chunk_rows = (TT_SWIGLU_GATE_L1_ADDR - TT_BF16_MVMUL_OUT_L1_ADDR) / sizeof(float);
    const uint32_t chunk_blocks = chunk_rows / TT_MVMUL_TILE_DIM;
    const uint32_t k_tiles = TT_GPT_OSS_DIM / TT_MVMUL_TILE_DIM;
    const uint32_t block_bytes = k_tiles * TT_MVMUL_BF16_A_TILE_BYTES;

    // Each chunk's first strips are read during the norm, or the chunk before it.
    const uint32_t end_block = first_block + block_count;
    NextStrips next = {output_weight, block_count < chunk_blocks ? block_count : chunk_blocks};
    StripsAhead ahead = rms_norm_to_bf16_vector((volatile float *)TT_MOE_RESIDUAL_L1_ADDR, output_norm,
                                                TT_MVMUL_B_L1_ADDR, TT_RMS_SCALAR_L1_ADDR, &next);

    for (uint32_t block = first_block; block < end_block; block += chunk_blocks) {
        const DramRef chunk_weight = next.weight;
        const uint32_t current_blocks = next.blocks;
        const uint32_t current_rows = current_blocks * TT_MVMUL_TILE_DIM;
        const uint32_t next_block = block + current_blocks;

        next.weight.addr += current_blocks * block_bytes;
        next.blocks = end_block - next_block < chunk_blocks ? end_block - next_block : chunk_blocks;
        ahead =
            mvmul_bf16_fp32_dram(chunk_weight, TT_GPT_OSS_DIM, current_blocks, ahead, next.blocks ? &next : nullptr);
        noc_write_from_l1_wide_async(logits.coord, logits_addr + block * TT_MVMUL_TILE_DIM * sizeof(float),
                                     TT_BF16_MVMUL_OUT_L1_ADDR, current_rows * sizeof(float));
        noc_wait_outstanding_id0();
    }
}

static void final_logits_shard() {
    const uint32_t shard = mesh_shard_index();
    const uint32_t shard_count = MESH_SHARD_COUNT;
    const uint32_t first_block = tt_logits_block_bound(shard, shard_count);
    const uint32_t block_count = tt_logits_block_bound(shard + 1u, shard_count) - first_block;

    final_logits(first_block, block_count);
}

static void load_token_embedding(uint32_t token) {
    volatile uint16_t *input = (volatile uint16_t *)TT_RMS_WEIGHT_L1_ADDR;
    volatile float *output = (volatile float *)TT_MOE_RESIDUAL_L1_ADDR;
    const uint32_t shard = mesh_shard_index();
    const uint32_t shard_count = MESH_SHARD_COUNT;
    const uint32_t first = residual_first(shard, shard_count);
    const uint32_t elements = residual_elements(shard, shard_count);
    const uint32_t dst = TT_RMS_WEIGHT_L1_ADDR + first * sizeof(uint16_t);
    if (shard_count > TT_MAX_SHARDS) {
        const uint64_t base =
            uint64_t(PHYS_RD32(TT_L1_EMBEDDING_DMA_ADDR)) | (uint64_t(PHYS_RD32(TT_L1_EMBEDDING_DMA_ADDR + 4u)) << 32);
        const uint64_t address = base + (uint64_t(token) * TT_GPT_OSS_DIM + first) * sizeof(uint16_t);
        noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_MID), uint32_t(address >> 32));
        noc_read_to_l1(19u | (24u << 6), uint32_t(address), dst, elements * sizeof(uint16_t));
        noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_MID), 0u);
    } else {
        const uint32_t rows_per_stripe = TT_GPT_OSS_VOCAB / shard_count;
        const uint32_t stripe = token / rows_per_stripe;
        const uint32_t ref_addr = TT_L1_EMBEDDING_STRIPE_ADDR + stripe * 8u;
        const DramRef embeddings = make_dram_ref(ref_addr, ref_addr + 4u);
        const uint32_t offset = (token % rows_per_stripe) * TT_GPT_OSS_DIM * sizeof(uint16_t);
        noc_read_to_l1(embeddings.coord, embeddings.addr + offset + first * sizeof(uint16_t), dst,
                       elements * sizeof(uint16_t));
    }
    FENCE(); // BRISC widens the embedding below.
    for (uint32_t i = first; i < first + elements; ++i) {
        output[i] = bf16_to_f32(input[i]);
    }
}

static void token(uint32_t token_index, uint32_t position, uint32_t layer_count, uint32_t flags) {
    const DramRef rope = make_dram_ref(TT_L1_ROPE_COORD_ADDR, TT_L1_ROPE_SRC_ADDR);
    // The position's RoPE tables, read under the embedding's NOC ID: its wait covers both.
    noc_read_to_l1_async(rope.coord, rope.addr + position * TT_PREFILL_ROPE_BYTES, TT_ROPE_COS_L1_ADDR,
                         TT_PREFILL_ROPE_BYTES);
    load_token_embedding(token_index);
    profile_stage(TT_PROFILE_EMBED);
    layers(position, layer_count);
    if (flags & TT_TOKEN_FLAG_LOGITS) {
        final_logits_shard();
        profile_stage(TT_PROFILE_LOGITS);
    }
}

// Prefill's buffers (tt_prefill_layout), constants of the image's mapping.
static constexpr TtPrefillLayout prefill_layout = tt_prefill_layout(MESH_SHARD_COUNT);

// This shard's prefill staging in DRAM, `offset` bytes in: each prompt token's post-attention norm output, then each
// one's four down projection slices, then each one's owned residual slice (between layers).
static DramRef prefill_stage(uint32_t offset) {
    DramRef ref = make_dram_ref(TT_L1_PREFILL_STAGE_COORD_ADDR, TT_L1_PREFILL_STAGE_SRC_ADDR);
    ref.addr += offset;
    return ref;
}

[[gnu::noinline]] static uint32_t prefill_slot_bytes() {
    return residual_elements(mesh_shard_index(), MESH_SHARD_COUNT) * sizeof(float);
}

[[gnu::noinline]] static DramRef prefill_residual_stage(uint32_t token) {
    return prefill_stage(TT_PREFILL_MAX_TOKENS * (TT_GPT_OSS_DIM * sizeof(uint16_t) + 4u * prefill_layout.down_bytes) +
                         token * prefill_slot_bytes());
}

// A batch's residual slots in L1: row `row`'s owned slice.
static uint32_t prefill_residual_slot(uint32_t row) {
    return prefill_layout.residual + row * prefill_slot_bytes();
}

// Tokens first...first + count - 1's slots between DRAM and the batch's (rows 0...), in commands of at most
// TT_NOC_MAX_BULK_BYTES under NOC ID 0, once the caller has waited for the batch slots' earlier traffic. A load is
// complete (with everything else under ID 0) when it returns.
static void prefill_residuals(uint32_t first, uint32_t count, bool save) {
    const DramRef stage = prefill_residual_stage(first);
    const uint32_t bytes = count * prefill_slot_bytes();
    for (uint32_t done = 0; done < bytes; done += TT_NOC_MAX_BULK_BYTES) {
        const uint32_t size = bytes - done < TT_NOC_MAX_BULK_BYTES ? bytes - done : TT_NOC_MAX_BULK_BYTES;
        if (save) {
            noc_write_from_l1_async(stage.coord, stage.addr + done, prefill_layout.residual + done, size);
        } else {
            noc_read_to_l1_async(stage.coord, stage.addr + done, prefill_layout.residual + done, size);
        }
    }
    if (!save) {
        noc_wait_outstanding_id0();
    }
}

// Two BF16 vectors, alternating between consecutive tokens (a peer may already be gathering into the next one's).
static constexpr uint32_t prefill_vector(uint32_t row) {
    return TT_PREFILL_STAGE_L1_ADDR + (row & 1u) * TT_PREFILL_VECTOR_BYTES;
}

// The batch's token groups of matvec inputs, after the two vectors.
static constexpr uint32_t prefill_groups_addr = TT_PREFILL_STAGE_L1_ADDR + 2u * TT_PREFILL_VECTOR_BYTES;

static uint32_t prefill_group_input() {
    return prefill_groups_addr;
}

static constexpr uint32_t prefill_row_output(uint32_t row) {
    return prefill_layout.row_output + row * prefill_layout.row_output_bytes;
}

// A batch's norm output (BF16), or an expert pass's input, in slot `slot`.
static constexpr uint32_t prefill_input_bytes = TT_GPT_OSS_DIM * sizeof(uint16_t);

static constexpr uint32_t prefill_moe_input(uint32_t slot) {
    return TT_PREFILL_MOE_INPUT_L1_ADDR + slot * prefill_input_bytes;
}

// Prefill's norms, eight rows a group (one a local peer: its owner), a batch's two groups in two sets of buffers: the
// owner's row input (the whole row, FP32) and the norm weights (the weights' unpack counts from the input, at most 256
// rows of 64 values on). Across chips the batch's rows go in one exchange: past decode's residual (which the token
// embeddings use), the couriers' chip stage (every row's chip slices, a slice apart), then each tile's own slices of
// the rows. Their scalars alternate as the vectors do.
static constexpr uint32_t prefill_norm_rows = 8u;
static constexpr uint32_t prefill_norm_set = 0x6000u;
static constexpr uint32_t prefill_norm_weight_offset = 0x3000u;
static constexpr uint32_t prefill_norm_stage_offset = 0x12000u;
static constexpr uint32_t prefill_norm_own_offset = 0x1D400u;
// A shard's residual slice, rounded up to 512 bytes.
static constexpr uint32_t prefill_norm_own_bytes =
    (tt_residual_blocks_max(MESH_SHARD_COUNT) * TT_MVMUL_TILE_DIM * sizeof(float) + 511u) & ~511u;
static constexpr uint32_t prefill_norm_chip_bytes =
    TT_GPT_OSS_DIM * sizeof(float) / (MESH_SHARD_COUNT / MESH_PEER_COUNT);
static_assert(TT_PREFILL_NORM_INPUT_L1_ADDR >= TT_RMS_SCALAR_L1_ADDR + 2u * TT_MAX_SHARDS * sizeof(float));
static_assert(MESH_SHARD_COUNT == MESH_PEER_COUNT ||
              TT_PREFILL_NORM_INPUT_L1_ADDR + prefill_norm_own_offset + TT_MVMUL_ROWS_MAX * prefill_norm_own_bytes <=
                  TT_PREFILL_MOE_INPUT_L1_ADDR);
static_assert(TT_PREFILL_NORM_INPUT_L1_ADDR + 2u * prefill_norm_set <= TT_MOE_RESIDUAL_L1_ADDR &&
              TT_MOE_RESIDUAL_L1_ADDR + residual.bytes <= TT_PREFILL_NORM_INPUT_L1_ADDR + prefill_norm_stage_offset);
static_assert(TT_GPT_OSS_DIM * sizeof(float) <= prefill_norm_weight_offset);
static_assert(prefill_norm_weight_offset + TT_GPT_OSS_DIM * sizeof(float) <= prefill_norm_set);
static_assert(MESH_SHARD_COUNT == MESH_PEER_COUNT ||
              prefill_norm_stage_offset + TT_MVMUL_ROWS_MAX * prefill_norm_chip_bytes <= prefill_norm_own_offset);
static_assert(prefill_norm_weight_offset / (64u * sizeof(float)) + (TT_GPT_OSS_DIM + 63u) / 64u <= 256u);
static_assert(TT_MVMUL_ROWS_MAX <= 2u * prefill_norm_rows && prefill_norm_rows <= MESH_PEER_COUNT &&
              TT_MVMUL_ROWS_MAX * 2880u <= TT_PCIE_STAGE_BYTES);

static constexpr uint32_t prefill_norm_set_base(uint32_t row) {
    return TT_PREFILL_NORM_INPUT_L1_ADDR + row / prefill_norm_rows % 2u * prefill_norm_set;
}

static constexpr uint32_t prefill_norm_input(uint32_t row) {
    return prefill_norm_set_base(row);
}

static constexpr uint32_t prefill_norm_weight(uint32_t row) {
    return prefill_norm_set_base(row) + prefill_norm_weight_offset;
}

static constexpr uint32_t prefill_norm_own(uint32_t row) {
    return TT_PREFILL_NORM_INPUT_L1_ADDR + prefill_norm_own_offset + row * prefill_norm_own_bytes;
}

static constexpr uint32_t prefill_norm_scalars(uint32_t row) {
    return TT_RMS_SCALAR_L1_ADDR + (row & 1u) * TT_MAX_SHARDS * sizeof(float);
}

// A batch's `rows` rows: each one's residual slice (in the batch's slots, or with `token`, the batch's first, read from
// the rows' saved residuals in DRAM into this tile's own slices) sent to the row's owner (local peer row % 8) and into
// every courier's chip stage, and the chip stage posted to the other chips (exchange_send; prefill_norms finishes it).
// Returns whether it posted (otherwise it copies nothing, and each row is normalized by every peer,
// prefill_norm_group).
static bool prefill_norm_post(uint32_t rows, uint32_t token = ~0u) {
    const uint32_t shard = mesh_shard_index();
    const uint32_t peers = MESH_PEER_COUNT;
    const uint32_t couriers = MESH_SHARD_COUNT / peers - 1u;
    const uint32_t bytes = prefill_slot_bytes();
    if (!couriers || rows < 2u) {
        return false;
    }
    for (uint32_t i = 0; i < rows && token != ~0u; ++i) {
        const DramRef slot = prefill_residual_stage(token + i);
        noc_read_to_l1_async(slot.coord, slot.addr, prefill_norm_own(i), bytes);
    }
    if (token != ~0u) {
        noc_wait_outstanding_id0();
    }
    const uint32_t owned = residual_first(shard, MESH_SHARD_COUNT) * sizeof(float);
    const uint32_t chip_offset = residual_first(shard - shard % peers, MESH_SHARD_COUNT) * sizeof(float);
    const uint32_t stage = TT_PREFILL_NORM_INPUT_L1_ADDR + prefill_norm_stage_offset;
    for (uint32_t i = 0; i < rows; ++i) {
        const uint32_t source = token == ~0u ? prefill_residual_slot(i) : prefill_norm_own(i);
        noc_write_from_l1_async<true>(mesh_peer_coord(i % peers), prefill_norm_input(i) + owned, source, bytes);
        for (uint32_t courier = 0; courier < couriers; ++courier) {
            noc_write_from_l1_async<true>(mesh_peer_coord(courier),
                                          stage + i * prefill_norm_chip_bytes + owned - chip_offset, source, bytes);
        }
    }
    noc_wait_cmd_accepted(NOC_WRITE_CMD_BUF);
    noc_wait_outstanding_id0();
    allgather_barrier();
    // The chip stage's slices go out as the pieces at `chip_offset` of a row: each lands at its owner's row input
    // there.
    exchange_send(stage - chip_offset, chip_offset, prefill_norm_chip_bytes, prefill_norm_chip_bytes, rows,
                  TT_PCIE_STAGE_ADDR, 1u);
    return true;
}

// The norms of slots first...end - 1 (BF16, into prefill_moe_input). Posted, each row is normalized by its owner
// alone, which then sends the output to the other local peers, and with `barrier` (the batch's last group) waits for
// theirs (without, its sends are acked before the last group's barrier); otherwise every peer takes part in every
// row's.
static void prefill_norm_group(DramRef weight, uint32_t first, uint32_t end, bool posted, bool barrier) {
    if (!posted) {
        const uint32_t owned = residual_first(mesh_shard_index(), MESH_SHARD_COUNT) * sizeof(float);
        for (uint32_t row = first; row < end; ++row) {
            noc_write_from_l1(noc_own_coord(), prefill_norm_input(row) + owned, prefill_residual_slot(row),
                              prefill_slot_bytes());
            rms_norm_to_bf16_vector((volatile float *)prefill_norm_input(row), weight, prefill_moe_input(row),
                                    prefill_norm_scalars(row), nullptr, false, prefill_norm_weight(row));
        }
        return;
    }
    const uint32_t row = first + mesh_peer_index();
    const bool owner = row < end;
    if (owner) {
        rms_norm_to_bf16_vector((volatile float *)prefill_norm_input(row), weight, prefill_moe_input(row),
                                prefill_norm_scalars(row), nullptr, true, prefill_norm_weight(row));
    }
    if (barrier) {
        allgather_group_range(prefill_moe_input(row), 0u, owner ? prefill_input_bytes : 0u, 0u, MESH_PEER_COUNT);
    } else if (owner) {
        allgather_group_send(prefill_moe_input(row), 0u, prefill_input_bytes, 0u, MESH_PEER_COUNT);
        peer_writes_wait();
    }
}

// The next batch's norms (the first of tokens first...first + count - 1), posted from their saved residuals while the
// current batch still computes: across chips, its gather and exchange are then in flight under that work, and the
// batch's prefill_norms finishes them. Only between exchanges, and while nothing else uses the norm buffers. Returns
// whether it posted (prefill_norms' `posted`).
static bool prefill_norms_ahead(uint32_t first, uint32_t count) {
    return MESH_SHARD_COUNT > MESH_PEER_COUNT &&
           prefill_norm_post(count < prefill_layout.rows ? count : prefill_layout.rows, first);
}

// The norms of a batch's `count` rows (their residual slices in the batch's slots; BF16 into prefill_moe_input): the
// rows' gather and exchange (one for the batch), then eight rows a group. `posted`: prefill_norms_ahead posted them.
static void prefill_norms(DramRef weight, uint32_t count, bool posted = false) {
    const bool gathered = posted || prefill_norm_post(count);
    if (gathered) {
        exchange_finish(prefill_norm_input(0u), prefill_norm_set, count, true, TT_PCIE_STAGE_ADDR, nullptr, 1u);
    }
    for (uint32_t group = 0; group < count; group += prefill_norm_rows) {
        const uint32_t end = group + prefill_norm_rows < count ? group + prefill_norm_rows : count;
        prefill_norm_group(weight, group, end, gathered, end == count);
    }
}

// A token's BF16 vector of `columns` values into its slot of a token group set.
static void prefill_group_store(uint32_t groups, uint32_t row, uint32_t src, uint32_t columns) {
    group_store_slot(src, columns / TT_MVMUL_TILE_DIM,
                     groups + (row / 8u) * columns * TT_MVMUL_GROUP_ROW_BYTES / TT_MVMUL_TILE_DIM, row % 8u);
}

// The first `rows` prefill_moe_input slots into the token groups, eight rows a group: a gather, or a lone row's store.
static void prefill_inputs_to_groups(uint32_t rows) {
    for (uint32_t first = 0; first < rows; first += 8u) {
        const uint32_t group_rows = rows - first < 8u ? rows - first : 8u;
        uint32_t src[8];
        for (uint32_t i = 0; i < group_rows; ++i) {
            src[i] = prefill_moe_input(first + i);
        }
        if (group_rows > 1u) {
            group_store_gather(src, group_rows, prefill_group_input() + first / 8u * TT_PREFILL_DIM_GROUP_BYTES);
        } else {
            prefill_group_store(prefill_group_input(), first, src[0], TT_GPT_OSS_DIM);
        }
    }
}

// The same bias goes under every row's output, which the pack accumulates onto.
template<DataFormat output>
static void prefill_rows_matvec(DramRef weight, DramRef bias, uint32_t columns, uint32_t blocks, uint32_t count,
                                const uint32_t *output_base) {
    const uint32_t block_bytes = TT_MVMUL_TILE_DIM * (output == DataFormat::FP32 ? sizeof(float) : sizeof(uint16_t));
    for (uint32_t row = 0; row < count; ++row) {
        noc_read_to_l1_async(bias.coord, bias.addr, output_base[row], blocks * block_bytes);
    }
    const MvmulGroups tokens = {count, prefill_group_input(), output_base, TT_SWIGLU_TILE_BYTES};
    mvmul_bf16_setup<output>(true);
    mvmul_groups_dram(DataFormat::BF16, weight, columns, 0u, blocks, tokens, block_bytes);
}

// A batch's K and V (this shard's blocks; FP32 and BF16) for `count` rows from the batch's token groups.
static void prefill_kv_matvecs(uint32_t count, DramRef k_weight, DramRef k_bias, DramRef v_weight, DramRef v_bias,
                               const uint32_t *key, const uint32_t *value) {
    const uint32_t kv_blocks = TT_KV_ROW_BLOCKS / MESH_SHARD_COUNT;
    prefill_rows_matvec<DataFormat::FP32>(k_weight, k_bias, TT_GPT_OSS_DIM, kv_blocks, count, key);
    prefill_rows_matvec<DataFormat::BF16>(v_weight, v_bias, TT_GPT_OSS_DIM, kv_blocks, count, value);
}

// A batch's K and V to this shard's first helper (prefill_partner_kv; kind 3: the rows, the weights and biases, the
// first rows' outputs). Returns the task's sequence number.
[[gnu::cold]] static uint32_t prefill_partner_kv_post(uint32_t count, DramRef k_weight, DramRef k_bias,
                                                      DramRef v_weight, DramRef v_bias, uint32_t key, uint32_t value) {
    volatile uint32_t *task = prefill_partner_words();
    task[prefill_word::kind] = 3u;
    task[prefill_word::kv::count] = count;
    task[prefill_word::kv::k_weight] = k_weight.coord;
    task[prefill_word::kv::k_weight + 1u] = k_weight.addr;
    task[prefill_word::kv::k_bias] = k_bias.coord;
    task[prefill_word::kv::k_bias + 1u] = k_bias.addr;
    task[prefill_word::kv::v_weight] = v_weight.coord;
    task[prefill_word::kv::v_weight + 1u] = v_weight.addr;
    task[prefill_word::kv::v_bias] = v_bias.coord;
    task[prefill_word::kv::v_bias + 1u] = v_bias.addr;
    task[prefill_word::kv::key] = key;
    task[prefill_word::kv::value] = value;
    return prefill_partner_send(prefill_word::kv::value, value);
}

// On a helper: a batch's K and V (prefill_partner_kv_post) from the shard's token groups, read into its own, and each
// row's outputs written back into the shard's rows.
[[gnu::cold]] static void prefill_partner_kv(const volatile uint32_t *task, uint32_t worker) {
    const uint32_t count = task[prefill_word::kv::count];
    const uint32_t bytes = (count + 7u) / 8u * TT_PREFILL_DIM_GROUP_BYTES;
    for (uint32_t done = 0; done < bytes; done += TT_NOC_MAX_BULK_BYTES) {
        noc_read_to_l1_async(worker, prefill_group_input() + done, prefill_group_input() + done,
                             bytes - done < TT_NOC_MAX_BULK_BYTES ? bytes - done : TT_NOC_MAX_BULK_BYTES);
    }
    uint32_t key[TT_MVMUL_ROWS_MAX];
    uint32_t value[TT_MVMUL_ROWS_MAX];
    for (uint32_t row = 0; row < TT_MVMUL_ROWS_MAX; ++row) {
        key[row] = task[prefill_word::kv::key] + row * TT_GPT_OSS_HEAD_SIZE * sizeof(float);
        value[row] = task[prefill_word::kv::value] + row * 2u * TT_ATTENTION_CACHE_ROW_BYTES;
    }
    noc_wait_outstanding_id0();
    namespace kv = prefill_word::kv;
    prefill_kv_matvecs(count, {task[kv::k_weight], task[kv::k_weight + 1u]}, {task[kv::k_bias], task[kv::k_bias + 1u]},
                       {task[kv::v_weight], task[kv::v_weight + 1u]}, {task[kv::v_bias], task[kv::v_bias + 1u]}, key,
                       value);
    const uint32_t kv_blocks = TT_KV_ROW_BLOCKS / MESH_SHARD_COUNT;
    for (uint32_t row = 0; row < count; ++row) {
        noc_write_from_l1_async(worker, key[row], key[row], kv_blocks * TT_MVMUL_TILE_DIM * sizeof(float));
        noc_write_from_l1_async(worker, value[row], value[row], kv_blocks * TT_MVMUL_TILE_DIM * sizeof(uint16_t));
    }
}

// A prefill row's gathered queries (the KV head group's eight heads, roped), and its key (FP32, the group's pieces)
// before RoPE.
static constexpr uint32_t prefill_query(uint32_t row) {
    return TT_PREFILL_QUERY_L1_ADDR + row * TT_ATTENTION_QUERY_FACE_BYTES;
}

static constexpr uint32_t prefill_key_f32(uint32_t row) {
    return TT_PREFILL_KEY_F32_L1_ADDR + row * TT_GPT_OSS_HEAD_SIZE * sizeof(float);
}

// A prefill row's roped key, then its value (the group's pieces gathered), as the cache rows hold them.
static constexpr uint32_t prefill_kv(uint32_t row) {
    return TT_PREFILL_KV_L1_ADDR + row * 2u * TT_ATTENTION_CACHE_ROW_BYTES;
}

// A batch's inputs to attention, `count` rows from `position`: each row's queries (FP32, this shard's heads, at
// query, a row output apart) roped with the row's RoPE tables, its key and value pieces (already in their rows of
// prefill_key_f32 and prefill_kv); the KV head group's pieces gathered with one barrier, the keys roped, each row's key
// and value into the cache (by one shard of the group: the piece holding the row, or row % kv_group when the cache is
// one piece), and its eight heads' queries staged for its pass (a sliding layer's only on the shard attending it, row
// % kv_group). The gather's barrier is the first after the batch's ring reads (prefill_sliding_attention).
static void prefill_attention_inputs(volatile uint32_t *desc, uint32_t cache_mask, uint32_t position, uint32_t count,
                                     uint32_t query, const AttentionShard &a, bool sliding) {
    const KvCache cache = attention_cache(desc);
    const uint32_t query_slice = a.query_heads * TT_GPT_OSS_HEAD_SIZE * sizeof(uint16_t);
    const uint32_t kv_blocks = a.kv_end - a.kv_start;
    const uint32_t key_slice = kv_blocks * TT_MVMUL_TILE_DIM * sizeof(float);
    const uint32_t value_slice = kv_blocks * TT_MVMUL_TILE_DIM * sizeof(uint16_t);

    sfpu_rope(query, prefill_query(0u) + a.piece * query_slice, a.query_heads, true, count, TT_PREFILL_ROPE_L1_ADDR,
              prefill_layout.row_output_bytes, TT_ATTENTION_QUERY_FACE_BYTES);
    if (a.kv_group > 1u) {
        for (uint32_t row = 0; row < count; ++row) {
            allgather_group_send(prefill_query(row), a.piece * query_slice, query_slice, a.group_first, a.kv_group);
            allgather_group_send(prefill_key_f32(row), a.piece * key_slice, key_slice, a.group_first, a.kv_group);
            allgather_group_send(prefill_kv(row) + TT_ATTENTION_CACHE_ROW_BYTES, a.piece * value_slice, value_slice,
                                 a.group_first, a.kv_group);
        }
        peer_writes_wait();
        allgather_group_range(0u, 0u, 0u, a.group_first, a.kv_group);
    }
    sfpu_rope(prefill_key_f32(0u), prefill_kv(0u), 1u, false, count, TT_PREFILL_ROPE_L1_ADDR,
              TT_GPT_OSS_HEAD_SIZE * sizeof(float), 2u * TT_ATTENTION_CACHE_ROW_BYTES);
    for (uint32_t row = 0; row < count; ++row) {
        const uint32_t cache_row = (position + row) & cache_mask;
        uint32_t piece;
        uint32_t run;
        const uint32_t piece_block = attention_cache_block(cache, cache_row / TT_ATTENTION_BLOCK_TOKENS, &piece, &run);
        if ((cache.pieces == 1u ? row % a.kv_group : piece) == a.piece) {
            write_cache_vector(cache.piece[piece], 0u, piece_block, cache_row, prefill_kv(row));
            write_cache_vector(cache.piece[piece], cache.value_offset, piece_block, cache_row,
                               prefill_kv(row) + TT_ATTENTION_CACHE_ROW_BYTES);
        }
        if (!sliding || row % a.kv_group == a.piece) {
            attention_stage_query_faces((const volatile uint16_t *)prefill_query(row),
                                        attention_faces(row * TT_GPT_OSS_QUERY_GROUP), 0u, TT_GPT_OSS_QUERY_GROUP);
        }
    }
    noc_wait_outstanding_id0();
    // A full layer's pass reads rows of the cache other shards of the group wrote.
    if (!sliding && a.kv_group > 1u) {
        allgather_group_range(0u, 0u, 0u, a.group_first, a.kv_group);
    }
}

// Prefill attention in a sliding-window layer for `count` rows at positions `first`... (their inputs as for
// prefill_attention_inputs); each row's output slice (this shard's heads) to its slot at
// TT_PREFILL_ATTENTION_OUT_L1_ADDR.
[[gnu::noinline]] static void prefill_sliding_attention(volatile uint32_t *desc, SinksRead &sinks, uint32_t layer_index,
                                                        uint32_t first, uint32_t count, uint32_t query) {
    const AttentionShard a = attention_shard();
    const uint32_t me = noc_own_coord();
    const uint32_t attended_slice = a.query_heads * TT_GPT_OSS_HEAD_SIZE * sizeof(uint16_t);
    const uint32_t cache_mask = attention_ring_cache_mask;
    // The ring is read into L1 once, before any of the rows' writes (the inputs' gather waits for the whole KV head
    // group). Row r is attended by shard r % kv_group, which brings the ring's copy up to row r from the rows'
    // keys and values (prefill_kv), as the ring is when the row attends it token by token.
    const KvCache cache = attention_cache(desc);
    const uint32_t ring_blocks = TT_GPT_OSS_SLIDING_WINDOW / TT_ATTENTION_BLOCK_TOKENS;
    const DramRef ring = {me, TT_ATTENTION_KEY_CHUNK_L1_ADDR};
    const uint32_t ring_values = TT_ATTENTION_VALUE_CHUNK_L1_ADDR - TT_ATTENTION_KEY_CHUNK_L1_ADDR;
    attention_load_blocks(cache, 0u, 0u, 0u, ring_blocks, TT_ATTENTION_KEY_CHUNK_L1_ADDR, noc_id::blocking);
    attention_load_blocks(cache, cache.value_offset, 0u, 0u, ring_blocks, TT_ATTENTION_VALUE_CHUNK_L1_ADDR,
                          noc_id::second);
    noc_wait_outstanding_id0();
    noc_wait_outstanding_id(sinks); // and the ring's values, read under the same ID
    prefill_attention_inputs(desc, cache_mask, first, count, query, a, true);
    FENCE(); // BRISC reads the sinks in attention_pass.
    uint32_t ring_rows = 0u;
    for (uint32_t row = a.piece; row < count; row += a.kv_group) {
        const uint32_t position = first + row;

        for (; ring_rows <= row; ++ring_rows) {
            const uint32_t ring_row = (first + ring_rows) & cache_mask;
            const uint32_t staged = prefill_kv(ring_rows);
            write_cache_vector(ring, 0u, ring_row / TT_ATTENTION_BLOCK_TOKENS, ring_row, staged);
            write_cache_vector(ring, ring_values, ring_row / TT_ATTENTION_BLOCK_TOKENS, ring_row,
                               staged + TT_ATTENTION_CACHE_ROW_BYTES);
        }
        noc_wait_outstanding_id0();
        attention_pass(cache, a.query_head_first - a.query_head_first % TT_GPT_OSS_QUERY_GROUP, TT_GPT_OSS_QUERY_GROUP,
                       1u, position + 1u - attention_first_token(layer_index, position), TT_ATTENTION_OUT_L1_ADDR, 0u,
                       row * TT_GPT_OSS_QUERY_GROUP, true);
        // Each shard of the group its heads' slice.
        for (uint32_t peer = 0; peer < a.kv_group; ++peer) {
            noc_write_from_l1_async(mesh_peer_coord(a.group_first + peer),
                                    TT_PREFILL_ATTENTION_OUT_L1_ADDR + row * attended_slice,
                                    TT_ATTENTION_OUT_L1_ADDR + peer * attended_slice, attended_slice);
        }
        noc_wait_outstanding_id0();
    }
    if (a.kv_group > 1u) {
        allgather_group_range(0u, 0u, 0u, a.group_first, a.kv_group);
    }
    profile_stage(TT_PROFILE_ATTENTION);
}

// Q, K and V for a batch's `count` rows from its token groups: Q into the rows' outputs, K and V into their rows.
[[gnu::noinline]] static void prefill_qkv(volatile uint32_t *desc, uint32_t count) {
    const uint32_t shard = mesh_shard_index();
    const uint32_t shard_count = MESH_SHARD_COUNT;
    const uint32_t q_blocks = TT_QUERY_ROW_BLOCKS / shard_count;
    const uint32_t kv_blocks = TT_KV_ROW_BLOCKS / shard_count;
    const uint32_t f32_block_bytes = TT_MVMUL_TILE_DIM * sizeof(float);
    const uint32_t bf16_block_bytes = TT_MVMUL_TILE_DIM * sizeof(uint16_t);
    const AttentionShard a = attention_shard();
    uint32_t query[TT_MVMUL_ROWS_MAX];
    uint32_t key[TT_MVMUL_ROWS_MAX];
    uint32_t value[TT_MVMUL_ROWS_MAX];
    for (uint32_t row = 0; row < count; ++row) {
        query[row] = prefill_row_output(row);
        // The key and value pieces straight into the group's rows (each as far into a 64-byte line as the shard's
        // bias, which the pack accumulates onto: a read keeps them).
        key[row] = prefill_key_f32(row) + a.piece * kv_blocks * f32_block_bytes;
        value[row] = prefill_kv(row) + TT_ATTENTION_CACHE_ROW_BYTES + a.piece * kv_blocks * bf16_block_bytes;
    }
    DramRef q_bias = desc_dram_ref(desc, TT_LAYER_REF_QUERY_BIAS);
    DramRef k_bias = desc_dram_ref(desc, TT_LAYER_REF_KEY_BIAS);
    DramRef v_bias = desc_dram_ref(desc, TT_LAYER_REF_VALUE_BIAS);
    q_bias.addr += tt_attention_block_bound(TT_QUERY_ROW_BLOCKS, shard, shard_count) * f32_block_bytes;
    k_bias.addr += tt_attention_block_bound(TT_KV_ROW_BLOCKS, shard, shard_count) * f32_block_bytes;
    v_bias.addr += tt_attention_block_bound(TT_KV_ROW_BLOCKS, shard, shard_count) * bf16_block_bytes;
    const DramRef k_weight = desc_dram_ref(desc, TT_LAYER_REF_KEY_WEIGHT);
    const DramRef v_weight = desc_dram_ref(desc, TT_LAYER_REF_VALUE_WEIGHT);
    // With helpers, K and V on the first (prefill_partner_kv) while this shard computes Q.
    const uint32_t kv =
        prefill_helpers() ? prefill_partner_kv_post(count, k_weight, k_bias, v_weight, v_bias, key[0], value[0]) : 0u;
    prefill_rows_matvec<DataFormat::FP32>(desc_dram_ref(desc, TT_LAYER_REF_QUERY_WEIGHT), q_bias, TT_GPT_OSS_DIM,
                                          q_blocks, count, query);
    if (kv) {
        prefill_partner_wait(kv);
    } else {
        prefill_kv_matvecs(count, k_weight, k_bias, v_weight, v_bias, key, value);
    }
}

// Across chips, a batch's gathered attention outputs: a row a vector apart, over the MoE half's inputs (idle from the
// next batch's norm groups to the norm groups after; the output projection writes its outputs here too).
static constexpr uint32_t prefill_output_rows = TT_PREFILL_MOE_INPUT_L1_ADDR;
static_assert(TT_MVMUL_ROWS_MAX * TT_GPT_OSS_QUERY_WIDTH * sizeof(uint16_t) / (TT_MAX_GLOBAL_SHARDS / TT_MAX_SHARDS) <=
              TT_PCIE_STAGE_BYTES);

// Across chips, a batch's attention outputs (each shard its heads' slice of each row) gathered whole on every shard
// into prefill_output_rows (the barrier first: every local peer has combined), with one local gather and one exchange
// across chips, posted on NoC 1; then each row into its slot of the output projection's token groups. With `desc`, the
// next batch's `next` rows' Q, K and V (prefill_qkv; their norms are done) are computed while the exchange is in
// flight.
[[gnu::noinline]] static void prefill_attention_outputs(uint32_t count, const AttentionShard &a,
                                                        volatile uint32_t *desc, uint32_t next) {
    const uint32_t rows = prefill_output_rows;
    const uint32_t slice = a.query_heads * TT_GPT_OSS_HEAD_SIZE * sizeof(uint16_t);
    const uint32_t peers = MESH_PEER_COUNT;
    uint32_t offsets[TT_MVMUL_ROWS_MAX];
    uint32_t sizes[TT_MVMUL_ROWS_MAX];
    allgather_barrier();
    for (uint32_t row = 0; row < count; ++row) {
        noc_write_from_l1_async(noc_own_coord(), rows + row * TT_PREFILL_VECTOR_BYTES + a.shard * slice,
                                TT_PREFILL_ATTENTION_OUT_L1_ADDR + row * slice, slice);
        offsets[row] = a.shard * slice;
        sizes[row] = slice;
    }
    noc_wait_outstanding_id0();
    allgather_strided(rows, TT_PREFILL_VECTOR_BYTES, count, offsets, sizes);
    exchange_send(rows, (a.shard - a.shard % peers) * slice, peers * slice, TT_PREFILL_VECTOR_BYTES, count,
                  TT_PCIE_STAGE_ADDR, 1u);
    if (desc) {
        profile_stage(TT_PROFILE_ATTENTION);
        prefill_qkv(desc, next);
        profile_stage(TT_PROFILE_QKV);
    }
    exchange_finish(rows, TT_PREFILL_VECTOR_BYTES, count, false, TT_PCIE_STAGE_ADDR, nullptr, 1u);
    profile_stage(TT_PROFILE_ATTENTION);
    // Eight rows a group: a gather, or a lone row's store.
    for (uint32_t first = 0; first < count; first += 8u) {
        const uint32_t group_rows = count - first < 8u ? count - first : 8u;
        uint32_t src[8];
        for (uint32_t i = 0; i < group_rows; ++i) {
            src[i] = rows + (first + i) * TT_PREFILL_VECTOR_BYTES;
        }
        if (group_rows > 1u) {
            group_store_gather(src, group_rows, prefill_group_input() + first / 8u * TT_PREFILL_GROUP_BYTES,
                               TT_GPT_OSS_QUERY_WIDTH);
        } else {
            prefill_group_store(prefill_group_input(), first, src[0], TT_GPT_OSS_QUERY_WIDTH);
        }
    }
}

// prefill_attention's state between a layer's batches.
static constexpr uint32_t prefill_posted = 1u; // the next norms to finish were posted (prefill_norms_ahead)
static constexpr uint32_t prefill_ready = 2u;  // this batch's norms and Q, K and V were done in the batch before

// One layer's attention half for a batch of prompt tokens: their norms, then Q, K and V for all of them (each weight
// strip read once), their attention (a token a pass in a sliding-window layer, one pass in a full one), then the
// output projection for all of them. Each row's values are exactly what layer() computes for its token. Across chips
// the batch after (`next` rows) has its norms posted ahead, under this batch's Q, K and V or output projection; once
// they are, its norms are finished before this batch's attention and its Q, K and V computed under this batch's output
// exchange (`state`, returned for the batch after: prefill_posted, prefill_ready).
[[gnu::noinline]] static uint32_t prefill_attention(volatile uint32_t *desc, uint32_t layer_index,
                                                    uint32_t first_position, uint32_t first_token, uint32_t count,
                                                    uint32_t next, uint32_t state) {
    const uint32_t shard = mesh_shard_index();
    const uint32_t shard_count = MESH_SHARD_COUNT;
    const uint32_t me = noc_own_coord();
    const uint32_t f32_block_bytes = TT_MVMUL_TILE_DIM * sizeof(float);
    const AttentionShard a = attention_shard();
    const DramRef norm = desc_dram_ref(desc, TT_LAYER_REF_ATTENTION_NORM);
    uint32_t output[TT_MVMUL_ROWS_MAX];

    // The rows' RoPE tables and residual slots, under ID 0, once the last batch's slots are saved.
    static_assert(TT_MVMUL_ROWS_MAX * TT_PREFILL_ROPE_BYTES <= TT_NOC_MAX_BULK_BYTES);
    noc_wait_outstanding_id0();
    noc_read_to_l1_async(PHYS_RD32(TT_L1_ROPE_COORD_ADDR),
                         PHYS_RD32(TT_L1_ROPE_SRC_ADDR) + (first_position + first_token) * TT_PREFILL_ROPE_BYTES,
                         TT_PREFILL_ROPE_L1_ADDR, count * TT_PREFILL_ROPE_BYTES);
    prefill_residuals(first_token, count, false);
    if (!(state & prefill_ready)) {
        prefill_norms(norm, count, state & prefill_posted);
        prefill_inputs_to_groups(count);
        state = next && prefill_norms_ahead(first_token + count, next) ? prefill_posted : 0u;
        profile_stage(TT_PROFILE_NORM);
        prefill_qkv(desc, count);
        profile_stage(TT_PROFILE_QKV);
    }
    // The batch after's norms, if posted, into its token groups (this batch's Q, K and V are done with them).
    const uint32_t ahead = next < prefill_layout.rows ? next : prefill_layout.rows;
    const bool pipelined = state & prefill_posted;
    if (pipelined) {
        prefill_norms(norm, ahead, true);
        prefill_inputs_to_groups(ahead);
        profile_stage(TT_PROFILE_NORM);
    }

    // Each row's attention output slice (this shard's heads) goes to its slot of the pass output, then the rows'
    // outputs are gathered: across chips all at once (prefill_attention_outputs), on one chip two at a time.
    const uint32_t attended_slice = a.query_heads * TT_GPT_OSS_HEAD_SIZE * sizeof(uint16_t);
    SinksRead sinks = attention_sinks_read(desc);
    if (attention_is_sliding(layer_index)) {
        prefill_sliding_attention(desc, sinks, layer_index, first_position + first_token, count,
                                  prefill_row_output(0u));
    } else {
        // Full attention: every token's key and value go into the cache first, then one pass attends for all of them,
        // each token to its own position.
        prefill_attention_inputs(desc, attention_full_cache_mask, first_position + first_token, count,
                                 prefill_row_output(0u), a, false);
        attention_tokens(desc, sinks, count, first_position + first_token + 1u, TT_PREFILL_ATTENTION_OUT_L1_ADDR, a);
    }
    const uint32_t peers = MESH_PEER_COUNT;
    if (shard_count > peers) {
        prefill_attention_outputs(count, a, pipelined ? desc : nullptr, ahead);
    }
    for (uint32_t row = 0; row < count && shard_count == peers; ++row) {
        noc_write_from_l1(me, prefill_vector(row) + a.shard * attended_slice,
                          TT_PREFILL_ATTENTION_OUT_L1_ADDR + row * attended_slice, attended_slice);
        attention_gather_output(prefill_vector(row), a);
        prefill_group_store(prefill_group_input(), row, prefill_vector(row), TT_GPT_OSS_QUERY_WIDTH);
    }
    // The projections overwrite the rows' Q, K and V, which their attention consumed; across chips they go into the
    // gathered rows instead (the rows' outputs may hold the batch after's Q).
    for (uint32_t row = 0; row < count; ++row) {
        output[row] =
            shard_count > peers ? prefill_output_rows + row * TT_PREFILL_VECTOR_BYTES : prefill_row_output(row);
    }

    const uint32_t first_block = tt_residual_block_bound(shard, shard_count);
    const uint32_t block_count = tt_residual_block_bound(shard + 1u, shard_count) - first_block;
    DramRef o_bias = desc_dram_ref(desc, TT_LAYER_REF_ATTENTION_OUTPUT_BIAS);
    o_bias.addr += first_block * f32_block_bytes;
    const uint32_t after = pipelined ? next - ahead : next;
    state = (pipelined ? prefill_ready : 0u) |
            (after && prefill_norms_ahead(first_token + count + next - after, after) ? prefill_posted : 0u);
    prefill_rows_matvec<DataFormat::FP32>(desc_dram_ref(desc, TT_LAYER_REF_ATTENTION_OUTPUT_WEIGHT), o_bias,
                                          TT_GPT_OSS_QUERY_WIDTH, block_count, count, output);
    profile_stage(TT_PROFILE_PROJECT);
    // Each row's residual in its slot, before the next batch's Q, K and V overwrite the projections.
    for (uint32_t row = 0; row < count; ++row) {
        add_f32_range(prefill_residual_slot(row), output[row], residual_elements(shard, shard_count));
    }
    prefill_residuals(first_token, count, true);
    profile_stage(TT_PROFILE_RESIDUAL);
    return state;
}

static uint32_t prefill_down_stage(uint32_t row, uint32_t rank) {
    return TT_PREFILL_MAX_TOKENS * prefill_input_bytes + (row * 4u + rank) * prefill_layout.down_bytes;
}

// Slot `slot` of the L1 down area: a down projection output, BF16 from block `first` on, as far into a 64-byte line
// as that block's bias (a NOC read keeps the address bits below 64).
static constexpr uint32_t prefill_down_slice(uint32_t slot, uint32_t first) {
    return prefill_layout.down + slot * prefill_layout.down_bytes + first * 32u % 64u;
}
// An expert pass's most rows: TT_PREFILL_PASS_GROUPS_MAX token groups, a group tile's own groups at most its down input
// set's (tt_prefill_pass_groups); the reduction reads back prefill_down_rows rows' slices at a time. A tile computes up
// to prefill_tile_rows of a pass's rows (the token-group kernel takes up to four groups).
static constexpr uint32_t prefill_pass_groups = tt_prefill_pass_groups(MESH_SHARD_COUNT);
static constexpr uint32_t prefill_pass_rows = 8u * TT_PREFILL_PASS_GROUPS_MAX;
static constexpr uint32_t prefill_down_rows = 2u * prefill_pass_groups;
static constexpr uint32_t prefill_tile_rows = 32u;

// An expert's BFP8 matvec for a pass's `count` rows in its token groups, with the bias under each output (tile_bytes
// apart per four blocks).
static void prefill_expert_matvec(DramRef weight, DramRef bias, uint32_t group, uint32_t count, const uint32_t *output,
                                  uint32_t first_block, uint32_t block_count, uint32_t tile_bytes, bool chained,
                                  bool last) {
    for (uint32_t row = 0; row < count; ++row) {
        mvmul_bfp8_bias_read(bias, output[row], first_block, block_count, noc_id::blocking, tile_bytes);
    }
    const MvmulGroups tokens = {count, group, output, tile_bytes};
    mvmul_bfp8_setup();
    strip_chain = chained;
    strip_chain_last = last;
    mvmul_groups_dram(DataFormat::BFP8, weight, TT_GPT_OSS_DIM, first_block, block_count, tokens, 32u);
    strip_chain = false;
}

// Pass n's down input set (n % 2): each group tile's own groups from its base; on a shard, its chip stage
// (TT_PREFILL_CHIP_GROUP_BYTES a group past them at 32 shards; on one chip the set itself, a whole group a group).
static constexpr uint32_t prefill_pass_set(uint32_t n) {
    return n & 1u ? TT_PREFILL_DOWN_INPUT2_L1_ADDR : prefill_layout.down_input;
}

static constexpr uint32_t prefill_chip_stride =
    MESH_SHARD_COUNT > TT_MAX_SHARDS ? TT_PREFILL_CHIP_GROUP_BYTES : TT_PREFILL_DIM_GROUP_BYTES;

static uint32_t prefill_chip_stage(uint32_t set) {
    return MESH_SHARD_COUNT > TT_MAX_SHARDS ? set + (prefill_helpers() < 3u ? 2u : 1u) * TT_PREFILL_DIM_GROUP_BYTES
                                            : set;
}

// Prefill's buffers live together, stage by stage, as for decode (attention_norm_regions and the others): a batch's
// TT_MVMUL_ROWS_MAX rows' buffers row by row, with this image's layout. Through the whole command: the layer
// descriptors and the PCIe stage; through a batch's attention half, its RoPE tables and residual slots.
constexpr void prefill_command_regions(l1::Regions &list) {
    list.add(layer_descs);
    list.add(pcie_stage);
}

constexpr void prefill_batch_regions(l1::Regions &list) {
    prefill_command_regions(list);
    list.add(TT_PREFILL_ROPE_L1_ADDR, TT_MVMUL_ROWS_MAX * TT_PREFILL_ROPE_BYTES, 64u);
    list.add(prefill_layout.residual, prefill_layout.end - prefill_layout.residual);
}

// A batch's norms: both sets, each row's BF16 output, and across chips the chip stage and each row's own slice; without
// `outputs`, only what posting them ahead (prefill_norm_post) writes.
constexpr void prefill_norm_regions(l1::Regions &list, bool outputs = true) {
    if (outputs) {
        list.add(norm_scalars);
        list.add(norm_partials);
    }
    for (uint32_t row = 0; row < TT_MVMUL_ROWS_MAX; row += prefill_norm_rows) {
        list.add(prefill_norm_input(row), TT_GPT_OSS_DIM * sizeof(float));
        list.add(prefill_norm_weight(row), TT_GPT_OSS_DIM * sizeof(float));
    }
    if (MESH_SHARD_COUNT > MESH_PEER_COUNT) {
        list.add(TT_PREFILL_NORM_INPUT_L1_ADDR + prefill_norm_stage_offset,
                 TT_MVMUL_ROWS_MAX * prefill_norm_chip_bytes);
    }
    for (uint32_t row = 0; row < TT_MVMUL_ROWS_MAX; ++row) {
        if (MESH_SHARD_COUNT > MESH_PEER_COUNT) {
            list.add(prefill_norm_own(row),
                     tt_residual_blocks_max(MESH_SHARD_COUNT) * TT_MVMUL_TILE_DIM * sizeof(float));
        }
        if (outputs) {
            list.add(prefill_moe_input(row), prefill_input_bytes);
        }
    }
}

// Across chips, a batch's gathered attention outputs (and its output projection's).
constexpr void prefill_output_rows_regions(l1::Regions &list) {
    if (MESH_SHARD_COUNT > MESH_PEER_COUNT) {
        list.add(prefill_output_rows, TT_MVMUL_ROWS_MAX * TT_PREFILL_VECTOR_BYTES);
    }
}

constexpr void prefill_groups_regions(l1::Regions &list) {
    list.add(prefill_groups_addr, prefill_layout.row_output - prefill_groups_addr);
}

constexpr void prefill_row_output_regions(l1::Regions &list) {
    for (uint32_t row = 0; row < TT_MVMUL_ROWS_MAX; ++row) {
        list.add(prefill_row_output(row), prefill_layout.row_output_bytes);
    }
}

// Each row's key (FP32, before RoPE) and its roped key and value.
constexpr void prefill_kv_regions(l1::Regions &list) {
    for (uint32_t row = 0; row < TT_MVMUL_ROWS_MAX; ++row) {
        list.add(prefill_key_f32(row), TT_GPT_OSS_HEAD_SIZE * sizeof(float));
        list.add(prefill_kv(row), 2u * TT_ATTENTION_CACHE_ROW_BYTES);
    }
}

// The attention half's norms (across chips, the batch after's under this batch's Q, K and V).
consteval uint32_t prefill_attention_norm_layout() {
    l1::Regions list;
    prefill_batch_regions(list);
    prefill_norm_regions(list);
    prefill_groups_regions(list);
    prefill_row_output_regions(list);
    prefill_kv_regions(list);
    return l1::bad_region(list);
}

// Q into the rows' outputs, K and V into their rows (across chips, the batch after's, with the batch's output exchange
// in flight, or with the batch after's norms posted).
consteval uint32_t prefill_qkv_layout() {
    l1::Regions list;
    prefill_batch_regions(list);
    prefill_groups_regions(list);
    prefill_row_output_regions(list);
    prefill_kv_regions(list);
    prefill_output_rows_regions(list);
    prefill_norm_regions(list, false);
    list.add(bf16_strips(TT_GPT_OSS_DIM, 3u));
    return l1::bad_region(list);
}

// The output projection, into the gathered rows (across chips, with the batch after's Q, K and V in their rows and
// the norms after posted) or the rows' outputs.
consteval uint32_t prefill_output_projection_layout() {
    l1::Regions list;
    prefill_batch_regions(list);
    prefill_groups_regions(list);
    if (MESH_SHARD_COUNT > MESH_PEER_COUNT) {
        prefill_output_rows_regions(list);
        prefill_row_output_regions(list);
        prefill_kv_regions(list);
        prefill_norm_regions(list, false);
    } else {
        prefill_row_output_regions(list);
    }
    list.add(bf16_strips(TT_GPT_OSS_QUERY_WIDTH, 3u));
    return l1::bad_region(list);
}

// The rows' attention: their roped queries and staged faces, keys and values, decode's pass scratch, the saves and the
// rows' output slices (tt_prefill_attention_fits' sizes), and a sliding layer's one-token output.
consteval uint32_t prefill_attention_layout() {
    const uint32_t quarters = MESH_SHARD_COUNT > TT_GPT_OSS_KV_HEADS ? MESH_SHARD_COUNT / TT_GPT_OSS_KV_HEADS : 1u;
    const uint32_t owned = TT_GPT_OSS_QUERY_HEADS / MESH_SHARD_COUNT;
    const uint32_t faces =
        (TT_MVMUL_ROWS_MAX * owned * quarters + TT_GPT_OSS_QUERY_GROUP - 1u) / TT_GPT_OSS_QUERY_GROUP;
    l1::Regions list;
    prefill_batch_regions(list);
    prefill_groups_regions(list);
    prefill_row_output_regions(list);
    prefill_kv_regions(list);
    for (uint32_t row = 0; row < TT_MVMUL_ROWS_MAX; ++row) {
        list.add(prefill_query(row), TT_ATTENTION_QUERY_FACE_BYTES);
    }
    list.add(TT_ATTENTION_QUERY_FACE_L1_ADDR, faces * TT_ATTENTION_QUERY_FACE_BYTES);
    list.add(attention_sinks);
    list.add(key_chunk);
    list.add(value_chunk);
    list.add(attention_dot);
    list.add(attention_p);
    list.add(attention_scores);
    list.add(attention_stats);
    list.add(TT_ATTENTION_OUTPUT_SAVE_L1_ADDR, faces * quarters * TT_ATTENTION_PARTIAL_BYTES);
    list.add(TT_PREFILL_ATTENTION_OUT_L1_ADDR, TT_MVMUL_ROWS_MAX * owned * TT_GPT_OSS_HEAD_SIZE * sizeof(uint16_t));
    list.add(TT_ATTENTION_OUT_L1_ADDR, decode_group_query_bytes);
    return l1::bad_region(list);
}

// The rows' outputs gathered (across chips into prefill_output_rows, on one chip through the two vectors) into the
// projection's token groups.
consteval uint32_t prefill_attention_outputs_layout() {
    const uint32_t owned = TT_GPT_OSS_QUERY_HEADS / MESH_SHARD_COUNT;
    l1::Regions list;
    prefill_batch_regions(list);
    prefill_groups_regions(list);
    prefill_output_rows_regions(list);
    list.add(TT_PREFILL_ATTENTION_OUT_L1_ADDR, TT_MVMUL_ROWS_MAX * owned * TT_GPT_OSS_HEAD_SIZE * sizeof(uint16_t));
    list.add(prefill_vector(0u), TT_PREFILL_VECTOR_BYTES);
    list.add(prefill_vector(1u), TT_PREFILL_VECTOR_BYTES);
    return l1::bad_region(list);
}

// The MoE half's norms and the router (each row's logits; its top four through decode's logits buffer), with the next
// batch's first norm group posted under it.
consteval uint32_t prefill_router_layout() {
    l1::Regions list;
    prefill_command_regions(list);
    list.add(prefill_layout.residual, prefill_layout.end - prefill_layout.residual);
    prefill_norm_regions(list);
    prefill_groups_regions(list);
    list.add(prefill_layout.router, TT_MVMUL_ROWS_MAX * TT_GPT_OSS_MAX_EXPERTS * sizeof(float));
    list.add(bf16_strips(TT_GPT_OSS_DIM, 3u));
    list.add(TT_BF16_MVMUL_OUT_L1_ADDR, MODEL_EXPERT_COUNT * sizeof(float));
    list.add(TT_PREFILL_ROUTES_L1_ADDR, TT_PREFILL_MAX_TOKENS * TT_PREFILL_ROUTE_BYTES);
    return l1::bad_region(list);
}

// The expert passes: the routed order, a pass's inputs read ahead and its token groups, gate and up, the two down input
// sets, the down area and (across chips) the pass stage.
consteval uint32_t prefill_passes_layout() {
    l1::Regions list;
    prefill_command_regions(list);
    list.add(TT_PREFILL_ROUTES_L1_ADDR, TT_PREFILL_MAX_TOKENS * TT_PREFILL_ROUTE_BYTES);
    list.add(TT_PREFILL_ORDER_L1_ADDR, TT_PREFILL_MAX_TOKENS * 4u * sizeof(uint32_t));
    list.add(TT_PREFILL_EXPERT_END_L1_ADDR, TT_GPT_OSS_MAX_EXPERTS * sizeof(uint32_t));
    for (uint32_t slot = 0; slot < TT_MVMUL_ROWS_MAX; ++slot) {
        list.add(prefill_moe_input(slot), prefill_input_bytes);
    }
    prefill_groups_regions(list);
    list.add(TT_SWIGLU_GATE_L1_ADDR, 2u * TT_SWIGLU_EXPERT_BYTES);
    list.add(TT_BFP8_STAGE_L1_ADDR, 3u * TT_BFP8_STRIP_BYTES);
    list.add(prefill_pass_set(0u), prefill_pass_groups * TT_PREFILL_DIM_GROUP_BYTES);
    list.add(prefill_pass_set(1u), prefill_pass_groups * TT_PREFILL_DIM_GROUP_BYTES);
    list.add(prefill_down_slice(0u, 0u), prefill_tile_rows * prefill_layout.down_bytes);
    if (MESH_SHARD_COUNT > MESH_PEER_COUNT) {
        list.add(TT_PREFILL_PASS_STAGE_L1_ADDR, TT_PREFILL_PASS_GROUPS_MAX * TT_PREFILL_CHIP_GROUP_BYTES);
    }
    return l1::bad_region(list);
}

// The reduction: rows' four down slices read back, the residual slots, decode's four expert outputs.
consteval uint32_t prefill_reduction_layout() {
    l1::Regions list;
    prefill_command_regions(list);
    list.add(TT_PREFILL_ROUTES_L1_ADDR, TT_PREFILL_MAX_TOKENS * TT_PREFILL_ROUTE_BYTES);
    list.add(prefill_down_slice(0u, 0u), prefill_down_rows * 4u * prefill_layout.down_bytes);
    list.add(prefill_layout.residual, prefill_layout.end - prefill_layout.residual);
    list.add(TT_MOE_DOWN4_L1_ADDR, 4u * TT_MOE_DOWN4_EXPERT_BYTES);
    return l1::bad_region(list);
}

static_assert(prefill_attention_norm_layout() == 0u);
static_assert(prefill_qkv_layout() == 0u);
static_assert(prefill_attention_layout() == 0u);
static_assert(prefill_attention_outputs_layout() == 0u);
static_assert(prefill_output_projection_layout() == 0u);
static_assert(prefill_router_layout() == 0u);
static_assert(prefill_passes_layout() == 0u);
static_assert(prefill_reduction_layout() == 0u);

// A MoE row's four experts, then their scales.
static uint32_t *prefill_route(uint32_t row) {
    return (uint32_t *)(TT_PREFILL_ROUTES_L1_ADDR + row * TT_PREFILL_ROUTE_BYTES);
}

// An expert pass: up to prefill_pass_rows rows routed to one expert, and the down projection input groups its hidden
// vectors go to.
struct PrefillPass {
    uint32_t expert;
    uint32_t count;
    uint32_t keep; // the rows this tile computes (the first): count, or fewer when its partner takes the rest
    uint32_t group;
    bool chained;    // three or more tiles of the group have rows: the strips go along the group's chain
    bool chain_last; // this tile ends the pass's chain
    TtExpertSlice hidden;
    uint32_t row[prefill_pass_rows];
    uint32_t rank[prefill_pass_rows];
};

// The pass at entry `first` of the routed order (one expert's next entries, up to prefill_pass_rows): its rows' norm
// outputs from DRAM into input slots 0..., under NOC ID 4, which nothing else waits on. Returns the entry after the
// pass.
static void prefill_read_input(uint32_t row, uint32_t slot) {
    const DramRef input = prefill_stage(row * prefill_input_bytes);
    noc_read_to_l1_async_id(noc_id::pass_inputs, input.coord, input.addr, prefill_moe_input(slot), prefill_input_bytes);
}

// With helper tiles a pass's token groups are split over the shard's group, in order: group tile t (0 the
// shard, 1 + h helper h) computes rows prefill_pass_split(count, t) to prefill_pass_split(count, t + 1), the first
// tiles one group more than the rest where they don't divide evenly (so the tiles with rows are the first ones,
// prefill_pass_tiles of them).
static uint32_t prefill_pass_split(uint32_t count, uint32_t tile) {
    const uint32_t tiles = 1u + prefill_helpers();
    const uint32_t groups = (count + 7u) / 8u;
    const uint32_t rest = groups % tiles;
    const uint32_t first = (tile * (groups / tiles) + (tile < rest ? tile : rest)) * 8u;
    return first < count ? first : count;
}

static uint32_t prefill_pass_tiles(uint32_t count) {
    const uint32_t tiles = 1u + prefill_helpers();
    const uint32_t groups = (count + 7u) / 8u;
    return groups < tiles ? groups : tiles;
}

// The group tile computing group g of a pass of `count` rows: its column (0: the shard), and in `base` where the group
// is in its set at `set`.
static uint32_t prefill_pass_owner(uint32_t count, uint32_t set, uint32_t g, uint32_t &base) {
    uint32_t tile = 0;
    while (prefill_pass_split(count, tile + 1u) <= g * 8u) {
        ++tile;
    }
    base = set + (g * 8u - prefill_pass_split(count, tile)) / 8u * TT_PREFILL_DIM_GROUP_BYTES;
    return tile ? PHYS_RD32(TT_L1_HELPER_COORD_ADDR + (tile - 1u) * sizeof(uint32_t)) & 63u : 0u;
}

static uint32_t prefill_pass_keep(uint32_t count) {
    return prefill_pass_split(count, 1u);
}

// A pass: an expert's next rows, up to 8 rows a group tile (at least 32 rows, at most prefill_pass_rows).
static uint32_t prefill_pass_read(const uint32_t *order, uint32_t total, uint32_t first) {
    const uint32_t tiles_rows = 8u * (1u + prefill_helpers());
    const uint32_t wide = tiles_rows < 32u ? 32u : tiles_rows;
    const uint32_t cap = wide < prefill_pass_rows ? wide : prefill_pass_rows;
    uint32_t end = first;
    while (end < total && end < first + cap && order[end] >> 13 == order[first] >> 13) {
        ++end;
    }
    for (uint32_t i = 0; i < prefill_pass_keep(end - first); ++i) {
        prefill_read_input(order[first + i] >> 2 & 0x7FFu, i);
    }
    return end;
}

// A pass's inputs (prefill_pass_read's) into its token groups, where the router's consumed groups were.
static void prefill_pass_inputs(const PrefillPass &pass) {
    noc_wait_outstanding_id(noc_id::pass_inputs);
    prefill_inputs_to_groups(pass.keep);
}

// A pass's gate and up over its inputs (to the first two quarters of a part of the gate and up arrays for each two
// rows, a part holding only the tiles of this shard's blocks), and this shard's slice of their SwiGLU outputs into the
// pass's down input groups.
static void prefill_pass_hidden(volatile uint32_t *desc, const PrefillPass &pass) {
    const uint32_t pass_input = prefill_group_input();
    const TtExpertSlice &hidden = pass.hidden;
    const uint32_t tile_first = hidden.first / 4u;
    const uint32_t gate_part = ((hidden.first + hidden.count - 1u) / 4u + 1u - tile_first) * TT_SWIGLU_TILE_BYTES;
    // A part's tile t (of the expert's) is at its base + t * tile bytes.
    const uint32_t gate_base = TT_SWIGLU_GATE_L1_ADDR - tile_first * TT_SWIGLU_TILE_BYTES;
    uint32_t output[prefill_tile_rows];
    // A shard's blocks span at most seven tiles (23 blocks at 8 shards).
    static_assert(prefill_tile_rows / 2u * 7u * TT_SWIGLU_TILE_BYTES <= TT_SWIGLU_EXPERT_BYTES);

    for (uint32_t gate = 0; gate < 2u; ++gate) {
        const uint32_t array = gate_base + (gate ? 0u : TT_SWIGLU_EXPERT_BYTES);
        for (uint32_t i = 0; i < pass.keep; ++i) {
            output[i] = array + i / 2u * gate_part + i % 2u * 128u;
        }
        DramRef weight = desc_dram_ref(desc, gate ? TT_LAYER_REF_GATE_WEIGHT : TT_LAYER_REF_UP_WEIGHT);
        DramRef bias = desc_dram_ref(desc, gate ? TT_LAYER_REF_GATE_BIAS : TT_LAYER_REF_UP_BIAS);
        weight.addr += hidden.offset * TT_BFP8_STRIP_BYTES;
        bias.addr += pass.expert * TT_GPT_OSS_DIM * sizeof(uint16_t);
        prefill_expert_matvec(weight, bias, pass_input, pass.keep, output, hidden.first, hidden.count,
                              TT_SWIGLU_TILE_BYTES, pass.chained, pass.chain_last);
    }
    profile_stage(TT_PROFILE_EXPERT);
    // Two rows a part: both quarters from one unpack, packed straight into their slots of the down input groups.
    const uint32_t row_bytes = TT_MVMUL_GROUP_ROW_BYTES;
    cfg(14, row_bytes << 16);
    for (uint32_t i = 0; i < pass.keep; i += 2u) {
        swiglu_blocks(pass.group + i / 8u * TT_PREFILL_DIM_GROUP_BYTES + i % 8u * 32u, hidden.first, hidden.count,
                      gate_base + i / 2u * gate_part, pass.keep - i > 1u ? 2u : 1u, row_bytes);
    }
    cfg(14, 0u);
    profile_stage(TT_PROFILE_SWIGLU);
}

// This chip's part of a pass's hidden vectors in every local peer's chip stage (one gather; this tile's slices of its
// own groups copied in first, the helpers' already there), then posted to the other chips (exchange_send, to the pass
// stage, on NoC 1) and to each group's owner tile (its own column already there). The post goes on NoC 1 because the
// PCIe tile takes it only as fast as its link drains: on NoC 0 these copies and the next pass's writes would wait
// behind it. On one chip the chip stage is the set and the gather is of this tile's own groups only: each helper
// gathers its own with the same helper of every peer (prefill_partner_task). The groups alternate between two sets by
// pass, so the next pass's gate, up and SwiGLU run while this exchange is in flight, and this gather's barrier finds
// every peer, and every peer's helpers, done with the set's last pass (two passes back).
static void prefill_pass_send(const PrefillPass &pass) {
    const uint32_t shard = mesh_shard_index();
    const uint32_t shard_count = MESH_SHARD_COUNT;
    const uint32_t chip_first = shard - shard % MESH_PEER_COUNT;
    const uint32_t chip_begin = tt_hidden_block_bound(chip_first, shard_count);
    const uint32_t chip_end = tt_hidden_block_bound(chip_first + MESH_PEER_COUNT, shard_count);
    const uint32_t groups = (pass.count + 7u) / 8u;
    const uint32_t stage = prefill_chip_stage(pass.group);
    const uint32_t me = noc_own_coord();
    const uint32_t begin = chip_begin * TT_MVMUL_GROUP_ROW_BYTES;
    const uint32_t bytes = (chip_end - chip_begin) * TT_MVMUL_GROUP_ROW_BYTES;
    uint32_t offset[prefill_pass_rows / 8u];
    uint32_t size[prefill_pass_rows / 8u];

    for (uint32_t g = 0; g < groups; ++g) {
        offset[g] = pass.hidden.first * TT_MVMUL_GROUP_ROW_BYTES - begin;
        size[g] = pass.hidden.count * TT_MVMUL_GROUP_ROW_BYTES;
        if (stage != pass.group && g * 8u < pass.keep) {
            noc_write_from_l1_async(me, stage + g * prefill_chip_stride + offset[g],
                                    pass.group + g * TT_PREFILL_DIM_GROUP_BYTES + offset[g] + begin, size[g]);
        }
    }
    noc_wait_outstanding_id0();
    allgather_strided(stage, prefill_chip_stride, stage != pass.group ? groups : (pass.keep + 7u) / 8u, offset, size);
    exchange_tag = 1u + pass.expert;
    exchange_send(stage - begin, begin, bytes, prefill_chip_stride, groups, TT_PREFILL_PASS_STAGE_L1_ADDR, 1u);
    exchange_tag = 0u;
    for (uint32_t g = 0; stage != pass.group && g < groups; ++g) {
        uint32_t base;
        const uint32_t column = prefill_pass_owner(pass.count, pass.group, g, base);
        noc_write_from_l1_async(column ? (me & ~63u) | column : me, base + begin, stage + g * prefill_chip_stride,
                                bytes);
    }
}

// A pass's exchange finished (its hidden vectors from every shard), then its down projections: each routed row's
// slice, contiguous BF16 from block down_first on, into the down area, then to its place in DRAM.
static void prefill_pass_down_rows(volatile uint32_t *desc, const PrefillPass &pass) {
    const uint32_t shard = mesh_shard_index() % TT_MAX_GLOBAL_SHARDS; // a partner's: its shard's
    const uint32_t shard_count = MESH_SHARD_COUNT;
    const uint32_t down_first = tt_residual_block_bound(shard, shard_count);
    const uint32_t down_count = tt_residual_block_bound(shard + 1u, shard_count) - down_first;
    uint32_t output[prefill_tile_rows];

    noc_wait_outstanding_id0(); // the previous pass's slices are out of the down area
    for (uint32_t i = 0; i < pass.keep; ++i) {
        output[i] = prefill_down_slice(i, down_first) - down_first * 32u;
    }
    DramRef weight = desc_dram_ref(desc, TT_LAYER_REF_DOWN_WEIGHT);
    DramRef bias = desc_dram_ref(desc, TT_LAYER_REF_DOWN_BIAS);
    weight.addr += pass.expert * down_count * TT_BFP8_STRIP_BYTES;
    bias.addr += pass.expert * TT_GPT_OSS_DIM * sizeof(uint16_t);
    prefill_expert_matvec(weight, bias, pass.group, pass.keep, output, down_first, down_count, 128u, pass.chained,
                          pass.chain_last);
    for (uint32_t i = 0; i < pass.keep; ++i) {
        const DramRef down = prefill_stage(prefill_down_stage(pass.row[i], pass.rank[i]));
        noc_write_from_l1_async(down.coord, down.addr, prefill_layout.down + i * prefill_layout.down_bytes,
                                prefill_layout.down_bytes);
    }
}

// Helper h's token groups of a pass (prefill_pass_split's rows for group tile 1 + h) to it (prefill_partner_task):
// kind 0 their inputs, gate, up and SwiGLU into its own set (the pass's) and, across chips, its slices into the shard's
// chip stage; kind 1 their down projections once the set holds their whole inputs (on one chip, once the helper has
// gathered them with the same helper of every local peer). One task at a time a helper: waits for the
// helper to finish its last. Returns the task's sequence number, or 0 when the helper has no rows in the pass.
[[gnu::cold]] static uint32_t prefill_partner_post(volatile uint32_t *desc, uint32_t kind, const PrefillPass &pass,
                                                   uint32_t helper) {
    const uint32_t first = prefill_pass_split(pass.count, 1u + helper);
    const uint32_t end = prefill_pass_split(pass.count, 2u + helper);
    if (first == end) {
        return 0u;
    }
    volatile uint32_t *task = prefill_partner_words(helper);
    task[prefill_word::kind] = kind | uint32_t(pass.chained) << 8 |
                               uint32_t(2u + helper == prefill_pass_tiles(pass.count)) << 9 |
                               uint32_t(pass.group != prefill_layout.down_input) << 10;
    task[prefill_word::desc] = uint32_t(desc);
    task[prefill_word::pass::expert] = pass.expert;
    task[prefill_word::pass::count] = end - first;
    task[prefill_word::pass::stage] = prefill_chip_stage(pass.group) + first / 8u * prefill_chip_stride;
    task[prefill_word::pass::stage_coord] = PHYS_RD32(TT_L1_PREFILL_STAGE_COORD_ADDR);
    task[prefill_word::pass::stage_src] = PHYS_RD32(TT_L1_PREFILL_STAGE_SRC_ADDR);
    for (uint32_t i = first; i < end; ++i) {
        task[prefill_word::pass::rows + i - first] = pass.row[i] << 2 | pass.rank[i];
    }
    return prefill_partner_send(prefill_word::pass::rows - 1u + end - first,
                                pass.row[end - 1u] << 2 | pass.rank[end - 1u], 0u, 0u, helper);
}

// A pass's exchange finished, then its down projections: this shard's rows here, the other groups' on the helpers.
static void prefill_pass_down(volatile uint32_t *desc, const PrefillPass &pass) {
    const uint32_t groups = (pass.count + 7u) / 8u;
    ExchangeOwners tiles;
    for (uint32_t g = 0; g < groups; ++g) {
        tiles.column[g] = prefill_pass_owner(pass.count, pass.group, g, tiles.base[g]);
    }
    exchange_finish(pass.group, TT_PREFILL_DIM_GROUP_BYTES, groups, false, TT_PREFILL_PASS_STAGE_L1_ADDR, &tiles, 1u);
    noc_wait_outstanding_id0(); // this chip's columns are at their owners
    profile_stage(TT_PROFILE_SWIGLU);
    for (uint32_t helper = 0; pass.keep < pass.count && helper < prefill_helpers(); ++helper) {
        prefill_partner_post(desc, 1u, pass, helper);
    }
    prefill_pass_down_rows(desc, pass);
    profile_stage(TT_PROFILE_EXPERT);
}

// A helper's finished task: once its writes are acked, its sequence number to its word of the shard's
// TT_L1_PREFILL_PARTNER_DONE_ADDR (read back before the NoC reads it).
static void prefill_partner_done(const volatile uint32_t *task, uint32_t worker) {
    noc_wait_outstanding_id0();
    const uint32_t sequence = task[prefill_word::sequence];
    const uint32_t done =
        TT_L1_PREFILL_PARTNER_DONE_ADDR + (mesh_shard_index() / TT_MAX_GLOBAL_SHARDS - 1u) * sizeof(uint32_t);
    PHYS_WR32(done, sequence);
    while (PHYS_RD32(done) != sequence) {
    }
    noc_write_from_l1(worker, done, done, sizeof(uint32_t));
}

// A helper tile's prefill task from its shard (prefill_partner_post), in its own L1 at the shard's addresses (none
// in use on a helper during prefill); then its sequence number to its word of the shard's
// TT_L1_PREFILL_PARTNER_DONE_ADDR.
[[gnu::cold, gnu::noinline]] static void prefill_partner_task(const volatile uint32_t *task) {
    const uint32_t shard = mesh_shard_index() % TT_MAX_GLOBAL_SHARDS;
    const uint32_t worker = PHYS_RD32(TT_L1_PARTNER_COORD_ADDR);
    volatile uint32_t *desc = (volatile uint32_t *)task[prefill_word::desc];
    if (task[prefill_word::kind] >= 2u && task[prefill_word::kind] <= 4u) {
        if (task[prefill_word::kind] == 2u) {
            prefill_partner_attention(task, worker);
        } else if (task[prefill_word::kind] == 3u) {
            prefill_partner_kv(task, worker);
        } else if constexpr (MESH_SHARD_COUNT > TT_GPT_OSS_KV_HEADS) {
            prefill_partner_combine(task, worker); // posted only with a spread cache
        }
        prefill_partner_done(task, worker);
        return;
    }
    PHYS_WR32(TT_L1_PREFILL_STAGE_COORD_ADDR, task[prefill_word::pass::stage_coord]);
    PHYS_WR32(TT_L1_PREFILL_STAGE_SRC_ADDR, task[prefill_word::pass::stage_src]);
    PrefillPass pass;
    pass.expert = task[prefill_word::pass::expert];
    pass.count = task[prefill_word::pass::count];
    pass.keep = pass.count;
    pass.group = prefill_pass_set(task[prefill_word::kind] >> 10 & 1u);
    pass.chained = task[prefill_word::kind] >> 8 & 1u;
    pass.chain_last = task[prefill_word::kind] >> 9 & 1u;
    pass.hidden = tt_expert_hidden_slice(pass.expert, shard, MESH_SHARD_COUNT, MESH_PEER_COUNT);
    for (uint32_t i = 0; i < pass.count; ++i) {
        pass.row[i] = task[prefill_word::pass::rows + i] >> 2;
        pass.rank[i] = task[prefill_word::pass::rows + i] & 3u;
    }
    const uint32_t groups = (pass.count + 7u) / 8u;
    if ((task[prefill_word::kind] & 0xFFu) == 0u) {
        for (uint32_t i = 0; i < pass.count; ++i) {
            prefill_read_input(pass.row[i], i);
        }
        prefill_pass_inputs(pass);
        prefill_pass_hidden(desc, pass);
        const uint32_t offset = pass.hidden.first * TT_MVMUL_GROUP_ROW_BYTES;
        // Its columns of the chip stage: from the chip's first block on.
        const uint32_t stage =
            task[prefill_word::pass::stage] + offset -
            tt_hidden_block_bound(shard - shard % MESH_PEER_COUNT, MESH_SHARD_COUNT) * TT_MVMUL_GROUP_ROW_BYTES;
        for (uint32_t g = 0; MESH_SHARD_COUNT > MESH_PEER_COUNT && g < groups; ++g) {
            noc_write_from_l1_async(worker, stage + g * prefill_chip_stride,
                                    pass.group + g * TT_PREFILL_DIM_GROUP_BYTES + offset,
                                    pass.hidden.count * TT_MVMUL_GROUP_ROW_BYTES);
        }
    } else {
        if (MESH_SHARD_COUNT == MESH_PEER_COUNT) {
            uint32_t offset[prefill_pass_rows / 8u];
            uint32_t size[prefill_pass_rows / 8u];
            for (uint32_t g = 0; g < groups; ++g) {
                offset[g] = pass.hidden.first * TT_MVMUL_GROUP_ROW_BYTES;
                size[g] = pass.hidden.count * TT_MVMUL_GROUP_ROW_BYTES;
            }
            allgather_strided(pass.group, TT_PREFILL_DIM_GROUP_BYTES, groups, offset, size);
        }
        prefill_pass_down_rows(desc, pass);
    }
    prefill_partner_done(task, worker);
}

// One layer's MoE half for a prefill command's tokens, after their attention halves: the post-attention norms and the
// router `rows` rows at a time (each norm output into DRAM too), then expert by expert the rows routed to it (each
// expert's weights read once a pass of up to prefill_pass_rows rows, the inputs read back from DRAM a pass ahead), then
// each row's reduction over its four experts in order. Each row's values are exactly what moe() computes for its token.
[[gnu::noinline]] static void prefill_moe(volatile uint32_t *desc, uint32_t count) {
    const uint32_t shard = mesh_shard_index();
    const uint32_t shard_count = MESH_SHARD_COUNT;
    const uint32_t peers = MESH_PEER_COUNT;
    const uint32_t me = noc_own_coord();
    const uint32_t experts = MODEL_EXPERT_COUNT;
    const uint32_t residual_offset = residual_first(shard, shard_count) * sizeof(float);
    const DramRef stage = prefill_stage(0u);
    uint32_t output[TT_MVMUL_ROWS_MAX];

    const uint32_t parts = tt_router_shards(experts, peers);
    const uint32_t router_rows = experts / parts;
    const uint32_t router_offset = (mesh_peer_index() % parts) * router_rows * sizeof(float);
    DramRef router_bias = desc_dram_ref(desc, TT_LAYER_REF_ROUTER_BIAS);
    router_bias.addr += router_offset;
    bool posted = false;
    for (uint32_t base = 0; base < count; base += prefill_layout.rows) {
        const uint32_t rows = count - base < prefill_layout.rows ? count - base : prefill_layout.rows;
        const uint32_t batch_end = base + rows;
        // Once the attention half's last slots are saved; the load also waits for the previous batch's norm outputs
        // to leave their slots.
        noc_wait_outstanding_id0();
        prefill_residuals(base, rows, false);
        prefill_norms(desc_dram_ref(desc, TT_LAYER_REF_POST_ATTENTION_NORM), rows, posted);
        for (uint32_t row = base; row < batch_end; ++row) {
            noc_write_from_l1_async(stage.coord, stage.addr + row * prefill_input_bytes, prefill_moe_input(row - base),
                                    prefill_input_bytes);
        }
        profile_stage(TT_PROFILE_NORM);
        // These rows' norm outputs into the router's groups.
        prefill_inputs_to_groups(rows);
        profile_stage(TT_PROFILE_NORM);
        for (uint32_t row = 0; row < rows; ++row) {
            output[row] = prefill_layout.router + row * TT_GPT_OSS_MAX_EXPERTS * sizeof(float) + router_offset;
        }
        // The next batch's first norm group, under the router.
        posted = batch_end < count && prefill_norms_ahead(batch_end, count - batch_end);
        prefill_rows_matvec<DataFormat::FP32>(desc_dram_ref(desc, TT_LAYER_REF_ROUTER_WEIGHT), router_bias,
                                              TT_GPT_OSS_DIM, router_rows / TT_MVMUL_TILE_DIM, rows, output);
        for (uint32_t row = 0; row < rows; ++row) {
            const uint32_t logits = output[row] - router_offset;
            if (parts > 1u) {
                allgather_range(logits, router_offset, router_rows * sizeof(float));
            }
            noc_write_from_l1(me, TT_BF16_MVMUL_OUT_L1_ADDR, logits, experts * sizeof(float));
            moe_top4(experts, prefill_route(base + row), prefill_route(base + row) + 4);
        }
        profile_stage(TT_PROFILE_ROUTER);
    }

    // The routed rows in expert order (expert << 13 | row << 2 | rank), each expert's in row and rank order.
    uint32_t *order = (uint32_t *)TT_PREFILL_ORDER_L1_ADDR;
    uint32_t *expert_end = (uint32_t *)TT_PREFILL_EXPERT_END_L1_ADDR;
    uint32_t total = 0u;
    for (uint32_t expert = 0; expert < experts; ++expert) {
        expert_end[expert] = 0u;
    }
    for (uint32_t row = 0; row < count; ++row) {
        for (uint32_t selected = 0; selected < 4u; ++selected) {
            ++expert_end[prefill_route(row)[selected]];
        }
    }
    for (uint32_t expert = 0; expert < experts; ++expert) {
        total += expert_end[expert];
        expert_end[expert] = total;
    }
    for (uint32_t row = count; row-- > 0u;) {
        for (uint32_t selected = 4u; selected-- > 0u;) {
            const uint32_t expert = prefill_route(row)[selected];
            order[--expert_end[expert]] = expert << 13 | row << 2 | selected;
        }
    }

    const uint32_t down_first = tt_residual_block_bound(shard, shard_count);
    const uint32_t down_count = tt_residual_block_bound(shard + 1u, shard_count) - down_first;
    // Pass n's down input groups in set n % 2; each pass's down projections run after the next pass's gate, up and
    // SwiGLU, with its exchange in flight between.
    PrefillPass passes[2];
    noc_wait_outstanding_id0(); // the norm outputs are in DRAM, and out of the slots the passes read into
    uint32_t end = prefill_pass_read(order, total, 0u);
    uint32_t n = 0u;
    for (uint32_t first = 0; first < total; ++n) {
        PrefillPass &pass = passes[n & 1u];
        pass.group = prefill_pass_set(n);
        pass.expert = order[first] >> 13;
        pass.count = end - first;
        pass.keep = prefill_pass_keep(pass.count);
        // Two tiles read their strips themselves: the shard's channel feeds two readers, and a chain only adds its lag.
        pass.chained = prefill_pass_tiles(pass.count) > 2u;
        pass.chain_last = false;
        pass.hidden = tt_expert_hidden_slice(pass.expert, shard, shard_count, peers);
        for (uint32_t i = 0; i < pass.count; ++i) {
            pass.row[i] = order[first + i] >> 2 & 0x7FFu;
            pass.rank[i] = order[first + i] & 3u;
        }
        prefill_pass_inputs(pass);
        uint32_t upper[TT_MAX_HELPERS];
        for (uint32_t helper = 0; helper < prefill_helpers(); ++helper) {
            upper[helper] = prefill_partner_post(desc, 0u, pass, helper);
        }
        first = end;
        if (first < total) {
            end = prefill_pass_read(order, total, first);
        }
        prefill_pass_hidden(desc, pass);
        if (n) {
            prefill_pass_down(desc, passes[(n - 1u) & 1u]);
        }
        for (uint32_t helper = 0; helper < prefill_helpers(); ++helper) {
            prefill_partner_wait(upper[helper], helper); // the helpers' groups' SwiGLU outputs are in
        }
        prefill_pass_send(pass);
    }
    prefill_pass_down(desc, passes[(n - 1u) & 1u]);
    for (uint32_t helper = 0; helper < prefill_helpers(); ++helper) {
        prefill_partner_wait(prefill_helper_sequence[helper], helper); // the helpers' down slices are in DRAM
    }
    // The passes' down input sets overlap the norm scratch, which the peers' next norms write: every local peer is done
    // with its last pass first.
    allgather_barrier();

    for (uint32_t row = 0; row < count; ++row) {
        const uint32_t chunk_row = row % prefill_down_rows;
        const uint32_t rest = count - (row - chunk_row);
        const uint32_t rows = rest < prefill_down_rows ? rest : prefill_down_rows;
        if (!chunk_row) {
            // The next rows' slices and residual slots back from DRAM, once the passes' writes (and the last rows'
            // copies and slots) are done.
            noc_wait_outstanding_id0();
            mvmul_read_strip(stage, prefill_down_stage(row, 0u), rows * 4u * prefill_layout.down_bytes,
                             prefill_layout.down, 0u);
            prefill_residuals(row, rows, false);
        }
        for (uint32_t selected = 0; selected < 4u; ++selected) {
            const uint32_t slice = prefill_down_slice(chunk_row * 4u + selected, down_first);
            const uint32_t end_block = down_first + down_count;
            for (uint32_t block = down_first; block < end_block;) {
                const uint32_t tile_end = (block / 4u + 1u) * 4u;
                const uint32_t run_end = tile_end < end_block ? tile_end : end_block;
                noc_write_from_l1_async(me,
                                        TT_MOE_DOWN4_L1_ADDR + selected * TT_MOE_DOWN4_EXPERT_BYTES +
                                            (block / 4u) * TT_SWIGLU_TILE_BYTES + (block & 3u) * 32u,
                                        slice + (block - down_first) * 32u, (run_end - block) * 32u);
                block = run_end;
            }
        }
        noc_wait_outstanding_id0();
        moe_reduce_blocks(prefill_route(row) + 4, down_first, down_count,
                          prefill_residual_slot(chunk_row) - residual_offset);
        if (chunk_row + 1u == rows) {
            prefill_residuals(row - chunk_row, rows, true);
        }
    }
    profile_stage(TT_PROFILE_RESIDUAL);
}

// Layer by layer over the prompt tokens: the attention half in batches of up to two token groups, then the MoE half
// for all of them. The order changes, not the arithmetic: token t of a layer reads the cache rows the
// tokens before it wrote in that layer, as it would in order.
static void prefill(uint32_t first_position, uint32_t count, uint32_t layer_count, uint32_t flags) {
    const uint32_t batch = prefill_layout.rows;
    peer_north = true;

    const uint32_t owned =
        TT_MOE_RESIDUAL_L1_ADDR + residual_first(mesh_shard_index(), MESH_SHARD_COUNT) * sizeof(float);
    for (uint32_t t = 0; t < count; ++t) {
        const DramRef slot = prefill_residual_stage(t);
        load_token_embedding(PHYS_RD32(TT_PREFILL_TOKENS_L1_ADDR + t * sizeof(uint32_t)));
        noc_write_from_l1(slot.coord, slot.addr, owned, prefill_slot_bytes());
    }
    // Across chips the norms' chip stage lies over the embeddings' buffers: every peer is done with them first.
    if (MESH_SHARD_COUNT > MESH_PEER_COUNT) {
        allgather_barrier();
    }
    profile_stage(TT_PROFILE_EMBED);
    for (uint32_t i = 0; i < layer_count; ++i) {
        volatile uint32_t *desc = (volatile uint32_t *)(TT_LAYER_DESC_L1_ADDR + i * TT_LAYER_DESC_BYTES);

        uint32_t state = 0u;
        for (uint32_t first = 0; first < count; first += batch) {
            const uint32_t rows = count - first < batch ? count - first : batch;
            state = prefill_attention(desc, i, first_position, first, rows, count - first - rows, state);
        }
        prefill_moe(desc, count);
    }
    peer_north = false; // every peer write was waited for (peer_writes_wait)
    if (flags & TT_TOKEN_FLAG_LOGITS) {
        const DramRef slot = prefill_residual_stage(count - 1u);
        noc_wait_outstanding_id0(); // the last row's slot is saved
        noc_read_to_l1(slot.coord, slot.addr, owned, prefill_slot_bytes());
        final_logits_shard();
        profile_stage(TT_PROFILE_LOGITS);
    }
}

// The values tools/collectives.py models the cross-tile protocols with, as this image has them, in the ELF only
// (brisc.ld's .collectives isn't loaded). The tool reads each entry's name from this list and checks the ones it
// computes itself.
[[gnu::section(".collectives"), gnu::used]] static const uint32_t collectives_values[] = {
    MESH_SHARD_COUNT,
    MESH_PEER_COUNT,
    MODEL_EXPERT_COUNT,
    prefill_layout.rows,
    prefill_layout.row_output,
    prefill_layout.row_output_bytes,
    prefill_layout.down_input,
    prefill_layout.router,
    prefill_layout.down,
    prefill_layout.down_bytes,
    prefill_layout.residual,
    prefill_norm_rows,
    prefill_norm_set,
    prefill_norm_weight_offset,
    prefill_norm_stage_offset,
    prefill_norm_own_offset,
    prefill_norm_own_bytes,
    prefill_norm_chip_bytes,
    prefill_input_bytes,
    prefill_pass_groups,
    prefill_pass_rows,
    prefill_down_rows,
    prefill_tile_rows,
    prefill_chip_stride,
    exchange_payload_id,
    attention_quarter_run,
    attention_chunk_blocks,
    attention_partial_output_bytes,
    tt_residual_block_bound(1u, MESH_SHARD_COUNT),
    tt_residual_block_bound(MESH_SHARD_COUNT - 1u, MESH_SHARD_COUNT),
    tt_residual_blocks_max(MESH_SHARD_COUNT),
    tt_hidden_block_bound(MESH_SHARD_COUNT - 3u, MESH_SHARD_COUNT),
    tt_attention_block_bound(TT_KV_ROW_BLOCKS, MESH_SHARD_COUNT - 1u, MESH_SHARD_COUNT),
    tt_logits_block_bound(MESH_SHARD_COUNT - 1u, MESH_SHARD_COUNT),
    tt_expert_hidden_slice(5u, MESH_SHARD_COUNT - 3u, MESH_SHARD_COUNT, MESH_PEER_COUNT).first,
    tt_expert_hidden_slice(5u, MESH_SHARD_COUNT - 3u, MESH_SHARD_COUNT, MESH_PEER_COUNT).count,
    tt_router_shards(MODEL_EXPERT_COUNT, MESH_PEER_COUNT),
    tt_prefill_pass_groups(MESH_SHARD_COUNT),
};

extern "C" void brisc_main() {
    hw_init();
    // A helper tile serves its shard and stays out of the shards' barriers. It writes no tile's matvec
    // input: only its shard's partial save and done word, after a task the shard sends once past this barrier.
    if (mesh_shard_index() >= TT_MAX_GLOBAL_SHARDS) {
        attention_helper();
    }
    // Peers gather into the matvec input, where hw_init's code is: none starts a command before every one has left it.
    allgather_barrier();
    for (;;) {
        while (!PHYS_RD32(TT_L1_GO_ADDR)) {
            FENCE();
        }

        uint32_t command = PHYS_RD32(TT_L1_COMMAND_ADDR);
        if (command == TT_COMMAND_TOKEN || command == TT_COMMAND_PREFILL) {
            const uint32_t position = PHYS_RD32(TT_L1_LAYER_POSITION_ADDR);
            const uint32_t layer_count = PHYS_RD32(TT_L1_LAYER_COUNT_ADDR);
            const uint32_t flags = PHYS_RD32(TT_L1_TOKEN_FLAGS_ADDR);

            profile_begin();
            if (command == TT_COMMAND_TOKEN) {
                token(PHYS_RD32(TT_L1_TOKEN_INDEX_ADDR), position, layer_count, flags);
            } else {
                prefill(position, PHYS_RD32(TT_L1_PREFILL_COUNT_ADDR), layer_count, flags);
            }
            // Clear before the barrier: the host can post the next token as soon as
            // shard 0 reports completion, while another shard is still leaving it.
            PHYS_WR32(TT_L1_GO_ADDR, 0);
            FENCE();
            allgather_barrier();
            exchange_across_chips(0u, 0u, 0u, 0u, 1u);
            profile_stage(TT_PROFILE_COMPLETION);
            if (mesh_shard_index() == 0u) {
                PHYS_WR32(TT_L1_SENTINEL_ADDR, TT_SENTINEL_TOKEN);
            }
        } else {
            PHYS_WR32(TT_L1_GO_ADDR, 0);
            PHYS_WR32(TT_L1_SENTINEL_ADDR, 0xBAD00000u | command);
        }
    }
}
