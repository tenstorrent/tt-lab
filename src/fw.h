// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// General firmware helpers/constants that are minimally project-specific and likely to be useful for
// arbitrary device-side code (e.g. other workloads or probes)
#pragma once

#define PHYS_RD32(addr) (*(volatile uint32_t *)(addr))
#define PHYS_WR32(addr, data)                                                                                          \
    do {                                                                                                               \
        *(volatile uint32_t *)(addr) = data;                                                                           \
    } while (0)

#define FENCE() __asm__ volatile("fence rw, rw" ::: "memory")

// FENCE, then this core's earlier stores are in L1: a fence retires once the L1 port has taken them, and a load
// through the same port (any L1 word), consumed, returns only after they are written. Before the NoC or an unpacker
// reads what the core just stored.
#define FENCE_L1()                                                                                                     \
    do {                                                                                                               \
        uint32_t fence_l1_word;                                                                                        \
        __asm__ volatile("fence rw, rw\n\tlw %0, 0(x0)\n\taddi x0, %0, 0" : "=&r"(fence_l1_word) : : "memory");        \
    } while (0)

#define NOC0_BASE 0xFFB20000u
#define NOC_INSTANCE_OFFSET 0x10000u // NoC 1's registers: NOC0_BASE + this
#define NOC_OVERLAY_BASE 0xFFB40000u
#define TENSIX_REGFILE_BASE 0xFFE00000u
#define TENSIX_INST_BASE 0xFFE40000u
#define TENSIX_CFG_BASE 0xFFEF0000u

#define NOC_TARG_ADDR_LO 0x000u
#define NOC_TARG_ADDR_MID 0x004u
#define NOC_TARG_ADDR_HI 0x008u
#define NOC_RET_ADDR_LO 0x00Cu
#define NOC_RET_ADDR_MID 0x010u
#define NOC_RET_ADDR_HI 0x014u
#define NOC_PACKET_TAG 0x018u
#define NOC_CTRL 0x01Cu
#define NOC_AT_LEN_BE 0x020u
#define NOC_AT_DATA 0x028u
#define NOC_CMD_CTRL 0x040u
#define NOC_COUNTER_CLEAR 0x060u
#define NOC_CMD_BUF_AVAIL 0x064u
#define NOC_ID_LOGICAL 0x148u
#define NOC_COUNTER_BASE 0x200u
#define NOC_MST_REQS_OUTSTANDING_ID0 16u

#define NOC_CMD_BUF_OFFSET 0x800u

#define NOC_CTRL_RD_NONPOSTED 0x2090u // static VC 1
#define NOC_CTRL_WR_NONPOSTED 0x12u
#define NOC_CTRL_AT_POSTED 0x01u
#define NOC_AT_INCR_GET 0x107Cu // NOC_AT_WRAP(31) | NOC_AT_INS_INCR_GET

#define STALL_PACK (1 << 2)
#define STALL_UNPACK (1 << 3)
#define STALL_THCON (1 << 5)
#define STALL_MATH (1 << 6)
#define STALL_SFPU (1 << 8)
#define WAIT_UNPACK0 (1 << 1)
#define WAIT_PACK (1 << 3)
#define WAIT_FPU (1 << 4)
#define WAIT_SFPU (1 << 11)

enum class DataFormat : uint32_t {
    FP32 = 0u,
    TF32 = 4u,
    BF16 = 5u,
    BFP8 = 6u
};

enum class L1Base : uint32_t {
    Pack = 69,
    Unpack0 = 76,
    Unpack1 = 124
};

static inline void tensix_instruction(uint32_t instruction) {
    // Replace with __builtin_rvtt_submit(uint32_t opcode) when SFPI supports it:
    // https://github.com/tenstorrent/tt-metal/issues/56906
    // Select after inlining/constant propagation; runtime operands use the instruction port.
    if (__builtin_constant_p(instruction)) {
        INSTRUCTION_WORD(instruction);
    } else {
        PHYS_WR32(TENSIX_INST_BASE, instruction);
    }
}

// One PACK with xttzbkb (BH's subset of Zbkb).
static inline uint32_t pack_u16(uint32_t low, uint32_t high) {
    return (low & 0xFFFFu) | (high << 16);
}
