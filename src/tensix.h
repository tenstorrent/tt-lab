// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Named-field forms of the Tensix instructions the firmware writes most (encodings from ckernel_ops.h). Each returns
// the instruction word: TTI(word) inserts a constant one into the instruction stream, checked at compile time (a
// field out of range, or set to a mode the ISA documents as unsupported, fails the build); tensix_instruction(word)
// takes words with run-time fields, unchecked.

#pragma once

#include "ckernel_ops.h"
#include "fw.h"
#include <stdint.h>

void tensix_field_out_of_range(); // not constexpr: calling it stops constant evaluation with an error

static inline constexpr uint32_t tensix_field(uint32_t value, uint32_t max) {
    if (__builtin_is_constant_evaluated() && value > max) {
        tensix_field_out_of_range();
    }
    return value;
}

template<uint32_t word> constexpr uint32_t tensix_constant = word;
#define TTI(word) INSTRUCTION_WORD(tensix_constant<(word)>)

// UNPACR in multi-context mode, context 0, ADC 0, Last set (the only form used here). The ADCs advance after the
// unpack: channel 0 addresses L1, channel 1 the destination.
struct Unpacr {
    uint32_t unpacker = 0; // 0: SrcA (or Dst), 1: SrcB
    uint32_t ch0_z = 0;
    uint32_t ch0_y = 0;
    uint32_t ch1_z = 0;
    uint32_t ch1_y = 0;
    bool flip_src = false; // hand the Src bank to the Matrix Unit when done
};

static inline constexpr uint32_t unpacr(Unpacr u) {
    const uint32_t addr_mode = (tensix_field(u.ch1_y, 3u) << 6) + (tensix_field(u.ch1_z, 3u) << 4) +
                               (tensix_field(u.ch0_y, 3u) << 2) + tensix_field(u.ch0_z, 3u);
    return TT_OP_UNPACR(tensix_field(u.unpacker, 1u), addr_mode, 0u, 0u, 0u, 1u, uint32_t(u.flip_src), 0u, 0u, 0u, 0u,
                        0u, 1u);
}

// PACR with the supported fields only.
struct Pacr {
    uint32_t addr_mod = 0; // the packer AddrMod (set_pack_addr_mod)
    bool strided = false;  // DstAccessMode: read interfaces read rows 8 apart
    uint32_t rows = 0;     // ReadIntfSel: which of the group's four Dst rows to read; 0 reads all four
    bool last = false;
};

static inline constexpr uint32_t pacr(Pacr p) {
    // ReadIntfSel values other than 0, 0b0001, 0b0011, 0b0101, 0b0111, 0b1010 and 0b1111 are UnsupportedFunctionality.
    if (__builtin_is_constant_evaluated() && (p.rows > 15u || !((0x84ABu >> p.rows) & 1u))) {
        tensix_field_out_of_range();
    }
    return TT_OP_PACR(0u, 0u, uint32_t(p.strided), tensix_field(p.addr_mod, 3u), 0u, 0u, p.rows, 0u, 0u, 0u, 0u,
                      uint32_t(p.last));
}

// ADDR_MOD_AB_SEC[index] and ADDR_MOD_DST_SEC[index]: how Matrix and Vector Unit instructions with AddrMod `index`
// advance the RWCs.
struct AddrMod {
    uint32_t srca_incr = 0;
    bool srca_clear = false;
    uint32_t srcb_incr = 0;
    bool srcb_clear = false;
    uint32_t dst_incr = 0;
    uint32_t fidelity_incr = 0;
    bool fidelity_clear = false;
};

template<uint32_t index, AddrMod m> static inline void set_addr_mod() {
    TTI(TT_OP_SETC16(12u + tensix_field(index, 7u), tensix_field(m.srca_incr, 63u) + (uint32_t(m.srca_clear) << 7) +
                                                        (tensix_field(m.srcb_incr, 63u) << 8) +
                                                        (uint32_t(m.srcb_clear) << 15)));
    TTI(TT_OP_SETC16(28u + index, tensix_field(m.dst_incr, 1023u) + (tensix_field(m.fidelity_incr, 3u) << 13) +
                                      (uint32_t(m.fidelity_clear) << 15)));
}

// ADDR_MOD_PACK_SEC[index]: how a PACR with AddrMod `index` advances the packer's source (Dst) and destination Y.
struct PackAddrMod {
    uint32_t ysrc_incr = 0;
    bool ysrc_clear = false; // clears source Y and its carry register
    uint32_t ydst_incr = 0;
};

template<uint32_t index, PackAddrMod m> static inline void set_pack_addr_mod() {
    TTI(TT_OP_SETC16(37u + tensix_field(index, 3u), tensix_field(m.ysrc_incr, 15u) + (uint32_t(m.ysrc_clear) << 5) +
                                                        (tensix_field(m.ydst_incr, 15u) << 6)));
}
