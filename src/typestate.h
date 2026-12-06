// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Data hazards between this tile's agents (BRISC, the NoC and the Tensix engines through L1), rejected when the
// firmware is compiled. brisc.cpp's own header: it uses fw.h, tensix.h and constants.h.
//
// Every check here is a C++ type rule, so whether a program builds doesn't depend on the optimizer or the compiler
// version. For code written through these types, the build fails if
//   - a NoC read's destination is used before the read is waited for, or the read uses a transaction ID someone else
//     waits on;
//   - the NoC or an unpacker is handed bytes BRISC stored without the fence and read-back that puts them in L1;
//   - BRISC loads what the NoC or the packer wrote without the fence first (its data cache doesn't see their writes);
//   - a buffer is passed where a buffer of another role or element type goes;
//   - a stage's fixed buffers overlap or are misaligned (l1::bad_region).
// A NoC read never waited for is not an error: its token waits when it goes out of scope (late, never missing).
// tools/typestate_lint.py makes sure the typed stages it lists don't go around the types (no raw NoC reads, fences,
// PHYS_WR32 or volatile pointers).
//
// It can't see
//   - anything across tiles or chips: a post without its wait, a missing barrier, deadlock (collectives.py's job);
//   - the order of Tensix work: stalls, config under queued work, the packer's drain (plain TTI_ statements);
//   - state carried across loop iterations or calls (e.g. a stall needed on every iteration but the first);
//   - buffers that share L1 at different times: a layout list holds only buffers live together;
//   - a store through Writes after its publish();
//   - code that goes around the types: raw addresses, the untyped primitives, ready().
//
// Cost: none at run time. A buffer is its address in a register, and the tokens are locals the optimizer deletes.

#pragma once

#include <bit>
#include <stdint.h>

// brisc.cpp's primitives, which the typed forms below call.
static void noc_read_to_l1_async_id(uint32_t id, uint32_t src_coord, uint32_t src_addr, uint32_t dst_addr,
                                    uint32_t size);
static void noc_wait_outstanding_id(uint32_t id, uint32_t noc);
static void allgather_range(uint32_t base, uint32_t offset, uint32_t bytes);
static void exchange_across_chips(uint32_t base, uint32_t offset, uint32_t bytes, uint32_t stride, uint32_t pieces);
static void sfpu_sum_of_squares(uint32_t input_addr, uint32_t elements);
static inline void set_base_cfg(L1Base base, uint32_t l1_addr);
static void sfpu_scale_to_bf16(uint32_t input_addr, uint32_t weight_addr, uint32_t output_base, uint32_t scale_bits,
                               uint32_t elements);

// The NoC transaction IDs, by role. A wait on an ID waits for every read issued under it, so reads in flight together
// that are waited for at different points need different IDs: each role here has its own, and a read or wait names its
// role's. A new role goes in noc_ids_in_use too, whose check catches two roles on one ID.
namespace noc_id {
// Every blocking read and write and every collective's completion wait; a matvec's even strips, with the bias reads its
// first strip's wait completes; a chunk's keys.
constexpr uint32_t blocking = 0u;
// A matvec's odd strips; the norm's weight, the attention sinks and a chunk's values, each waited for by its own stage
// (a strip wait on the way completes one early, never late).
constexpr uint32_t second = 1u;
// The next matvec's first two strips, read ahead (this ID and the one after it), and a bias read ahead with the first.
constexpr uint32_t ahead = 2u;
// An expert pass's inputs, read during the pass before it.
constexpr uint32_t pass_inputs = 4u;
// The cross-chip exchanges' posts, on NoC 1's write buffer.
constexpr uint32_t exchange = 6u;
} // namespace noc_id

constexpr uint32_t noc_ids_in_use[] = {noc_id::blocking,   noc_id::second,      noc_id::ahead,
                                       noc_id::ahead + 1u, noc_id::pass_inputs, noc_id::exchange};

constexpr bool noc_ids_distinct() {
    for (uint32_t i = 0; i < sizeof(noc_ids_in_use) / sizeof(noc_ids_in_use[0]); ++i) {
        if (noc_ids_in_use[i] >= 16u) {
            return false;
        }
        for (uint32_t j = 0; j < i; ++j) {
            if (noc_ids_in_use[i] == noc_ids_in_use[j]) {
                return false;
            }
        }
    }
    return true;
}
static_assert(noc_ids_distinct(), "two NoC ID roles on one transaction ID, or an ID past 15");
// A matvec's strips alternate between the first two.
static_assert(noc_id::second == noc_id::blocking + 1u);

namespace l1 {

// A buffer's role is an empty struct naming what it holds; T is its element type. Its state:
//   Free   a destination: nothing here may read it yet.
//   Ready  its bytes are in L1: the NoC and the unpackers may read it, BRISC through view().
enum class State {
    Free,
    Ready
};

template<class R, class T, State S> struct Span;

// A whole buffer: its address.
template<class R, class T, State S> struct L1 {
    uint32_t base;

    Span<R, T, S> slice(uint32_t first, uint32_t count) const {
        return {base, first, count};
    }
};

template<class R, class T> using Buf = L1<R, T, State::Free>;
template<class R, class T> using Ready = L1<R, T, State::Ready>;

// Elements first .. first + count - 1 of a buffer.
template<class R, class T, State S> struct Span {
    uint32_t base;
    uint32_t first;
    uint32_t count;

    uint32_t offset() const {
        return first * uint32_t(sizeof(T));
    }
    uint32_t addr() const {
        return base + offset();
    }
    uint32_t bytes() const {
        return count * uint32_t(sizeof(T));
    }
};

// A buffer someone else filled (an earlier stage's result): the caller vouches that its bytes are in L1.
template<class R, class T> Ready<R, T> ready(Buf<R, T> b) {
    return {b.base};
}

// What BRISC may load from: made only by view(), after the fence.
template<class R, class T> struct View {
    uint32_t base;

    T operator[](uint32_t i) const {
        return ((volatile T *)base)[i];
    }
};

template<class R, class T> View<R, T> view(Ready<R, T> b) {
    FENCE();
    return {b.base};
}

// BRISC stores not yet in L1, to one element (store) or a buffer (write). publish() fences and reads back, so the
// NoC and the unpackers see them. A buffer the NoC or the packer wrote is fenced before BRISC stores into it, as
// before a load.
template<class R, class T> struct [[nodiscard]] Stored {
    Span<R, T, State::Free> dst;
};

template<class R, class T> Stored<R, T> store(Buf<R, T> b, uint32_t i, T value) {
    ((volatile T *)b.base)[i] = value;
    return {b.slice(i, 1u)};
}

template<class R, class T> Span<R, T, State::Ready> publish(Stored<R, T> s) {
    FENCE_L1();
    return {s.dst.base, s.dst.first, s.dst.count};
}

// Writes to a buffer from element `at` on; publish() makes the whole buffer Ready.
template<class R, class T> struct [[nodiscard]] Writes {
    uint32_t base;
    volatile T *at;

    volatile T &operator[](uint32_t i) const {
        return at[i];
    }
    Writes operator+(uint32_t i) const {
        return {base, at + i};
    }
};

template<class R, class T> Writes<R, T> write(Buf<R, T> b) {
    return {b.base, (volatile T *)b.base};
}

template<class R, class T> Writes<R, T> write(Ready<R, T> b) {
    FENCE();
    return {b.base, (volatile T *)b.base};
}

template<class R, class T> Ready<R, T> publish(Writes<R, T> w) {
    FENCE_L1();
    return {w.base};
}

// A DRAM region: a tile's NoC coordinate and an address there.
template<class T> struct Dram {
    uint32_t coord;
    uint32_t base;

    Dram<T> slice(uint32_t first) const {
        return {coord, base + first * uint32_t(sizeof(T))};
    }
};

// A NoC read in flight under transaction ID Id; noc_wait_outstanding_id() makes its destination Ready. One never
// waited for is waited for when it goes out of scope.
template<uint32_t Id, class R, class T> struct [[nodiscard]] Pending {
    Span<R, T, State::Free> dst;
    bool waited = false;

    explicit Pending(Span<R, T, State::Free> d) : dst(d) {}
    Pending(const Pending &) = delete;
    ~Pending() {
        if (!waited) {
            ::noc_wait_outstanding_id(Id, 0u);
        }
    }
};

// Blocking traffic's and the exchange payload's IDs: a read under either would be waited for by someone else's wait (a
// stall at best, at worst a wait that passes early).
constexpr bool noc_id_reserved(uint32_t id) {
    return id == noc_id::blocking || id == noc_id::exchange;
}

// A stage's buffers, for its layout check:
//     static_assert(l1::bad_region(regions) == 0u);
// bad_region() is 0 when the regions are aligned and pairwise disjoint; otherwise it is the position (from 1) of the
// first region that is misaligned or overlaps one before it, and GCC prints it ("the comparison reduces to (3 == 0)").
struct Region {
    uint32_t addr;
    uint32_t bytes;
    uint32_t align;
};

constexpr uint32_t bad_region(const Region *r, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        if (r[i].addr % r[i].align) {
            return i + 1u;
        }
        for (uint32_t j = 0; j < i; ++j) {
            if (r[i].addr < r[j].addr + r[j].bytes && r[j].addr < r[i].addr + r[i].bytes) {
                return i + 1u;
            }
        }
    }
    return 0u;
}

template<uint32_t N> constexpr uint32_t bad_region(const Region (&r)[N]) {
    return bad_region(r, N);
}

// A list built in a loop (a stage's buffers row by row): add() appends. A 129th region doesn't compile.
struct Regions {
    Region r[128];
    uint32_t n = 0;

    constexpr void add(uint32_t addr, uint32_t bytes, uint32_t align = 16u) {
        r[n++] = {addr, bytes, align};
    }
    constexpr void add(Region region) {
        r[n++] = region;
    }
};

constexpr uint32_t bad_region(const Regions &list) {
    return bad_region(list.r, list.n);
}

// The typed forms of brisc.cpp's primitives. They keep the primitives' names, so a call reads the same and
// collectives.py counts it as the primitive it is.
template<uint32_t Id, class R, class T>
Pending<Id, R, T> noc_read_to_l1_async_id(Dram<T> src, Span<R, T, State::Free> dst) {
    static_assert(Id < 16u && !noc_id_reserved(Id),
                  "a NoC read under a reserved transaction ID: someone else waits on it");
    ::noc_read_to_l1_async_id(Id, src.coord, src.base, dst.addr(), dst.bytes());
    return Pending<Id, R, T>(dst);
}

template<uint32_t Id, class R, class T> Span<R, T, State::Ready> noc_wait_outstanding_id(Pending<Id, R, T> &read) {
    if (!read.waited) {
        ::noc_wait_outstanding_id(Id, 0u);
    }
    read.waited = true;
    return {read.dst.base, read.dst.first, read.dst.count};
}

// This tile's slice to every peer on the chip, then the barrier: the whole buffer is Ready.
template<class R, class T> Ready<R, T> allgather_range(Span<R, T, State::Ready> own) {
    ::allgather_range(own.base, own.offset(), own.bytes());
    return {own.base};
}

template<class R, class T> void exchange_across_chips(Span<R, T, State::Ready> chip) {
    ::exchange_across_chips(chip.base, chip.offset(), chip.bytes(), 0u, 1u);
}

// An unpacker's base: only a Ready buffer.
template<class R, class T> void set_base_cfg(L1Base base, Ready<R, T> b) {
    ::set_base_cfg(base, b.base);
}

// The norm's SFPU steps. Each returns with the packer done, so its output is Ready.
struct RmsPartials {};

template<class R> Ready<RmsPartials, float> sfpu_sum_of_squares(Span<R, float, State::Ready> input) {
    ::sfpu_sum_of_squares(input.addr(), input.count);
    return {TT_RMS_PARTIAL_L1_ADDR};
}

template<class Ri, class Rw, class Ro>
Span<Ro, uint16_t, State::Ready> sfpu_scale_to_bf16(Span<Ri, float, State::Ready> input,
                                                    Span<Rw, float, State::Ready> weight,
                                                    Span<Ro, uint16_t, State::Free> output, float scale) {
    ::sfpu_scale_to_bf16(input.addr(), weight.addr(), output.addr(), std::bit_cast<uint32_t>(scale), input.count);
    return {output.base, output.first, output.count};
}

} // namespace l1
