// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Lanes as wide as the target's vector registers, on the GCC/Clang vector extensions: no intrinsics and no per-ISA
// code, only the width below and vclz's test for a per-lane leading-zero count. Every operation on lanes has its C
// meaning in each lane (a comparison gives 0 or -1, ?: picks per lane, float arithmetic is IEEE with nothing fused), so
// results don't depend on the host or the width; the compiler maps them to whatever the target has. The width is the
// target's own because GCC lowers a vector wider than the target has element by element wherever it compares, selects
// or converts.
#pragma once

#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__AVX512F__)
#define VEC_BYTES 64
#elif defined(__AVX2__)
#define VEC_BYTES 32
#elif defined(__riscv_v_min_vlen) && __riscv_v_min_vlen >= 256
#define VEC_BYTES 32
#else
#define VEC_BYTES 16
#endif

// Whether the target counts leading zeros per lane (AVX-512CD, NEON, Zvbb), for vclz
#if defined(__AVX512CD__)
#define VEC_HAS_CLZ 1
#elif defined(__ARM_NEON)
#define VEC_HAS_CLZ 1
#elif defined(__riscv_zvbb)
#define VEC_HAS_CLZ 1
#else
#define VEC_HAS_CLZ 0
#endif

typedef uint32_t vec_u32 __attribute__((vector_size(VEC_BYTES)));
typedef int32_t vec_i32 __attribute__((vector_size(VEC_BYTES)));
typedef float vec_f32 __attribute__((vector_size(VEC_BYTES)));

// As many lanes as vec_u32 in other element sizes, for __builtin_convertvector to and from it (a quarter or half its
// bytes)
typedef uint8_t vec_u8_quarter __attribute__((vector_size(VEC_BYTES / 4)));
typedef uint16_t vec_u16_half __attribute__((vector_size(VEC_BYTES / 2)));

// Vectors as wide as their data (16-byte rows, sums in a fixed lane order), whatever the target
typedef uint8_t vec_u8x16 __attribute__((vector_size(16)));
typedef int8_t vec_i8x16 __attribute__((vector_size(16)));
typedef int8_t vec_i8x8 __attribute__((vector_size(8)));
typedef float vec_f32x8 __attribute__((vector_size(32)));

// A vector from (or into) an array of its elements, at any alignment
template<class V, class T> static inline V vec_load(const T *p) {
    V v;
    memcpy(&v, p, sizeof(v));
    return v;
}

template<class V, class T> static inline void vec_store(T *p, V v) {
    memcpy(p, &v, sizeof(v));
}

// Whether any lane of a mask is set
template<class V> static inline bool vec_any(V mask) {
    bool any = false;
    for (uint32_t i = 0; i < sizeof(V) / sizeof(mask[0]); i++) {
        any |= mask[i] != 0;
    }
    return any;
}

// The larger (or smaller) of two lanes (or of two values: code using these is written once for lanes and plain
// integers alike). An unordered pair (a NaN) gives b.
template<class T> static inline T vmax(T a, T b) {
    return (a > b) ? a : b;
}

template<class T> static inline T vmin(T a, T b) {
    return (a < b) ? a : b;
}

// The leading zeros of each WIDTH-bit lane (or of an unsigned integer that wide), WIDTH for a zero lane. A target with
// a leading-zero count per lane (AVX-512CD, NEON, Zvbb) gets a loop of the scalar count, which GCC and Clang vectorize
// into it; elsewhere GCC would turn that loop into one scalar count per lane, so lanes take a branch-free shift ladder
template<uint32_t WIDTH, class U> static inline U vclz(U x) {
    if constexpr (std::is_integral_v<U>) {
        return x ? U((WIDTH == 64) ? __builtin_clzll(x) : __builtin_clz(x)) : U(WIDTH);
    } else if constexpr (VEC_HAS_CLZ) {
        for (uint32_t i = 0; i < sizeof(U) / sizeof(x[0]); i++) {
            x[i] = vclz<WIDTH>(x[i]);
        }
        return x;
    } else {
        U n = {};
        for (uint32_t bits = WIDTH / 2; bits; bits >>= 1) {
            auto high_clear = (x >> (WIDTH - bits)) == 0;
            n = high_clear ? n + bits : n;
            x = high_clear ? x << bits : x;
        }
        return (x == 0) ? n + 1 : n;
    }
}

// Transposes 16 rows of 16 bytes: four rounds of byte interleaves rotate the 8-bit (row, column) index by four
static inline void vec_transpose_16x16_u8(vec_u8x16 rows[16]) {
    for (uint32_t round = 0; round < 4; ++round) {
        vec_u8x16 next[16];
        for (uint32_t i = 0; i < 8; ++i) {
            next[2 * i] =
                __builtin_shufflevector(rows[i], rows[i + 8], 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
            next[2 * i + 1] = __builtin_shufflevector(rows[i], rows[i + 8], 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13,
                                                      29, 14, 30, 15, 31);
        }
        memcpy(rows, next, sizeof(next));
    }
}
