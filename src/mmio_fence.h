// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The host's ordering of its accesses to a chip's BARs (uncached and write-combining) against each other and against
// host memory the chip reads or writes by DMA. Not __atomic_thread_fence: that orders only cacheable memory between
// threads (aarch64 DMB ISH, riscv64 FENCE RW,RW, nothing at all on x86 for acquire/release), never device accesses.
// x86-64: write-combining stores are weakly ordered (SDM vol. 3A, "Memory Ordering" and "Methods of Caching
// Available"), so SFENCE after them and MFENCE before a read (GCC's builtins, what _mm_sfence and _mm_mfence are);
// the rest is ordered already, so the read barrier only stops the compiler.
// aarch64: Normal non-cacheable (write-combining) stores are weakly ordered and Device memory is Outer Shareable (Arm
// ARM, "The AArch64 Application Level Memory Model"), so the barriers are DMBs to the outer shareable domain.
// riscv64: accesses to a BAR are device input and output (I, O) to FENCE, and with PBMT=NC both I/O and main memory
// (unprivileged ISA, FENCE; privileged ISA, Svpbmt), so each FENCE names I/O and memory in both sets.
#pragma once

// After writes to a BAR (and any host memory the chip will read), before a later write the chip may act on.
inline void fence_after_mmio_write() {
#if defined(__x86_64__)
    __builtin_ia32_sfence();
#elif defined(__aarch64__)
    __asm__ __volatile__("dmb oshst" ::: "memory");
#elif defined(__riscv) && __riscv_xlen == 64
    __asm__ __volatile__("fence ow, ow" ::: "memory");
#else
#error "no MMIO fences for this architecture"
#endif
}

// Before a read from a BAR: no earlier write, to a BAR or to memory, may pass it.
inline void fence_before_mmio_read() {
#if defined(__x86_64__)
    __builtin_ia32_mfence();
#elif defined(__aarch64__)
    __asm__ __volatile__("dmb osh" ::: "memory");
#elif defined(__riscv) && __riscv_xlen == 64
    __asm__ __volatile__("fence iorw, iorw" ::: "memory");
#endif
}

// After a read from a BAR, before reading host memory the chip wrote by DMA ahead of the value read (e.g. its logits
// once the completion word says done).
inline void fence_after_mmio_read() {
#if defined(__x86_64__)
    __asm__ __volatile__("" ::: "memory");
#elif defined(__aarch64__)
    __asm__ __volatile__("dmb oshld" ::: "memory");
#elif defined(__riscv) && __riscv_xlen == 64
    __asm__ __volatile__("fence ir, ir" ::: "memory");
#endif
}
