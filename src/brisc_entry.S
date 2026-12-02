// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

.section .text.boot, "ax"
.global _start
.extern brisc_main

_start:
    j start

.section .text
start:
    li sp, 0xFFB02000
    // Zero .bss: a firmware load writes only text and data, so static variables would otherwise start with whatever
    // the previous image left in L1.
    la t0, __bss_start
    la t1, __bss_end
1:
    bgeu t0, t1, 2f
    sw zero, 0(t0)
    addi t0, t0, 4
    j 1b
2:
    call brisc_main
loop:
    j loop
