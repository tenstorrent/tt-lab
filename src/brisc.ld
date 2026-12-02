/* SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc. */
/* SPDX-License-Identifier: Apache-2.0 */

ENTRY(_start)

SECTIONS
{
    . = 0;
    .text : {
        KEEP(*(.text.boot))
        boot_end = .;
        /* tt-metal's low L1 layout: a boot jump at 0, the NOC atomic return value at 4, the L1 barrier at 12, and at
           0x10-0x1F the ARC firmware's throttle state (MEM_L1_ARC_FW_SCRATCH), which it writes at any time. */
        . = 0x20;
        *(.text*)
    }
    ASSERT(boot_end <= 4, "BRISC boot code is more than one jump")
    .rodata : {
        *(.rodata*)
        *(.srodata*)
    }
    .data : {
        *(.data*)
        *(.sdata*)
    }
    /* _start zeroes [__bss_start, __bss_end). */
    .bss : {
        __bss_start = .;
        *(.bss*)
        *(.sbss*)
        *(.scommon)
        *(COMMON)
        . = ALIGN(4);
        __bss_end = .;
    }
    ASSERT(. <= 0xC000, "BRISC image (with .bss) overlaps the matvec input at TT_MVMUL_B_L1_ADDR")
    /* Code run once before the first command, loaded over the matvec input, which nothing reads or writes until then.
       The image file is zero-filled up to it. */
    .once 0xC000 : {
        *(.once)
    }
    ASSERT(. <= 0xE000, "BRISC run-once code overlaps the L1 control block at TT_L1_SENTINEL_ADDR")
    /* tools/collectives.py's values (brisc.cpp), in the ELF only: not loaded, so not in the image. */
    .collectives 0 (INFO) : {
        KEEP(*(.collectives))
    }
}
