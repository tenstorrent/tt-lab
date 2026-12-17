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
           0x10-0x1F the ARC firmware's throttle state (MEM_L1_ARC_FW_SCRATCH), which it writes at any time. The host
           writes the boot code's SOFT_RESET_0 value at 8 (TT_BOOT_SOFT_RESET_ADDR), which tt-metal leaves unused. */
        . = 0x20;
        /* The TRISCs' park and the start of an unused tile's BRISC (TT_PARK_END: lib.rs's boot code). */
        KEEP(*(.text.park))
        park_end = .;
        . = TT_PARK_END;
        KEEP(*(.text.start))
        *(.text*)
    }
    ASSERT(boot_end <= 4, "BRISC boot code is more than one jump")
    ASSERT(park_end <= TT_PARK_END, "BRISC park code is past TT_PARK_END")
    .rodata : {
        *(.rodata*)
        *(.srodata*)
    }
    .data : {
        *(.data*)
        *(.sdata*)
    }
    ASSERT(SIZEOF(.data) == 0, "a resident resume rewrites only .once; mutable statics must be zero-initialized (.bss)")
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
    ASSERT(. <= TT_IMAGE_END, "BRISC image (with .bss) overlaps the matvec input at TT_MVMUL_B_L1_ADDR")
    /* Code run once before the first command, loaded over the matvec input, which nothing reads or writes until then.
       The image file is zero-filled up to it. */
    .once TT_IMAGE_END : {
        *(.once)
    }
    ASSERT(. <= TT_ONCE_END, "BRISC run-once code overlaps the L1 control block at TT_L1_SENTINEL_ADDR")
    /* Unwind tables: nothing here unwinds. */
    /DISCARD/ : {
        *(.eh_frame*)
    }
}
