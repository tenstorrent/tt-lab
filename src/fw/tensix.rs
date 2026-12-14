// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! The Tensix from BRISC: waiting for its units, and the run-time DMA register writes the pipelined config uses.
use crate::constants::{TT_MVMUL_B_STRIDE_BYTES, TT_MVMUL_TILE_DIM};
use crate::hw::{At, TENSIX_REGFILE_BASE, cfg, fence, push, rd32, rdf, unwaited_tensix_work, wr32, wrf};
use crate::isa::*;
use crate::sfpu;
use core::marker::PhantomData;

pub const STALL_PACK: u32 = 1 << 2;
pub const STALL_UNPACK: u32 = 1 << 3;
pub const STALL_THCON: u32 = 1 << 5;
pub const STALL_MATH: u32 = 1 << 6;
pub const STALL_SFPU: u32 = 1 << 8;
pub const WAIT_UNPACK0: u32 = 1 << 1;
pub const WAIT_PACK: u32 = 1 << 3;
pub const WAIT_FPU: u32 = 1 << 4;
pub const WAIT_SFPU: u32 = 1 << 11;

/// Wait until the units in `mask` are idle: a STALLWAIT holds a SETDMAREG that writes GPR 63, which BRISC polls.
/// (GPR 63 is reserved for this; address construction uses GPR 0.)
#[inline]
pub fn wait(mask: u32) {
    const DONE: u32 = TENSIX_REGFILE_BASE + 63 * 4;
    wr32(DONE, 0);
    // Consume the readback before issuing SETDMAREG: a fence alone does not drain a BRISC store.
    while rd32(DONE) != 0 {}
    push(StallWait { stall: STALL_THCON, wait: mask });
    tti!(SetDmaReg { value: 1, half_reg: 126 });
    while rd32(DONE) == 0 {}
}

/// The replay buffer's instruction slots.
pub const REPLAY_SLOTS: u32 = 32;

/// Every register write counter (SrcA, SrcB, Dst) and the fidelity phase back to zero.
pub const RESET_RWCS: SetRwc =
    SetRwc { flip: FLIP_NONE, cr: 0, dst: 0, srcb: 0, srca: 0, set: RWC_SRCA | RWC_SRCB | RWC_DST | RWC_FIDELITY };
/// The Dst register write counter back to row 0.
pub const RESET_DST_RWC: SetRwc = SetRwc { flip: FLIP_NONE, cr: 0, dst: 0, srcb: 0, srca: 0, set: RWC_DST };

/// Data formats the firmware's units read and write (the hardware's codes).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Format {
    Fp32 = 0,
    Bf16 = 5,
    Bfp8 = 6,
}

/// The L1 base registers the firmware moves between operations.
#[derive(Clone, Copy)]
#[repr(u32)]
pub enum Base {
    Pack = 69,
    Unpack0 = 76,
    Unpack1 = 124,
}

/// Two 16-bit halves in one word (one PACK on BH).
#[inline(always)]
pub const fn pack_u16(low: u32, high: u32) -> u32 {
    (low & 0xFFFF) | (high << 16)
}

/// UNPACR in multi-context mode, context 0, ADC 0, Last set (the only form used). The ADCs advance after the unpack:
/// channel 0 addresses L1, channel 1 the destination.
#[derive(Clone, Copy)]
pub struct Unpacr {
    pub unpacker: u32, // 0: SrcA (or Dst), 1: SrcB
    pub ch0_z: u32,
    pub ch0_y: u32,
    pub ch1_z: u32,
    pub ch1_y: u32,
    pub flip_src: bool, // hand the Src bank to the Matrix Unit when done
}

impl Unpacr {
    pub const A: Unpacr = Unpacr { unpacker: 0, ch0_z: 0, ch0_y: 0, ch1_z: 0, ch1_y: 0, flip_src: false };
    pub const B: Unpacr = Unpacr { unpacker: 1, ..Unpacr::A };

    pub const fn word(self) -> u32 {
        assert!(self.unpacker <= 1 && self.ch0_z <= 3 && self.ch0_y <= 3 && self.ch1_z <= 3 && self.ch1_y <= 3);
        let addr_mode = (self.ch1_y << 6) + (self.ch1_z << 4) + (self.ch0_y << 2) + self.ch0_z;
        UnpacrFields {
            unpack_block_selection: self.unpacker,
            addr_mode,
            cfg_context_cnt_inc: 0,
            cfg_context_id: 0,
            addr_cnt_context_id: 0,
            ovrd_thread_id: 1,
            set_dat_valid: self.flip_src as u32,
            srcb_bcast: 0,
            zero_write2: 0,
            auto_inc_context_id: 0,
            row_search: 0,
            search_cache_flush: 0,
            last: 1,
        }
        .word()
    }
}

/// PACR with the supported fields only.
#[derive(Clone, Copy)]
pub struct Pacr {
    pub addr_mod: u32, // the packer AddrMod (set_pack_addr_mod)
    pub strided: bool, // DstAccessMode: read interfaces read rows 8 apart
    pub rows: u32,     // ReadIntfSel: which of the group's four Dst rows to read; 0 reads all four
    pub last: bool,
}

impl Pacr {
    pub const ALL: Pacr = Pacr { addr_mod: 0, strided: false, rows: 0, last: false };

    pub const fn word(self) -> u32 {
        // ReadIntfSel values other than 0, 0b0001, 0b0011, 0b0101, 0b0111, 0b1010 and 0b1111 are
        // UnsupportedFunctionality (checked when the word is a constant).
        assert!(self.rows <= 15 && (0x84ABu32 >> self.rows) & 1 == 1 && self.addr_mod <= 3);
        self.with_rows(self.rows)
    }

    /// The same PACR with a run-time row mask, unchecked.
    #[inline(always)]
    pub const fn with_rows(self, rows: u32) -> u32 {
        PacrFields {
            cfg_context: 0,
            row_pad_zero: 0,
            dst_access_mode: self.strided as u32,
            addr_mode: self.addr_mod,
            addr_cnt_context: 0,
            zero_write: 0,
            read_intf_sel: rows,
            ovrd_thread_id: 0,
            concat: 0,
            ctxt_ctrl: 0,
            flush: 0,
            last: self.last as u32,
        }
        .word()
    }
}

/// ADDR_MOD_AB_SEC / ADDR_MOD_DST_SEC: how Matrix and Vector Unit instructions with an AddrMod advance the RWCs.
#[derive(Clone, Copy)]
pub struct AddrMod {
    pub srca_incr: u32,
    pub srca_clear: bool,
    pub srcb_incr: u32,
    pub srcb_clear: bool,
    pub dst_incr: u32,
    pub fidelity_incr: u32,
    pub fidelity_clear: bool,
}

impl AddrMod {
    pub const NONE: AddrMod = AddrMod {
        srca_incr: 0,
        srca_clear: false,
        srcb_incr: 0,
        srcb_clear: false,
        dst_incr: 0,
        fidelity_incr: 0,
        fidelity_clear: false,
    };

    pub const fn setc16s(self, index: u32) -> (SetC16, SetC16) {
        assert!(index <= 7 && self.srca_incr <= 63 && self.srcb_incr <= 63 && self.dst_incr <= 1023);
        assert!(self.fidelity_incr <= 3);
        let ab =
            self.srca_incr + ((self.srca_clear as u32) << 7) + (self.srcb_incr << 8) + ((self.srcb_clear as u32) << 15);
        let dst = self.dst_incr + (self.fidelity_incr << 13) + ((self.fidelity_clear as u32) << 15);
        (SetC16 { reg: 12 + index, value: ab }, SetC16 { reg: 28 + index, value: dst })
    }
}

/// ADDR_MOD_PACK_SEC: how a PACR with an AddrMod advances the packer's source (Dst) and destination Y.
#[derive(Clone, Copy)]
pub struct PackAddrMod {
    pub ysrc_incr: u32,
    pub ysrc_clear: bool, // clears source Y and its carry register
    pub ydst_incr: u32,
}

impl PackAddrMod {
    pub const NONE: PackAddrMod = PackAddrMod { ysrc_incr: 0, ysrc_clear: false, ydst_incr: 0 };

    pub const fn setc16(self, index: u32) -> SetC16 {
        assert!(index <= 3 && self.ysrc_incr <= 15 && self.ydst_incr <= 15);
        SetC16 { reg: 37 + index, value: self.ysrc_incr + ((self.ysrc_clear as u32) << 5) + (self.ydst_incr << 6) }
    }
}

macro_rules! set_addr_mod {
    ($index:expr, $m:expr) => {{
        tti!($crate::tensix::AddrMod::setc16s($m, $index).0);
        tti!($crate::tensix::AddrMod::setc16s($m, $index).1);
    }};
}

macro_rules! set_pack_addr_mod {
    ($index:expr, $m:expr) => {
        tti!($crate::tensix::PackAddrMod::setc16($m, $index))
    };
}

pub fn pack_config(read_32b: bool, fp32_out: bool, l1_accumulate: bool) {
    cfg(18, read_32b as u32);
    cfg(70, if fp32_out { 0x0000_0001 } else { 0x0000_0551 });
    cfg(71, if l1_accumulate { 0x0008_0000 } else { 0 });
}

/// The packer's source Y stride. Address units follow the intermediate format, independently of 32-bit Dst reads;
/// X stride stays zero. Kernels leave source Y and its carry zero; only packs using nonzero Y need this.
pub fn pack_source_y_stride(bytes: u32) {
    cfg(12, bytes << 16);
}

/// SrcA, SrcB and the pack intermediate's formats; `fpu_fp32`: 32-bit Dst. SFPU loads and stores name their format,
/// so the default-format bit stays clear.
pub fn math_pack_config(src_a: Format, src_b: Format, pack_intermediate: Format, fpu_fp32: bool) {
    cfg(
        1,
        ((src_a as u32) << 17)
            | ((src_b as u32) << 21)
            | ((pack_intermediate as u32) << 25)
            | ((fpu_fp32 as u32) << 29),
    );
}

/// Unpacker 0's input tile (uncompressed) and where it goes: SrcA, or Dst (`to_dst`).
pub fn unpack0_config(format: Format, x_dim: u32, y_dim: u32, z_dim: u32, transpose: bool, to_dst: bool) {
    cfg(64, (x_dim << 16) | 0x10 | format as u32);
    cfg(65, (z_dim << 16) | y_dim);
    cfg(72, format as u32 | ((transpose as u32) << 8) | ((to_dst as u32) << 11));
    cfg(73, if to_dst { 0x11 } else { 0x03 });
    if to_dst {
        tti!(SetC16 { reg: 5, value: 0 }); // SRCA_SET_SetOvrdWithAddr
    } else {
        tti!(SetC16 { reg: 5, value: 4 });
    }
}

pub fn unpack1_descriptor(format: Format, x_dim: u32) {
    cfg(112, (x_dim << 16) | 0x10 | format as u32);
}

pub fn unpack0_destination(tile_x_dim: u32) {
    cfg(86, (tile_x_dim << 16) | tile_x_dim);
}

/// An L1 base register, written by BRISC now.
#[inline(always)]
pub fn set_base(base: Base, l1_addr: u32) {
    cfg(base as u32, l1_addr / 16 - 1);
}

/// An L1 base register, written in order with the Tensix work before it: through GPR 0 (address construction's), two
/// SETDMAREGs, then WRCFG.
#[inline(always)]
pub fn set_base_pipelined(base: Base, l1_addr: u32) {
    let value = l1_addr / 16 - 1;
    push(SetDmaReg { value: value & 0xFFFF, half_reg: 0 });
    push(SetDmaReg { value: value >> 16, half_reg: 1 });
    push(WrCfg { gpr: 0, wr128b: false, cfg_reg: base as u32 });
}

/// The packer's output base, once its previous pack is done (THCON blocked holds every later instruction).
pub fn set_pack_output_base_pipelined(output_addr: u32) {
    tti!(StallWait { stall: STALL_THCON, wait: WAIT_PACK });
    set_base_pipelined(Base::Pack, output_addr);
}

/// Pack 1..4 consecutive rows within one four-row group, then reset source Y.
#[inline(always)]
pub fn pack_output_rows(rows: u32) {
    push(Pacr { addr_mod: 2, last: true, ..Pacr::ALL }.with_rows((1 << rows) - 1));
}

/// Pack consecutive four-row groups of Dst to consecutive L1 rows (pack AddrMod 1 steps source Y four rows; AddrMod 2's
/// Last ends the pack and resets it), then, if `wait`, wait for the packer.
#[inline(always)]
pub fn pack_row_groups(groups: u32, wait: bool) {
    for _ in 1..groups {
        tti!(Pacr { addr_mod: 1, ..Pacr::ALL });
    }
    tti!(Pacr { addr_mod: 2, last: true, ..Pacr::ALL });
    if wait {
        self::wait(WAIT_PACK);
    }
}

/// A 32-bit value into SFPU LReg `REG`: two halfword loads.
#[inline(always)]
pub fn load_bits32_to_lreg<const REG: u32>(value: u32) {
    const { assert!(REG < 8) };
    push(SfpLoadI { lreg: REG, format: ImmFormat::High16, imm: value >> 16 });
    push(pack_u16(value, SfpLoadI { lreg: REG, format: ImmFormat::Low16, imm: 0 }.word() >> 16));
}

/// FP32 in L1 unpacked to Dst, for SFPU work; `output` the pack format (FP32 or BF16).
pub fn setup_f32_sfpu(output: Format) {
    math_pack_config(Format::Bf16, Format::Bf16, output, true);
    pack_config(true, output == Format::Fp32, false);
    unpack0_config(Format::Fp32, 64, 1, 0, false, true);
    unpack0_destination(64);
}

#[inline(always)]
pub fn unpack_f32_to_dst_block(block: u32, dst_row: u32) {
    push(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch0, dim: Dim::Z, value: block });
    push(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch1, dim: Dim::Y, value: dst_row * 4 });
    tti!(Unpacr::A);
}

/// `blocks` 64-element blocks from `first_block` to Dst from `dst_row`, each unpack within the 8 KiB FP32 input X
/// range.
pub fn unpack_f32_to_dst_blocks(first_block: u32, blocks: u32, dst_row: u32) {
    let first_blocks = blocks.min(32);
    push(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch1, dim: Dim::X, value: first_blocks * 64 - 1 });
    unpack_f32_to_dst_block(first_block, dst_row);
    if blocks > 32 {
        push(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch1, dim: Dim::X, value: (blocks - 32) * 64 - 1 });
        unpack_f32_to_dst_block(first_block + 32, dst_row + 128);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Tensix work as values. A stage takes a job from the tile's `Tensix` (`t.sfpu::<Bf16>()`: the config words are
// written then, from the output type). An unpack returns the Dst rows it fills, as a value that borrows the L1 it
// reads; handing those rows to the next unit (`s.sfpu_on(rows)`, a pack) emits the STALLWAIT their writer's type
// names. A pack returns `Queued`, which holds the job and every buffer the work reads or writes until `.wait()` (or
// `.wait_fenced()`, before BRISC loads what it wrote): the compiler refuses BRISC touching them meanwhile, a second
// job, or a buffer outliving its phase. A `Queued` that is never waited doesn't link.

/// The L1 a phase owns: its buffers borrow the tile's `Arena` until the phase's struct is gone.
pub struct Arena {
    _private: (),
}

impl Arena {
    /// The tile's L1, at a stage boundary: no other phase's buffers are live.
    pub fn assume() -> Arena {
        Arena { _private: () }
    }

    /// Places a phase's buffers (`Placer::fp32`, `Placer::bf16`), which live as long as this borrow.
    pub fn enter(&mut self) -> Placer<'_> {
        Placer { _arena: PhantomData }
    }
}

pub struct Placer<'p> {
    _arena: PhantomData<&'p mut Arena>,
}

impl<'p> Placer<'p> {
    pub fn fp32(&self, addr: u32, len: u32) -> Buf<'p, Fp32> {
        Buf { addr, len, _phase: PhantomData }
    }
    pub fn bf16(&self, addr: u32, len: u32) -> Buf<'p, Bf16> {
        Buf { addr, len, _phase: PhantomData }
    }
}

/// A value format in L1.
pub trait Element {
    const FORMAT: Format;
    const BYTES: u32;
}
pub struct Fp32;
pub struct Bf16;
impl Element for Fp32 {
    const FORMAT: Format = Format::Fp32;
    const BYTES: u32 = 4;
}
impl Element for Bf16 {
    const FORMAT: Format = Format::Bf16;
    const BYTES: u32 = 2;
}

/// `len` values at `addr`, owned by phase `'p`.
pub struct Buf<'p, F> {
    addr: u32,
    len: u32,
    _phase: PhantomData<(&'p mut Arena, F)>,
}

/// Values of a buffer, read-only while held (by BRISC, an unpacker or the NoC).
#[derive(Clone, Copy)]
pub struct View<'a, F> {
    addr: u32,
    len: u32,
    _borrow: PhantomData<(&'a (), F)>,
}

/// Values of a buffer, writable while held: no one else reads or writes them.
pub struct ViewMut<'a, F> {
    addr: u32,
    len: u32,
    _borrow: PhantomData<(&'a mut (), F)>,
}

impl<F: Element> Buf<'_, F> {
    /// The address, for the cross-tile protocols and the NoC, which take addresses.
    pub fn addr(&self) -> u32 {
        self.addr
    }
    pub fn all_mut(&mut self) -> ViewMut<'_, F> {
        self.at_mut(0, self.len)
    }
    pub fn at(&self, first: u32, len: u32) -> View<'_, F> {
        View { addr: self.addr + first * F::BYTES, len, _borrow: PhantomData }
    }
    pub fn at_mut(&mut self, first: u32, len: u32) -> ViewMut<'_, F> {
        ViewMut { addr: self.addr + first * F::BYTES, len, _borrow: PhantomData }
    }
}

impl Buf<'_, Fp32> {
    /// Value `i`, as BRISC reads it (current once the work that wrote it was waited).
    #[inline(always)]
    pub fn get(&self, i: u32) -> f32 {
        rdf(self.addr + i * 4)
    }
    /// Value `i`'s bits (an integer the SFPU stored as INT32).
    #[inline(always)]
    pub fn bits(&self, i: u32) -> u32 {
        rd32(self.addr + i * 4)
    }
    #[inline(always)]
    pub fn set(&mut self, i: u32, value: f32) {
        wrf(self.addr + i * 4, value)
    }
}

impl<F> View<'_, F> {
    pub fn len(&self) -> u32 {
        self.len
    }
}

/// The tile's Tensix, taken `&mut` by the job that uses it.
pub struct Tensix {
    _private: (),
}

impl Tensix {
    /// The Tensix at a stage boundary: every earlier job has been waited.
    pub fn assume_idle() -> Tensix {
        Tensix { _private: () }
    }

    /// The Tensix as every job expects to find it, once at boot (lib.rs's `entry::hw_init`): the config words no job
    /// changes, the firmware-wide SFPU constants, SrcA, SrcB and Dst zeroed, the AddrMods jobs step their counters by,
    /// unpacker 1's and the packer's X bounds.
    #[inline(always)]
    pub fn init() -> Tensix {
        cfg(2, 0);
        cfg(20, 0);
        cfg(24, 0x0000_FFFF);
        cfg(28, 0x0000_0100);
        cfg(50, 0x0000_0100); // unpack0: add destination counters to the context base
        cfg(56, 0x0010_0000);
        cfg(59, 0x0000_0100); // unpack1: destination Z stride, in bytes
        cfg(84, 0x0040_0040); // unpack0 contexts: compensate for the four-row destination offset
        unpack1_descriptor(Format::Bf16, 4 * TT_MVMUL_B_STRIDE_BYTES / 2);
        cfg(113, 0x0000_0008);
        cfg(120, 0x0000_0005);
        cfg(121, 0x0000_0003);

        // Firmware-wide SFPU constants: LReg11/12 = +/-7, LReg13/14 = log2(e)/ln(2).
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: 0x40E0 });
        tti!(SfpConfig { imm: 0, dest: 11, mode: CONFIG_FROM_LREG0 });
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: 0xC0E0 });
        tti!(SfpConfig { imm: 0, dest: 12, mode: CONFIG_FROM_LREG0 });
        load_bits32_to_lreg::<0>(0x3FB8_AA3B);
        tti!(SfpConfig { imm: 0, dest: 13, mode: CONFIG_FROM_LREG0 });
        load_bits32_to_lreg::<0>(0x3F31_7218);
        tti!(SfpConfig { imm: 0, dest: 14, mode: CONFIG_FROM_LREG0 });

        tti!(ZeroSrc { negative_inf: false, single_bank: false, both_banks: true, srcs: ZERO_SRCA | ZERO_SRCB }); // zero all banks of SrcA and SrcB
        tti!(ZeroAcc { mode: ZeroMode::All, dst_32b: false, revert: false, addr_mod: 0, index: 0 }); // set zero flags for all Dst rows
        set_addr_mod!(0, AddrMod::NONE);
        set_addr_mod!(1, AddrMod { dst_incr: 4, ..AddrMod::NONE });
        set_addr_mod!(2, AddrMod { srca_incr: 16, srcb_incr: 1, ..AddrMod::NONE });
        set_addr_mod!(3, AddrMod { srca_incr: 16, srcb_incr: 8, ..AddrMod::NONE });
        set_addr_mod!(4, AddrMod { srca_clear: true, srcb_clear: true, fidelity_incr: 1, ..AddrMod::NONE });
        set_addr_mod!(5, AddrMod { srca_incr: 16, ..AddrMod::NONE });
        set_addr_mod!(
            6,
            AddrMod { srca_clear: true, srcb_clear: true, dst_incr: 8, fidelity_clear: true, ..AddrMod::NONE }
        );
        set_addr_mod!(7, AddrMod { srca_clear: true, srcb_clear: true, fidelity_clear: true, ..AddrMod::NONE });
        set_pack_addr_mod!(0, PackAddrMod::NONE);
        set_pack_addr_mod!(1, PackAddrMod { ysrc_incr: 4, ..PackAddrMod::NONE });
        set_pack_addr_mod!(2, PackAddrMod { ysrc_clear: true, ..PackAddrMod::NONE });
        set_pack_addr_mod!(3, PackAddrMod { ysrc_incr: 1, ydst_incr: 1, ..PackAddrMod::NONE });
        tti!(SetAdcXx { adcs: ADC_UNPACK1, x_end: 63, x_start: 0 }); // every unpack1 operation uses X bounds 0..63
        tti!(SetAdcXx { adcs: ADC_PACK, x_end: 15, x_start: 0 }); // every pack uses X bounds 0..15
        Tensix { _private: () }
    }

    /// The next `LEN` instructions recorded at replay slot `START`, not executed (an SFPU body a job replays).
    #[inline(always)]
    pub fn record_replay<const START: u32, const LEN: u32>(&mut self) {
        const { assert!(START + LEN <= REPLAY_SLOTS) };
        tti!(Replay { start: START, len: LEN, execute_while_loading: false, load: true });
    }

    /// FP32 values unpacked to Dst for the SFPU, packed as `Out`.
    pub fn sfpu<Out: Element>(&mut self) -> SfpuJob<'_, Out> {
        setup_f32_sfpu(Out::FORMAT);
        SfpuJob { unpack_base: 0, _t: PhantomData }
    }
}

/// Where in FP32 Dst unpacked values go: the low half (rows 0-255) or the high half (rows 256-511).
pub trait DstRows {
    const ROW: u32;
}
pub struct DstLow;
pub struct DstHigh;
impl DstRows for DstLow {
    const ROW: u32 = 0;
}
impl DstRows for DstHigh {
    const ROW: u32 = 256;
}

/// The unit that last wrote Dst rows, so the STALLWAIT the next unit needs.
pub trait Writer {
    fn sfpu_waits();
    fn pack_waits();
    /// Before the Matrix Unit overwrites the rows.
    fn fpu_waits();
}
/// Written by unpacker 0.
pub struct Unpacked;
/// Written by the SFPU.
pub struct BySfpu;
impl Writer for Unpacked {
    #[inline(always)]
    fn sfpu_waits() {
        tti!(StallWait { stall: STALL_SFPU, wait: WAIT_UNPACK0 });
    }
    #[inline(always)]
    fn pack_waits() {
        tti!(StallWait { stall: STALL_PACK, wait: WAIT_UNPACK0 });
    }
    #[inline(always)]
    fn fpu_waits() {
        tti!(StallWait { stall: STALL_MATH, wait: WAIT_UNPACK0 });
    }
}
impl Writer for BySfpu {
    #[inline(always)]
    fn sfpu_waits() {}
    #[inline(always)]
    fn pack_waits() {
        tti!(StallWait { stall: STALL_PACK, wait: WAIT_SFPU });
    }
    #[inline(always)]
    fn fpu_waits() {
        tti!(StallWait { stall: STALL_MATH, wait: WAIT_SFPU });
    }
}

/// Dst rows `R` holding values written by `W`, from L1 that stays borrowed (`'a`) until the job's pack is waited.
#[must_use = "Dst rows filled and never used"]
pub struct InDst<'a, W, R> {
    _held: PhantomData<(&'a (), W, R)>,
}

/// `x` into Dst rows `R`, unpacker 0's L1 base set by the first unpack (`*base` 0) and later ones whole 64-value
/// blocks on from it.
fn unpack_f32<'a, R: DstRows>(base: &mut u32, x: View<'a, Fp32>, _rows: R) -> InDst<'a, Unpacked, R> {
    let block = if *base == 0 {
        set_base(Base::Unpack0, x.addr);
        *base = x.addr;
        0
    } else {
        (x.addr - *base) / (64 * 4)
    };
    unpack_f32_to_dst_blocks(block, x.len.div_ceil(64), R::ROW);
    InDst { _held: PhantomData }
}

/// `out.len()` values from Dst's 64-value blocks to `out`, as one vector, once `W` is done with the rows.
fn pack_vector<W: Writer, F: Element>(out: ViewMut<'_, F>) {
    set_base(Base::Pack, out.addr);
    pack_source_y_stride(16 * F::BYTES);
    W::pack_waits();
    for _ in 1..out.len.div_ceil(64) {
        tti!(Pacr { addr_mod: 1, ..Pacr::ALL });
    }
    pack_output_rows(((out.len - 1) % 64) / 16 + 1);
}

/// Unpacker 0 into Dst, the SFPU over it, the packer out as `Out`.
pub struct SfpuJob<'t, Out> {
    unpack_base: u32,
    _t: PhantomData<(&'t mut Tensix, Out)>,
}

impl<Out: Element> SfpuJob<'_, Out> {
    /// `x` into Dst rows `R` (queued: `x` stays borrowed until the pack is waited). A job's later unpacks address from
    /// its first one's base, whole 64-value blocks on.
    pub fn unpack<'a, R: DstRows>(&mut self, x: View<'a, Fp32>, rows: R) -> InDst<'a, Unpacked, R> {
        unpack_f32(&mut self.unpack_base, x, rows)
    }

    /// `x` into Dst rows `R` in one unpack, unpacker 0 reading only `x.len()` values (the router's 32 or 128).
    pub fn unpack_values<'a, R: DstRows>(&mut self, x: View<'a, Fp32>, _rows: R) -> InDst<'a, Unpacked, R> {
        push(SetAdcXx { adcs: ADC_UNPACK0, x_end: x.len - 1, x_start: 0 });
        set_base(Base::Unpack0, x.addr);
        self.unpack_base = x.addr;
        unpack_f32_to_dst_block(0, R::ROW);
        InDst { _held: PhantomData }
    }

    /// The SFPU takes `rows`, once their writer is done; what it writes there is the result.
    pub fn sfpu_on<'a, W: Writer, R>(&mut self, rows: InDst<'a, W, R>) -> InDst<'a, BySfpu, R> {
        let _ = rows;
        W::sfpu_waits();
        InDst { _held: PhantomData }
    }

    /// The same, reading `other`'s rows too (written by the same unit: one wait); the result is in `rows`'.
    pub fn sfpu_on_both<'a, W: Writer, R, S>(
        &mut self,
        rows: InDst<'a, W, R>,
        other: InDst<'a, W, S>,
    ) -> InDst<'a, BySfpu, R> {
        let _ = (rows, other);
        W::sfpu_waits();
        InDst { _held: PhantomData }
    }
}

impl<Out: Element> SfpuJob<'_, Out> {
    /// The SFPU body recorded at replay slot `START` (`LEN` instructions; `entry::hw_init` records them).
    #[inline(always)]
    pub fn replay<const START: u32, const LEN: u32>(&mut self) {
        const { assert!(START + LEN <= REPLAY_SLOTS) };
        tti!(Replay { start: START, len: LEN, execute_while_loading: false, load: false });
    }

    /// LReg6 = the even-column element index (LReg15) minus `elements`: negative on the lanes a final partial block
    /// of `elements` values covers (the squares tail's test). `elements` is even.
    #[inline(always)]
    pub fn tail_test(&mut self, elements: u32) {
        push(SfpIAdd { imm: elements.wrapping_neg() & 0xFFF, src: 15, dest: 6, mode: IADD_IMM | IADD_CC_NONE });
    }

    /// The Dst write counter back to row 0, after SFPU work that stepped it.
    #[inline(always)]
    pub fn rewind_dst(&mut self) {
        tti!(RESET_DST_RWC);
    }
}

impl SfpuJob<'_, Fp32> {
    /// One 64-value block of Dst (four rows) to `out`, once its writer is done.
    pub fn pack_block<'a, W: Writer, R>(&'a mut self, rows: InDst<'a, W, R>, out: ViewMut<'a, Fp32>) -> Queued<'a> {
        let _ = rows;
        set_base(Base::Pack, out.addr);
        W::pack_waits();
        tti!(Pacr { last: true, ..Pacr::ALL });
        Queued { _held: PhantomData }
    }
}

impl SfpuJob<'_, Fp32> {
    /// Rows 0-1 and 4-5 of Dst (each four-row group's first two) to `out`, once their writer is done.
    pub fn pack_pairs<'a, W: Writer, R>(&'a mut self, rows: InDst<'a, W, R>, out: ViewMut<'a, Fp32>) -> Queued<'a> {
        let _ = rows;
        set_base(Base::Pack, out.addr);
        W::pack_waits();
        pack_source_y_stride(64);
        tti!(Pacr { addr_mod: 1, rows: 3, ..Pacr::ALL });
        tti!(Pacr { addr_mod: 2, rows: 3, last: true, ..Pacr::ALL });
        Queued { _held: PhantomData }
    }
}

impl SfpuJob<'_, Bf16> {
    /// `out.len()` values from Dst's 64-value blocks to `out`, as one vector, once their writer is done.
    pub fn pack_vector<'a, W: Writer, R>(&'a mut self, rows: InDst<'a, W, R>, out: ViewMut<'a, Bf16>) -> Queued<'a> {
        let _ = rows;
        pack_vector::<W, Bf16>(out);
        Queued { _held: PhantomData }
    }
}

impl<Out> Drop for SfpuJob<'_, Out> {
    /// Unpacker 0's X range and Z counter back to the convention the other stages assume.
    fn drop(&mut self) {
        tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: 63, x_start: 0 });
        tti!(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch0, dim: Dim::Z, value: 0 });
    }
}

/// FP32 values unpacked to Dst and added onto FP32 in L1 by the packer's accumulation.
pub struct AddJob<'t> {
    unpack_base: u32,
    _t: PhantomData<&'t mut Tensix>,
}

impl Tensix {
    pub fn add_f32(&mut self) -> AddJob<'_> {
        math_pack_config(Format::Bf16, Format::Bf16, Format::Fp32, true);
        pack_config(true, true, true);
        unpack0_config(Format::Fp32, 64, 1, 0, false, true);
        unpack0_destination(64);
        AddJob { unpack_base: 0, _t: PhantomData }
    }
}

impl AddJob<'_> {
    /// `x` into Dst rows `R` (queued, as `SfpuJob::unpack`).
    pub fn unpack<'a, R: DstRows>(&mut self, x: View<'a, Fp32>, rows: R) -> InDst<'a, Unpacked, R> {
        unpack_f32(&mut self.unpack_base, x, rows)
    }

    /// `rows`' first `out.len()` values added onto `out`, once their writer is done. Only `out` is written: another
    /// tile may be writing the values after it.
    pub fn add_onto<'a, W: Writer, R>(&'a mut self, rows: InDst<'a, W, R>, out: ViewMut<'a, Fp32>) -> Queued<'a> {
        let _ = rows;
        pack_vector::<W, Fp32>(out);
        Queued { _held: PhantomData }
    }
}

impl Drop for AddJob<'_> {
    /// Unpacker 0's Z counter back to zero.
    fn drop(&mut self) {
        tti!(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch0, dim: Dim::Z, value: 0 });
    }
}

/// bf16_matvec's config words, out of line for size (bf16_matvec has several callers).
#[inline(never)]
fn bf16_setup(output: Format, accumulate: bool) {
    math_pack_config(Format::Bf16, Format::Bf16, output, true);
    pack_config(true, output == Format::Fp32, accumulate);
    unpack0_config(Format::Bf16, 16, 16, 180, false, false);
    unpack0_destination(16);
}

/// Written by the Matrix Unit (the FPU).
pub struct ByFpu;
impl Writer for ByFpu {
    #[inline(always)]
    fn sfpu_waits() {
        tti!(StallWait { stall: STALL_SFPU, wait: WAIT_FPU });
    }
    #[inline(always)]
    fn pack_waits() {
        tti!(StallWait { stall: STALL_PACK, wait: WAIT_FPU });
    }
    #[inline(always)]
    fn fpu_waits() {}
}

/// The matvec: a weight strip (16 rows, BFP8 or BF16) unpacked to SrcA against the BF16 vector in SrcB, accumulated
/// by MVMULs in Dst rows 0 and 8 (disjoint replicas), folded by the SFPU, packed onto (or into) the output block.
pub struct Matvec<'t> {
    weights: Format,
    _t: PhantomData<&'t mut Tensix>,
}

impl Tensix {
    /// BFP8 weights, BF16 outputs the packer adds onto (the bias already in L1).
    pub fn bfp8_matvec(&mut self) -> Matvec<'_> {
        math_pack_config(Format::Bfp8, Format::Bf16, Format::Bf16, true);
        pack_config(true, false, true);
        unpack0_config(Format::Bfp8, 16, 16, 180, true, false);
        unpack0_destination(16);
        Matvec { weights: Format::Bfp8, _t: PhantomData }
    }

    /// BF16 weights; `output` FP32 or BF16; `onto`: the packer adds onto the output (a bias already there).
    pub fn bf16_matvec(&mut self, output: Format, onto: bool) -> Matvec<'_> {
        bf16_setup(output, onto);
        Matvec { weights: Format::Bf16, _t: PhantomData }
    }
}

impl Matvec<'_> {
    pub fn weights(&self) -> Format {
        self.weights
    }

    /// The blocks that follow use the vector at `vector` (unpacker 1's L1 base), from zeroed counters.
    pub fn begin(&mut self, vector: u32) {
        set_base(Base::Unpack1, vector);
        tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: 1023, x_start: 0 });
        tti!(RESET_RWCS);
    }

    /// One 16-row block: the strip at `strip` (`k_tiles` 16-column tiles) times the vector, folded and packed to
    /// `output`. Queued: the strip is read and the output written until it is waited.
    pub fn block(&mut self, strip: u32, output: u32, k_tiles: u32) -> Queued<'_> {
        set_base(Base::Pack, output);
        set_base(Base::Unpack0, strip);
        tti!(ZeroAcc { mode: ZeroMode::Face, dst_32b: false, revert: false, addr_mod: 0, index: 0 });
        tti!(ZeroAcc { mode: ZeroMode::Face, dst_32b: false, revert: false, addr_mod: 0, index: 1 });
        tti!(SetAdcXy { adcs: ADC_UNPACK0 | ADC_UNPACK1, ch1_y: 0, ch1_x: 0, ch0_y: 0, ch0_x: 0, set: CH0_Y | CH1_Y });
        tti!(SetAdcZw { adcs: ADC_UNPACK0, ch1_w: 0, ch1_z: 0, ch0_w: 0, ch0_z: 0, set: CH0_Z | CH1_Z });
        self.unpack64();
        let mut k = 4;
        while k < k_tiles {
            self.unpack64();
            self.math64();
            k += 4;
        }
        self.math64();
        ByFpu::sfpu_waits();
        sfpu::sfpu_mvmul_fold_body();
        BySfpu::pack_waits();
        tti!(Pacr { rows: 1, last: true, ..Pacr::ALL });
        Queued { _held: PhantomData }
    }

    /// Unpackers', packer's and register write counters back to zero, for whatever runs next.
    pub fn end(&mut self) {
        reset_state();
    }

    /// Four 16-column tiles: the strip's to SrcA, the vector's to SrcB.
    fn unpack64(&mut self) {
        tti!(Unpacr { flip_src: true, ..Unpacr::A });
        tti!(IncAdcZw { adcs: ADC_UNPACK0, ch1_w: 0, ch1_z: 0, ch0_w: 0, ch0_z: 4 }); // UNPACR's source-Z increment is only two bits
        tti!(Unpacr { ch0_y: 1, flip_src: true, ..Unpacr::B });
    }

    /// SrcA rows 0/16/32/48 against SrcB rows 0/1/2/3, into Dst bases 0 and 8. BF16 takes a second pass at the low
    /// SrcA fidelity phase.
    #[inline(always)]
    fn math64(&mut self) {
        tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: true, addr_mod: 2, dst_row: 0 });
        tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: true, addr_mod: 2, dst_row: 8 });
        tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: true, addr_mod: 2, dst_row: 0 });
        if self.weights == Format::Bfp8 {
            tti!(MvMul { flip: FLIP_SRCA | FLIP_SRCB, broadcast_srcb_row: true, addr_mod: 7, dst_row: 8 });
        } else {
            tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: true, addr_mod: 4, dst_row: 8 }); // rewind A/B and advance to the low SrcA fidelity phase
            tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: true, addr_mod: 2, dst_row: 0 });
            tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: true, addr_mod: 2, dst_row: 8 });
            tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: true, addr_mod: 2, dst_row: 0 });
            tti!(MvMul { flip: FLIP_SRCA | FLIP_SRCB, broadcast_srcb_row: true, addr_mod: 7, dst_row: 8 });
        }
    }
}

/// Unpackers', packer's and register write counters back to zero (a matvec's end; attention and the token groups
/// call it directly).
pub fn reset_state() {
    tti!(SetAdcXy {
        adcs: ADC_UNPACK0 | ADC_UNPACK1 | ADC_PACK,
        ch1_y: 0,
        ch1_x: 0,
        ch0_y: 0,
        ch0_x: 0,
        set: CH0_Y | CH1_Y,
    }); // reset Y on both unpackers and packer, preserving X bounds
    tti!(SetAdcZw {
        adcs: ADC_UNPACK0 | ADC_UNPACK1 | ADC_PACK,
        ch1_w: 0,
        ch1_z: 0,
        ch0_w: 0,
        ch0_z: 0,
        set: CH0_Z | CH0_W | CH1_Z | CH1_W,
    });
    tti!(RESET_RWCS);
}

// The token groups' matvec (matvec.rs's `groups`).

/// A token's Dst rows: group g's eight in rows 16 g..
const fn dst(token: u32) -> u32 {
    (token / 8) * 16 + token % 8
}

/// A token-group matvec, taken from a Matvec (whose config it keeps): each weight strip against up to four groups of
/// eight tokens' BF16 inputs (a MVMUL multiplies eight tokens), folded and packed to each token's output.
pub struct TokenGroups<'m> {
    weights: Format,
    count: u32,
    k_tiles: u32,
    strided: bool,
    step_pairs: bool,
    _m: PhantomData<&'m mut ()>,
}

impl Matvec<'_> {
    /// `count` tokens' inputs in token groups from `input_base` (`columns` values wide), their outputs
    /// `pack_row_bytes` a row; `stride`: the bytes from one token's output to the next's when one pack base serves
    /// them all (else 0).
    pub fn token_groups(
        &mut self,
        input_base: u32,
        columns: u32,
        pack_row_bytes: u32,
        stride: u32,
        count: u32,
    ) -> TokenGroups<'_> {
        // An unpack takes four K rows of a group.
        const UNPACK_DATUMS: u32 = 4 * 8 * TT_MVMUL_TILE_DIM;
        let k_tiles = columns / TT_MVMUL_TILE_DIM;
        // One group of BFP8 weights at an odd number of K steps over one: two steps a SrcB bank (block()).
        let step_pairs = self.weights == Format::Bfp8 && count <= 8 && k_tiles % 8 == 4 && k_tiles > 4;
        set_base(Base::Unpack1, input_base);
        unpack1_descriptor(Format::Bf16, UNPACK_DATUMS);
        cfg(113, columns / 64); // unpack1 Y steps an unpack's K rows of a group (64 values), Z one group
        pack_source_y_stride(pack_row_bytes);
        tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: 1023, x_start: 0 });
        tti!(SetAdcXx { adcs: ADC_UNPACK1, x_end: UNPACK_DATUMS - 1, x_start: 0 });
        tti!(RESET_RWCS);
        cfg(14, stride << 16); // packer destination Y stride
        if count > 8 {
            cfg(59, 0x0000_0400); // unpack1 destination Z stride: 32 rows, the second group's half of the bank
            set_addr_mod!(0, AddrMod { srcb_incr: 32, ..AddrMod::NONE });
            set_addr_mod!(5, AddrMod { srca_incr: 16, srcb_incr: 40, ..AddrMod::NONE });
        } else if step_pairs {
            cfg(59, 0x0000_0400); // unpack1 destination Z stride: 32 rows, the second K step's half of the bank
            set_addr_mod!(5, AddrMod { srca_clear: true, srcb_incr: 8, fidelity_clear: true, ..AddrMod::NONE });
        }
        TokenGroups { weights: self.weights, count, k_tiles, strided: stride != 0, step_pairs, _m: PhantomData }
    }
}

impl<'m> TokenGroups<'m> {
    /// One strip (at `stage`) against every token's inputs, folded and packed to each token's output (`outputs`) +
    /// output_offset: strided, from the first's base, a token's one L1 row after the one before. Queued: the strip is
    /// read and the outputs written until it is waited.
    #[inline(never)]
    pub fn block(&mut self, stage: u32, outputs: &[u32], output_offset: u32) -> Queued<'_> {
        let (weights, count, k_tiles) = (self.weights, self.count, self.k_tiles);
        let groups = count.div_ceil(8);
        set_base(Base::Unpack0, stage);
        for block in 0..2 * groups {
            push(ZeroAcc { mode: ZeroMode::Face, dst_32b: false, revert: false, addr_mod: 0, index: block });
        }
        tti!(SetAdcXy { adcs: ADC_UNPACK0 | ADC_UNPACK1, ch1_y: 0, ch1_x: 0, ch0_y: 0, ch0_x: 0, set: CH0_Y | CH1_Y });
        tti!(SetAdcZw { adcs: ADC_UNPACK0 | ADC_UNPACK1, ch1_w: 0, ch1_z: 0, ch0_w: 0, ch0_z: 0, set: CH0_Z | CH1_Z });

        if self.step_pairs {
            // The first K step alone in a SrcB bank, then two a bank with their tokens unpacked two steps ahead: a bank
            // changes hands every other step, so the token unpacks run back to back instead of each waiting for the
            // MVMULs of the step before to release its bank.
            unpack_weights();
            unpack_tokens(1);
            unpack_token_pair();
            unpack_weights();
            math64(weights);
            let mut k = 4;
            while k + 8 < k_tiles {
                unpack_weights();
                unpack_token_pair();
                math64_first();
                unpack_weights();
                math64(weights);
                k += 8;
            }
            unpack_weights();
            math64_first();
            math64(weights);
        } else if groups == 4 {
            pairs::<true>(weights, k_tiles);
        } else if groups == 3 {
            pairs::<false>(weights, k_tiles);
        } else {
            unpack_weights();
            unpack_tokens(groups);
            let mut k = 0;
            while k < k_tiles {
                if k + 4 < k_tiles {
                    unpack_weights();
                    unpack_tokens(groups);
                }
                if groups == 2 {
                    math_pair(weights);
                } else {
                    math64(weights);
                }
                k += 4;
            }
        }

        ByFpu::sfpu_waits();
        let mut token = 0;
        while token < count {
            sfpu::sfpu_mvmul_fold_rows_body(dst(token));
            token += 4;
        }
        BySfpu::pack_waits();
        if self.strided {
            // One base for the block; pack AddrMod 3 steps to the next Dst row and the next token's L1 row.
            set_pack_output_base_pipelined(outputs.at(0) + output_offset);
            tti!(SetAdcXy { adcs: ADC_PACK, ch1_y: 0, ch1_x: 0, ch0_y: 0, ch0_x: 0, set: CH0_Y | CH1_Y });
            for token in 0..count {
                if token != 0 && token % 8 == 0 {
                    push(SetAdc { adcs: ADC_PACK, channel: Channel::Ch0, dim: Dim::Y, value: dst(token) }); // the next group's rows
                }
                tti!(Pacr { addr_mod: 3, rows: 1, last: true, ..Pacr::ALL });
            }
            tti!(SetAdcXy { adcs: ADC_PACK, ch1_y: 0, ch1_x: 0, ch0_y: 0, ch0_x: 0, set: CH0_Y | CH1_Y });
        } else {
            for (token, &output) in (0..count).zip(outputs) {
                set_pack_output_base_pipelined(output + output_offset);
                push(SetAdc { adcs: ADC_PACK, channel: Channel::Ch0, dim: Dim::Y, value: dst(token) });
                pack_output_rows(1);
            }
        }
        Queued { _held: PhantomData }
    }

    /// The unpackers', packer's and register write counters, the X bounds, config words and AddrMods back as the
    /// other jobs expect them. A TokenGroups dropped without `end` doesn't link.
    pub fn end(self) {
        let (count, step_pairs) = (self.count, self.step_pairs);
        core::mem::forget(self);
        reset_state();
        tti!(SetAdcXx { adcs: ADC_UNPACK1, x_end: 63, x_start: 0 });
        wait(WAIT_PACK);
        unpack1_descriptor(Format::Bf16, 4 * TT_MVMUL_B_STRIDE_BYTES / 2);
        cfg(113, 0x0000_0008);
        cfg(14, 0);
        if count > 8 {
            cfg(59, 0x0000_0100);
            set_addr_mod!(0, AddrMod::NONE);
            set_addr_mod!(5, AddrMod { srca_incr: 16, ..AddrMod::NONE });
        } else if step_pairs {
            cfg(59, 0x0000_0100);
            set_addr_mod!(5, AddrMod { srca_incr: 16, ..AddrMod::NONE });
        }
    }
}

impl Drop for TokenGroups<'_> {
    /// Reached only by a path that never calls `end`: the image then fails to link.
    fn drop(&mut self) {
        unwaited_tensix_work();
    }
}

fn unpack_weights() {
    tti!(Unpacr { flip_src: true, ..Unpacr::A });
    tti!(IncAdcZw { adcs: ADC_UNPACK0, ch1_w: 0, ch1_z: 0, ch0_w: 0, ch0_z: 4 });
}

/// Every group's four K rows into one SrcB bank (group 1 at rows 32-63: dram()'s destination Z stride), then the
/// bank to the Matrix Unit; Y steps to the next four K rows and both Zs back to group 0.
fn unpack_tokens(groups: u32) {
    if groups == 2 {
        tti!(Unpacr { ch0_z: 1, ch1_z: 1, ..Unpacr::B });
        tti!(Unpacr { ch0_y: 1, flip_src: true, ..Unpacr::B });
        tti!(SetAdcZw { adcs: ADC_UNPACK1, ch1_w: 0, ch1_z: 0, ch0_w: 0, ch0_z: 0, set: CH0_Z | CH1_Z });
    } else {
        tti!(Unpacr { ch0_y: 1, flip_src: true, ..Unpacr::B });
        tti!(SetAdcZw { adcs: ADC_UNPACK1, ch1_w: 0, ch1_z: 0, ch0_w: 0, ch0_z: 0, set: CH0_Z });
    }
}

/// One group, two K steps' four K rows into one SrcB bank (the first to rows 0-31, the second to rows 32-63), then
/// the bank to the Matrix Unit.
fn unpack_token_pair() {
    tti!(Unpacr { ch0_y: 1, ch1_z: 1, ..Unpacr::B });
    tti!(Unpacr { ch0_y: 1, flip_src: true, ..Unpacr::B });
    tti!(SetAdcZw { adcs: ADC_UNPACK1, ch1_w: 0, ch1_z: 0, ch0_w: 0, ch0_z: 0, set: CH0_Z | CH1_Z });
}

/// Three or four groups, pair PAIR (groups 2 PAIR and the next; with BOTH false the first alone) into one SrcB bank
/// as unpack_tokens puts two: the source Z steps a group; after the first pair the destination Z goes back to the
/// bank's first half, and after the second, Y to the next four K rows and both Zs back to group 0.
#[inline(always)]
fn unpack_pair<const PAIR: u32, const BOTH: bool>() {
    const { assert!(PAIR <= 1) };
    if BOTH {
        tti!(Unpacr { ch0_z: 1, ch1_z: 1, ..Unpacr::B });
    }
    if PAIR == 1 {
        tti!(Unpacr { ch0_y: 1, flip_src: true, ..Unpacr::B });
        tti!(SetAdcZw { adcs: ADC_UNPACK1, ch1_w: 0, ch1_z: 0, ch0_w: 0, ch0_z: 0, set: CH0_Z | CH1_Z });
    } else {
        tti!(Unpacr { ch0_z: 1, flip_src: true, ..Unpacr::B });
        tti!(SetAdcZw { adcs: ADC_UNPACK1, ch1_w: 0, ch1_z: 0, ch0_w: 0, ch0_z: 0, set: CH1_Z });
    }
}

/// Fidelity phases: BF16 weights take a second at the low SrcA phase.
fn phases(weights: Format) -> u32 {
    if weights == Format::Bf16 { 2 } else { 1 }
}

/// One group: SrcA rows 0/16/32/48 against SrcB rows 0/8/16/24 (the group's four K rows), Dst replicas in rows 0-15.
fn math64(weights: Format) {
    for phase in (0..phases(weights)).rev() {
        tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 3, dst_row: 0 });
        tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 3, dst_row: 8 });
        tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 3, dst_row: 0 });
        if phase != 0 {
            tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 4, dst_row: 8 }); // rewind A/B, low SrcA fidelity phase
        }
    }
    tti!(MvMul { flip: FLIP_SRCA | FLIP_SRCB, broadcast_srcb_row: false, addr_mod: 7, dst_row: 8 });
}

/// The first of two K steps from one SrcB bank (BFP8): as math64, but its last MVMUL hands over only SrcA and steps
/// SrcB on to the second step's rows (AddrMod 5, borrowed: SrcA cleared, SrcB +8).
fn math64_first() {
    tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 3, dst_row: 0 });
    tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 3, dst_row: 8 });
    tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 3, dst_row: 0 });
    tti!(MvMul { flip: FLIP_SRCA, broadcast_srcb_row: false, addr_mod: 5, dst_row: 8 });
}

/// Two groups from one SrcB bank, their MVMULs interleaved over four Dst row sets: group 0's (Dst 0/8) step SrcB on
/// to group 1's same K row (AddrMod 0, borrowed: SrcB +32), group 1's (Dst 16/24) to the next SrcA rows and group
/// 0's next K row (AddrMod 5: SrcA +16, SrcB +40, wrapping). Each Dst row gets one group's products in the same order.
fn math_pair(weights: Format) {
    for phase in (0..phases(weights)).rev() {
        tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 0, dst_row: 0 });
        tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 5, dst_row: 16 });
        tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 0, dst_row: 8 });
        tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 5, dst_row: 24 });
        tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 0, dst_row: 0 });
        tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 5, dst_row: 16 });
        tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 0, dst_row: 8 });
        if phase != 0 {
            tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 4, dst_row: 24 }); // rewind A/B, low SrcA fidelity phase
        }
    }
    tti!(MvMul { flip: FLIP_SRCA | FLIP_SRCB, broadcast_srcb_row: false, addr_mod: 7, dst_row: 24 });
}

/// Three or four groups, pair PAIR's MVMULs as math_pair's (or a lone second pair group's as math64's) into its own
/// four Dst row sets from row 32 PAIR; the second pair releases SrcA as well as its SrcB bank.
#[inline(always)]
fn math_pairs<const PAIR: u32, const BOTH: bool>(weights: Format) {
    const { assert!(PAIR <= 1) };
    for phase in (0..phases(weights)).rev() {
        if BOTH {
            tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 0, dst_row: 32 * PAIR });
            tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 5, dst_row: 32 * PAIR + 16 });
            tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 0, dst_row: 32 * PAIR + 8 });
            tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 5, dst_row: 32 * PAIR + 24 });
            tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 0, dst_row: 32 * PAIR });
            tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 5, dst_row: 32 * PAIR + 16 });
            tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 0, dst_row: 32 * PAIR + 8 });
        } else {
            tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 3, dst_row: 32 * PAIR });
            tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 3, dst_row: 32 * PAIR + 8 });
            tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 3, dst_row: 32 * PAIR });
        }
        if phase != 0 {
            tti!(MvMul {
                flip: FLIP_NONE,
                broadcast_srcb_row: false,
                addr_mod: 4,
                dst_row: 32 * PAIR + if BOTH { 24 } else { 8 },
            }); // rewind A/B, next fidelity phase
        }
    }
    tti!(MvMul {
        flip: if PAIR == 1 { FLIP_SRCA | FLIP_SRCB } else { FLIP_SRCB },
        broadcast_srcb_row: false,
        addr_mod: 7,
        dst_row: 32 * PAIR + if BOTH { 24 } else { 8 },
    });
}

/// Three or four groups: the second pair's unpack goes ahead of the first pair's MVMULs (one SrcB bank each), the
/// next K step's weights (the other SrcA bank) and first pair ahead of the second pair's.
fn pairs<const FOUR: bool>(weights: Format, k_tiles: u32) {
    unpack_weights();
    unpack_pair::<0, true>();
    let mut k = 0;
    while k < k_tiles {
        unpack_pair::<1, FOUR>();
        math_pairs::<0, true>(weights);
        if k + 4 < k_tiles {
            unpack_weights();
            unpack_pair::<0, true>();
        }
        math_pairs::<1, FOUR>(weights);
        k += 4;
    }
}

/// Dst rows from `ROW` (16-bit Dst, a tile's MOVA2D rows).
pub struct DstRow<const ROW: u32>;
impl<const ROW: u32> DstRows for DstRow<ROW> {
    const ROW: u32 = ROW;
}

/// Read by the packer: a second pack needs no wait.
pub struct Packed;
impl Writer for Packed {
    #[inline(always)]
    fn sfpu_waits() {
        tti!(StallWait { stall: STALL_SFPU, wait: WAIT_PACK });
    }
    #[inline(always)]
    fn pack_waits() {}
    #[inline(always)]
    fn fpu_waits() {
        tti!(StallWait { stall: STALL_MATH, wait: WAIT_PACK });
    }
}

/// A tile unpacked to a SrcA bank, until the Matrix Unit moves it to Dst and hands the bank back.
#[must_use = "a tile unpacked to SrcA and never moved to Dst"]
pub struct InSrcA {
    _private: (),
}

/// BF16 tiles (16x16, 512 bytes) from L1 through SrcA into Dst by MOVA2D, the SFPU over them, packed out as `Out`.
/// Each pack's L1 address is written in order with the Tensix work (`pack_at`), so one job packs many times; `end`
/// queues its restores, and the wait for them covers every pack. A job dropped without `end` doesn't link.
pub struct TileJob<'t, Out> {
    _t: PhantomData<(&'t mut Tensix, Out)>,
}

impl Tensix {
    /// SwiGLU's: the gate and up tiles from `tiles` on, 16-bit Dst, BF16 out.
    pub fn swiglu_tiles(&mut self, tiles: u32) -> TileJob<'_, Bf16> {
        math_pack_config(Format::Bf16, Format::Bf16, Format::Bf16, false);
        pack_config(false, false, false);
        unpack0_config(Format::Bf16, 16, 16, 0, false, false);
        pack_source_y_stride(32);
        TileJob::start(tiles)
    }

    /// The experts' weighted sum: tiles of `tile_rows` rows from `tiles` on, 32-bit Dst, FP32 added onto L1 by the
    /// packer.
    pub fn expert_sum_tiles(&mut self, tiles: u32, tile_rows: u32) -> TileJob<'_, Fp32> {
        unpack0_config(Format::Bf16, 16, tile_rows, 0, false, false);
        unpack0_destination(16);
        let job = TileJob::start(tiles);
        math_pack_config(Format::Bf16, Format::Bf16, Format::Fp32, true);
        pack_config(true, true, true);
        pack_source_y_stride(64);
        job
    }
}

#[inline(always)]
fn move_to_dst<R: DstRows>() {
    tti!(MovA2D { dst_32b_lo: false, src_row: 0, addr_mod: 0, rows: MoveRows::Eight, dst_row: R::ROW });
    tti!(ClearDvalid { flip: FLIP_SRCA, reset: 0 });
}

impl<'t, Out> TileJob<'t, Out> {
    fn start(tiles: u32) -> Self {
        set_base(Base::Unpack0, tiles);
        tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: 255, x_start: 0 });
        tti!(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch1, dim: Dim::Y, value: 0 }); // every tile to SrcA row 0
        TileJob { _t: PhantomData }
    }

    /// Later unpacks read the first `values` of each tile only.
    pub fn tile_values(&mut self, values: u32) {
        push(SetAdcXx { adcs: ADC_UNPACK0, x_end: values - 1, x_start: 0 });
    }

    /// The next pack writes to `addr` from row `row` of the Dst tile, once the previous pack is done.
    pub fn pack_at(&mut self, addr: u32, row: u32) {
        set_pack_output_base_pipelined(addr);
        push(SetAdc { adcs: ADC_PACK, channel: Channel::Ch0, dim: Dim::Y, value: row });
    }

    /// Dst rows 0-15 to zero.
    pub fn zero_dst(&mut self) {
        tti!(ZeroAcc { mode: ZeroMode::Face, dst_32b: false, revert: false, addr_mod: 0, index: 0 });
    }

    /// Tile `tile` (counted from the job's first) to the next SrcA bank.
    #[inline(always)]
    pub fn unpack(&mut self, tile: u32) -> InSrcA {
        push(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch0, dim: Dim::Z, value: tile });
        tti!(Unpacr { flip_src: true, ..Unpacr::A });
        InSrcA { _private: () }
    }

    /// The oldest unpacked tile to Dst rows `R` (eight, by MOVA2D), its SrcA bank back to the unpacker.
    #[inline(always)]
    pub fn to_dst<R: DstRows>(&mut self, tile: InSrcA, _rows: R) -> InDst<'static, ByFpu, R> {
        let _ = tile;
        move_to_dst::<R>();
        InDst { _held: PhantomData }
    }

    /// The same, over `rows`, once their last user is done with them.
    #[inline(always)]
    pub fn to_dst_over<'a, W: Writer, R: DstRows>(
        &mut self,
        tile: InSrcA,
        rows: InDst<'a, W, R>,
    ) -> InDst<'a, ByFpu, R> {
        let _ = (tile, rows);
        W::fpu_waits();
        move_to_dst::<R>();
        InDst { _held: PhantomData }
    }

    /// The SFPU takes `rows`, once their writer is done (as `SfpuJob::sfpu_on`).
    #[inline(always)]
    pub fn sfpu_on<'a, W: Writer, R>(&mut self, rows: InDst<'a, W, R>) -> InDst<'a, BySfpu, R> {
        let _ = rows;
        W::sfpu_waits();
        InDst { _held: PhantomData }
    }

    /// The same, reading `other`'s rows too (as `SfpuJob::sfpu_on_both`).
    #[inline(always)]
    pub fn sfpu_on_both<'a, W: Writer, R, S>(
        &mut self,
        rows: InDst<'a, W, R>,
        other: InDst<'a, W, S>,
    ) -> InDst<'a, BySfpu, R> {
        let _ = (rows, other);
        W::sfpu_waits();
        InDst { _held: PhantomData }
    }

    /// `n` (1..4) consecutive rows of the Dst tile, from the `pack_at` row, to consecutive L1 rows.
    #[inline(always)]
    pub fn pack_rows<'a, W: Writer, R>(&mut self, rows: InDst<'a, W, R>, n: u32) -> InDst<'a, Packed, R> {
        let _ = rows;
        W::pack_waits();
        pack_output_rows(n);
        InDst { _held: PhantomData }
    }

    /// The same, one PACR a row, each to the next L1 row of the packer's destination Y stride (cfg 14, set by the
    /// caller).
    #[inline(always)]
    pub fn pack_rows_strided<'a, W: Writer, R>(&mut self, rows: InDst<'a, W, R>, n: u32) -> InDst<'a, Packed, R> {
        let _ = rows;
        W::pack_waits();
        tti!(SetAdc { adcs: ADC_PACK, channel: Channel::Ch1, dim: Dim::Y, value: 0 }); // L1 row 0
        for _ in 0..n {
            tti!(Pacr { addr_mod: 3, rows: 1, last: true, ..Pacr::ALL }); // next Dst row, next L1 row
        }
        InDst { _held: PhantomData }
    }

    /// Unpacker 0's Z counter and the packer's Y counters back to zero, after the packs: waiting for these waits
    /// for every pack.
    pub fn end(self) -> Queued<'t> {
        tti!(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch0, dim: Dim::Z, value: 0 });
        tti!(SetAdcXy { adcs: ADC_PACK, ch1_y: 0, ch1_x: 0, ch0_y: 0, ch0_x: 0, set: CH0_Y | CH1_Y });
        core::mem::forget(self);
        Queued { _held: PhantomData }
    }
}

impl<Out> Drop for TileJob<'_, Out> {
    /// Reached only by a path that never calls `end`: the image then fails to link.
    fn drop(&mut self) {
        unwaited_tensix_work();
    }
}

/// Tensix work in flight: holds its job and every buffer it reads or writes until waited.
#[must_use = "queued Tensix work must be waited"]
pub struct Queued<'a> {
    _held: PhantomData<&'a mut ()>,
}

impl Queued<'_> {
    /// The packer is done: its buffers are free again, for the NoC, the next job or BRISC's stores.
    #[inline(always)]
    pub fn wait(self) {
        wait(WAIT_PACK);
        core::mem::forget(self);
    }

    /// The same, then a fence, so BRISC's later loads see what the packer wrote (not lines its L0 cache held).
    #[inline(always)]
    pub fn wait_fenced(self) {
        wait(WAIT_PACK);
        fence();
        core::mem::forget(self);
    }
}

impl Drop for Queued<'_> {
    /// Reached only by a path that never waits: the image then fails to link (hw::unwaited_tensix_work).
    fn drop(&mut self) {
        unwaited_tensix_work();
    }
}
