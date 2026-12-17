// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! The Tensix instructions the firmware issues, one struct each, and how each encodes as a word: the opcode in the
//! top byte, the fields below it. A struct names every field the firmware sets (a field the ISA always has at zero
//! has none, and encodes as zero); a field that picks a mode is an enum, or one of a set of named constants (ORed
//! where they are bits, `_NONE` for none) whose type names the set. `tti!(SfpLoad { .. })` inserts a constant one in
//! the instruction stream, `push(..)` writes a run-time one to the instruction port (hw.rs). tools/sfpu.py reads this
//! file for the SFPU kernels it writes. An instruction the firmware starts using gets a struct here.
// Every mode an instruction has is named, used or not, so a reader sees the choices.
#![allow(dead_code, clippy::identity_op)]
use crate::hw::Instruction;

/// A field's value, checked to fit its `bits` (a word built in a constant fails to compile; one built at run time
/// stops the core): an overflowing value would spill into the next field, or be dropped by the hardware.
const fn field(value: u32, bits: u32) -> u32 {
    assert!(value < 1 << bits, "an instruction field's value overflows the field");
    value
}

const fn op(opcode: u32, params: u32) -> u32 {
    (opcode << 24) + params
}

/// An address counter's channel: 0, its input side, or 1, its output side.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Channel {
    Ch0 = 0,
    Ch1 = 1,
}

/// An address counter's dimension.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Dim {
    X = 0,
    Y = 1,
    Z = 2,
    W = 3,
}

/// How SFPLOAD converts Dst data to an LReg, and SFPSTORE back.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum SfpFormat {
    SrcB = 0,
    Fp16 = 1,
    Bf16 = 2,
    Fp32 = 3,
    Int32 = 4,
    Int8 = 5,
    UInt16 = 6,
    Hi16 = 7,
    Int16 = 8,
    Lo16 = 9,
}

/// What SFPLOADI's 16-bit immediate is: a value converted to FP32 or an integer, or one half of the LReg, the other
/// half kept.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ImmFormat {
    Bf16 = 0,
    Fp16 = 1,
    UInt16 = 2,
    Int16 = 4,
    High16 = 8,
    Low16 = 10,
}

/// How many Dst rows ZEROACC marks undefined (read as zero): one row, a face of 16 rows, half of Dst or all of it.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ZeroMode {
    Row = 0,
    Face = 1,
    Half = 2,
    All = 3,
}

/// How many rows MOVA2D moves.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum MoveRows {
    One = 0,
    Eight = 2,
}

/// SFPSHFT2's operation: copies and shuffles across LRegs 0-3, or a shift.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Shft2Mode {
    Copy4 = 0,
    ChainedCopy4 = 1,
    ShflRor1AndCopy4 = 2,
    ShflRor1 = 3,
    ShflShr1 = 4,
    ShiftLReg = 5,
    ShiftImm = 6,
}

/// SFPARECIP's operation.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum RecipMode {
    Recip = 0,
    CondRecip = 1,
    Exp = 2,
}

/// SFP_STOCH_RND's rounding.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Rounding {
    Nearest = 0,
    Stochastic = 1,
    Zero = 2,
}

/// The address counters (ADCs) an ADC instruction sets or increments.
pub type Adcs = u32;
pub const ADC_UNPACK0: Adcs = 1;
pub const ADC_UNPACK1: Adcs = 2;
pub const ADC_PACK: Adcs = 4;

/// Which of SETADCXY's four values it sets.
pub type AdcXy = u32;
pub const CH0_X: AdcXy = 1;
pub const CH0_Y: AdcXy = 2;
pub const CH1_X: AdcXy = 4;
pub const CH1_Y: AdcXy = 8;

/// Which of SETADCZW's four values it sets.
pub type AdcZw = u32;
pub const CH0_Z: AdcZw = 1;
pub const CH0_W: AdcZw = 2;
pub const CH1_Z: AdcZw = 4;
pub const CH1_W: AdcZw = 8;

/// The register write counters SETRWC sets (the fidelity phase to zero).
pub type Rwcs = u32;
pub const RWC_SRCA: Rwcs = 1;
pub const RWC_SRCB: Rwcs = 2;
pub const RWC_DST: Rwcs = 4;
pub const RWC_FIDELITY: Rwcs = 8;

/// The Src banks an instruction hands back to the unpackers when done.
pub type Flips = u32;
pub const FLIP_NONE: Flips = 0;
pub const FLIP_SRCA: Flips = 1;
pub const FLIP_SRCB: Flips = 2;

/// The Src registers ZEROSRC zeroes.
pub type ZeroSrcs = u32;
pub const ZERO_SRCA: ZeroSrcs = 1;
pub const ZERO_SRCB: ZeroSrcs = 2;

/// SFPMAD, SFPADD, SFPMUL and SFPADDI (dest = a * b + c): negations and indirect registers.
pub type MadMode = u32;
pub const MAD_NONE: MadMode = 0;
pub const MAD_NEGATE_A: MadMode = 1;
pub const MAD_NEGATE_C: MadMode = 2;
pub const MAD_INDIRECT_A: MadMode = 4;
pub const MAD_INDIRECT_DEST: MadMode = 8;

/// SFPIADD: dest = src + dest by default, src + the immediate, or src - dest; the lane flags it sets (the result < 0 by
/// default; none, or >= 0).
pub type IAddMode = u32;
pub const IADD_IMM: IAddMode = 1;
pub const IADD_SUB: IAddMode = 2;
pub const IADD_CC_NONE: IAddMode = 4;
pub const IADD_CC_GTE0: IAddMode = 8;

/// SFPMOV: negate, write lanes that are disabled too, or read a special register.
pub type MovMode = u32;
pub const MOV_NONE: MovMode = 0;
pub const MOV_NEGATE: MovMode = 1;
pub const MOV_ALL_LANES: MovMode = 2;
pub const MOV_FROM_SPECIAL: MovMode = 8;

/// SFPSWAP: an unconditional swap, or min/max (whole vectors, or per row group of 8 lanes; the last puts the maximum in
/// b).
pub type SwapMode = u32;
pub const SWAP_ALWAYS: SwapMode = 0;
pub const SWAP_MIN_MAX: SwapMode = 1;
pub const SWAP_MIN01_MAX23: SwapMode = 2;
pub const SWAP_MIN02_MAX13: SwapMode = 3;
pub const SWAP_MIN03_MAX12: SwapMode = 4;
pub const SWAP_MIN0_MAX123: SwapMode = 5;
pub const SWAP_MIN1_MAX023: SwapMode = 6;
pub const SWAP_MIN2_MAX013: SwapMode = 7;
pub const SWAP_MIN3_MAX012: SwapMode = 8;
pub const SWAP_MAX_MIN: SwapMode = 9;

/// SFPCONFIG: the value is LReg 0's or the immediate, or the immediate combines with the old value, or is a lane mask.
pub type ConfigMode = u32;
pub const CONFIG_FROM_LREG0: ConfigMode = 0;
pub const CONFIG_IMM: ConfigMode = 1;
pub const CONFIG_OR: ConfigMode = 2;
pub const CONFIG_AND: ConfigMode = 4;
pub const CONFIG_XOR: ConfigMode = 6;
pub const CONFIG_LANE_MASK: ConfigMode = 8;

/// SFPENCC: invert lane enabling by flags, set it from the immediate, set the lane flags from it.
pub type EnccMode = u32;
pub const ENCC_INVERT: EnccMode = 1;
pub const ENCC_SET_ENABLE: EnccMode = 2;
pub const ENCC_SET_FLAGS: EnccMode = 8;

/// SFPENCC's immediate bits: enable lanes by their flags, and the flags' value.
pub type EnccImm = u32;
pub const ENCC_ENABLE: EnccImm = 1;
pub const ENCC_FLAGS: EnccImm = 2;

/// SFPSETCC: which test of the LReg sets the lane flags (< 0 by default), or the immediate, or clear.
pub type SetCcMode = u32;
pub const SETCC_LT0: SetCcMode = 0;
pub const SETCC_IMM: SetCcMode = 1;
pub const SETCC_NE0: SetCcMode = 2;
pub const SETCC_GTE0: SetCcMode = 4;
pub const SETCC_EQ0: SetCcMode = 6;
pub const SETCC_CLEAR: SetCcMode = 8;

/// SFPSETSGN: the sign from the immediate (else from dest).
pub type SetSgnMode = u32;
pub const SETSGN_IMM: SetSgnMode = 1;

/// SFPSETEXP: the exponent from the immediate, or from dest's exponent (else dest's low bits).
pub type SetExpMode = u32;
pub const SETEXP_NONE: SetExpMode = 0;
pub const SETEXP_IMM: SetExpMode = 1;
pub const SETEXP_FROM_EXPONENT: SetExpMode = 2;

/// SFP_STOCH_RND's conversion (FP32 to FP16 or to BF16 precision).
pub type StochMode = u32;
pub const STOCH_FP32_TO_FP16: StochMode = 0;
pub const STOCH_FP32_TO_BF16: StochMode = 1;

/// STALLWAIT: Hold the `stall` units' instructions until the `wait` units are idle.
#[derive(Clone, Copy)]
pub struct StallWait {
    pub stall: u32,
    pub wait: u32,
}

impl StallWait {
    pub const fn word(self) -> u32 {
        op(0xa2, (self.stall << 15) + self.wait)
    }
}

impl Instruction for StallWait {
    #[inline(always)]
    fn word(self) -> u32 {
        StallWait::word(self)
    }
}

/// SETADC: Set one value of the `adcs` address counters.
#[derive(Clone, Copy)]
pub struct SetAdc {
    pub adcs: Adcs,
    pub channel: Channel,
    pub dim: Dim,
    pub value: u32,
}

impl SetAdc {
    pub const fn word(self) -> u32 {
        op(0x50, (self.adcs << 21) + ((self.channel as u32) << 20) + ((self.dim as u32) << 18) + field(self.value, 16))
    }
}

impl Instruction for SetAdc {
    #[inline(always)]
    fn word(self) -> u32 {
        SetAdc::word(self)
    }
}

/// SETADCXX: Set the X range: channel 0's X is where a row starts, channel 1's where it ends.
#[derive(Clone, Copy)]
pub struct SetAdcXx {
    pub adcs: Adcs,
    pub x_end: u32,
    pub x_start: u32,
}

impl SetAdcXx {
    pub const fn word(self) -> u32 {
        op(0x5e, (self.adcs << 21) + (field(self.x_end, 10) << 10) + field(self.x_start, 10))
    }
}

impl Instruction for SetAdcXx {
    #[inline(always)]
    fn word(self) -> u32 {
        SetAdcXx::word(self)
    }
}

/// SETADCXY: Set the X and Y values that `set` names.
#[derive(Clone, Copy)]
pub struct SetAdcXy {
    pub adcs: Adcs,
    pub ch1_y: u32,
    pub ch1_x: u32,
    pub ch0_y: u32,
    pub ch0_x: u32,
    pub set: AdcXy,
}

impl SetAdcXy {
    pub const fn word(self) -> u32 {
        op(
            0x51,
            (self.adcs << 21)
                + (self.ch1_y << 15)
                + (self.ch1_x << 12)
                + (self.ch0_y << 9)
                + (self.ch0_x << 6)
                + self.set,
        )
    }
}

impl Instruction for SetAdcXy {
    #[inline(always)]
    fn word(self) -> u32 {
        SetAdcXy::word(self)
    }
}

/// SETADCZW: Set the Z and W values that `set` names.
#[derive(Clone, Copy)]
pub struct SetAdcZw {
    pub adcs: Adcs,
    pub ch1_w: u32,
    pub ch1_z: u32,
    pub ch0_w: u32,
    pub ch0_z: u32,
    pub set: AdcZw,
}

impl SetAdcZw {
    pub const fn word(self) -> u32 {
        op(
            0x54,
            (self.adcs << 21)
                + (self.ch1_w << 15)
                + (self.ch1_z << 12)
                + (self.ch0_w << 9)
                + (self.ch0_z << 6)
                + self.set,
        )
    }
}

impl Instruction for SetAdcZw {
    #[inline(always)]
    fn word(self) -> u32 {
        SetAdcZw::word(self)
    }
}

/// INCADCZW: Increment the Z and W values.
#[derive(Clone, Copy)]
pub struct IncAdcZw {
    pub adcs: Adcs,
    pub ch1_w: u32,
    pub ch1_z: u32,
    pub ch0_w: u32,
    pub ch0_z: u32,
}

impl IncAdcZw {
    pub const fn word(self) -> u32 {
        op(0x55, (self.adcs << 21) + (self.ch1_w << 15) + (self.ch1_z << 12) + (self.ch0_w << 9) + (self.ch0_z << 6))
    }
}

impl Instruction for IncAdcZw {
    #[inline(always)]
    fn word(self) -> u32 {
        IncAdcZw::word(self)
    }
}

/// SETRWC: Set the register write counters that `set` names (`cr`: add to their carry values).
#[derive(Clone, Copy)]
pub struct SetRwc {
    pub flip: Flips,
    pub cr: u32,
    pub dst: u32,
    pub srcb: u32,
    pub srca: u32,
    pub set: Rwcs,
}

impl SetRwc {
    pub const fn word(self) -> u32 {
        op(
            0x37,
            (self.flip << 22) + (self.cr << 18) + (self.dst << 14) + (self.srcb << 10) + (self.srca << 6) + self.set,
        )
    }
}

impl Instruction for SetRwc {
    #[inline(always)]
    fn word(self) -> u32 {
        SetRwc::word(self)
    }
}

/// SETC16: Write a thread configuration register.
#[derive(Clone, Copy)]
pub struct SetC16 {
    pub reg: u32,
    pub value: u32,
}

impl SetC16 {
    pub const fn word(self) -> u32 {
        op(0xb2, (field(self.reg, 8) << 16) + field(self.value, 16))
    }
}

impl Instruction for SetC16 {
    #[inline(always)]
    fn word(self) -> u32 {
        SetC16::word(self)
    }
}

/// SETDMAREG: Write a 16-bit immediate into half of a GPR (`half_reg`: GPR n's low half is 2n).
#[derive(Clone, Copy)]
pub struct SetDmaReg {
    pub value: u32,
    pub half_reg: u32,
}

impl SetDmaReg {
    pub const fn word(self) -> u32 {
        op(0x45, (field(self.value, 16) << 8) + field(self.half_reg, 7))
    }
}

impl Instruction for SetDmaReg {
    #[inline(always)]
    fn word(self) -> u32 {
        SetDmaReg::word(self)
    }
}

/// WRCFG: Write a GPR to a configuration register.
#[derive(Clone, Copy)]
pub struct WrCfg {
    pub gpr: u32,
    pub wr128b: bool,
    pub cfg_reg: u32,
}

impl WrCfg {
    pub const fn word(self) -> u32 {
        op(0xb0, (field(self.gpr, 6) << 16) + ((self.wr128b as u32) << 15) + field(self.cfg_reg, 15))
    }
}

impl Instruction for WrCfg {
    #[inline(always)]
    fn word(self) -> u32 {
        WrCfg::word(self)
    }
}

/// REPLAY: Record the next `len` instructions into the replay buffer at `start` (`load`), or replay them.
#[derive(Clone, Copy)]
pub struct Replay {
    pub start: u32,
    pub len: u32,
    pub execute_while_loading: bool,
    pub load: bool,
}

impl Replay {
    pub const fn word(self) -> u32 {
        op(0x04, (self.start << 14) + (self.len << 4) + ((self.execute_while_loading as u32) << 1) + (self.load as u32))
    }
}

impl Instruction for Replay {
    #[inline(always)]
    fn word(self) -> u32 {
        Replay::word(self)
    }
}

/// MVMUL: Dst rows from `dst_row` += SrcB times SrcA (the Matrix Unit).
#[derive(Clone, Copy)]
pub struct MvMul {
    pub flip: Flips,
    pub broadcast_srcb_row: bool,
    pub addr_mod: u32,
    pub dst_row: u32,
}

impl MvMul {
    pub const fn word(self) -> u32 {
        op(0x26, (self.flip << 22) + ((self.broadcast_srcb_row as u32) << 19) + (self.addr_mod << 14) + self.dst_row)
    }
}

impl Instruction for MvMul {
    #[inline(always)]
    fn word(self) -> u32 {
        MvMul::word(self)
    }
}

/// MOVA2D: Move SrcA rows to Dst.
#[derive(Clone, Copy)]
pub struct MovA2D {
    pub dst_32b_lo: bool,
    pub src_row: u32,
    pub addr_mod: u32,
    pub rows: MoveRows,
    pub dst_row: u32,
}

impl MovA2D {
    pub const fn word(self) -> u32 {
        op(
            0x12,
            ((self.dst_32b_lo as u32) << 23)
                + (self.src_row << 17)
                + (self.addr_mod << 14)
                + ((self.rows as u32) << 12)
                + self.dst_row,
        )
    }
}

impl Instruction for MovA2D {
    #[inline(always)]
    fn word(self) -> u32 {
        MovA2D::word(self)
    }
}

/// CLEARDVALID: Hand Src banks back to the unpackers.
#[derive(Clone, Copy)]
pub struct ClearDvalid {
    pub flip: Flips,
    pub reset: u32,
}

impl ClearDvalid {
    pub const fn word(self) -> u32 {
        op(0x36, (self.flip << 22) + self.reset)
    }
}

impl Instruction for ClearDvalid {
    #[inline(always)]
    fn word(self) -> u32 {
        ClearDvalid::word(self)
    }
}

/// ZEROACC: Mark Dst rows undefined, so they read as zero (`index`: the row or face).
#[derive(Clone, Copy)]
pub struct ZeroAcc {
    pub mode: ZeroMode,
    pub dst_32b: bool,
    pub revert: bool,
    pub addr_mod: u32,
    pub index: u32,
}

impl ZeroAcc {
    pub const fn word(self) -> u32 {
        op(
            0x10,
            ((self.mode as u32) << 19)
                + ((self.dst_32b as u32) << 18)
                + ((self.revert as u32) << 17)
                + (self.addr_mod << 14)
                + self.index,
        )
    }
}

impl Instruction for ZeroAcc {
    #[inline(always)]
    fn word(self) -> u32 {
        ZeroAcc::word(self)
    }
}

/// ZEROSRC: Zero SrcA and/or SrcB.
#[derive(Clone, Copy)]
pub struct ZeroSrc {
    pub negative_inf: bool,
    pub single_bank: bool,
    pub both_banks: bool,
    pub srcs: ZeroSrcs,
}

impl ZeroSrc {
    pub const fn word(self) -> u32 {
        op(
            0x11,
            ((self.negative_inf as u32) << 4)
                + ((self.single_bank as u32) << 3)
                + ((self.both_banks as u32) << 2)
                + self.srcs,
        )
    }
}

impl Instruction for ZeroSrc {
    #[inline(always)]
    fn word(self) -> u32 {
        ZeroSrc::word(self)
    }
}

/// UNPACR: Unpack, every field (tensix::Unpacr fills it from the few the firmware sets).
#[derive(Clone, Copy)]
pub struct UnpacrFields {
    pub unpack_block_selection: u32,
    pub addr_mode: u32,
    pub cfg_context_cnt_inc: u32,
    pub cfg_context_id: u32,
    pub addr_cnt_context_id: u32,
    pub ovrd_thread_id: u32,
    pub set_dat_valid: u32,
    pub srcb_bcast: u32,
    pub zero_write2: u32,
    pub auto_inc_context_id: u32,
    pub row_search: u32,
    pub search_cache_flush: u32,
    pub last: u32,
}

impl UnpacrFields {
    pub const fn word(self) -> u32 {
        op(
            0x42,
            (self.unpack_block_selection << 23)
                + (self.addr_mode << 15)
                + (self.cfg_context_cnt_inc << 13)
                + (self.cfg_context_id << 10)
                + (self.addr_cnt_context_id << 8)
                + (self.ovrd_thread_id << 7)
                + (self.set_dat_valid << 6)
                + (self.srcb_bcast << 5)
                + (self.zero_write2 << 4)
                + (self.auto_inc_context_id << 3)
                + (self.row_search << 2)
                + (self.search_cache_flush << 1)
                + self.last,
        )
    }
}

impl Instruction for UnpacrFields {
    #[inline(always)]
    fn word(self) -> u32 {
        UnpacrFields::word(self)
    }
}

/// PACR: Pack, every field (tensix::Pacr fills it from the few the firmware sets).
#[derive(Clone, Copy)]
pub struct PacrFields {
    pub cfg_context: u32,
    pub row_pad_zero: u32,
    pub dst_access_mode: u32,
    pub addr_mode: u32,
    pub addr_cnt_context: u32,
    pub zero_write: u32,
    pub read_intf_sel: u32,
    pub ovrd_thread_id: u32,
    pub concat: u32,
    pub ctxt_ctrl: u32,
    pub flush: u32,
    pub last: u32,
}

impl PacrFields {
    pub const fn word(self) -> u32 {
        op(
            0x41,
            (self.cfg_context << 21)
                + (self.row_pad_zero << 18)
                + (self.dst_access_mode << 17)
                + (self.addr_mode << 15)
                + (self.addr_cnt_context << 13)
                + (self.zero_write << 12)
                + (self.read_intf_sel << 8)
                + (self.ovrd_thread_id << 7)
                + (self.concat << 4)
                + (self.ctxt_ctrl << 2)
                + (self.flush << 1)
                + self.last,
        )
    }
}

impl Instruction for PacrFields {
    #[inline(always)]
    fn word(self) -> u32 {
        PacrFields::word(self)
    }
}

/// SFPLOAD: Load Dst rows at `dst_addr` into LReg `lreg`.
#[derive(Clone, Copy)]
pub struct SfpLoad {
    pub lreg: u32,
    pub format: SfpFormat,
    pub addr_mod: u32,
    pub dst_addr: u32,
}

impl SfpLoad {
    pub const fn word(self) -> u32 {
        op(0x70, (self.lreg << 20) + ((self.format as u32) << 16) + (self.addr_mod << 13) + self.dst_addr)
    }
}

impl Instruction for SfpLoad {
    #[inline(always)]
    fn word(self) -> u32 {
        SfpLoad::word(self)
    }
}

/// SFPSTORE: Store LReg `lreg` to Dst rows at `dst_addr`.
#[derive(Clone, Copy)]
pub struct SfpStore {
    pub lreg: u32,
    pub format: SfpFormat,
    pub addr_mod: u32,
    pub dst_addr: u32,
}

impl SfpStore {
    pub const fn word(self) -> u32 {
        op(0x72, (self.lreg << 20) + ((self.format as u32) << 16) + (self.addr_mod << 13) + self.dst_addr)
    }
}

impl Instruction for SfpStore {
    #[inline(always)]
    fn word(self) -> u32 {
        SfpStore::word(self)
    }
}

/// SFPLOADI: Load a 16-bit immediate into LReg `lreg`.
#[derive(Clone, Copy)]
pub struct SfpLoadI {
    pub lreg: u32,
    pub format: ImmFormat,
    pub imm: u32,
}

impl SfpLoadI {
    pub const fn word(self) -> u32 {
        op(0x71, (self.lreg << 20) + ((self.format as u32) << 16) + self.imm)
    }
}

impl Instruction for SfpLoadI {
    #[inline(always)]
    fn word(self) -> u32 {
        SfpLoadI::word(self)
    }
}

/// SFPMAD: dest = a * b + c, lanewise in FP32.
#[derive(Clone, Copy)]
pub struct SfpMad {
    pub a: u32,
    pub b: u32,
    pub c: u32,
    pub dest: u32,
    pub mode: MadMode,
}

impl SfpMad {
    pub const fn word(self) -> u32 {
        op(0x84, (self.a << 16) + (self.b << 12) + (self.c << 8) + (self.dest << 4) + self.mode)
    }
}

impl Instruction for SfpMad {
    #[inline(always)]
    fn word(self) -> u32 {
        SfpMad::word(self)
    }
}

/// SFPADD: dest = a * b + c, with a = LReg 10 (1.0): an add.
#[derive(Clone, Copy)]
pub struct SfpAdd {
    pub a: u32,
    pub b: u32,
    pub c: u32,
    pub dest: u32,
    pub mode: MadMode,
}

impl SfpAdd {
    pub const fn word(self) -> u32 {
        op(0x85, (self.a << 16) + (self.b << 12) + (self.c << 8) + (self.dest << 4) + self.mode)
    }
}

impl Instruction for SfpAdd {
    #[inline(always)]
    fn word(self) -> u32 {
        SfpAdd::word(self)
    }
}

/// SFPMUL: dest = a * b + c, with c = LReg 9 (0.0): a multiply.
#[derive(Clone, Copy)]
pub struct SfpMul {
    pub a: u32,
    pub b: u32,
    pub c: u32,
    pub dest: u32,
    pub mode: MadMode,
}

impl SfpMul {
    pub const fn word(self) -> u32 {
        op(0x86, (self.a << 16) + (self.b << 12) + (self.c << 8) + (self.dest << 4) + self.mode)
    }
}

impl Instruction for SfpMul {
    #[inline(always)]
    fn word(self) -> u32 {
        SfpMul::word(self)
    }
}

/// SFPADDI: dest += the BF16 immediate.
#[derive(Clone, Copy)]
pub struct SfpAddI {
    pub imm: u32,
    pub dest: u32,
    pub mode: MadMode,
}

impl SfpAddI {
    pub const fn word(self) -> u32 {
        op(0x75, (self.imm << 8) + (self.dest << 4) + self.mode)
    }
}

impl Instruction for SfpAddI {
    #[inline(always)]
    fn word(self) -> u32 {
        SfpAddI::word(self)
    }
}

/// SFPIADD: Integer add (IAddMode); sets the lane flags.
#[derive(Clone, Copy)]
pub struct SfpIAdd {
    pub imm: u32,
    pub src: u32,
    pub dest: u32,
    pub mode: IAddMode,
}

impl SfpIAdd {
    pub const fn word(self) -> u32 {
        op(0x79, (self.imm << 12) + (self.src << 8) + (self.dest << 4) + self.mode)
    }
}

impl Instruction for SfpIAdd {
    #[inline(always)]
    fn word(self) -> u32 {
        SfpIAdd::word(self)
    }
}

/// SFPMOV: dest = src.
#[derive(Clone, Copy)]
pub struct SfpMov {
    pub src: u32,
    pub dest: u32,
    pub mode: MovMode,
}

impl SfpMov {
    pub const fn word(self) -> u32 {
        op(0x7c, (self.src << 8) + (self.dest << 4) + self.mode)
    }
}

impl Instruction for SfpMov {
    #[inline(always)]
    fn word(self) -> u32 {
        SfpMov::word(self)
    }
}

/// SFPSWAP: Swap LRegs a and b, or sort them (a gets the minimum).
#[derive(Clone, Copy)]
pub struct SfpSwap {
    pub a: u32,
    pub b: u32,
    pub mode: SwapMode,
}

impl SfpSwap {
    pub const fn word(self) -> u32 {
        op(0x92, (self.a << 8) + (self.b << 4) + self.mode)
    }
}

impl Instruction for SfpSwap {
    #[inline(always)]
    fn word(self) -> u32 {
        SfpSwap::word(self)
    }
}

/// SFPSHFT2: Move or shuffle LRegs 0-3 across lanes, or shift.
#[derive(Clone, Copy)]
pub struct SfpShft2 {
    pub imm: u32,
    pub src: u32,
    pub dest: u32,
    pub mode: Shft2Mode,
}

impl SfpShft2 {
    pub const fn word(self) -> u32 {
        op(0x94, (self.imm << 12) + (self.src << 8) + (self.dest << 4) + (self.mode as u32))
    }
}

impl Instruction for SfpShft2 {
    #[inline(always)]
    fn word(self) -> u32 {
        SfpShft2::word(self)
    }
}

/// SFPTRANSP: Transpose LRegs 0-3, and 4-7, as 4x4 blocks of row groups.
#[derive(Clone, Copy)]
pub struct SfpTransp;

impl SfpTransp {
    pub const fn word(self) -> u32 {
        op(0x8c, 0)
    }
}

impl Instruction for SfpTransp {
    #[inline(always)]
    fn word(self) -> u32 {
        SfpTransp::word(self)
    }
}

/// SFPCONFIG: Write an SFPU configuration value or programmable constant (`dest`).
#[derive(Clone, Copy)]
pub struct SfpConfig {
    pub imm: u32,
    pub dest: u32,
    pub mode: ConfigMode,
}

impl SfpConfig {
    pub const fn word(self) -> u32 {
        op(0x91, (self.imm << 8) + (self.dest << 4) + self.mode)
    }
}

impl Instruction for SfpConfig {
    #[inline(always)]
    fn word(self) -> u32 {
        SfpConfig::word(self)
    }
}

/// SFPENCC: Set how lane flags enable lanes, and the flags.
#[derive(Clone, Copy)]
pub struct SfpEnCc {
    pub imm: EnccImm,
    pub dest: u32,
    pub mode: EnccMode,
}

impl SfpEnCc {
    pub const fn word(self) -> u32 {
        op(0x8a, (self.imm << 12) + (self.dest << 4) + self.mode)
    }
}

impl Instruction for SfpEnCc {
    #[inline(always)]
    fn word(self) -> u32 {
        SfpEnCc::word(self)
    }
}

/// SFPSETCC: Set the lane flags from a test of LReg `src`.
#[derive(Clone, Copy)]
pub struct SfpSetCc {
    pub imm: u32,
    pub src: u32,
    pub dest: u32,
    pub mode: SetCcMode,
}

impl SfpSetCc {
    pub const fn word(self) -> u32 {
        op(0x7b, (self.imm << 12) + (self.src << 8) + (self.dest << 4) + self.mode)
    }
}

impl Instruction for SfpSetCc {
    #[inline(always)]
    fn word(self) -> u32 {
        SfpSetCc::word(self)
    }
}

/// SFPSETSGN: dest = src with its sign replaced (the immediate's, or dest's).
#[derive(Clone, Copy)]
pub struct SfpSetSgn {
    pub imm: u32,
    pub src: u32,
    pub dest: u32,
    pub mode: SetSgnMode,
}

impl SfpSetSgn {
    pub const fn word(self) -> u32 {
        op(0x89, (self.imm << 12) + (self.src << 8) + (self.dest << 4) + self.mode)
    }
}

impl Instruction for SfpSetSgn {
    #[inline(always)]
    fn word(self) -> u32 {
        SfpSetSgn::word(self)
    }
}

/// SFPSETEXP: dest = src with its exponent replaced (SetExpMode).
#[derive(Clone, Copy)]
pub struct SfpSetExp {
    pub imm: u32,
    pub src: u32,
    pub dest: u32,
    pub mode: SetExpMode,
}

impl SfpSetExp {
    pub const fn word(self) -> u32 {
        op(0x82, (self.imm << 12) + (self.src << 8) + (self.dest << 4) + self.mode)
    }
}

impl Instruction for SfpSetExp {
    #[inline(always)]
    fn word(self) -> u32 {
        SfpSetExp::word(self)
    }
}

/// SFPARECIP: An approximate reciprocal (or exponential) of `src`.
#[derive(Clone, Copy)]
pub struct SfpARecip {
    pub src: u32,
    pub dest: u32,
    pub mode: RecipMode,
}

impl SfpARecip {
    pub const fn word(self) -> u32 {
        op(0x99, (self.src << 8) + (self.dest << 4) + (self.mode as u32))
    }
}

impl Instruction for SfpARecip {
    #[inline(always)]
    fn word(self) -> u32 {
        SfpARecip::word(self)
    }
}

/// SFP_STOCH_RND: Round FP32 to a narrower precision.
#[derive(Clone, Copy)]
pub struct SfpStochRnd {
    pub rounding: Rounding,
    pub imm: u32,
    pub b: u32,
    pub src: u32,
    pub dest: u32,
    pub mode: StochMode,
}

impl SfpStochRnd {
    pub const fn word(self) -> u32 {
        op(
            0x8e,
            ((self.rounding as u32) << 21)
                + (self.imm << 16)
                + (self.b << 12)
                + (self.src << 8)
                + (self.dest << 4)
                + self.mode,
        )
    }
}

impl Instruction for SfpStochRnd {
    #[inline(always)]
    fn word(self) -> u32 {
        SfpStochRnd::word(self)
    }
}

/// SFPNOP: Nothing, for one SFPU cycle.
#[derive(Clone, Copy)]
pub struct SfpNop;

impl SfpNop {
    pub const fn word(self) -> u32 {
        op(0x8f, 0)
    }
}

impl Instruction for SfpNop {
    #[inline(always)]
    fn word(self) -> u32 {
        SfpNop::word(self)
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
        self.fields(self.rows)
    }

    /// The same PACR with a run-time row mask, unchecked.
    #[inline(always)]
    pub const fn with_rows(self, rows: u32) -> PacrRows {
        PacrRows(self.fields(rows))
    }

    const fn fields(self, rows: u32) -> u32 {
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

impl Instruction for Pacr {
    #[inline(always)]
    fn word(self) -> u32 {
        Pacr::word(self)
    }
}

/// A PACR with a run-time row mask (Pacr::with_rows).
#[derive(Clone, Copy)]
pub struct PacrRows(u32);

impl Instruction for PacrRows {
    #[inline(always)]
    fn word(self) -> u32 {
        self.0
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
