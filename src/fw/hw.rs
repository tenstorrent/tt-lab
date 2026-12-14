// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! The unsafe layer: MMIO and L1 words, the Tensix instruction push, the two fences, the waits on L1 counter words and
//! the scalar float helpers. `unsafe` appears only here; everything above calls these.
#![allow(unsafe_code)] // lib.rs denies it everywhere else
use core::arch::asm;
use core::ptr::{read_volatile, write_volatile};

pub const NOC0_BASE: u32 = 0xFFB2_0000;
pub const NOC_INSTANCE_OFFSET: u32 = 0x1_0000; // NoC 1's registers: NOC0_BASE + this
pub const TENSIX_REGFILE_BASE: u32 = 0xFFE0_0000;
pub const TENSIX_INST_BASE: u32 = 0xFFE4_0000;
pub const TENSIX_CFG_BASE: u32 = 0xFFEF_0000;
const WALL_CLOCK_0: u32 = 0xFFB1_21F0;

/// A 32-bit word at `addr`: a register or an L1 word, read volatile.
#[inline(always)]
pub fn rd32(addr: u32) -> u32 {
    // SAFETY: firmware addresses are MMIO registers or L1 words, always mapped and 4-aligned.
    unsafe { read_volatile(addr as usize as *const u32) }
}

#[inline(always)]
pub fn wr32(addr: u32, value: u32) {
    // SAFETY: as rd32.
    unsafe { write_volatile(addr as usize as *mut u32, value) }
}

/// Word `i` of the words at `base` (rd32(base + 4 * i)): one base address and an offset, which the compiler folds
/// into the load (an address computed in u32 hides the base from its loop and addressing optimizations).
#[inline(always)]
pub fn rd32_at(base: u32, i: u32) -> u32 {
    // SAFETY: as rd32.
    unsafe { read_volatile((base as usize as *const u32).wrapping_add(i as usize)) }
}

#[inline(always)]
pub fn wr32_at(base: u32, i: u32, value: u32) {
    // SAFETY: as rd32.
    unsafe { write_volatile((base as usize as *mut u32).wrapping_add(i as usize), value) }
}

#[inline(always)]
pub fn rdf(addr: u32) -> f32 {
    f32::from_bits(rd32(addr))
}

#[inline(always)]
pub fn wrf(addr: u32, value: f32) {
    wr32(addr, value.to_bits())
}

#[inline(always)]
pub fn rd16(addr: u32) -> u16 {
    // SAFETY: as rd32 (L1 only: 16-bit loads are fine there).
    unsafe { read_volatile(addr as usize as *const u16) }
}

/// `fence rw, rw`: before the core reads what another agent (the packer, the NoC) wrote to L1.
#[inline(always)]
pub fn fence() {
    // SAFETY: a fence.
    unsafe { asm!("fence rw, rw", options(nostack)) }
}

/// FENCE, then a load through the L1 port, consumed: this core's earlier stores are in L1 before the NoC or an
/// unpacker reads them.
#[inline(always)]
pub fn fence_l1() {
    // SAFETY: a fence and a load of L1 word 0.
    unsafe { asm!("fence rw, rw", "lw {t}, 0(x0)", "addi x0, {t}, 0", t = out(reg) _, options(nostack)) }
}

/// A Tensix instruction: one of ops' structs (`SfpLoad { .. }`), or a word built by hand.
pub trait Instruction {
    fn word(self) -> u32;
}

impl Instruction for u32 {
    #[inline(always)]
    fn word(self) -> u32 {
        self
    }
}

/// A Tensix instruction with run-time fields, through the instruction port.
#[inline(always)]
pub fn push(instruction: impl Instruction) {
    wr32(TENSIX_INST_BASE, instruction.word());
}

pub const fn swizzle(word: u32) -> u32 {
    word.rotate_left(2)
}

/// A Tensix instruction whose fields are compile-time constants (`tti!(SfpNop)`), inserted in the instruction stream
/// (sfpi's `.ttinsn`: the word rotated left by two). Evaluated at compile time, so an encoder's field check fails the
/// build.
macro_rules! tti {
    ($i:expr) => {{
        // SAFETY: a Tensix instruction word; the core pushes it to the Tensix and touches no register or memory.
        #[allow(unsafe_code)]
        unsafe { core::arch::asm!(".4byte {w}", w = const $crate::hw::swizzle(($i).word()), options(nostack)) };
    }};
}

/// `$body` eight times with `$i` = 0..8 as a constant: a loop unrolled that LLVM's default threshold leaves rolled.
macro_rules! unroll8 {
    ($i:ident => $body:block) => {{
        {
            const $i: u32 = 0;
            $body
        }
        {
            const $i: u32 = 1;
            $body
        }
        {
            const $i: u32 = 2;
            $body
        }
        {
            const $i: u32 = 3;
            $body
        }
        {
            const $i: u32 = 4;
            $body
        }
        {
            const $i: u32 = 5;
            $body
        }
        {
            const $i: u32 = 6;
            $body
        }
        {
            const $i: u32 = 7;
            $body
        }
    }};
}

/// Tensix configuration register `reg` (a word index).
#[inline(always)]
pub fn cfg(reg: u32, value: u32) {
    wr32(TENSIX_CFG_BASE + reg * 4, value);
}

#[allow(dead_code)] // until tensix::Queued is used
unsafe extern "C" {
    /// Defined nowhere: a reference fails the link.
    fn tensix_work_dropped_without_wait();
}

/// Called where queued Tensix work would be dropped unwaited (tensix::Queued's drop). Every waited path removes the
/// call, so it is in the image only if a path never waits, and then the image doesn't link.
#[allow(dead_code)] // until tensix::Queued is used
#[inline(always)]
pub fn unwaited_tensix_work() {
    // SAFETY: never runs: a reference to the undefined symbol fails the link.
    unsafe { tensix_work_dropped_without_wait() }
}

/// AICLK cycles: charges elapsed time on this tile's BRISC timeline without draining asynchronous work.
#[inline(always)]
pub fn wall_clock() -> u32 {
    rd32(WALL_CLOCK_0)
}

/// A word of a record that lives in L1 at a fixed address (the PCIe exchange block, the host's launch words) and
/// that other agents read or write: every access volatile.
#[repr(transparent)]
pub struct Vol<T: Copy>(core::cell::UnsafeCell<T>);

impl<T: Copy> Vol<T> {
    #[inline(always)]
    pub fn get(&self) -> T {
        // SAFETY: the cell is in L1, mapped and aligned (records are placed by `at`).
        unsafe { read_volatile(self.0.get()) }
    }

    #[inline(always)]
    pub fn set(&self, value: T) {
        // SAFETY: as get.
        unsafe { write_volatile(self.0.get(), value) }
    }

    /// The word's L1 address (a NoC source or destination).
    #[inline(always)]
    pub fn addr(&self) -> u32 {
        self.0.get() as usize as u32
    }
}

/// The record of type `T` at L1 address `addr`. Only for `#[repr(C)]` records of `Vol` words.
#[inline(always)]
pub fn at<T>(addr: u32) -> &'static T {
    // SAFETY: firmware places such records at fixed, aligned L1 addresses (constants.rs) that stay mapped; all their
    // fields are `Vol` cells, so shared references never assume the memory is unchanging.
    unsafe { &*(addr as usize as *const T) }
}

/// Stop this tile: the host sees 0xBADC0000 | `code` where a command's result goes, and the tile loops. What a
/// broken invariant does instead of a panic (core's panics would bring its formatting into the image).
#[inline(never)]
#[cold]
pub fn stop(code: u32) -> ! {
    wr32(crate::constants::TT_L1_SENTINEL_ADDR, 0xBADC_0000 | code);
    #[allow(clippy::empty_loop)]
    loop {}
}

pub const STOP_INDEX: u32 = 1;
pub const STOP_DIVIDE: u32 = 2;

/// Indexing that stops the tile on an index out of range (LLVM drops core's own check after this one).
pub trait At<T> {
    fn at(&self, i: u32) -> &T;
    fn at_mut(&mut self, i: u32) -> &mut T;
    /// Elements i.. (and ..n): the same, for subslices.
    fn from(&self, i: u32) -> &[T];
    fn from_mut(&mut self, i: u32) -> &mut [T];
    fn upto(&self, n: u32) -> &[T];
}

impl<T> At<T> for [T] {
    #[inline(always)]
    fn at(&self, i: u32) -> &T {
        match self.get(i as usize) {
            Some(x) => x,
            None => stop(STOP_INDEX),
        }
    }

    #[inline(always)]
    fn at_mut(&mut self, i: u32) -> &mut T {
        match self.get_mut(i as usize) {
            Some(x) => x,
            None => stop(STOP_INDEX),
        }
    }

    #[inline(always)]
    fn from(&self, i: u32) -> &[T] {
        match self.get(i as usize..) {
            Some(x) => x,
            None => stop(STOP_INDEX),
        }
    }

    #[inline(always)]
    fn from_mut(&mut self, i: u32) -> &mut [T] {
        match self.get_mut(i as usize..) {
            Some(x) => x,
            None => stop(STOP_INDEX),
        }
    }

    #[inline(always)]
    fn upto(&self, n: u32) -> &[T] {
        match self.get(..n as usize) {
            Some(x) => x,
            None => stop(STOP_INDEX),
        }
    }
}

/// a / b and a % b for a divisor known only at run time: a zero divisor stops the tile.
#[inline(always)]
pub fn div(a: u32, b: u32) -> u32 {
    match a.checked_div(b) {
        Some(q) => q,
        None => stop(STOP_DIVIDE),
    }
}

#[inline(always)]
pub fn rem(a: u32, b: u32) -> u32 {
    match a.checked_rem(b) {
        Some(r) => r,
        None => stop(STOP_DIVIDE),
    }
}

/// Up to N values written in order (`push`) and read as the slice written so far: a local array that, unlike
/// `[x; N]`, isn't filled first (a call's per-row state where N is the largest call's row count).
pub struct Rows<T: Copy, const N: usize> {
    len: usize,
    buf: [core::mem::MaybeUninit<T>; N],
}

impl<T: Copy, const N: usize> Rows<T, N> {
    #[inline(always)]
    pub fn new() -> Self {
        Rows { len: 0, buf: [const { core::mem::MaybeUninit::uninit() }; N] }
    }

    #[inline(always)]
    pub fn push(&mut self, value: T) {
        match self.buf.get_mut(self.len) {
            Some(slot) => *slot = core::mem::MaybeUninit::new(value),
            None => stop(STOP_INDEX),
        }
        self.len += 1;
    }

    /// Pushes f(0), .., f(n - 1). (In place: a Rows returned by value is a copy of the whole buffer.)
    #[inline(always)]
    pub fn fill(&mut self, n: u32, mut f: impl FnMut(u32) -> T) {
        for i in 0..n {
            self.push(f(i));
        }
    }
}

impl<T: Copy, const N: usize> core::ops::Deref for Rows<T, N> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &[T] {
        // SAFETY: the first len elements were written by push.
        unsafe { core::slice::from_raw_parts(self.buf.as_ptr().cast::<T>(), self.len) }
    }
}

impl<T: Copy, const N: usize> core::ops::DerefMut for Rows<T, N> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as deref.
        unsafe { core::slice::from_raw_parts_mut(self.buf.as_mut_ptr().cast::<T>(), self.len) }
    }
}

impl<'a, T: Copy, const N: usize> IntoIterator for &'a Rows<T, N> {
    type Item = &'a T;
    type IntoIter = core::slice::Iter<'a, T>;
    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

// Waits on counter words in this tile's L1 that one poster (another tile, or another chip's courier) writes through
// the NoC. `wait_reached` is the usual one: the count reaches `target` or is already past it, so the poster may run
// ahead. `wait_equal` is for a word whose poster can't move it past `value` before the wait sees it.
#[inline(always)]
pub fn wait_reached(addr: u32, target: u32) {
    while (rd32(addr).wrapping_sub(target) as i32) < 0 {
        fence();
    }
}

#[inline(always)]
pub fn wait_equal(addr: u32, value: u32) {
    while rd32(addr) != value {
        fence();
    }
}

// Scalar float helpers. BRISC has no fdiv.s or fsqrt.s and ignores a static rounding mode, so these are the only
// ways to divide, take square roots or round. Rust never fuses a multiply and an add on its own, so each multiply-add
// these results are rounded once in is written as the instruction (`fma`, `fnmsub`).
/// a * b + c, rounded once (fmadd.s; on BH neither fused nor unfused: ttsim models the hardware's rounding).
#[inline(always)]
pub fn fma(a: f32, b: f32, c: f32) -> f32 {
    let r: f32;
    // SAFETY: a register-only instruction.
    unsafe {
        asm!("fmadd.s {r}, {a}, {b}, {c}", r = lateout(freg) r, a = in(freg) a, b = in(freg) b, c = in(freg) c,
                  options(pure, nomem, nostack))
    }
    r
}

/// c - a * b (fnmsub.s).
#[inline(always)]
pub fn fnmsub(a: f32, b: f32, c: f32) -> f32 {
    let r: f32;
    // SAFETY: as fma.
    unsafe {
        asm!("fnmsub.s {r}, {a}, {b}, {c}", r = lateout(freg) r, a = in(freg) a, b = in(freg) b, c = in(freg) c,
                  options(pure, nomem, nostack))
    }
    r
}

/// Round to the nearest integer, ties to even (BH's fcvt rounds RNE whatever the instruction says; `dyn` says so).
#[inline(always)]
pub fn to_i32_rtne(x: f32) -> i32 {
    let r: i32;
    // SAFETY: as fma.
    unsafe { asm!("fcvt.w.s {r}, {x}, dyn", r = lateout(reg) r, x = in(freg) x, options(pure, nomem, nostack)) }
    r
}

#[inline(always)]
pub fn bf16_to_f32(value: u16) -> f32 {
    f32::from_bits((value as u32) << 16)
}

/// e^x for x <= 0 (x > 0 is taken as 0): a degree-5 polynomial on the remainder after powers of two.
#[allow(clippy::excessive_precision)] // the literals as written, digit for digit
#[inline(always)]
pub fn exp_approx(x: f32) -> f32 {
    const INV_LN2: f32 = 1.4426950408889634;
    const LN2: f32 = 0.6931471805599453;
    if x <= -20.0 {
        return 0.0;
    }
    let x = if x >= 0.0 { 0.0 } else { x };
    let n = to_i32_rtne(x * INV_LN2);
    let r = fnmsub(n as f32, LN2, x);
    let r2 = r * r;
    let r3 = r2 * r;
    let r4 = r2 * r2;
    let r5 = r4 * r;
    if n < -126 {
        return 0.0;
    }
    let scale = f32::from_bits(((n + 127) as u32) << 23);
    let p = fma(r2, 0.5, 1.0 + r);
    let p = fma(r3, 0.1666666716, p);
    let p = fma(r4, 0.0416666679, p);
    scale * fma(r5, 0.0083333338, p)
}

/// 1/x: a bit-trick seed and three Newton steps.
#[inline(always)]
pub fn recip_approx(x: f32) -> f32 {
    let mut y = f32::from_bits(0x7EF3_11C3u32.wrapping_sub(x.to_bits()));
    for _ in 0..3 {
        y *= fnmsub(x, y, 2.0);
    }
    y
}

/// 1/sqrt(x): a bit-trick seed and three Newton steps.
#[inline(always)]
pub fn rsqrt_approx(x: f32) -> f32 {
    let mut y = f32::from_bits(0x5F37_59DFu32.wrapping_sub(x.to_bits() >> 1));
    for _ in 0..3 {
        let half_x = -0.5 * x;
        y *= fma(half_x, y * y, 1.5);
    }
    y
}
