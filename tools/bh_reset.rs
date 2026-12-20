// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! bh-reset: a health check of a set of Blackhole chips and a reset of their Tensix tiles, with an ASIC reset only if
//! asked (docs/tools.md).
//!
//!   bh-reset [check] [--device N[,N...]]                     read-only health check
//!   bh-reset healthy [--device N[,N...]]                     the check, then the BRISC liveness probe
//!   bh-reset reset [--device N[,N...]] [--dram-bytes N]      healthy, the light reset, healthy again
//!   bh-reset asic [--device N[,N...]] [--dram-bytes N]       an ASIC reset, then reset
//!
//! Exit 0: healthy; 2: not, the last line says why (after `reset`: the chips need `bh-reset asic`); 3: a chip's PCIe
//! path did not answer; 1: an error (bad arguments, no device, a failed ioctl).

use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io::ErrorKind;
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::time::Instant;

// Tile addresses
const SOFT_RESET_0: u64 = 0xFFB121B0;
const ALL_RISC: u32 = 0x47800; // BRISC 11, TRISC0-2 12-14, NCRISC 18
const BRISC: u32 = 0x800;
const NIU0: u64 = 0xFFB20000;
const NIU1: u64 = 0xFFB30000;
const NODE_ID: u64 = 0x44;
const CMD_CTRL: u64 = 0x40; // command buffer b at + 0x800 * b
const REQS_OUTSTANDING_ID: u64 = 0x240; // 16 per-transaction-ID counters
const NIU_CFG_0: u64 = 0x100;
const TILE_CLK_OFF: u32 = 1 << 12;
const AXI_SUBORDINATE: u32 = 1 << 15; // DRAM NIU_CFG_0: NOC2AXI, the cold-boot mode
const NOC_TRANSLATE: u32 = 1 << 14; // NIU_CFG_0: the coordinates this NIU sends are translated
const ETH_STATUS: u64 = 0x7CC00; // base firmware status: word 1 port status (1 = up), 2 training status, 4-5 stage
const ETH_HEARTBEAT: u64 = 0x7CC70; // 16 bytes the base firmware keeps changing
const WALL_CLOCK: u32 = 0xFFB121F0;
const HANG: u32 = 0xFFFFFFFF;
const ARC_L1: usize = 0x10; // L1 [0x10, 0x20) belongs to the ARC firmware on every Tensix: never written
const ARC_L1_END: usize = 0x20;

// The ARC: its registers over the NOC, or through BAR0 when the PCIe tile is at x = 11
const ARC_X: u32 = 8;
const ARC_Y: u32 = 0;
const ARC_NOC: u32 = 0x80000000;
const ARC_BAR0: u32 = 0x1FF00000;
const TENSIX_RISC_RESET: u32 = 0x30040; // 8 banks: the RISC reset input of every Tensix (0 holds)
const SCRATCH_RAM_2: u32 = 0x30408; // boot status: 5 once the firmware is up
const SCRATCH_RAM_12: u32 = 0x30430; // telemetry values
const SCRATCH_RAM_13: u32 = 0x30434; // telemetry table: count at + 4, entries (tag | value index << 16) from + 8
const MSG_REINIT_TENSIX: u32 = 0x20;
const MSG_FORCE_AICLK: u32 = 0x33;
const MSG_GET_AICLK: u32 = 0x34; // the read-only round trip: data 1 MHz, 2 mode (19.4.1 answers NOP with an error)
const MSG_TOGGLE_TENSIX_RESET: u32 = 0xAF;
const TAG_TIMER_HEARTBEAT: u32 = 32; // bumped every 100 ms by the firmware's telemetry timer
const TAG_ENABLED_GDDR: u32 = 36;
const TAG_GDDR_STATUS: u32 = 22; // 2 bits a channel: 0b01 trained
const TAG_MRISC_PORT: u32 = 72; // the GDDR MRISC NOC2AXI port assignment, present once the firmware relocates it
const DRAM_MRISC_PORTS_PRE: i64 = 2;

// BAR0
const PCIE_NODE_ID_BAR: u32 = 0x1FD04044; // the PCIe tile's NIU NODE_ID, all ones when the PCIe path is dead
const PCIE_NIU_CFG_BAR: u32 = 0x1FD04100;

const T6_X: [u32; 14] = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16];
const ETH_X: [u32; 14] = [1, 16, 2, 15, 3, 14, 4, 13, 5, 12, 6, 11, 7, 10]; // row 1, in port order
// DRAM channel c's three endpoints (physical NOC 0 coordinates) and the one tt-metal uses for NOC 0 (the MRISC port
// before its relocation): x 0 for channels 0-3, 9 for 4-7
const DRAM_EP_Y: [[u32; 3]; 8] =
    [[0, 1, 11], [2, 10, 3], [9, 4, 8], [5, 7, 6], [0, 1, 11], [2, 10, 3], [9, 4, 8], [5, 7, 6]];
const DRAM_NOC0_EP: [usize; 8] = [2, 0, 0, 0, 2, 2, 2, 2];
const DRAM_CHANNEL_BYTES: u64 = 0xFF000000; // the top 16 MiB below 4 GiB is the NIU's register window

fn fatal(msg: &str) -> ! {
    println!("ERROR: {msg}");
    std::process::exit(1);
}

// Device access: the KMD's TLB windows, with the ioctls of the driver's Apache-2.0 ioctl.h (tt-umd's
// tt-kmd-lib/src/ioctl.h)
const IOCTL_GET_DEVICE_INFO: u64 = 0xFA00;
const IOCTL_QUERY_MAPPINGS: u64 = 0xFA02;
const IOCTL_RESET_DEVICE: u64 = 0xFA06;
const RESET_ASIC: u32 = 4;
const RESET_POST: u32 = 6;
const IOCTL_ALLOCATE_TLB: u64 = 0xFA0B;
const IOCTL_CONFIGURE_TLB: u64 = 0xFA0D;
const IOCTL_SET_POWER_STATE: u64 = 0xFA0F;
const IOCTL_SMC_MSG: u64 = 0xFA11;
const SMC_POST: u32 = 1;
const SMC_POLL: u32 = 2;
const MAPPING_RESOURCE0_UC: u32 = 1;
const BAR0_SIZE: usize = 0x20000000;
const TLB_2M: u64 = 1 << 21;

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct KmdMapping {
    mapping_id: u32,
    reserved: u32,
    mapping_base: u64,
    mapping_size: u64,
}

#[repr(C)]
#[derive(Default)]
struct QueryMappings {
    output_mapping_count: u32,
    reserved: u32,
    mappings: [KmdMapping; 8],
}

#[repr(C)]
#[derive(Default)]
struct AllocateTlb {
    size: u64,
    reserved: u64,
    id: u32,
    reserved0: u32,
    mmap_offset_uc: u64,
    mmap_offset_wc: u64,
    reserved1: u64,
}

#[repr(C)]
#[derive(Default)]
struct ConfigureTlb {
    id: u32,
    pad: u32,
    addr: u64,
    x_end: u16,
    y_end: u16,
    x_start: u16,
    y_start: u16,
    noc: u8,
    mcast: u8,
    ordering: u8,
    linked: u8,
    static_vc: u8,
    reserved0: [u8; 3],
    reserved1: [u32; 2],
    out_reserved: u64,
}

#[repr(C)]
#[derive(Default)]
struct DeviceInfo {
    output_size_bytes_in: u32,
    output_size_bytes: u32,
    vendor_id: u16,
    device_id: u16,
    subsystem_vendor_id: u16,
    subsystem_id: u16,
    bus_dev_fn: u16,
    max_dma_buf_size_log2: u16,
    pci_domain: u16,
    reserved: u16,
}

#[repr(C)]
#[derive(Default)]
struct ResetDevice {
    output_size_bytes_in: u32,
    flags: u32,
    output_size_bytes: u32,
    result: u32,
}

#[repr(C)]
#[derive(Default)]
struct PowerState {
    argsz: u32,
    flags: u32,
    reserved0: u8,
    validity: u8,
    power_flags: u16,
    power_settings: [u16; 14],
}

#[repr(C)]
#[derive(Default)]
struct SmcMsg {
    argsz: u32,
    flags: u32,
    queue_index: u32,
    reserved0: u32,
    message: [u32; 8],
}

const _: () = assert!(
    size_of::<QueryMappings>() == 8 + (24 * 8) && size_of::<AllocateTlb>() == 48 && size_of::<ConfigureTlb>() == 48
);
const _: () = assert!(size_of::<DeviceInfo>() == 24 && size_of::<ResetDevice>() == 16 && size_of::<SmcMsg>() == 48);
const _: () = assert!(size_of::<PowerState>() == 40);

unsafe extern "C" {
    fn ioctl(fd: i32, request: u64, ...) -> i32;
    fn mmap(addr: *mut c_void, length: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> i32;
    fn getrandom(buf: *mut c_void, length: usize, flags: u32) -> isize;
}

/// The driver's ioctl `request` on `file` with `arg`.
fn kmd<T>(file: &File, request: u64, arg: &mut T, what: &str) -> Result<(), String> {
    match ioctl_errno(file, request, arg) {
        0 => Ok(()),
        _ => Err(format!("{what} failed")),
    }
}

/// The driver's ioctl `request` on `file` with `arg`: 0, or the errno it failed with.
fn ioctl_errno<T>(file: &File, request: u64, arg: &mut T) -> i32 {
    // SAFETY: `arg` is the structure `request` takes, live for the call.
    match unsafe { ioctl(file.as_raw_fd(), request, arg as *mut T as *mut c_void) } {
        0 => 0,
        _ => std::io::Error::last_os_error().raw_os_error().unwrap_or(-1),
    }
}

/// A shared mapping of the driver's file, unmapped on drop.
struct Mapping {
    p: *mut u8,
    len: usize,
}

impl Mapping {
    fn new(file: &File, len: usize, offset: u64, what: &str) -> Result<Mapping, String> {
        const PROT_READ_WRITE: i32 = 3;
        const MAP_SHARED: i32 = 1;
        // SAFETY: a new mapping the kernel places; nothing else refers to its range.
        let p =
            unsafe { mmap(core::ptr::null_mut(), len, PROT_READ_WRITE, MAP_SHARED, file.as_raw_fd(), offset as i64) };
        if p as isize == -1 {
            return Err(format!("could not map {what}"));
        }
        Ok(Mapping { p: p as *mut u8, len })
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: this process's mapping, not used again.
        unsafe { munmap(self.p as *mut c_void, self.len) };
    }
}

struct Window {
    id: u32,
    map: Mapping,
    key: u64, // the (x, y, 2 MB base) it maps
}

/// A chip open through /dev/tenstorrent/N: BAR0 and two TLB windows, 0 uncached with strict ordering (registers,
/// reads), 1 write-combined and relaxed (bulk writes). Dropping it unmaps and closes, so the KMD frees the windows.
struct Device {
    win: [Option<Window>; 2],
    bar0: Mapping,
    file: File,
}

/// `path`, read-write and exclusive: refused if any other process has it open. Appending, so the driver starts this
/// file's power request at nothing (`power_up` makes it).
fn claim(path: &str) -> Result<File, String> {
    const O_EXCL: i32 = 0o200;
    const O_NONBLOCK: i32 = 0o4000;
    let open = |flags| OpenOptions::new().read(true).write(true).append(true).custom_flags(flags).open(path);
    // EAGAIN or EBUSY: another process has the device.
    let busy = |e: &std::io::Error| matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::ResourceBusy);
    let file = open(O_EXCL | O_NONBLOCK).map_err(|e| {
        if busy(&e) {
            format!("{path} is busy; stop the other device user and retry")
        } else {
            format!("cannot open {path}: {e}")
        }
    })?;
    // Older drivers ignore O_EXCL. A second, ordinary nonblocking open must be refused.
    match open(O_NONBLOCK) {
        Ok(_) => return Err("KMD does not enforce exclusive device ownership; update the driver".into()),
        Err(e) if !busy(&e) => return Err(format!("cannot verify exclusive ownership of {path}: {e}")),
        Err(_) => {}
    }
    Ok(file)
}

/// The chip `file` holds, `path`, with BAR0 mapped.
fn open(file: File, path: &str) -> Result<Device, String> {
    let mut maps = QueryMappings { output_mapping_count: 8, ..Default::default() };
    kmd(&file, IOCTL_QUERY_MAPPINGS, &mut maps, "QUERY_MAPPINGS")?;
    let bar0 = maps.mappings.iter().rev().find(|m| m.mapping_id == MAPPING_RESOURCE0_UC);
    let bar0 = bar0.ok_or(format!("{path}: no BAR0 UC mapping"))?;
    let bar0 = Mapping::new(&file, BAR0_SIZE, bar0.mapping_base, "BAR0")?;
    Ok(Device { win: [None, None], bar0, file })
}

/// `file`'s power request for its chip, tt-lab's: the maximum AI clock, the GDDR PHYs awake and the Tensix tiles
/// enabled; not the L2CPU.
fn power_up(file: &File) -> Result<(), String> {
    const FULL: u16 = 0x7;
    let mut power = PowerState { argsz: 40, validity: 4, power_flags: FULL, ..Default::default() };
    match ioctl_errno(file, IOCTL_SET_POWER_STATE, &mut power) {
        0 => Ok(()),
        e => Err(format!("SET_POWER_STATE: errno {e}")),
    }
}

/// The PCI address of the device `file` holds, as sysfs names it.
fn pci_address(file: &File) -> Result<String, String> {
    let mut info = DeviceInfo { output_size_bytes_in: 20, ..Default::default() };
    kmd(file, IOCTL_GET_DEVICE_INFO, &mut info, "GET_DEVICE_INFO")?;
    let (domain, bdf) = (info.pci_domain, info.bus_dev_fn);
    Ok(format!("{domain:04x}:{:02x}:{:02x}.{:x}", bdf >> 8, (bdf >> 3) & 0x1F, bdf & 7))
}

/// RESET_DEVICE with `flags` on `file`, the chip `path`.
fn kmd_reset(file: &File, path: &str, flags: u32) -> Result<(), String> {
    let mut r = ResetDevice { output_size_bytes_in: 8, flags, ..Default::default() };
    kmd(file, IOCTL_RESET_DEVICE, &mut r, &format!("{path}: RESET_DEVICE {flags}"))?;
    match r.result {
        0 => Ok(()),
        e => Err(format!("{path}: RESET_DEVICE {flags} returned {e}")),
    }
}

/// The /dev/tenstorrent node of the device at PCI address `pci` once it is back on the bus after an ASIC reset: its
/// reset marker (bit 6 of the config-space command register) clear and a node bound to it.
fn back_on_bus(pci: &str) -> Option<u32> {
    let dir = format!("/sys/bus/pci/devices/{pci}");
    let config = std::fs::read(format!("{dir}/config")).ok()?;
    if config.len() < 5 || config[4] & 0x40 != 0 {
        return None;
    }
    let nodes = std::fs::read_dir(format!("{dir}/tenstorrent")).ok()?.flatten();
    let n = nodes.filter_map(|e| e.file_name().to_str()?.strip_prefix("tenstorrent!")?.parse().ok()).next()?;
    std::fs::metadata(format!("/dev/tenstorrent/{n}")).is_ok().then_some(n)
}

impl Device {
    /// An ARC message through the driver, which owns the ARC's message queue (tt-kmd 2.11.0 and later): the
    /// response, polled for up to 2 s; its status (word 0) is the caller's to check.
    fn smc_msg(&mut self, message: [u32; 8]) -> Result<[u32; 8], String> {
        const EAGAIN: i32 = 11;
        const ENOTTY: i32 = 25;
        const EOPNOTSUPP: i32 = 95;
        let mut m = SmcMsg { argsz: 48, flags: SMC_POST, message, ..Default::default() };
        match ioctl_errno(&self.file, IOCTL_SMC_MSG, &mut m) {
            0 => {}
            ENOTTY => fatal("ARC messages need tt-kmd 2.11.0 or later (SMC_MSG)"),
            EOPNOTSUPP => fatal("the firmware publishes no ARC message queue"),
            e => return Err(format!("SMC_MSG post: errno {e}")),
        }
        let t0 = now();
        m.flags = SMC_POLL;
        loop {
            match ioctl_errno(&self.file, IOCTL_SMC_MSG, &mut m) {
                0 => return Ok(m.message),
                EAGAIN if now() - t0 < 2.0 => {}
                e => return Err(format!("SMC_MSG poll: errno {e}")),
            }
        }
    }

    /// The window onto (x, y, addr): unicast on NOC 0. A failed ioctl or mapping here is fatal.
    fn window(&mut self, wc: bool, x: u32, y: u32, addr: u64) -> *mut u8 {
        let slot = &mut self.win[wc as usize];
        if slot.is_none() {
            let mut a = AllocateTlb { size: TLB_2M, ..Default::default() };
            kmd(&self.file, IOCTL_ALLOCATE_TLB, &mut a, "ALLOCATE_TLB").unwrap_or_else(|e| fatal(&e));
            let offset = if wc { a.mmap_offset_wc } else { a.mmap_offset_uc };
            let map = Mapping::new(&self.file, TLB_2M as usize, offset, "a TLB window").unwrap_or_else(|e| fatal(&e));
            *slot = Some(Window { id: a.id, map, key: !0 });
        }
        let w = slot.as_mut().unwrap();
        let base = addr & !(TLB_2M - 1);
        let key = ((x as u64) << 58) | ((y as u64) << 52) | base;
        if w.key != key {
            let ordering = !wc as u8; // strict for registers, relaxed for bulk writes
            let mut t =
                ConfigureTlb { id: w.id, addr: base, x_end: x as u16, y_end: y as u16, ordering, ..Default::default() };
            kmd(&self.file, IOCTL_CONFIGURE_TLB, &mut t, "CONFIGURE_TLB").unwrap_or_else(|e| fatal(&e));
            w.key = key;
        }
        // SAFETY: addr - base is within the 2 MB window.
        unsafe { w.map.p.add((addr - base) as usize) }
    }

    fn rd32(&mut self, x: u32, y: u32, addr: u64) -> u32 {
        // SAFETY: an aligned word of a live TLB window.
        unsafe { (self.window(false, x, y, addr) as *const u32).read_volatile() }
    }

    fn wr32(&mut self, x: u32, y: u32, addr: u64, v: u32) {
        // SAFETY: as rd32.
        unsafe { (self.window(false, x, y, addr) as *mut u32).write_volatile(v) }
    }

    /// Bulk write through the write-combined window (Chip::write then flushes it).
    fn write_bytes(&mut self, x: u32, y: u32, mut addr: u64, mut p: &[u8]) {
        while !p.is_empty() {
            let w = self.window(true, x, y, addr);
            let k = p.len().min((TLB_2M - (addr & (TLB_2M - 1))) as usize);
            // SAFETY: k bytes from addr stay within the window.
            unsafe { core::ptr::copy_nonoverlapping(p.as_ptr(), w, k) };
            p = &p[k..];
            addr += k as u64;
        }
    }

    fn read(&mut self, x: u32, y: u32, addr: u64, p: &mut [u8]) {
        for (i, chunk) in p.chunks_mut(4).enumerate() {
            let v = self.rd32(x, y, addr + 4 * i as u64).to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
    }

    fn bar_rd32(&mut self, off: u32) -> u32 {
        // SAFETY: an aligned word of the mapped BAR0.
        unsafe { (self.bar0.p.add(off as usize) as *const u32).read_volatile() }
    }

    fn bar_wr32(&mut self, off: u32, v: u32) {
        // SAFETY: as bar_rd32.
        unsafe { (self.bar0.p.add(off as usize) as *mut u32).write_volatile(v) }
    }
}

/// Every /dev/tenstorrent/N, in order.
fn devices() -> Vec<u32> {
    let entries = std::fs::read_dir("/dev/tenstorrent").into_iter().flatten().flatten();
    let mut ns: Vec<u32> = entries.filter_map(|e| e.file_name().to_str()?.parse().ok()).collect();
    ns.sort();
    ns
}

static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

fn now() -> f64 {
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

fn nonce() -> u32 {
    let mut v = 0u32;
    // SAFETY: four writable bytes.
    if unsafe { getrandom(&mut v as *mut u32 as *mut c_void, 4, 0) } != 4 {
        fatal("getrandom failed");
    }
    v
}

fn bytes(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn word(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap())
}

/// A problem found: printed at once, and the reason if it is the first.
fn problem(msg: String) -> String {
    println!("NOT CLEAN: {msg}");
    msg
}

/// The problems a step finds, each printed as found; the first is the step's error.
#[derive(Default)]
struct Problems(Option<String>);

impl Problems {
    fn add(&mut self, msg: String) {
        let msg = problem(msg);
        self.0.get_or_insert(msg);
    }

    fn result(self) -> Result<(), String> {
        self.0.map_or(Ok(()), Err)
    }
}

/// An open chip and the Tensix tiles with their clock on, (x, y) in NOC 0 coordinates.
struct Chip {
    n: u32,
    dev: Device,
    pcie_x: u32,
    tiles: Vec<(u32, u32)>,
}

/// Every chip `ns` names, claimed and open.
fn open_all(ns: &[u32]) -> Result<Vec<Chip>, String> {
    ns.iter()
        .map(|&n| {
            let path = format!("/dev/tenstorrent/{n}");
            Ok(Chip { n, dev: open(claim(&path)?, &path)?, pcie_x: 0, tiles: Vec::new() })
        })
        .collect()
}

impl Chip {
    /// Bulk write, then a strict read through the same tile, which flushes the posted writes ahead of it.
    fn write(&mut self, x: u32, y: u32, addr: u64, p: &[u8]) {
        self.dev.write_bytes(x, y, addr, p);
        self.dev.rd32(x, y, NIU0 + NODE_ID);
    }

    fn zero(&mut self, x: u32, y: u32, addr: u64, n: usize) -> bool {
        let mut b = [0u8; 64];
        self.dev.read(x, y, addr, &mut b[..n]);
        b[..n].iter().all(|&v| v == 0)
    }

    fn arc_reg_rd32(&mut self, off: u32) -> u32 {
        if self.pcie_x == 11 {
            return self.dev.bar_rd32(ARC_BAR0 + off);
        }
        self.dev.rd32(ARC_X, ARC_Y, (ARC_NOC + off) as u64)
    }

    fn arc_reg_wr32(&mut self, off: u32, v: u32) {
        if self.pcie_x == 11 {
            self.dev.bar_wr32(ARC_BAR0 + off, v);
        } else {
            self.dev.wr32(ARC_X, ARC_Y, (ARC_NOC + off) as u64, v);
        }
    }

    fn arc_rd32(&mut self, addr: u32) -> u32 {
        self.dev.rd32(ARC_X, ARC_Y, addr as u64)
    }

    /// An ARC message: the response, or why not if the ARC doesn't answer within 2 s or answers with an error status.
    fn arc_msg(&mut self, code: u32, a0: u32, a1: u32) -> Result<[u32; 8], String> {
        let resp = self.dev.smc_msg([code, a0, a1, 0, 0, 0, 0, 0]);
        let resp = resp.map_err(|why| format!("chip {}: ARC message 0x{code:x}: {why}", self.n))?;
        if (resp[0] & 0xFF) >= 240 {
            return Err(format!("chip {}: ARC message 0x{code:x}: status 0x{:x}", self.n, resp[0] & 0xFF));
        }
        Ok(resp)
    }

    /// Two telemetry values from one read of the table (the last entry for a tag wins); -1 if the table lacks the tag.
    fn telemetry(&mut self, tag0: u32, tag1: u32) -> (i64, i64) {
        let table = self.arc_reg_rd32(SCRATCH_RAM_13);
        let values = self.arc_reg_rd32(SCRATCH_RAM_12);
        let n = self.arc_rd32(table.wrapping_add(4));
        let (mut v0, mut v1) = (-1, -1);
        for i in 0..n.min(256) {
            let e = self.arc_rd32(table.wrapping_add(8 + (4 * i)));
            let value = self.arc_rd32(values.wrapping_add(4 * (e >> 16))) as i64;
            if (e & 0xFFFF) == tag0 {
                v0 = value;
            } else if (e & 0xFFFF) == tag1 {
                v1 = value;
            }
        }
        (v0, v1)
    }

    /// After an ASIC reset: polled for up to 60 s until the ARC firmware reports it has booted, has published its
    /// telemetry, every enabled GDDR channel is trained and the heartbeat has restarted from below `hb0` (the one read
    /// before the reset, when that was at least 20: 2 s of uptime). Prints how long it took.
    fn firmware_ready(&mut self, hb0: i64) -> Result<(), String> {
        let t0 = now();
        loop {
            let node = self.dev.bar_rd32(PCIE_NODE_ID_BAR);
            let mut state = "PCIe path does not answer".to_string();
            if node != HANG {
                self.pcie_x = node & 0x3F;
                let boot = self.arc_reg_rd32(SCRATCH_RAM_2);
                state = format!("boot status 0x{boot:x}");
                if boot & 7 == 5 && self.arc_reg_rd32(SCRATCH_RAM_13) != 0 {
                    let (en, gddr) = self.telemetry(TAG_ENABLED_GDDR, TAG_GDDR_STATUS);
                    let hb = self.telemetry(TAG_TIMER_HEARTBEAT, !0).0;
                    let trained = (0..8).filter(|ch| en >> ch & 1 != 0).all(|ch| gddr >> (2 * ch) & 3 == 1);
                    if hb >= 0 && (hb0 < 20 || hb < hb0) && en >= 0 && trained {
                        let ms = (now() - t0) * 1e3;
                        println!("chip {}: firmware ready in {ms:.1} ms, heartbeat {hb0} -> {hb}", self.n);
                        return Ok(());
                    }
                    state = format!("heartbeat {hb} (before the reset {hb0}), GDDR enabled 0x{en:x} status 0x{gddr:x}");
                }
            }
            if now() - t0 > 60.0 {
                return Err(format!("chip {}: firmware not ready 60 s after the ASIC reset: {state}", self.n));
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Every Tensix with its clock on; else 3 if the PCIe path is dead, 2 if a Tensix NIU didn't answer.
    fn discover(&mut self) -> Result<(), (i32, String)> {
        let node = self.dev.bar_rd32(PCIE_NODE_ID_BAR);
        if node == HANG {
            return Err((3, format!("chip {}: PCIe path does not answer", self.n)));
        }
        self.pcie_x = node & 0x3F;
        self.tiles.clear();
        for x in T6_X {
            for y in 2..=11 {
                let cfg = self.dev.rd32(x, y, NIU0 + NIU_CFG_0);
                if cfg == HANG {
                    return Err((2, format!("chip {}: NIU read at ({x},{y}) timed out", self.n)));
                }
                if cfg & TILE_CLK_OFF == 0 {
                    self.tiles.push((x, y));
                }
            }
        }
        Ok(())
    }

    /// Tile i's 16 per-ID NOC request counts on both NOCs, as they are: they move while a request is in flight; a
    /// count that holds still is a leftover, or a request stuck for good.
    fn counts(&mut self, i: usize) -> [[u32; 16]; 2] {
        let (x, y) = self.tiles[i];
        let mut out = [[0u32; 16]; 2];
        for (noc, ids) in out.iter_mut().enumerate() {
            for (id, o) in ids.iter_mut().enumerate() {
                *o = self.dev.rd32(x, y, niu(noc as u32) + REQS_OUTSTANDING_ID + (4 * id as u64));
            }
        }
        out
    }

    /// True if (x, y)'s NIU answers with its own coordinates (else it is reported and skipped).
    fn answers(&mut self, x: u32, y: u32) -> bool {
        let node = self.dev.rd32(x, y, NIU0 + NODE_ID);
        if (node & 0x3F) != x || ((node >> 6) & 0x3F) != y {
            println!("({x},{y}) answers as node_id=0x{node:x}: skipped");
            return false;
        }
        true
    }

    /// The read-only check: every Tensix has its RISCs held, no NOC request in flight and no command buffer busy;
    /// with `eth_dram`, every Ethernet port that reports up has a moving base firmware heartbeat, and each DRAM tile's
    /// NIU mode is reported. A RISC register of a tile whose clock is off is never read (that read times out and
    /// blocks the NOC).
    fn check(&mut self, eth_dram: bool) -> Result<(), String> {
        let mut p = Problems::default();
        let before: Vec<[[u32; 16]; 2]> = (0..self.tiles.len()).map(|i| self.counts(i)).collect();
        for i in 0..self.tiles.len() {
            let (x, y) = self.tiles[i];
            let sr = self.dev.rd32(x, y, SOFT_RESET_0);
            if sr & ALL_RISC != ALL_RISC {
                p.add(format!("chip {} ({x},{y}) RISCs running: SOFT_RESET_0=0x{sr:x}", self.n));
            }
            let after = self.counts(i);
            for noc in 0..2 {
                // The two reads are a chip sweep apart (a few ms); a request's round trip is microseconds.
                let (was, is) = (before[i][noc as usize], after[noc as usize]);
                if let Some(id) = (0..16).find(|&id| is[id] != was[id]) {
                    let (n, was, is) = (self.n, was[id], is[id]);
                    p.add(format!("chip {n} ({x},{y}) NOC{noc} ID {id} count {was} -> {is}: requests in flight"));
                }
                for b in 0..4 {
                    let cmd = self.dev.rd32(x, y, niu(noc) + CMD_CTRL + (0x800 * b));
                    if cmd != 0 {
                        p.add(format!("chip {} ({x},{y}) NOC{noc} cmd buf {b} CMD_CTRL=0x{cmd:x}", self.n));
                    }
                }
            }
        }
        if !eth_dram {
            return p.result();
        }
        // Ethernet: every port whose NIU answers as itself and whose clock is on
        let mut eth = Vec::new();
        for x in ETH_X {
            if !self.answers(x, 1) || (self.dev.rd32(x, 1, NIU0 + NIU_CFG_0) & TILE_CLK_OFF) != 0 {
                continue;
            }
            let mut heartbeat = [0u8; 16];
            let mut status = [0u8; 32];
            self.dev.read(x, 1, ETH_HEARTBEAT, &mut heartbeat);
            self.dev.read(x, 1, ETH_STATUS, &mut status);
            eth.push((x, heartbeat, status));
        }
        // Each port's heartbeat polled until it moves, for up to 50 ms.
        let t0 = now();
        for (x, heartbeat0, status) in eth {
            let mut heartbeat = [0u8; 16];
            loop {
                self.dev.read(x, 1, ETH_HEARTBEAT, &mut heartbeat);
                if heartbeat != heartbeat0 || now() - t0 >= 0.05 {
                    break;
                }
            }
            let still = heartbeat == heartbeat0;
            let (port, train, stage) = (word(&status, 1), word(&status, 2), (word(&status, 4), word(&status, 5)));
            let moving = if still { "STILL" } else { "moving" };
            println!(
                "ETH ({x},1) port_status={port} train_status={train} stage=0x{:x}/0x{:x} heartbeat {moving}",
                stage.0, stage.1
            );
            if still && port == 1 {
                p.add(format!("chip {} ETH ({x},1) port up but base firmware heartbeat not moving", self.n));
            }
        }
        // DRAM tiles: report only
        for x in [0, 9] {
            for y in 0..12 {
                if self.answers(x, y) {
                    let cfg0 = self.dev.rd32(x, y, NIU0 + NIU_CFG_0);
                    let cfg1 = self.dev.rd32(x, y, NIU1 + NIU_CFG_0);
                    let mode = if cfg0 & cfg1 & AXI_SUBORDINATE != 0 { "" } else { "  (an NIU in stream mode)" };
                    println!("DRAM ({x},{y}) NIU_CFG_0=0x{cfg0:x}/0x{cfg1:x}{mode}");
                }
            }
        }
        p.result()
    }

    /// The liveness probe: per tile a program at L1 0 (BRISC's reset PC) stores a nonce at 0x20 and spins; BRISC
    /// alone released, the nonce polled for up to `timeout`, BRISC held again and the 20 bytes restored. Every RISC
    /// must be held at the start (a tile that isn't is reported and not probed); it makes no NOC request.
    fn liveness(&mut self, timeout: f64) -> Result<(), String> {
        struct Probe {
            sr: u32,
            prog: [u8; 16],
            mark: [u8; 4],
            alive: bool,
        }
        let nonce = nonce() | 1;
        let hi = (nonce.wrapping_add(0x800) >> 12) & 0xFFFFF;
        let prog = bytes(&[
            (hi << 12) | (5 << 7) | 0x37,
            ((nonce & 0xFFF) << 20) | (5 << 15) | (5 << 7) | 0x13, // lui/addi t0
            (1 << 25) | (5 << 20) | (2 << 12) | 0x23,              // sw t0, 0x20(x0)
            0x6F,                                                  // jal x0, 0
        ]);
        let stale = (!nonce).to_le_bytes();
        let mut p = Problems::default();
        let mut probes: Vec<Option<Probe>> = Vec::new();
        for &(x, y) in &self.tiles {
            let sr = self.dev.rd32(x, y, SOFT_RESET_0);
            if sr == HANG || sr & ALL_RISC != ALL_RISC {
                p.add(format!("chip {} ({x},{y}) not held at the start: SOFT_RESET_0=0x{sr:x}; not probed", self.n));
                probes.push(None);
                continue;
            }
            let mut t = Probe { sr, prog: [0; 16], mark: [0; 4], alive: false };
            self.dev.read(x, y, 0, &mut t.prog);
            self.dev.read(x, y, 0x20, &mut t.mark);
            probes.push(Some(t));
        }
        let tiles = self.tiles.clone();
        let t0 = now();
        for (&(x, y), t) in tiles.iter().zip(&probes) {
            if let Some(t) = t {
                self.write(x, y, 0x20, &stale);
                self.write(x, y, 0, &prog);
                self.dev.wr32(x, y, SOFT_RESET_0, t.sr & !BRISC);
            }
        }
        loop {
            let mut pending = 0;
            for (&(x, y), t) in tiles.iter().zip(probes.iter_mut()) {
                if let Some(t) = t.as_mut().filter(|t| !t.alive) {
                    let mut m = [0u8; 4];
                    self.dev.read(x, y, 0x20, &mut m);
                    t.alive = u32::from_le_bytes(m) == nonce;
                    pending += !t.alive as u32;
                }
            }
            if pending == 0 || now() - t0 > timeout {
                break;
            }
        }
        let wall = now() - t0;
        for (&(x, y), t) in tiles.iter().zip(&probes) {
            if let Some(t) = t {
                self.dev.wr32(x, y, SOFT_RESET_0, t.sr);
            }
        }
        for (&(x, y), t) in tiles.iter().zip(&probes) {
            if let Some(t) = t {
                self.write(x, y, 0, &t.prog);
                self.write(x, y, 0x20, &t.mark);
            }
        }
        for (&(x, y), t) in tiles.iter().zip(&probes) {
            let Some(t) = t else {
                continue;
            };
            let sr = self.dev.rd32(x, y, SOFT_RESET_0);
            let mut prog = [0u8; 16];
            let mut mark = [0u8; 4];
            self.dev.read(x, y, 0, &mut prog);
            self.dev.read(x, y, 0x20, &mut mark);
            if sr != t.sr || prog != t.prog || mark != t.mark {
                p.add(format!("chip {} ({x},{y}) not restored: SOFT_RESET_0 0x{sr:x} (was 0x{:x})", self.n, t.sr));
            }
            if !t.alive {
                p.add(format!("chip {} ({x},{y}) BRISC never stored the marker", self.n));
            }
        }
        println!("chip {}: BRISC liveness, release to last marker {:.2} ms", self.n, wall * 1e3);
        p.result()
    }
}

fn niu(noc: u32) -> u64 {
    if noc == 0 { NIU0 } else { NIU1 }
}

fn discover_all(chips: &mut [Chip]) -> Result<(), (i32, String)> {
    for c in chips.iter_mut() {
        let t0 = now();
        if let Err((r, why)) = c.discover() {
            println!("chip {}: {why}", c.n);
            return Err((r, why));
        }
        println!(
            "chip {}: PCIe tile x={}, {} Tensix tiles on ({:.2} ms)",
            c.n,
            c.pcie_x,
            c.tiles.len(),
            (now() - t0) * 1e3
        );
    }
    Ok(())
}

/// Wait up to 100 ms for every Tensix NIU of every chip to be quiet (its counts unchanged between reads); the number
/// of tiles still changing, 0 when quiet.
fn drain(chips: &mut [Chip]) -> u32 {
    let t0 = now();
    let mut prev: Vec<Vec<[[u32; 16]; 2]>> =
        chips.iter_mut().map(|c| (0..c.tiles.len()).map(|i| c.counts(i)).collect()).collect();
    loop {
        let mut busy = 0;
        for (c, p) in chips.iter_mut().zip(prev.iter_mut()) {
            for (i, last) in p.iter_mut().enumerate() {
                let counts = c.counts(i);
                busy += (counts != *last) as u32;
                *last = counts;
            }
        }
        if busy == 0 || now() - t0 > 0.1 {
            return busy;
        }
    }
}

fn hold_all_tiles(chips: &mut [Chip]) {
    for c in chips.iter_mut() {
        for &(x, y) in &c.tiles {
            c.dev.wr32(x, y, SOFT_RESET_0, ALL_RISC);
        }
    }
}

/// The check of every chip, with the liveness probe if `live`: the exit code (2 or 3) and why, if not healthy.
fn healthy(chips: &mut [Chip], live: bool) -> Result<(), (i32, String)> {
    discover_all(chips)?;
    if let Some(c) = chips.iter().find(|c| c.tiles.is_empty()) {
        return Err((2, format!("chip {}: no Tensix tile clocked", c.n)));
    }
    // The ARC bumps its heartbeat every 100 ms: each chip's is polled until it moves, for up to 0.25 s.
    let t0 = now();
    let hb0: Vec<i64> = chips.iter_mut().map(|c| c.telemetry(TAG_TIMER_HEARTBEAT, !0).0).collect();
    for (c, hb0) in chips.iter_mut().zip(hb0) {
        let mut hb1 = c.telemetry(TAG_TIMER_HEARTBEAT, !0).0;
        while hb0 >= 0 && hb1 == hb0 && now() - t0 < 0.25 {
            hb1 = c.telemetry(TAG_TIMER_HEARTBEAT, !0).0;
        }
        if hb0 < 0 || hb0 == hb1 {
            return Err((2, format!("chip {}: ARC heartbeat not moving ({hb0} -> {hb1})", c.n)));
        }
    }
    for c in chips.iter_mut() {
        c.check(true).map_err(|why| (2, why))?;
    }
    if live {
        for c in chips.iter_mut() {
            c.liveness(0.01).map_err(|why| (2, why))?;
        }
    }
    Ok(())
}

// The scrub blob: a BRISC program (RV32I, assembled here) loaded at L1 0 on every Tensix. The host writes the
// parameter block, clears the result block and releases BRISC; the program does each step its MODE asks for, writes
// STATUS last and spins.
//   Dst  (MODE bit 0): every Dst cell set to DST_VALUE: SFPENCC (lanes on), SFPLOADI of the value into LReg 0, 256
//        SFPSTOREs in MOD0_FMT_HI16 over Dst32b rows 0-511, even and odd columns, then STALLWAIT for the SFPU and
//        SETGPR 63 as the completion flag. Relies on the thread state the tile reset leaves (RWCs, offsets, lanes 0).
//   DRAM (MODE bit 1): [START, START + BYTES) of one DRAM channel zeroed through NOC 0 by non-posted writes of CHUNK
//        bytes from a zeroed L1 buffer at ZBUF, command buffer 0 set up once and only the destination address and
//        CMD_CTRL written per write; with DEPTH nonzero a write waits until fewer than DEPTH are unacknowledged; done
//        when the write-ack counter has advanced by the number issued. Unless EXPECT is !0, a 4-byte NOC 0 read of
//        the target's NODE_ID must name the expected physical endpoint (y << 6 | x), else STATUS = BAD_NODE and
//        nothing is written. TARGET = SELF writes to the tile's own L1 (the L1 zero).
// Parameters (words): MODE, DST_VALUE, TARGET (the NOC 0 coordinate y << 6 | x in the frame the tile's NIU sends),
// EXPECT, START, BYTES, CHUNK, ZBUF, WR_CTRL (more NOC_CTRL bits: static VC v is VC_STATIC | v << 13), DEPTH.
// Results (words): STATUS, then WALL_CLOCK at the start, after Dst, after the last write issued, after its last ack;
// writes issued; the NODE_ID read.
const PARAM: u64 = 0x1000;
const RESULT: u64 = 0x1100;
const NODE_SCRATCH: u32 = 0x1204; // 4 mod 16, as its NIU source (0x44)
const ZBUF: u32 = 0x10000;
const CHUNK: u32 = 16384;
const DONE: u32 = 0x900D;
const SELF: u32 = 0xFFFFFFFF;
const L1_BYTES: u32 = 0x180000;
const L1_ZBUF: u32 = 0x4000;
const L1_BLOB_END: u32 = 0x8000;
const MODE_DST: u32 = 1;
const MODE_DRAM: u32 = 2;
const WR_CTRL: u32 = (1 << 7) | (1 << 13); // static VC 1, tt-metal's unicast write VC
const DEPTH: u32 = 4;
const RESULT_WORDS: usize = 7;

const X0: u32 = 0;
const T0: u32 = 5;
const T1: u32 = 6;
const T2: u32 = 7;
const S0: u32 = 8;
const S1: u32 = 9;
const A0: u32 = 10;
const A1: u32 = 11;
const A2: u32 = 12;
const A3: u32 = 13;
const A4: u32 = 14;
const A5: u32 = 15;
const A6: u32 = 16;
const A7: u32 = 17;
const S2: u32 = 18;
const S3: u32 = 19;
const S4: u32 = 20;
const S5: u32 = 21;
const S6: u32 = 22;
const S7: u32 = 23;
const S8: u32 = 24;
const T3: u32 = 28;
const T4: u32 = 29;
const T5: u32 = 30;
const T6: u32 = 31;

fn enc_i(op: u32, f3: u32, rd: u32, rs1: u32, imm: i32) -> u32 {
    ((imm as u32 & 0xFFF) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op
}

fn enc_r(f7: u32, f3: u32, rd: u32, rs1: u32, rs2: u32) -> u32 {
    (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | 0x33
}

fn enc_s(rs1: u32, rs2: u32, imm: i32) -> u32 {
    let imm = imm as u32;
    (((imm >> 5) & 0x7F) << 25) | (rs2 << 20) | (rs1 << 15) | (2 << 12) | ((imm & 0x1F) << 7) | 0x23
}

fn enc_b(f3: u32, rs1: u32, rs2: u32, off: i32) -> u32 {
    let o = off as u32 & 0x1FFF;
    (((o >> 12) & 1) << 31)
        | (((o >> 5) & 0x3F) << 25)
        | (rs2 << 20)
        | (rs1 << 15)
        | (f3 << 12)
        | (((o >> 1) & 0xF) << 8)
        | (((o >> 11) & 1) << 7)
        | 0x63
}

fn enc_jal(off: i32) -> u32 {
    let o = off as u32 & 0x1FFFFF;
    (((o >> 20) & 1) << 31) | (((o >> 1) & 0x3FF) << 21) | (((o >> 11) & 1) << 20) | (((o >> 12) & 0xFF) << 12) | 0x6F
}

// Branch kinds: beq 0, bne 1, bgeu 7; jal is kind 8
const BEQ: u32 = 0;
const BNE: u32 = 1;
const BGEU: u32 = 7;
const JAL: u32 = 8;

/// A two-pass assembler: branches and jumps name labels, resolved at the end. The code goes at L1 0x20.
#[derive(Default)]
struct Asm {
    w: Vec<u32>,
    label: [u32; 32],
    fix: Vec<(usize, u32, usize)>, // (word, kind, label)
}

impl Asm {
    fn w(&mut self, v: u32) {
        self.w.push(v);
    }

    fn li(&mut self, rd: u32, v: u32) {
        let mut lo = (v & 0xFFF) as i32;
        if lo & 0x800 != 0 {
            lo -= 0x1000;
        }
        let hi = (v.wrapping_sub(lo as u32) >> 12) & 0xFFFFF;
        if hi != 0 {
            self.w((hi << 12) | (rd << 7) | 0x37);
            if lo != 0 {
                self.w(enc_i(0x13, 0, rd, rd, lo));
            }
        } else {
            self.w(enc_i(0x13, 0, rd, X0, lo));
        }
    }

    fn lw(&mut self, rd: u32, rs: u32, imm: i32) {
        self.w(enc_i(0x03, 2, rd, rs, imm));
    }

    fn sw(&mut self, rs2: u32, rs1: u32, imm: i32) {
        self.w(enc_s(rs1, rs2, imm));
    }

    fn addi(&mut self, rd: u32, rs: u32, imm: i32) {
        self.w(enc_i(0x13, 0, rd, rs, imm));
    }

    fn andi(&mut self, rd: u32, rs: u32, imm: i32) {
        self.w(enc_i(0x13, 7, rd, rs, imm));
    }

    fn ori(&mut self, rd: u32, rs: u32, imm: i32) {
        self.w(enc_i(0x13, 6, rd, rs, imm));
    }

    fn slli(&mut self, rd: u32, rs: u32, sh: i32) {
        self.w(enc_i(0x13, 1, rd, rs, sh));
    }

    fn srli(&mut self, rd: u32, rs: u32, sh: i32) {
        self.w(enc_i(0x13, 5, rd, rs, sh));
    }

    fn add(&mut self, rd: u32, a: u32, b: u32) {
        self.w(enc_r(0, 0, rd, a, b));
    }

    fn sub(&mut self, rd: u32, a: u32, b: u32) {
        self.w(enc_r(0x20, 0, rd, a, b));
    }

    fn or(&mut self, rd: u32, a: u32, b: u32) {
        self.w(enc_r(0, 6, rd, a, b));
    }

    fn and(&mut self, rd: u32, a: u32, b: u32) {
        self.w(enc_r(0, 7, rd, a, b));
    }

    fn br(&mut self, kind: u32, rs1: u32, rs2: u32, lab: usize) {
        self.fix.push((self.w.len(), kind, lab));
        self.w((rs2 << 20) | (rs1 << 15));
    }

    fn label(&mut self, lab: usize) {
        self.label[lab] = 0x20 + (4 * self.w.len() as u32);
    }

    fn finish(mut self) -> Vec<u32> {
        for &(at, kind, lab) in &self.fix {
            let v = self.w[at];
            let off = self.label[lab].wrapping_sub(0x20 + (4 * at as u32)) as i32;
            self.w[at] = if kind == JAL { enc_jal(off) } else { enc_b(kind, (v >> 15) & 0x1F, (v >> 20) & 0x1F, off) };
        }
        self.w
    }
}

const L_DRAM: usize = 0;
const L_DST_LOOP: usize = 1;
const L_GPR_CLEAR: usize = 2;
const L_GPR_WAIT: usize = 3;
const L_ZBUF: usize = 4;
const L_PHYS_ID: usize = 5;
const L_OWN_ID: usize = 6;
const L_TARGET: usize = 7;
const L_RD_FREE: usize = 8;
const L_RD_WAIT: usize = 9;
const L_NO_CHECK: usize = 10;
const L_WR_FREE0: usize = 11;
const L_WR_LOOP: usize = 12;
const L_WR_DEPTH: usize = 13;
const L_WR_FREE: usize = 14;
const L_ISSUED: usize = 15;
const L_ACK_WAIT: usize = 16;
const L_DONE: usize = 17;
const L_SPIN: usize = 18;

// The blob's body, for L1 0x20 (L1 0 holds a jump to it)
fn assemble_blob() -> Vec<u32> {
    let niu0 = NIU0 as u32;
    let tensix_inst = 0xFFE40000u32; // BRISC's push into thread 0's instruction buffer
    let gpr63 = 0xFFE00000u32 + (63 * 4);
    let sfpstore_hi16 = 0x72070000u32; // LReg 0, MOD0_FMT_HI16, AddrMod 0, Imm10 = 0
    let c_wr = 1u32 << 1;
    let c_resp_marked = 1u32 << 4;
    let (targ_lo, targ_mid, targ_hi, ret_lo, ret_mid, ret_hi) = (0x0, 0x4, 0x8, 0xC, 0x10, 0x14);
    let (ctrl, len, cmd_ctrl, acks, rd_resp, noc_id_logical) = (0x1C, 0x20, 0x40, 0x204, 0x208, 0x148);
    let mut a = Asm::default();
    // csrrsi x0, 0x7C0, 8: BRISC's L1 data cache off, so the host reads the result block through the NOC
    a.w((0x7C0 << 20) | (8 << 15) | (6 << 12) | 0x73);
    a.li(S0, PARAM as u32);
    a.li(S1, niu0);
    a.li(S2, WALL_CLOCK);
    a.li(S3, RESULT as u32);
    a.lw(T0, S2, 0);
    a.sw(T0, S3, 4); // t_start
    a.lw(S4, S0, 0); // MODE
    // Dst
    a.andi(T0, S4, MODE_DST as i32);
    a.br(BEQ, T0, X0, L_DRAM);
    a.li(A0, tensix_inst);
    a.li(T1, 0x8A00300A); // SFPENCC(3, 0, 0, 10): LaneFlags and UseLaneFlagsForLaneEnable both on
    a.sw(T1, A0, 0);
    a.li(T1, 0x8F000000); // SFPNOP
    a.sw(T1, A0, 0);
    a.lw(T2, S0, 4); // DST_VALUE
    a.srli(T3, T2, 16);
    a.li(T1, 0x71080000); // SFPLOADI LReg 0, upper 16 bits
    a.or(T1, T1, T3);
    a.sw(T1, A0, 0);
    a.slli(T3, T2, 16);
    a.srli(T3, T3, 16);
    a.li(T1, 0x710A0000); // lower 16 bits
    a.or(T1, T1, T3);
    a.sw(T1, A0, 0);
    a.li(T1, sfpstore_hi16); // Imm10 = row group: 0, 4, ..., 508, each even (+0) and odd (+2) columns
    a.li(T4, sfpstore_hi16 + 512);
    a.label(L_DST_LOOP);
    a.sw(T1, A0, 0);
    a.addi(T5, T1, 2);
    a.sw(T5, A0, 0);
    a.addi(T1, T1, 4);
    a.br(BNE, T1, T4, L_DST_LOOP);
    a.li(A1, gpr63); // completion: GPR 63 cleared, read back, then STALLWAIT SFPU + SETGPR 63 = 1
    a.sw(X0, A1, 0);
    a.label(L_GPR_CLEAR);
    a.lw(T0, A1, 0);
    a.br(BNE, T0, X0, L_GPR_CLEAR);
    a.li(T1, 0xA2100800); // STALLWAIT(STALL_THCON, WAIT_SFPU)
    a.sw(T1, A0, 0);
    a.li(T1, 0x4500017E); // SETGPR 63 = 1
    a.sw(T1, A0, 0);
    a.label(L_GPR_WAIT);
    a.lw(T0, A1, 0);
    a.br(BEQ, T0, X0, L_GPR_WAIT);
    a.lw(T0, S2, 0);
    a.sw(T0, S3, 8); // t_dst
    // DRAM
    a.label(L_DRAM);
    a.andi(T0, S4, MODE_DRAM as i32);
    a.br(BEQ, T0, X0, L_DONE);
    a.lw(A2, S0, 28); // ZBUF
    a.lw(A3, S0, 24); // CHUNK
    a.add(A4, A2, A3);
    a.label(L_ZBUF);
    a.sw(X0, A2, 0);
    a.sw(X0, A2, 4);
    a.sw(X0, A2, 8);
    a.sw(X0, A2, 12);
    a.addi(A2, A2, 16);
    a.br(BNE, A2, A4, L_ZBUF);
    a.lw(T0, S1, NIU_CFG_0 as i32); // this tile's own coordinate in the frame its NIU sends: NOC_ID_LOGICAL when
    a.li(T3, NOC_TRANSLATE); // translation is on, else NODE_ID
    a.and(T0, T0, T3);
    a.br(BEQ, T0, X0, L_PHYS_ID);
    a.lw(S5, S1, noc_id_logical);
    a.br(JAL, 0, 0, L_OWN_ID);
    a.label(L_PHYS_ID);
    a.lw(S5, S1, NODE_ID as i32);
    a.label(L_OWN_ID);
    a.li(T3, 0xFFF);
    a.and(S5, S5, T3);
    a.lw(S6, S0, 8); // TARGET
    a.li(T2, SELF);
    a.br(BNE, S6, T2, L_TARGET);
    a.add(S6, S5, X0); // SELF: this tile
    a.label(L_TARGET);
    a.lw(T1, S0, 12); // EXPECT
    a.li(T2, 0xFFFFFFFF);
    a.br(BEQ, T1, T2, L_NO_CHECK);
    a.li(A5, niu0 + 0x800); // command buffer 1: a 4-byte read of the target's NODE_ID
    a.label(L_RD_FREE);
    a.lw(T0, A5, cmd_ctrl);
    a.br(BNE, T0, X0, L_RD_FREE);
    a.li(T0, c_resp_marked);
    a.sw(T0, A5, ctrl);
    a.li(T0, niu0 + NODE_ID as u32);
    a.sw(T0, A5, targ_lo);
    a.sw(X0, A5, targ_mid);
    a.sw(S6, A5, targ_hi);
    a.li(T0, NODE_SCRATCH);
    a.sw(T0, A5, ret_lo);
    a.sw(X0, A5, ret_mid);
    a.sw(S5, A5, ret_hi);
    a.li(T0, 4);
    a.sw(T0, A5, len);
    a.lw(A6, S1, rd_resp);
    a.li(T0, 1);
    a.sw(T0, A5, cmd_ctrl);
    a.label(L_RD_WAIT);
    a.lw(T0, S1, rd_resp);
    a.br(BEQ, T0, A6, L_RD_WAIT);
    a.li(T3, NODE_SCRATCH);
    a.lw(T0, T3, 0);
    a.sw(T0, S3, 24); // the NODE_ID read
    a.li(T3, 0xFFF);
    a.and(T0, T0, T3);
    a.br(BEQ, T0, T1, L_NO_CHECK);
    a.li(T0, 0xBAD1); // BAD_NODE
    a.sw(T0, S3, 0);
    a.br(JAL, 0, 0, L_SPIN);
    a.label(L_NO_CHECK);
    a.lw(A6, S0, 16); // address: START
    a.lw(T0, S0, 20); // BYTES
    a.add(A7, A6, T0); // end
    a.li(S7, 0); // writes issued
    a.lw(T6, S1, acks); // acks before
    a.br(BEQ, A6, A7, L_ISSUED);
    a.label(L_WR_FREE0);
    a.lw(T0, S1, cmd_ctrl);
    a.br(BNE, T0, X0, L_WR_FREE0);
    a.lw(T0, S0, 32); // WR_CTRL
    a.ori(T0, T0, (c_wr | c_resp_marked) as i32);
    a.sw(T0, S1, ctrl);
    a.lw(S8, S0, 36); // DEPTH
    a.lw(T0, S0, 28);
    a.sw(T0, S1, targ_lo); // source: ZBUF in this tile's L1
    a.sw(X0, S1, targ_mid);
    a.sw(S5, S1, targ_hi);
    a.sw(X0, S1, ret_mid);
    a.sw(S6, S1, ret_hi);
    a.sw(A3, S1, len);
    a.li(T2, 1);
    a.label(L_WR_LOOP);
    a.br(BEQ, S8, X0, L_WR_FREE);
    a.label(L_WR_DEPTH); // writes in flight = issued - (ACKS - acks before)
    a.lw(T0, S1, acks);
    a.sub(T0, T0, T6);
    a.sub(T0, S7, T0);
    a.br(BGEU, T0, S8, L_WR_DEPTH);
    a.label(L_WR_FREE);
    a.lw(T0, S1, cmd_ctrl);
    a.br(BNE, T0, X0, L_WR_FREE);
    a.sw(A6, S1, ret_lo);
    a.sw(T2, S1, cmd_ctrl);
    a.add(A6, A6, A3);
    a.addi(S7, S7, 1);
    a.br(BNE, A6, A7, L_WR_LOOP);
    a.label(L_ISSUED);
    a.lw(T0, S2, 0);
    a.sw(T0, S3, 12); // t_issued
    a.sw(S7, S3, 20); // writes issued
    a.label(L_ACK_WAIT);
    a.lw(T0, S1, acks);
    a.sub(T0, T0, T6);
    a.br(BNE, T0, S7, L_ACK_WAIT);
    a.lw(T0, S2, 0);
    a.sw(T0, S3, 16); // t_acked
    a.label(L_DONE);
    a.li(T0, DONE);
    a.sw(T0, S3, 0);
    a.label(L_SPIN);
    a.br(JAL, 0, 0, L_SPIN);
    a.finish()
}

/// One tile's blob run: which chip and tile, and its parameters.
struct Job {
    chip: usize,
    x: u32,
    y: u32,
    param: [u32; 10],
}

fn params(mode: u32, target: u32, expect: u32, start: u32, bytes: u32, zbuf: u32) -> [u32; 10] {
    [mode, 0, target, expect, start, bytes, CHUNK, zbuf, WR_CTRL, DEPTH]
}

/// A job with `param` on every Tensix of every chip.
fn all_tiles_jobs(chips: &[Chip], param: [u32; 10]) -> Vec<Job> {
    let tiles = chips.iter().enumerate().flat_map(|(k, c)| c.tiles.iter().map(move |&(x, y)| (k, x, y)));
    tiles.map(|(chip, x, y)| Job { chip, x, y, param }).collect()
}

/// Load the blob and each job's parameters, release BRISC on every tile, wait up to `timeout` for every STATUS, hold
/// BRISC again, read the results; a tile that didn't finish is a problem.
fn run_blob(chips: &mut [Chip], p: &mut Problems, blob: &[u32], jobs: &[Job], timeout: f64, what: &str) {
    let head = enc_jal(0x20).to_le_bytes();
    let body = bytes(blob);
    let zeros = [0u8; 4 * RESULT_WORDS];
    let t0 = now();
    for j in jobs {
        let c = &mut chips[j.chip];
        c.write(j.x, j.y, 0, &head);
        c.write(j.x, j.y, 0x20, &body);
        c.write(j.x, j.y, PARAM, &bytes(&j.param));
        c.write(j.x, j.y, RESULT, &zeros);
    }
    let t1 = now();
    for j in jobs {
        chips[j.chip].dev.wr32(j.x, j.y, SOFT_RESET_0, ALL_RISC & !BRISC);
    }
    let mut status = vec![0u32; jobs.len()];
    let mut pending = jobs.len();
    while pending != 0 && now() - t1 < timeout {
        pending = 0;
        for (j, s) in jobs.iter().zip(status.iter_mut()) {
            if *s == 0 {
                *s = chips[j.chip].dev.rd32(j.x, j.y, RESULT as u64);
                pending += (*s == 0) as usize;
            }
        }
    }
    let t2 = now();
    for j in jobs {
        chips[j.chip].dev.wr32(j.x, j.y, SOFT_RESET_0, ALL_RISC);
    }
    for j in jobs {
        let c = &mut chips[j.chip];
        let mut r = [0u8; 4 * RESULT_WORDS];
        c.dev.read(j.x, j.y, RESULT as u64, &mut r);
        if word(&r, 0) != DONE {
            p.add(format!("{what}: chip {} ({},{}) status 0x{:x}", c.n, j.x, j.y, word(&r, 0)));
        }
    }
    println!("{what} on {} tiles: load {:.1} ms, run {:.1} ms", jobs.len(), (t1 - t0) * 1e3, (t2 - t1) * 1e3);
}

fn dst_zero(chips: &mut [Chip], blob: &[u32]) -> Result<(), String> {
    let jobs = all_tiles_jobs(chips, params(MODE_DST, 0, 0xFFFFFFFF, 0, 0, ZBUF));
    let mut p = Problems::default();
    run_blob(chips, &mut p, blob, &jobs, 1.0, "Dst zero");
    p.result()
}

/// The free Tensix nearest the endpoint (ex, ey) going east, then south: fewest rows, then columns, then the lower
/// host coordinate; with `same_row`, only one on the endpoint's row within 8 columns.
fn nearest(c: &Chip, phys: &[(u32, u32)], used: &[bool], ex: u32, ey: u32, same_row: bool) -> Option<usize> {
    let key = |i: usize| {
        let rows = (ey as i32 - phys[i].1 as i32).rem_euclid(12) as u64;
        let cols = (ex as i32 - phys[i].0 as i32).rem_euclid(17) as u64;
        let (x, y) = c.tiles[i];
        (rows, cols, (rows << 32) | (cols << 16) | ((x as u64) << 8) | y as u64)
    };
    let free = (0..c.tiles.len()).filter(|&i| !used[i]).map(|i| (i, key(i)));
    let eligible = free.filter(|&(_, (rows, cols, _))| !same_row || (rows == 0 && cols <= 8));
    eligible.min_by_key(|&(_, (_, _, k))| k).map(|(i, _)| i)
}

/// The DRAM zero's jobs on chip k, appended to `jobs`: each channel's NOC 0 endpoint checked (live channels from
/// telemetry ENABLED_GDDR; harvested DRAM and a relocated MRISC refused, as the translated map then moves), then its
/// [0, bytes) split over up to 4 Tensix tiles on the endpoint's own row that reach it going east within 8 columns
/// (nearest first, without passing the other DRAM column), else the nearest free tile.
fn dram_jobs(chips: &mut [Chip], k: usize, jobs: &mut Vec<Job>, bytes: u64) -> Result<(), String> {
    let c = &mut chips[k];
    let (en, port) = c.telemetry(TAG_ENABLED_GDDR, TAG_MRISC_PORT);
    if en < 0 || (en & 0xFF) != 0xFF {
        return Err(problem(format!(
            "chip {} DRAM: ENABLED_GDDR = {en}: harvested or unknown DRAM is not supported",
            c.n
        )));
    }
    if port >= 0 && port != DRAM_MRISC_PORTS_PRE {
        return Err(problem(format!("chip {} DRAM: MRISC relocated (tag 72 = 0x{port:x})", c.n)));
    }
    let host_tr = c.dev.bar_rd32(PCIE_NIU_CFG_BAR) & NOC_TRANSLATE != 0;
    let mut tile_tr = 0u32;
    for &(x, y) in &c.tiles {
        tile_tr |= 1 << ((c.dev.rd32(x, y, NIU0 + NIU_CFG_0) & NOC_TRANSLATE != 0) as u32);
    }
    if tile_tr != 1 && tile_tr != 2 {
        return Err(problem(format!("chip {} DRAM: Tensix NIUs disagree about NOC translation", c.n)));
    }
    let mut ep = [(0u32, 0u32); 8];
    let mut target = [0u32; 8];
    for ch in 0..8 {
        let e = DRAM_NOC0_EP[ch];
        let (x, y) = (if ch < 4 { 0 } else { 9 }, DRAM_EP_Y[ch][e]);
        let (tr_x, tr_y) = (17 + (ch as u32 / 4), 12 + (3 * (ch as u32 % 4)) + e as u32);
        let node = if host_tr { c.dev.rd32(tr_x, tr_y, NIU0 + NODE_ID) } else { c.dev.rd32(x, y, NIU0 + NODE_ID) };
        if node == HANG || (node & 0x3F) != x || ((node >> 6) & 0x3F) != y {
            return Err(problem(format!("chip {} DRAM: channel {ch} endpoint answers NODE_ID 0x{node:x}", c.n)));
        }
        ep[ch] = (x, y);
        target[ch] = if tile_tr == 2 { (tr_y << 6) | tr_x } else { (y << 6) | x };
    }
    let mut phys = Vec::new();
    for i in 0..c.tiles.len() {
        let node = c.dev.rd32(c.tiles[i].0, c.tiles[i].1, NIU0 + NODE_ID);
        phys.push((node & 0x3F, (node >> 6) & 0x3F));
    }
    let mut used = vec![false; c.tiles.len()];
    let nchunks = (bytes / CHUNK as u64) as u32;
    for ch in 0..8 {
        let (ex, ey) = ep[ch];
        let mut near = Vec::new();
        while near.len() < 4 {
            let Some(best) = nearest(c, &phys, &used, ex, ey, true) else {
                break;
            };
            used[best] = true;
            near.push(best);
        }
        if near.is_empty() {
            let Some(best) = nearest(c, &phys, &used, ex, ey, false) else {
                fatal(&format!("chip {} DRAM: no free Tensix for channel {ch}", c.n));
            };
            used[best] = true;
            near.push(best);
        }
        let k_near = near.len() as u32;
        for (i, &t) in (0..).zip(&near) {
            let (c0, c1) = (nchunks * i / k_near, nchunks * (i + 1) / k_near);
            let param = params(MODE_DRAM, target[ch], (ey << 6) | ex, c0 * CHUNK, (c1 - c0) * CHUNK, ZBUF);
            jobs.push(Job { chip: k, x: c.tiles[t].0, y: c.tiles[t].1, param });
        }
    }
    Ok(())
}

fn dram_zero(chips: &mut [Chip], blob: &[u32], bytes: u64) -> Result<(), String> {
    let mut jobs = Vec::new();
    for k in 0..chips.len() {
        dram_jobs(chips, k, &mut jobs, bytes)?;
    }
    let mut p = Problems::default();
    run_blob(chips, &mut p, blob, &jobs, 10.0, "DRAM zero");
    p.result()
}

/// RISCs held, the NOC drained, then L1 zeroed: the blob writes zeros from its own L1 buffer to its own
/// [L1_BLOB_END, L1_BYTES), the host zeroes [0, 0x10) and [0x20, L1_ZBUF); a few spots of every tile read back.
fn l1_zero(chips: &mut [Chip], blob: &[u32]) -> Result<(), String> {
    const SPOTS: [u64; 8] = [0x20, 0x3000, 0x3FC0, 0x4000, 0x7FC0, 0x8000, 0x80000, 0x17FFC0];
    let zeros = vec![0u8; L1_ZBUF as usize];
    hold_all_tiles(chips);
    let busy = drain(chips);
    if busy != 0 {
        return Err(problem(format!("{busy} Tensix with NOC traffic still moving after 100 ms")));
    }
    let jobs = all_tiles_jobs(chips, params(MODE_DRAM, SELF, 0xFFFFFFFF, L1_BLOB_END, L1_BYTES - L1_BLOB_END, L1_ZBUF));
    let mut p = Problems::default();
    run_blob(chips, &mut p, blob, &jobs, 1.0, "L1 zero");
    for j in &jobs {
        let c = &mut chips[j.chip];
        c.write(j.x, j.y, 0, &zeros[..ARC_L1]);
        c.write(j.x, j.y, ARC_L1_END as u64, &zeros[ARC_L1_END..]);
    }
    for j in &jobs {
        let c = &mut chips[j.chip];
        let mut z = c.zero(j.x, j.y, 0, ARC_L1);
        for a in SPOTS {
            z = c.zero(j.x, j.y, a, 64) && z;
        }
        if !z {
            p.add(format!("chip {} ({},{}) L1 not zero", c.n, j.x, j.y));
        }
    }
    p.result()
}

/// An ARC message on every chip, stopping at the first whose ARC doesn't answer.
fn arc_all(chips: &mut [Chip], code: u32, a0: u32) -> Result<(), String> {
    chips.iter_mut().try_for_each(|c| c.arc_msg(code, a0, 0).map(|_| ()))
}

fn aiclk_all(chips: &mut [Chip], when: &str) -> Result<(), String> {
    for c in chips.iter_mut() {
        let r = c.arc_msg(MSG_GET_AICLK, 0, 0)?;
        println!("chip {} AICLK {when}: {} MHz mode {}", c.n, r[1], r[2]);
    }
    Ok(())
}

fn risc_resets_all(chips: &mut [Chip], v: u32) {
    for c in chips.iter_mut() {
        for i in 0..8 {
            c.arc_reg_wr32(TENSIX_RISC_RESET + (4 * i), v);
        }
    }
}

/// The ARC's whole-grid Tensix tile reset, as tt-system-firmware's e2e_smoke.py tensix_reset_sequence does it, on
/// every chip, each step on all chips before the next, with every Tensix RISC held and the NOC drained before any
/// chip's tiles are reset (Ethernet carries NOC traffic between the chips): a tile reset with traffic in flight across
/// its edge kills those links until an ASIC reset. A failure (the NOC doesn't drain, an ARC doesn't answer) leaves
/// the RISC resets held and AICLK forced for the ASIC reset.
fn tile_reset(chips: &mut [Chip]) -> Result<(), String> {
    aiclk_all(chips, "before")?;
    arc_all(chips, MSG_FORCE_AICLK, 250)?;
    risc_resets_all(chips, 0);
    let busy = drain(chips);
    if busy != 0 {
        return Err(problem(format!("{busy} Tensix with NOC traffic still moving before the tile reset; not reset")));
    }
    arc_all(chips, MSG_TOGGLE_TENSIX_RESET, 0)?;
    arc_all(chips, MSG_REINIT_TENSIX, 0)?;
    for c in chips.iter_mut() {
        c.discover().map_err(|(_, why)| why)?;
    }
    hold_all_tiles(chips);
    risc_resets_all(chips, 0xFFFFFFFF);
    arc_all(chips, MSG_FORCE_AICLK, 0)?;
    aiclk_all(chips, "after")
}

/// The light reset: the tile reset, Dst and DRAM zero, the L1 zero and the check. The tile reset is what clears a
/// Tensix's thread state, semaphores, pending waits, config, NIU, overlay and command FIFOs; Dst, DRAM and L1 survive
/// it, so the blob zeroes them.
fn light_reset(chips: &mut [Chip], blob: &[u32], dram_bytes: u64) -> Result<(), String> {
    let r = light_reset_steps(chips, blob, dram_bytes);
    println!("{}", if r.is_ok() { "CLEAN" } else { "NOT CLEAN" });
    r
}

fn light_reset_steps(chips: &mut [Chip], blob: &[u32], dram_bytes: u64) -> Result<(), String> {
    let t0 = now();
    discover_all(chips).map_err(|(_, why)| why)?;
    if let Some(c) = chips.iter().find(|c| c.tiles.is_empty()) {
        return Err(problem(format!("chip {}: no Tensix tile has its clock on", c.n)));
    }
    if let Err(why) = tile_reset(chips) {
        println!("light reset: {why}");
        return Err(why);
    }
    let t1 = now();
    let mut steps = vec![dst_zero(chips, blob), dram_zero(chips, blob, dram_bytes), l1_zero(chips, blob)];
    steps.extend(chips.iter_mut().map(|c| c.check(false)));
    println!("light reset: tile reset {:.1} ms, zero and check {:.1} ms", (t1 - t0) * 1e3, (now() - t1) * 1e3);
    steps.into_iter().collect()
}

/// The ASIC reset of every chip in `chips` as tt-umd's warm reset does it: the driver's ASIC_RESET on each, then, once
/// each is back on the bus, its POST_RESET; then each chip's firmware waited for. Each chip's mappings go before the
/// reset, its file stays open until every chip is back on the bus; then each is claimed again (its /dev/tenstorrent
/// number may have changed), since the old file still holds it.
fn asic_reset(chips: &mut Vec<Chip>) -> Result<(), (i32, String)> {
    let pci: Vec<String> =
        chips.iter().map(|c| pci_address(&c.dev.file)).collect::<Result<_, _>>().map_err(|why| (1, why))?;
    // Each chip's ARC heartbeat, -1 if it can't be read, so the wait below sees it restart
    let hb0: Vec<i64> =
        chips.iter_mut().map(|c| c.discover().map_or(-1, |()| c.telemetry(TAG_TIMER_HEARTBEAT, !0).0)).collect();
    let mut ns: Vec<u32> = chips.iter().map(|c| c.n).collect();
    // Each chip's file alone: its BAR0 and TLB windows unmapped
    let files: Vec<File> = chips.drain(..).map(|c| c.dev.file).collect();
    let t0 = now();
    for (file, n) in files.iter().zip(&ns) {
        kmd_reset(file, &format!("/dev/tenstorrent/{n}"), RESET_ASIC).map_err(|why| (1, why))?;
    }
    for (n, pci) in ns.iter_mut().zip(&pci) {
        let m = loop {
            if let Some(m) = back_on_bus(pci) {
                break m;
            }
            if now() - t0 > 10.0 {
                return Err((2, format!("chip {n} ({pci}): not back on the bus 10 s after the ASIC reset")));
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        };
        if m != *n {
            println!("chip {n} ({pci}) is now /dev/tenstorrent/{m}");
            *n = m;
        }
    }
    println!("ASIC reset: every chip back on the bus in {:.1} ms", (now() - t0) * 1e3);
    drop(files);
    for &n in &ns {
        let path = format!("/dev/tenstorrent/{n}");
        let file = claim(&path).map_err(|why| (1, why))?;
        kmd_reset(&file, &path, RESET_POST).map_err(|why| (1, why))?;
        let dev = open(file, &path).map_err(|why| (2, why))?;
        chips.push(Chip { n, dev, pcie_x: 0, tiles: Vec::new() });
    }
    for (c, hb0) in chips.iter_mut().zip(hb0) {
        c.firmware_ready(hb0).map_err(|why| (2, why))?;
    }
    Ok(())
}

fn sysfs_long(dir: &str, name: &str) -> i64 {
    std::fs::read_to_string(format!("{dir}/{name}")).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(-1)
}

/// Every Blackhole hwmon (one per chip, named by its PCI address): power, core voltage, current, ASIC temperature, fan.
fn report_hwmon() {
    for i in 0..64 {
        let dir = format!("/sys/class/hwmon/hwmon{i}");
        if std::fs::read_to_string(format!("{dir}/name")).ok().as_deref() != Some("blackhole\n") {
            continue;
        }
        let Ok(dev) = std::fs::read_link(format!("{dir}/device")) else {
            continue;
        };
        let pci = dev.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
        println!(
            "hwmon {pci}: {:.1} W, vcore {} mV, {:.1} A, asic {:.1} C, fan {} rpm",
            sysfs_long(&dir, "power1_input") as f64 * 1e-6,
            sysfs_long(&dir, "in0_input"),
            sysfs_long(&dir, "curr1_input") as f64 * 1e-3,
            sysfs_long(&dir, "temp1_input") as f64 * 1e-3,
            sysfs_long(&dir, "fan1_input")
        );
    }
}

fn usage() -> i32 {
    println!("usage: bh-reset [check | healthy | reset | asic] [--device N[,N...]] [--dram-bytes N]");
    1
}

/// A number in decimal or, with 0x, hexadecimal.
fn number(s: &str) -> Option<u64> {
    match s.strip_prefix("0x") {
        Some(hex) => u64::from_str_radix(hex, 16).ok(),
        None => s.parse().ok(),
    }
}

fn run(args: &[String]) -> i32 {
    let (mode, rest) = match args.first() {
        Some(m) if !m.starts_with('-') => (m.as_str(), &args[1..]),
        _ => ("check", args),
    };
    let mut ns = None;
    let mut dram_bytes = Some(DRAM_CHANNEL_BYTES);
    for pair in rest.chunks(2) {
        match pair {
            [flag, v] if flag == "--device" => ns = Some(v.split(',').map(|d| number(d)?.try_into().ok()).collect()),
            [flag, v] if flag == "--dram-bytes" => dram_bytes = number(v),
            _ => return usage(),
        }
    }
    let ns: Vec<u32> = match ns {
        Some(Some(ns)) => ns,
        Some(None) => return usage(),
        None => devices(),
    };
    let Some(dram_bytes) = dram_bytes.filter(|&n| n != 0 && n % CHUNK as u64 == 0 && n <= DRAM_CHANNEL_BYTES) else {
        return usage();
    };
    if !["check", "healthy", "reset", "asic"].contains(&mode) {
        return usage();
    }
    if ns.is_empty() {
        fatal("no device");
    }
    let blob = assemble_blob();
    let t0 = now();
    // Every chip is held exclusively from here to the end, so no other process can use one mid-sequence.
    let mut chips = match open_all(&ns) {
        Ok(chips) => chips,
        Err(why) => fatal(&format!("{why} (nothing was touched)")),
    };
    let mut r = if mode == "asic" { asic_reset(&mut chips) } else { Ok(()) };
    // After `asic`'s reset, so a hung ARC can't stop it; a refusal is reported NOT HEALTHY.
    r = r.and_then(|()| {
        chips.iter().try_for_each(|c| power_up(&c.dev.file).map_err(|why| (2, format!("chip {}: {why}", c.n))))
    });
    r = r.and_then(|()| healthy(&mut chips, mode != "check"));
    if (mode == "reset" || mode == "asic") && r.is_ok() {
        r = light_reset(&mut chips, &blob, dram_bytes).map_err(|why| (2, why)).and_then(|()| healthy(&mut chips, true));
    }
    if mode == "check" {
        report_hwmon();
    }
    match r {
        Ok(()) => {
            println!("HEALTHY ({:.2} s)", now() - t0);
            0
        }
        Err((code, why)) => {
            println!("NOT HEALTHY: {why} ({:.2} s)", now() - t0);
            code
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    std::process::exit(run(&args));
}
