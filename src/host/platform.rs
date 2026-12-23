// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! The host's runtime under the device protocol: the chips' BARs on silicon, through the kernel driver
//! (/dev/tenstorrent: its ioctls, the BARs mapped into the process, the MMIO fences), or in the simulator (libttsim,
//! loaded at run time, and the host memory it reads and writes for the device); and the prompts forked once the weights
//! are loaded. tt_backend.rs reaches the tiles through the primitives here (fwcheck's trusted layer for the host),
//! main.rs through the rest. One platform a process, open between open and close.
#![allow(unsafe_code)] // the C library's and libttsim's interfaces, the BARs' volatile accesses

use std::ffi::{CStr, CString, c_char, c_void};
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Seek, SeekFrom, Write};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::process::ExitStatusExt;
use std::process::ExitStatus;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};
use std::time::Instant;

use crate::constants::{
    TT_BOOT_SOFT_RESET_ADDR, TT_GPT_OSS_VOCAB, TT_HELPER_RUNS_DEFAULT, TT_L1_ARC_FW_SCRATCH_ADDR,
    TT_L1_ARC_FW_SCRATCH_SIZE, TT_MAX_HELPERS, TT_MAX_SHARDS, TT_PARK_END, helpers,
};
use crate::tt_backend::{BRISC_RESET, IdleTiles, Mesh};

const MAX_CHIPS: usize = 4;
const TILES_PER_CHIP: usize = TT_MAX_SHARDS as usize;
// A chip's BARs as the simulator places them (a 64-GiB stride a chip), and the same synthetic addresses on silicon.
const BAR0_BASE: u64 = 0x1_0000_0000;
const BAR4_BASE: u64 = 0x8_0000_0000;
// The BAR0 windows: a shard's L1 then its registers, then two for idle tiles, then each helper's
// pair (helper-major); a register window starts at the tiles' register base.
const WINDOW_BYTES: u64 = 2 << 20;
const REG_WINDOW_BASE: u64 = 0xFFA0_0000;
const PARTNER_WINDOW: u64 = 2 * TILES_PER_CHIP as u64 + 2;
// What a chip maps for its peers: its shards' L1 and register windows.
const PEER_BAR_BYTES: u64 = TILES_PER_CHIP as u64 * 2 * WINDOW_BYTES;
// The host addresses the simulated chips' DMA reads the embedding from and writes the logits to.
const SIM_EMBEDDING_BASE: u64 = 0x8000_0000_0000;
const SIM_LOGITS_BASE: u64 = 0x9000_0000_0000;
const LOGITS_BYTES: u64 = TT_GPT_OSS_VOCAB as u64 * 4;
// A RISC's soft reset register and the bits that hold all of a tile's RISCs in reset.
const SOFT_RESET_ADDR: u64 = 0xFFB1_21B0;
const ALL_RISCV_RESET_BITS: u64 = 0x47800;
// An idle tile's first L1 byte for data: past the image's boot code start_idle writes there.
const IDLE_L1_FREE: u32 = 0x1000;
const _: () = assert!(TT_PARK_END + 4 <= IDLE_L1_FREE);

/// The open platform: whether it is silicon, its chips and their BARs.
struct Info {
    silicon: bool,
    chips: usize,
    // Each chip's BAR0 (the tiles' windows) and BAR4 (its DRAM channels) as host addresses.
    bar0: [u64; MAX_CHIPS],
    bar4: [u64; MAX_CHIPS],
    // Each chip's /dev/tenstorrent index (on the simulator, its chip index).
    device_ids: [u32; MAX_CHIPS],
    // Each chip's address of each other chip's tile windows (its BAR0) over PCIe.
    peer_bars: [[u64; MAX_CHIPS]; MAX_CHIPS],
}

struct Sim {
    handle: *mut c_void,
    exit: unsafe extern "C" fn(),
    read: unsafe extern "C" fn(u64, *mut c_void, u32),
    write: unsafe extern "C" fn(u64, *const c_void, u32),
    clock: unsafe extern "C" fn(u32),
}

impl Drop for Sim {
    fn drop(&mut self) {
        // SAFETY: the library was initialized and nothing else calls it once the platform closes.
        unsafe {
            (self.exit)();
            dlclose(self.handle);
        }
    }
}

/// One of a device's BAR mappings.
struct Mapping {
    map: *mut u8,
    size: u64,
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: the mapping is this one's, and no access outlives the platform.
        unsafe { munmap(self.map as *mut c_void, self.size as usize) };
    }
}

/// An open chip: its BAR4 (DRAM, write-combining), its BAR0 (uncached), the driver's file (closed last).
struct Device {
    wc: Mapping,
    uc: Mapping,
    file: File,
}

struct Platform {
    info: Info,
    sim: Option<Sim>,
    devices: Vec<Device>,
    // The simulator's host memory for the device: the embedding table (empty with one chip) and the logits buffer.
    embedding: AtomicPtr<u8>,
    embedding_bytes: AtomicU64,
    logits: AtomicPtr<u8>,
    // The tiles no shard or helper uses (idle_tiles'), each chip's.
    idle: OnceLock<[Vec<u32>; MAX_CHIPS]>,
}

static PLATFORM: AtomicPtr<Platform> = AtomicPtr::new(core::ptr::null_mut());

fn platform() -> &'static Platform {
    let p = PLATFORM.load(Ordering::Acquire);
    assert!(!p.is_null(), "PCI access to an unopened chip");
    // SAFETY: set by open and cleared by close, between which no access to it ends.
    unsafe { &*p }
}

/// A message with the OS's text for `error`.
pub fn os_error(message: &str, error: std::io::Error) -> String {
    format!("{message}: {error}")
}

// -------------------------------------------------------------------------------------------------------------------
// Opening and closing.

/// Opens the simulator (libttsim at `sim_path`) or, with none, the first `chips` devices of /dev/tenstorrent, and maps
/// each chip's tile windows for its peers; the message if refused. No platform is open.
pub fn open(sim_path: Option<&str>, chips: usize) -> Result<(), String> {
    let opened = match sim_path {
        Some(path) => open_sim(path, chips),
        None => open_silicon(chips),
    };
    PLATFORM.store(Box::into_raw(opened.and_then(map_peer_bars)?), Ordering::Release);
    Ok(())
}

/// Closes the platform: the simulator ends and is unloaded, or each device's BARs are unmapped and its file closed.
pub fn close() {
    let p = PLATFORM.swap(core::ptr::null_mut(), Ordering::AcqRel);
    if !p.is_null() {
        // SAFETY: open's box, no longer reachable.
        drop(unsafe { Box::from_raw(p) });
    }
}

/// Whether the open platform is silicon.
pub fn silicon() -> bool {
    platform().info.silicon
}

fn new_platform(silicon: bool) -> Box<Platform> {
    Box::new(Platform {
        info: Info {
            silicon,
            chips: 0,
            bar0: [0; MAX_CHIPS],
            bar4: [0; MAX_CHIPS],
            device_ids: [0, 1, 2, 3],
            peer_bars: [[0; MAX_CHIPS]; MAX_CHIPS],
        },
        sim: None,
        devices: Vec::new(),
        embedding: AtomicPtr::new(core::ptr::null_mut()),
        embedding_bytes: AtomicU64::new(0),
        logits: AtomicPtr::new(core::ptr::null_mut()),
        idle: OnceLock::new(),
    })
}

fn open_sim(path: &str, chips: usize) -> Result<Box<Platform>, String> {
    const RTLD_NOW: i32 = 2;
    let path = CString::new(path).map_err(|_| "libttsim's path contains a NUL byte".to_string())?;
    // SAFETY: a NUL-terminated path.
    let handle = unsafe { dlopen(path.as_ptr(), RTLD_NOW) };
    if handle.is_null() {
        // SAFETY: dlerror's string, read before the next dl call.
        let text = unsafe { CStr::from_ptr(dlerror()) };
        return Err(format!("cannot dlopen libttsim: {}", text.to_string_lossy()));
    }
    let symbol = |name: &CStr| {
        // SAFETY: a live handle; dlerror is cleared first so a null symbol is told from a missing one.
        let p = unsafe {
            dlerror();
            dlsym(handle, name.as_ptr())
        };
        // SAFETY: as above.
        if p.is_null() || !unsafe { dlerror() }.is_null() {
            return Err(format!("missing libttsim symbol {}", name.to_string_lossy()));
        }
        Ok(p)
    };
    type Rw = unsafe extern "C" fn(u64, *mut c_void, u32);
    type Wr = unsafe extern "C" fn(u64, *const c_void, u32);
    type Dma = unsafe extern "C" fn(Rw, Wr);
    let symbols = (|| {
        Ok::<_, String>([
            symbol(c"libttsim_init")?,
            symbol(c"libttsim_exit")?,
            symbol(c"libttsim_pci_config_rd32")?,
            symbol(c"libttsim_pci_mem_rd_bytes")?,
            symbol(c"libttsim_pci_mem_wr_bytes")?,
            symbol(c"libttsim_set_pci_dma_mem_callbacks")?,
            symbol(c"libttsim_clock")?,
        ])
    })();
    let [init, exit, config, read, write, callbacks, clock] = match symbols {
        Ok(symbols) => symbols,
        Err(message) => {
            // SAFETY: the handle is ours and nothing from it is kept.
            unsafe { dlclose(handle) };
            return Err(message);
        }
    };
    // SAFETY: libttsim's functions, of these types (libttsim.h).
    let mut platform = new_platform(false);
    let config: unsafe extern "C" fn(u32, u32) -> u32 = unsafe {
        let callbacks: Dma = core::mem::transmute(callbacks);
        callbacks(sim_dma_read, sim_dma_write);
        let init: unsafe extern "C" fn() = core::mem::transmute(init);
        platform.sim = Some(Sim {
            handle,
            exit: core::mem::transmute::<*mut c_void, unsafe extern "C" fn()>(exit),
            read: core::mem::transmute::<*mut c_void, Rw>(read),
            write: core::mem::transmute::<*mut c_void, Wr>(write),
            clock: core::mem::transmute::<*mut c_void, unsafe extern "C" fn(u32)>(clock),
        });
        init();
        core::mem::transmute(config)
    };
    // Each Blackhole function's BAR0 and BAR4, from its configuration space.
    let info = &mut platform.info;
    let mut bdf = 0u32;
    while bdf < 0x10000 && info.chips < chips {
        // SAFETY: libttsim's configuration read.
        let read = |offset: u32| unsafe { config(bdf, offset) };
        if read(0) == 0xb140_1e52 {
            let bar = |offset: u32| (u64::from(read(offset + 4)) << 32) | u64::from(read(offset) & !0xF);
            info.bar0[info.chips] = bar(0x10);
            info.bar4[info.chips] = bar(0x20);
            info.chips += 1;
        }
        bdf += 8;
    }
    if info.chips != chips {
        return Err(format!("simulator exposes {} Blackhole chips, need {chips}", info.chips));
    }
    Ok(platform)
}

fn open_silicon(chips: usize) -> Result<Box<Platform>, String> {
    let mut ids = Vec::new();
    let entries =
        std::fs::read_dir("/dev/tenstorrent").map_err(|e| os_error("cannot enumerate /dev/tenstorrent", e))?;
    for entry in entries {
        let entry = entry.map_err(|e| os_error("cannot read /dev/tenstorrent", e))?;
        let name = entry.file_name();
        let name = name.as_encoded_bytes();
        // A decimal number that fits in 32 bits, nothing else.
        if !name.is_empty() && name.iter().all(u8::is_ascii_digit) {
            if let Some(id) = std::str::from_utf8(name).ok().and_then(|s| s.parse::<u32>().ok()) {
                ids.push(id);
            }
        }
    }
    ids.sort_unstable();
    if ids.len() < chips {
        return Err(format!("found {} TT devices, need {chips}", ids.len()));
    }
    let mut platform = new_platform(true);
    for (chip, &id) in ids.iter().take(chips).enumerate() {
        platform.devices.push(open_device(id)?);
        let info = &mut platform.info;
        info.device_ids[chip] = id;
        let base = (chip as u64) << 36;
        info.bar0[chip] = base + BAR0_BASE;
        info.bar4[chip] = base + BAR4_BASE;
        info.chips += 1;
    }
    Ok(platform)
}

// The driver's interface, as tt-umd's Apache-2.0 user-space header (tt-kmd-lib/src/ioctl.h) gives it: each ioctl's
// number, and the structures these take.
const IOCTL_GET_DEVICE_INFO: u64 = 0xFA00;
const IOCTL_QUERY_MAPPINGS: u64 = 0xFA02;
const IOCTL_GET_DRIVER_INFO: u64 = 0xFA05;
const IOCTL_PIN_PAGES: u64 = 0xFA07;
const IOCTL_MAP_PEER_BAR: u64 = 0xFA09;
const IOCTL_ALLOCATE_TLB: u64 = 0xFA0B;
const IOCTL_SET_NOC_CLEANUP: u64 = 0xFA0E;
const IOCTL_SET_POWER_STATE: u64 = 0xFA0F;
const MAPPING_UNUSED: u32 = 0;
const MAPPING_RESOURCE0_UC: u32 = 1;
const MAPPING_RESOURCE2_WC: u32 = 6;
const DEVICE_INFO_DMA_NONCOHERENT: u16 = 1;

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
    flags: u16,
}

#[repr(C)]
#[derive(Default)]
struct DriverInfo {
    output_size_bytes_in: u32,
    output_size_bytes: u32,
    driver_version: u32,
    version: [u8; 4],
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
#[derive(Default, Clone, Copy)]
struct KmdMapping {
    mapping_id: u32,
    reserved: u32,
    mapping_base: u64,
    mapping_size: u64,
}

const MAPPING_COUNT: usize = 8;

#[repr(C)]
#[derive(Default)]
struct QueryMappings {
    output_mapping_count: u32,
    reserved: u32,
    mappings: [KmdMapping; MAPPING_COUNT],
}

#[repr(C)]
#[derive(Default)]
struct PinPages {
    output_size_bytes: u32,
    flags: u32,
    virtual_address: u64,
    size: u64,
    physical_address: u64,
}

#[repr(C)]
#[derive(Default)]
struct MapPeerBar {
    peer_fd: u32,
    peer_bar_index: u32,
    peer_bar_offset: u32,
    peer_bar_length: u32,
    flags: u32,
    reserved: u32,
    dma_address: u64,
    reserved1: u64,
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
struct NocCleanup {
    argsz: u32,
    flags: u32,
    enabled: u8,
    x: u8,
    y: u8,
    noc: u8,
    reserved0: u32,
    addr: u64,
    data: u64,
}

const _: () = assert!(
    size_of::<DeviceInfo>() == 24
        && size_of::<DriverInfo>() == 16
        && size_of::<PowerState>() == 40
        && size_of::<QueryMappings>() == 8 + 24 * MAPPING_COUNT
        && size_of::<PinPages>() == 32
        && size_of::<MapPeerBar>() == 40
        && size_of::<AllocateTlb>() == 48
        && size_of::<NocCleanup>() == 32
);

/// The driver's ioctl `request` on `file`, with `arg`.
fn kmd<T>(file: &File, request: u64, arg: &mut T) -> std::io::Result<()> {
    // SAFETY: `arg` is the structure `request` takes, live for the call.
    if unsafe { ioctl(file.as_raw_fd(), request, arg as *mut T as *mut c_void) } < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

// A chip's four power features, each raised by its flag and lowered without it: the maximum AI clock (or the
// minimum), the DRAM PHYs awake (or powered down), Tensix enabled and L2CPU enabled (or clock gated). Full power is the
// first three: tt-lab never uses the L2CPU.
const POWER_FULL: u16 = 0x7;
const POWER_REST: u16 = 0;

/// This file's power request for its chip: the four flags, no settings.
fn set_power(file: &File, flags: u16) -> Result<(), String> {
    let mut power = PowerState { argsz: 40, validity: 4, power_flags: flags, ..Default::default() };
    kmd(file, IOCTL_SET_POWER_STATE, &mut power).map_err(|e| os_error("SET_POWER_STATE ioctl failed", e))
}

/// Silicon: every chip at its lowest power, for when no RISC of it is running: the minimum AI clock, Tensix and
/// L2CPU clock gated, the DRAM PHYs powered down. L1 and DRAM keep their contents. The reset on close of `mesh`'s shard
/// 0 tile is cleared meanwhile, since it would write a gated tile. The simulator has no power states.
pub fn rest(mesh: &Mesh) -> Result<(), String> {
    for (chip, device) in platform().devices.iter().enumerate() {
        reset_cleanup(&device.file, mesh.worker(chip, 0), false).map_err(|e| os_error("SET_NOC_CLEANUP failed", e))?;
        set_power(&device.file, POWER_REST)?;
    }
    Ok(())
}

/// Silicon: every chip back at full power after `rest`, its reset on close armed again. The request returns before
/// the AI clock is back at its maximum (it ramps), so the first commands after it take longer.
pub fn wake(mesh: &Mesh) -> Result<(), String> {
    for (chip, device) in platform().devices.iter().enumerate() {
        set_power(&device.file, POWER_FULL)?;
        reset_cleanup(&device.file, mesh.worker(chip, 0), true).map_err(|e| os_error("SET_NOC_CLEANUP failed", e))?;
    }
    Ok(())
}

fn open_device(id: u32) -> Result<Device, String> {
    const O_EXCL: i32 = 0o200;
    const O_NONBLOCK: i32 = 0o4000;
    let path = format!("/dev/tenstorrent/{id}");
    // Read and write, appending (the driver starts this file's power request at nothing), never inherited.
    let open = |flags| OpenOptions::new().read(true).write(true).append(true).custom_flags(flags).open(&path);
    // EAGAIN or EBUSY: another process has the device.
    let busy = |e: &std::io::Error| matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::ResourceBusy);
    let file = open(O_EXCL | O_NONBLOCK).map_err(|e| {
        if busy(&e) {
            format!("{path} is busy; stop the other device user and retry")
        } else {
            os_error(&format!("cannot open {path}"), e)
        }
    })?;
    // Older drivers ignore O_EXCL. A second, ordinary nonblocking open must be refused.
    match open(O_NONBLOCK) {
        Ok(_) => return Err("KMD does not enforce exclusive device ownership; update the driver".into()),
        Err(e) if !busy(&e) => return Err(os_error(&format!("cannot verify exclusive ownership of {path}"), e)),
        Err(_) => {}
    }
    let mut driver = DriverInfo { output_size_bytes_in: 12, ..Default::default() };
    kmd(&file, IOCTL_GET_DRIVER_INFO, &mut driver).map_err(|e| os_error("GET_DRIVER_INFO ioctl failed", e))?;
    let mut device = DeviceInfo { output_size_bytes_in: 20, ..Default::default() };
    kmd(&file, IOCTL_GET_DEVICE_INFO, &mut device).map_err(|e| os_error("GET_DEVICE_INFO ioctl failed", e))?;
    if device.vendor_id != 0x1e52 {
        return Err("unsupported PCI vendor id".into());
    }
    if device.device_id != 0xb140 {
        return Err("unsupported PCI device id; only Blackhole is supported by --device".into());
    }
    // Only a translating IOMMU domain confines the device's DMA.
    let bdf = device.bus_dev_fn;
    let sysfs = format!(
        "/sys/bus/pci/devices/{:04x}:{:02x}:{:02x}.{:x}/iommu_group/type",
        device.pci_domain,
        bdf >> 8,
        (bdf >> 3) & 0x1F,
        bdf & 7
    );
    let group = std::fs::read_to_string(&sysfs)
        .map_err(|e| os_error(&format!("{path}: no IOMMU group; tt-lab needs the host IOMMU on"), e))?;
    let domain = group.trim();
    if !matches!(domain, "DMA" | "DMA-FQ") {
        return Err(format!("{path}: IOMMU domain {domain}; tt-lab needs the IOMMU translating, not off or iommu=pt"));
    }
    // The device's DMA doesn't snoop the CPU's caches (drivers before 2.13 never say so).
    if device.flags & DEVICE_INFO_DMA_NONCOHERENT != 0 {
        return Err(format!("{path}: the host's DMA isn't cache-coherent; tt-lab doesn't support such hosts"));
    }
    set_power(&file, POWER_FULL)?;
    // Every TLB window tt-lab configures, allocated to this file: the driver's record of the windows it uses. The
    // fixed layout needs each at its own number.
    let bar4_tlbs = BAR4_FIRST_TLB..BAR4_FIRST_TLB + CHANNEL_COORDS.len() as u32;
    for tlb in (0..BAR0_TLBS).chain(bar4_tlbs) {
        let size = if tlb < BAR4_FIRST_TLB { WINDOW_BYTES } else { DRAM_WINDOW_BYTES };
        let mut allocate = AllocateTlb { size, ..Default::default() };
        kmd(&file, IOCTL_ALLOCATE_TLB, &mut allocate).map_err(|e| os_error("ALLOCATE_TLB ioctl failed", e))?;
        if allocate.id != tlb {
            return Err(format!("the driver gave TLB window {} for {tlb}", allocate.id));
        }
    }
    let mut query = QueryMappings { output_mapping_count: MAPPING_COUNT as u32, ..Default::default() };
    kmd(&file, IOCTL_QUERY_MAPPINGS, &mut query).map_err(|e| os_error("QUERY_MAPPINGS ioctl failed", e))?;
    let find = |id| query.mappings.iter().rev().find(|m| m.mapping_id != MAPPING_UNUSED && m.mapping_id == id);
    let map = |id, name: &str| {
        let Some(mapping) = find(id) else {
            return Err(format!("missing KMD mapping {name}"));
        };
        const PROT_READ_WRITE: i32 = 3;
        const MAP_SHARED: i32 = 1;
        // SAFETY: a new shared mapping of the driver's file at the driver's offset.
        let p = unsafe {
            mmap(
                core::ptr::null_mut(),
                mapping.mapping_size as usize,
                PROT_READ_WRITE,
                MAP_SHARED,
                file.as_raw_fd(),
                mapping.mapping_base as i64,
            )
        };
        if p as isize == -1 {
            return Err(os_error(&format!("cannot mmap KMD mapping {name}"), std::io::Error::last_os_error()));
        }
        Ok(Mapping { map: p as *mut u8, size: mapping.mapping_size })
    };
    let uc = map(MAPPING_RESOURCE0_UC, "resource0_uc")?;
    let wc = map(MAPPING_RESOURCE2_WC, "resource2_wc")?;
    Ok(Device { wc, uc, file })
}

/// Each chip's address of each other chip's tile windows: on silicon, the driver maps the peer's BAR0 for the chip's
/// DMA (until the chip's file closes); on the simulator, the peer's BAR0 itself.
fn map_peer_bars(mut platform: Box<Platform>) -> Result<Box<Platform>, String> {
    let chips = platform.info.chips;
    for src in 0..chips {
        for dst in 0..chips {
            if src == dst {
                continue;
            }
            let mut address = platform.info.bar0[dst];
            if platform.info.silicon {
                let mut peer = MapPeerBar {
                    peer_fd: platform.devices[dst].file.as_raw_fd() as u32,
                    peer_bar_length: PEER_BAR_BYTES as u32,
                    ..Default::default()
                };
                kmd(&platform.devices[src].file, IOCTL_MAP_PEER_BAR, &mut peer)
                    .map_err(|e| os_error(&format!("MAP_PEER_BAR {src} -> {dst} failed"), e))?;
                address = peer.dma_address;
            }
            require_direct_dma(address, PEER_BAR_BYTES)?;
            platform.info.peer_bars[src][dst] = address;
        }
    }
    Ok(platform)
}

/// Blackhole's low PCIe NoC window passes a DMA address straight to the host's IOMMU.
fn require_direct_dma(address: u64, bytes: u64) -> Result<(), String> {
    const LIMIT: u64 = 1 << 58;
    if bytes == 0 || address >= LIMIT || bytes > LIMIT - address {
        return Err("DMA mapping exceeds the Blackhole direct PCIe window".into());
    }
    Ok(())
}

/// Silicon: the driver holds every RISC of the tile at `coord` (x | y << 6) of `chip` in reset once the chip's file
/// closes, however the process ends (a warning if the driver can't).
pub fn reset_on_close(chip: usize, coord: u32) {
    if let Err(e) = reset_cleanup(&platform().devices[chip].file, coord, true) {
        eprintln!("{}", os_error(&format!("warning: could not arm shard 0 reset on close for chip {chip}"), e));
    }
}

/// The driver's write on `file`'s close that holds every RISC of the tile at `coord` in reset, armed or cleared.
fn reset_cleanup(file: &File, coord: u32, enabled: bool) -> std::io::Result<()> {
    let mut cleanup = NocCleanup {
        argsz: 32,
        enabled: enabled.into(),
        x: (coord & 63) as u8,
        y: (coord >> 6) as u8,
        addr: SOFT_RESET_ADDR,
        data: ALL_RISCV_RESET_BITS,
        ..Default::default()
    };
    kmd(file, IOCTL_SET_NOC_CLEANUP, &mut cleanup)
}

/// Silicon: `buffer` pinned for `chip`'s DMA; its address for the chip, or the message if refused.
///
/// # Safety
/// The buffer stays allocated while the platform is open (the chip may write it at any time).
pub unsafe fn pin<T>(chip: usize, buffer: &mut [T]) -> Result<u64, String> {
    let bytes = size_of_val(buffer) as u64;
    let virtual_address = buffer.as_mut_ptr() as u64;
    let mut pin = PinPages { output_size_bytes: 8, virtual_address, size: bytes, ..Default::default() };
    kmd(&platform().devices[chip].file, IOCTL_PIN_PAGES, &mut pin)
        .map_err(|e| os_error("cannot pin host buffer for NOC DMA", e))
        .and_then(|()| require_direct_dma(pin.physical_address, bytes))?;
    Ok(pin.physical_address)
}

/// The simulator: the host memory its chips' DMA reads the embedding table from (`embedding`, if any) and writes the
/// logits to (a vocabulary's floats), and the addresses the chips reach them at.
///
/// # Safety
/// Both stay allocated while the platform is open.
pub unsafe fn sim_dma(embedding: Option<&[u8]>, logits: &mut [f32]) -> (u64, u64) {
    assert_eq!(size_of_val(logits) as u64, LOGITS_BYTES);
    let platform = platform();
    let embedding = embedding.unwrap_or_default();
    platform.embedding.store(embedding.as_ptr() as *mut u8, Ordering::Relaxed);
    platform.embedding_bytes.store(embedding.len() as u64, Ordering::Relaxed);
    platform.logits.store(logits.as_mut_ptr() as *mut u8, Ordering::Relaxed);
    (SIM_EMBEDDING_BASE, SIM_LOGITS_BASE)
}

/// Whether a simulated chip's DMA of `size` bytes at `paddr` targets a chip's tile windows (a peer), not host memory.
fn sim_peer(platform: &Platform, paddr: u64, size: u32) -> bool {
    let size = u64::from(size);
    let bars = &platform.info.bar0[..platform.info.chips];
    bars.iter().any(|&base| paddr >= base && size <= PEER_BAR_BYTES && paddr - base <= PEER_BAR_BYTES - size)
}

/// libttsim's DMA read of host memory: a peer's windows, or the embedding table.
unsafe extern "C" fn sim_dma_read(paddr: u64, dst: *mut c_void, size: u32) {
    let platform = platform();
    let sim = platform.sim.as_ref().unwrap();
    if sim_peer(platform, paddr, size) {
        // SAFETY: libttsim's buffer of `size` bytes.
        unsafe { (sim.read)(paddr, dst, size) };
        return;
    }
    let base = platform.embedding.load(Ordering::Relaxed);
    let bytes = platform.embedding_bytes.load(Ordering::Relaxed);
    let at = paddr.wrapping_sub(SIM_EMBEDDING_BASE);
    if base.is_null() || paddr < SIM_EMBEDDING_BASE || at > bytes || u64::from(size) > bytes - at {
        panic!("device read host memory outside the embedding table");
    }
    // SAFETY: inside the table sim_dma gave; `dst` is libttsim's buffer of `size` bytes.
    unsafe { core::ptr::copy_nonoverlapping(base.add(at as usize), dst as *mut u8, size as usize) };
}

/// libttsim's DMA write of host memory: a peer's windows, or the logits buffer.
unsafe extern "C" fn sim_dma_write(paddr: u64, src: *const c_void, size: u32) {
    let platform = platform();
    let sim = platform.sim.as_ref().unwrap();
    if sim_peer(platform, paddr, size) {
        // SAFETY: libttsim's buffer of `size` bytes.
        unsafe { (sim.write)(paddr, src, size) };
        return;
    }
    let base = platform.logits.load(Ordering::Relaxed);
    let at = paddr.wrapping_sub(SIM_LOGITS_BASE);
    if base.is_null() || paddr < SIM_LOGITS_BASE || at > LOGITS_BYTES || u64::from(size) > LOGITS_BYTES - at {
        panic!("device wrote host memory outside the logits buffer");
    }
    // SAFETY: inside the buffer sim_dma gave; `src` is libttsim's buffer of `size` bytes.
    unsafe { core::ptr::copy_nonoverlapping(src as *const u8, base.add(at as usize), size as usize) };
}

// -------------------------------------------------------------------------------------------------------------------
// Reads and writes of the chips' BARs.

/// The mapped address of `size` bytes at host address `paddr`, and whether it is write-combining (BAR4); none outside
/// the mapped BARs.
fn silicon_target(platform: &Platform, paddr: u64, size: u32) -> Option<(*mut u8, bool)> {
    let chip = (paddr >> 36) as usize;
    if chip >= platform.info.chips {
        panic!("PCI access to an unopened chip");
    }
    let device = &platform.devices[chip];
    let size = u64::from(size);
    let inside =
        |mapping: &Mapping, base: u64| paddr >= base && size <= mapping.size && paddr - base <= mapping.size - size;
    if inside(&device.uc, platform.info.bar0[chip]) {
        // SAFETY: inside the mapping.
        return Some((unsafe { device.uc.map.add((paddr - platform.info.bar0[chip]) as usize) }, false));
    }
    if inside(&device.wc, platform.info.bar4[chip]) {
        // SAFETY: inside the mapping.
        return Some((unsafe { device.wc.map.add((paddr - platform.info.bar4[chip]) as usize) }, true));
    }
    None
}

/// `size` bytes from a BAR, unfenced: whole words when everything is word-aligned, else bytes.
///
/// # Safety
/// `src` is `size` mapped bytes and `dst` `size` writable ones.
unsafe fn copy_from_mmio(dst: *mut u8, src: *const u8, size: usize) {
    // SAFETY: the caller's contract; the word accesses only when aligned.
    unsafe {
        if (dst as usize | src as usize | size) & 3 == 0 {
            for i in 0..size / 4 {
                *(dst as *mut u32).add(i) = core::ptr::read_volatile((src as *const u32).add(i));
            }
        } else {
            for i in 0..size {
                *dst.add(i) = core::ptr::read_volatile(src.add(i));
            }
        }
    }
}

/// # Safety
/// `dst` is `size` mapped bytes and `src` `size` readable ones.
unsafe fn copy_to_mmio(dst: *mut u8, src: *const u8, size: usize) {
    // SAFETY: the caller's contract; the word accesses only when aligned.
    unsafe {
        if (dst as usize | src as usize | size) & 3 == 0 {
            for i in 0..size / 4 {
                core::ptr::write_volatile((dst as *mut u32).add(i), *(src as *const u32).add(i));
            }
        } else {
            for i in 0..size {
                core::ptr::write_volatile(dst.add(i), *src.add(i));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
type Wide = core::arch::x86_64::__m256i;
#[cfg(not(target_arch = "x86_64"))]
type Wide = [u128; 2];

/// To a write-combining BAR: up to 32-byte alignment in words (or bytes), then 32-byte stores, then the rest.
///
/// # Safety
/// As copy_to_mmio.
unsafe fn copy_to_wc(mut dst: *mut u8, mut src: *const u8, mut size: usize) {
    // SAFETY: the caller's contract; each access stays inside the `size` bytes left.
    unsafe {
        while dst as usize & 31 != 0 && size >= 32 {
            if (dst as usize | src as usize) & 3 == 0 {
                core::ptr::write_volatile(dst as *mut u32, *(src as *const u32));
                (dst, src, size) = (dst.add(4), src.add(4), size - 4);
            } else {
                core::ptr::write_volatile(dst, *src);
                (dst, src, size) = (dst.add(1), src.add(1), size - 1);
            }
        }
        if dst as usize & 31 == 0 && size >= 32 {
            let vectors = size / 32;
            for i in 0..vectors {
                let value = core::ptr::read_unaligned((src as *const Wide).add(i));
                core::ptr::write_volatile((dst as *mut Wide).add(i), value);
            }
            let bytes = vectors * 32;
            (dst, src, size) = (dst.add(bytes), src.add(bytes), size - bytes);
        }
        if size != 0 {
            copy_to_mmio(dst, src, size);
        }
    }
}

/// `dst.len()` bytes from host address `paddr` (a chip's BAR) into `dst`, unfenced; false outside the mapped BARs.
fn read(platform: &Platform, paddr: u64, dst: &mut [u8]) -> bool {
    let size = dst.len() as u32;
    match &platform.sim {
        // SAFETY: `dst` is `size` writable bytes.
        Some(sim) => unsafe { (sim.read)(paddr, dst.as_mut_ptr() as *mut c_void, size) },
        None => match silicon_target(platform, paddr, size) {
            // SAFETY: `size` mapped bytes, and `dst`.
            Some((p, _)) => unsafe { copy_from_mmio(dst.as_mut_ptr(), p, size as usize) },
            None => return false,
        },
    }
    true
}

/// `src` to host address `paddr` (a chip's BAR), unfenced; false outside the mapped BARs.
fn write(platform: &Platform, paddr: u64, src: &[u8]) -> bool {
    let size = src.len() as u32;
    match &platform.sim {
        // SAFETY: `src` is `size` readable bytes.
        Some(sim) => unsafe { (sim.write)(paddr, src.as_ptr() as *const c_void, size) },
        None => match silicon_target(platform, paddr, size) {
            // SAFETY: `size` mapped bytes, and `src`.
            Some((p, true)) => unsafe { copy_to_wc(p, src.as_ptr(), size as usize) },
            // SAFETY: as above.
            Some((p, false)) => unsafe { copy_to_mmio(p, src.as_ptr(), size as usize) },
            None => return false,
        },
    }
    true
}

/// A word's bytes, aligned so that a BAR access moves them as one word (copy_from_mmio, copy_to_mmio).
#[repr(align(4))]
struct Word([u8; 4]);

/// `dst.len()` bytes at host address `paddr` (a chip's BAR), read after every earlier access and before every later
/// read of host memory; false outside the mapped BARs.
fn read_fenced(paddr: u64, dst: &mut [u8]) -> bool {
    let platform = platform();
    let silicon = platform.info.silicon;
    if silicon {
        fence_before_read();
    }
    let done = read(platform, paddr, dst);
    if silicon {
        fence_after_read();
    }
    done
}

/// `src` to host address `paddr` (a chip's BAR), ordered before every later write; false outside the mapped BARs.
fn write_fenced(paddr: u64, src: &[u8]) -> bool {
    let platform = platform();
    let done = write(platform, paddr, src);
    if platform.info.silicon {
        fence_after_write();
    }
    done
}

/// Host address of a tile's L1 byte `addr` through its window: a shard's (`slot` 0) or one of its helpers' (1 +
/// helper).
fn l1_addr(shard: usize, slot: usize, addr: u32) -> u64 {
    let chip = shard / TILES_PER_CHIP;
    let platform = platform();
    assert!(chip < platform.info.chips, "PCI access to an unopened chip");
    let local = (shard % TILES_PER_CHIP) as u64;
    let window = match slot {
        0 => local * 2,
        _ => PARTNER_WINDOW + ((slot as u64 - 1) * TILES_PER_CHIP as u64 + local) * 2,
    };
    platform.info.bar0[chip] + window * WINDOW_BYTES + u64::from(addr)
}

/// Host address of a tile register (its tile-side address `addr`) through the tile's register window.
fn reg_addr(shard: usize, slot: usize, addr: u32) -> u64 {
    l1_addr(shard, slot, 0) + WINDOW_BYTES + u64::from(addr) - REG_WINDOW_BASE
}

// The MMIO fences (the host's accesses to a chip's BARs, uncached and write-combining, against each other and against
// host memory the chip reads or writes by DMA). Not atomic fences: those order only cacheable memory between threads
// (aarch64 DMB ISH, riscv64 FENCE RW,RW, nothing at all on x86 for acquire and release), never device accesses.
// x86-64: write-combining stores are weakly ordered (SDM vol. 3A, "Memory Ordering" and "Methods of Caching
// Available"), so SFENCE after them and MFENCE before a read; the rest is ordered already, so the read barrier only
// stops the compiler. aarch64: Normal non-cacheable (write-combining) stores are weakly ordered and Device memory is
// Outer Shareable (Arm ARM, "The AArch64 Application Level Memory Model"), so the barriers are DMBs to the outer
// shareable domain. riscv64: accesses to a BAR are device input and output (I, O) to FENCE, and with PBMT=NC both
// I/O and main memory (unprivileged ISA, FENCE; privileged ISA, Svpbmt), so each FENCE names I/O and memory in both
// sets. Each is a compiler barrier too (no `nomem`).

/// After writes to a BAR (and any host memory the chip will read), before a later write the chip may act on.
fn fence_after_write() {
    // SAFETY: a fence instruction.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        core::arch::asm!("sfence", options(nostack, preserves_flags));
        #[cfg(target_arch = "aarch64")]
        core::arch::asm!("dmb oshst", options(nostack, preserves_flags));
        #[cfg(target_arch = "riscv64")]
        core::arch::asm!("fence ow, ow", options(nostack, preserves_flags));
    }
}

/// Before a read from a BAR: no earlier write, to a BAR or to memory, may pass it.
fn fence_before_read() {
    // SAFETY: a fence instruction.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        core::arch::asm!("mfence", options(nostack, preserves_flags));
        #[cfg(target_arch = "aarch64")]
        core::arch::asm!("dmb osh", options(nostack, preserves_flags));
        #[cfg(target_arch = "riscv64")]
        core::arch::asm!("fence iorw, iorw", options(nostack, preserves_flags));
    }
}

/// After a read from a BAR, before reading host memory the chip wrote by DMA ahead of the value read (its logits once
/// the completion word says done).
fn fence_after_read() {
    // SAFETY: a fence instruction, or on x86-64 none (a compiler barrier).
    unsafe {
        #[cfg(target_arch = "x86_64")]
        core::arch::asm!("", options(nostack, preserves_flags));
        #[cfg(target_arch = "aarch64")]
        core::arch::asm!("dmb oshld", options(nostack, preserves_flags));
        #[cfg(target_arch = "riscv64")]
        core::arch::asm!("fence ir, ir", options(nostack, preserves_flags));
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "riscv64")))]
compile_error!("no MMIO fences for this architecture");

// -------------------------------------------------------------------------------------------------------------------
// The weights' copies (hf.rs's upload) and the tiles they may use: a chip's DRAM through its BAR4, and an idle tile's
// L1 and registers through the two BAR0 windows past the shards' (pointed at the tile first), each access fenced as
// read_fenced and write_fenced fence it.

const TLB_CFG_BASE: u64 = 0x1FC0_0000;
const SCRATCH_WINDOW: u32 = 2 * TILES_PER_CHIP as u32;
const DRAM_WINDOW_BYTES: u64 = 4 << 30;
const OUTSIDE_BARS: &str = "silicon PCI memory address is outside mapped BARs";

fn bar_write(paddr: u64, bytes: &[u8]) -> Result<(), String> {
    if write_fenced(paddr, bytes) { Ok(()) } else { Err(OUTSIDE_BARS.into()) }
}

fn bar_read_into(paddr: u64, out: &mut [u8]) -> Result<(), String> {
    if read_fenced(paddr, out) { Ok(()) } else { Err(OUTSIDE_BARS.into()) }
}

fn bar_read(paddr: u64) -> Result<u32, String> {
    let mut value = [0u8; 4];
    bar_read_into(paddr, &mut value)?;
    Ok(u32::from_le_bytes(value))
}

fn bar0(chip: usize) -> Result<u64, String> {
    let info = &platform().info;
    if chip < info.chips { Ok(info.bar0[chip]) } else { Err("PCI access to an unopened chip".into()) }
}

/// A TLB's three configuration words on `chip`.
fn write_tlb(chip: usize, tlb: u32, words: [u32; 3]) -> Result<(), String> {
    let cfg = bar0(chip)? + TLB_CFG_BASE + u64::from(tlb * 3) * 4;
    for (i, word) in words.into_iter().enumerate() {
        bar_write(cfg + 4 * i as u64, &word.to_le_bytes())?;
    }
    Ok(())
}

/// BAR0 window `window` of `chip` onto tile `coord`'s addresses from `local_addr` (a multiple of its 2 MiB).
fn configure_window(chip: usize, window: u32, coord: u32, local_addr: u64) -> Result<(), String> {
    let bits = local_addr >> 21;
    write_tlb(chip, window, [bits as u32, (bits >> 32) as u32 | (coord << 11), 0])
}

/// The host address of DRAM `channel` (chip * 8 + its own) at `offset`.
fn dram_addr(channel: u32, offset: u64) -> Result<u64, String> {
    let info = &platform().info;
    let chip = channel as usize / 8;
    if chip >= info.chips {
        return Err("PCI access to an unopened chip".into());
    }
    Ok(info.bar4[chip] + u64::from(channel % 8) * DRAM_WINDOW_BYTES + offset)
}

/// `bytes` to DRAM `channel` at `offset`, 64 MiB at a time.
pub fn write_dram(channel: u32, offset: u64, bytes: &[u8]) -> Result<(), String> {
    let base = dram_addr(channel, offset)?;
    for (i, chunk) in bytes.chunks(64 << 20).enumerate() {
        bar_write(base + (i as u64) * (64 << 20), chunk)?;
    }
    Ok(())
}

/// DRAM `channel` at `offset` into `out`, in one read.
pub fn read_dram(channel: u32, offset: u64, out: &mut [u8]) -> Result<(), String> {
    bar_read_into(dram_addr(channel, offset)?, out)
}

/// A shard's L1 from `addr` into `out`, in one read.
pub fn read_l1(shard: usize, addr: u32, out: &mut [u8]) -> Result<(), String> {
    bar_read_into(l1_addr(shard, 0, addr), out)
}

/// Every idle tile started on `image`'s boot code (its bytes below TT_PARK_END, around the ARC firmware's scratch, with
/// TT_BOOT_SOFT_RESET_ADDR's value, and a zero word at TT_PARK_END), BRISC let go: it parks the TRISCs, then waits or
/// holds itself (every RISC held again by stop_idle). The tiles' L1 from IDLE_L1_FREE is left alone.
pub fn start_idle(image: &[u8]) {
    let Some(idle) = platform().idle.get() else { return };
    let scratch_end = (TT_L1_ARC_FW_SCRATCH_ADDR + TT_L1_ARC_FW_SCRATCH_SIZE) as usize;
    let mut boot = image[..TT_L1_ARC_FW_SCRATCH_ADDR as usize].to_vec();
    let soft_reset = if silicon() { 0x40000u32 } else { 0x40800 }; // under ttsim BRISC holds itself
    boot[TT_BOOT_SOFT_RESET_ADDR as usize..][..4].copy_from_slice(&soft_reset.to_le_bytes());
    for (chip, tiles) in idle.iter().enumerate() {
        for &coord in tiles {
            let started = (|| {
                write_idle_reset(chip, coord, ALL_RISCV_RESET_BITS)?;
                write_idle_l1(chip, coord, 0, &boot)?;
                write_idle_l1(chip, coord, scratch_end as u32, &image[scratch_end..TT_PARK_END as usize])?;
                write_idle_l1(chip, coord, TT_PARK_END, &[0; 4])?;
                write_idle_reset(chip, coord, ALL_RISCV_RESET_BITS & !u64::from(BRISC_RESET))
            })();
            assert!(started.is_ok());
        }
    }
}

/// Every RISC of every idle tile back in reset, each reset landed.
pub fn stop_idle() {
    let Some(idle) = platform().idle.get() else { return };
    for (chip, tiles) in idle.iter().enumerate() {
        for &coord in tiles {
            assert!(write_idle_reset(chip, coord, ALL_RISCV_RESET_BITS).is_ok());
        }
    }
}

/// `bytes` to an idle tile's L1 at `addr`, read back through the window so they have landed (writes through one
/// window can land out of order, and a read is answered only after them).
pub fn write_idle_l1(chip: usize, coord: u32, addr: u32, bytes: &[u8]) -> Result<(), String> {
    configure_window(chip, SCRATCH_WINDOW, coord, 0)?;
    let at = bar0(chip)? + u64::from(SCRATCH_WINDOW) * WINDOW_BYTES + u64::from(addr);
    bar_write(at, bytes)?;
    bar_read(at).map(|_| ())
}

/// A tile's soft reset register through scratch window 1, set to `value` and read back so it has landed.
fn write_idle_reset(chip: usize, coord: u32, value: u64) -> Result<(), String> {
    configure_window(chip, SCRATCH_WINDOW + 1, coord, REG_WINDOW_BASE)?;
    let reset = bar0(chip)? + u64::from(SCRATCH_WINDOW + 1) * WINDOW_BYTES + SOFT_RESET_ADDR - REG_WINDOW_BASE;
    bar_write(reset, &(value as u32).to_le_bytes())?;
    bar_read(reset).map(|_| ())
}

/// The unharvested Tensix tiles no shard or helper of `mesh` uses, each chip's (TTLAB_EXTRA_HARVEST's columns
/// harvested too), with their RISCs held in reset; every unharvested tile is clocked. Prints the layout.
pub fn idle_tiles(mesh: &Mesh) -> Result<IdleTiles, String> {
    let mut idle = IdleTiles { tiles: Default::default(), next: [0; MAX_CHIPS] };
    let peers = mesh.shards.min(TILES_PER_CHIP);
    for chip in 0..mesh.chips {
        let shard = chip * peers;
        let reg = |offset: u32| bar_read(reg_addr(shard, 0, 0xFFB2_0000 + offset));
        let translated_x = |x: u32| reg(0x118 + x / 6 * 4).map(|word| (word >> (x % 6 * 5)) & 31);
        let harvested = reg(0x108)? | extra_harvest(chip)?;
        let rows_off = reg(0x110)?;
        if reg(0x100)? & (1 << 14) == 0 {
            return Err("unexpected worker coordinate translation configuration".into());
        }
        for y in 2..=11u32 {
            for x in [1u32, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16] {
                let physical = translated_x(x)?;
                let coord = x | (y << 6);
                let mut skip = !(1..=16).contains(&physical)
                    || physical == 8
                    || physical == 9
                    || harvested & (1 << physical) != 0
                    || rows_off & (1 << y) != 0;
                for local in 0..peers {
                    skip |= mesh.worker(chip, local) == coord;
                    for helper in 0..mesh.helpers {
                        skip |= mesh.helper(chip, local, helper) == coord;
                    }
                }
                if skip {
                    continue;
                }
                write_idle_reset(chip, coord, ALL_RISCV_RESET_BITS)?;
                idle.tiles[chip].push((coord, IDLE_L1_FREE));
            }
        }
    }
    let _ = platform().idle.set(idle.tiles.each_ref().map(|tiles| tiles.iter().map(|&(coord, _)| coord).collect()));
    let chips = mesh.chips;
    eprintln!(
        "layout: {chips} chip{}, {peers} worker tiles a chip with {} helper tiles each, {} idle tiles on chip 0",
        if chips == 1 { "" } else { "s" },
        mesh.helpers,
        idle.tiles[0].len()
    );
    Ok(idle)
}

// The tiles' placement on the open platform: each local shard's row, DRAM channel and the endpoint it reaches that
// channel through, each chip's worker column (aligned with the PCIe tile when chips exchange through it) and its
// helpers' columns (the usable ones nearest, in ring order), the BAR0 windows onto them and BAR4's onto the channels.

/// Each local shard's row, its own DRAM channel and that channel's endpoint, in translated coordinates. Shard 0
/// reaches physical DRAM row 1; the other endpoints are on their shard's row, keeping bulk responses on separate rows.
const SHARD_ROWS: [u32; TILES_PER_CHIP] = [2, 3, 4, 5, 6, 8, 10, 11];
const SHARD_CHANNELS: [u32; TILES_PER_CHIP] = [0, 1, 2, 3, 7, 6, 5, 4];
const SHARD_ENDPOINTS: [u32; TILES_PER_CHIP] =
    [17 | 13 << 6, 17 | 17 << 6, 17 | 19 << 6, 17 | 21 << 6, 18 | 23 << 6, 18 | 20 << 6, 18 | 16 << 6, 18 | 14 << 6];
/// A chip's DRAM channels' coordinates.
const CHANNEL_COORDS: [u32; 8] =
    [17 | 12 << 6, 17 | 15 << 6, 17 | 18 << 6, 17 | 21 << 6, 18 | 12 << 6, 18 | 15 << 6, 18 | 18 << 6, 18 | 21 << 6];

/// The shards own distinct DRAM channels and rows, each with its channel's endpoint.
const fn shards_hold() -> bool {
    let dram_rows = [0, 1, 11, 2, 10, 3, 9, 4, 8, 5, 7, 6];
    let mut i = 0;
    while i < TILES_PER_CHIP {
        let (channel, endpoint) = (SHARD_CHANNELS[i], SHARD_ENDPOINTS[i]);
        let y = endpoint >> 6;
        let row = if i == 0 { 1 } else { SHARD_ROWS[i] };
        if y < 12
            || y >= 24
            || endpoint & 63 != 17 + channel / 4
            || (y - 12) / 3 != channel % 4
            || dram_rows[y as usize - 12] != row
        {
            return false;
        }
        let mut j = 0;
        while j < i {
            if channel == SHARD_CHANNELS[j] || SHARD_ROWS[i] == SHARD_ROWS[j] {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}
const _: () = assert!(shards_hold());

const BAR4_FIRST_TLB: u32 = 202;
/// Helpers a shard at most: each takes two BAR0 windows a local shard past the idle tiles', below BAR4's.
const MAX_HELPERS: usize = (BAR4_FIRST_TLB as usize - PARTNER_WINDOW as usize) / (2 * TILES_PER_CHIP);
const _: () = assert!(TT_MAX_HELPERS as usize <= MAX_HELPERS);
/// The BAR0 windows in use: the shards', the two idle tiles' and the helpers'.
const BAR0_TLBS: u32 = PARTNER_WINDOW as u32 + 2 * (TT_MAX_HELPERS * TILES_PER_CHIP as u32);
/// The physical Tensix columns.
const COLUMNS: [u32; 14] = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16];

/// Environment variable `name`'s number in `range`, or `default` if it is unset; the message if it is anything else.
fn env_number(name: &str, default: u32, range: std::ops::RangeInclusive<u32>) -> Result<u32, String> {
    let Ok(text) = std::env::var(name) else { return Ok(default) };
    match text.trim().parse() {
        Ok(value) if range.contains(&value) => Ok(value),
        _ => Err(format!("{name} must be {} to {}", range.start(), range.end())),
    }
}

/// The helpers' threshold in runs (TT_L1_HELPER_RUNS_ADDR: TT_HELPER_RUNS_DEFAULT, or TTLAB_HELPER_RUNS).
pub fn helper_runs() -> Result<u32, String> {
    env_number("TTLAB_HELPER_RUNS", TT_HELPER_RUNS_DEFAULT, 1..=1024)
}

/// Physical Tensix columns of `chip` to treat as harvested on top of the firmware's mask: TTLAB_EXTRA_HARVEST,
/// comma-separated DEVICE:COLUMN pairs (e.g. "1:2,3:14"), DEVICE the /dev/tenstorrent index (with --sim, the
/// simulator's chip index). It can only take columns away.
fn extra_harvest(chip: usize) -> Result<u32, String> {
    let text = std::env::var("TTLAB_EXTRA_HARVEST").unwrap_or_default();
    let refuse = || format!("TTLAB_EXTRA_HARVEST must be DEVICE:COLUMN pairs separated by commas, not \"{text}\"");
    // Decimal digits only (parse alone also takes a sign).
    let number = |field: &str| {
        let digits = field.bytes().all(|b| b.is_ascii_digit());
        field.parse::<u32>().ok().filter(|_| digits).ok_or_else(refuse)
    };
    let mut mask = 0;
    let mut rest = &text[..];
    while !rest.is_empty() {
        let (pair, next) = rest.split_once(',').unwrap_or((rest, ""));
        let (device, column) = pair.split_once(':').ok_or_else(refuse)?;
        let (device, column) = (number(device)?, number(column)?);
        if !(1..=16).contains(&column) || column == 8 || column == 9 {
            return Err(format!("TTLAB_EXTRA_HARVEST column {column} is not a physical Tensix column (1-7, 10-16)"));
        }
        if device == platform().info.device_ids[chip] {
            mask |= 1 << column;
        }
        rest = next;
    }
    Ok(mask)
}

/// Every shard's and helper's two BAR0 windows (L1, registers).
fn configure_tile_windows(mesh: &Mesh) -> Result<(), String> {
    for shard in 0..mesh.shards {
        let (chip, local) = (shard / TILES_PER_CHIP, shard % TILES_PER_CHIP);
        configure_window(chip, (local * 2) as u32, mesh.worker(chip, local), 0)?;
        configure_window(chip, (local * 2 + 1) as u32, mesh.worker(chip, local), REG_WINDOW_BASE)?;
        for helper in 0..mesh.helpers {
            let window = PARTNER_WINDOW as u32 + ((helper * TILES_PER_CHIP + local) * 2) as u32;
            configure_window(chip, window, mesh.helper(chip, local, helper), 0)?;
            configure_window(chip, window + 1, mesh.helper(chip, local, helper), REG_WINDOW_BASE)?;
        }
    }
    Ok(())
}

/// Each chip's worker and helper columns, checked tile by tile through the bootstrap register window, then the tile
/// windows on them.
fn place_workers(mesh: &mut Mesh) -> Result<(), String> {
    // One chip has no couriers: its workers take the first usable column.
    let one_chip = mesh.chips == 1;
    for chip in 0..mesh.chips {
        let shard = chip * TILES_PER_CHIP;
        let reg = |offset: u32| bar_read(reg_addr(shard, 0, 0xFFB2_0000 + offset));
        let translated_x = |x: u32| reg(0x118 + x / 6 * 4).map(|word| (word >> (x % 6 * 5)) & 31);
        if reg(0x100)? & (1 << 14) == 0 || reg(0x150)? != 0 || reg(0x154)? != 3 {
            return Err("unexpected worker coordinate translation configuration".into());
        }
        let pcie_column = translated_x(19)?;
        let extra = extra_harvest(chip)?;
        let harvested = reg(0x108)? | extra;
        let extra_note = if extra != 0 { " with TTLAB_EXTRA_HARVEST" } else { "" };
        let usable = |x: u32| -> Result<bool, String> {
            let physical = translated_x(x)?;
            Ok((1..=16).contains(&physical) && physical != 8 && physical != 9 && harvested & (1 << physical) == 0)
        };
        let (mut column, mut fallback) = (0, 0);
        for x in COLUMNS {
            if !usable(x)? {
                continue;
            }
            if fallback == 0 {
                fallback = x;
            }
            if !one_chip && translated_x(x)? == pcie_column {
                column = x;
            }
        }
        if column == 0 {
            if fallback == 0 {
                return Err(format!("no active Tensix column available{extra_note}"));
            }
            column = fallback;
            if !one_chip {
                eprintln!(
                    "warning: chip {chip} PCIe-aligned physical Tensix column {pcie_column} is unavailable \
                     (harvested); using logical column {column} (physical {}), which may reduce PCIe performance",
                    translated_x(column)?
                );
            }
        }
        let physical = translated_x(column)?;
        mesh.worker_columns[chip] = column;
        // The helper tiles' columns: the usable ones physically nearest the workers', nearest first.
        let distance = |x: u32| translated_x(x).map(|t| (t as i32 - physical as i32).unsigned_abs());
        let mut group = vec![column];
        for helper in 0..mesh.helpers {
            let mut partner = 0;
            for x in COLUMNS {
                if usable(x)? && !group.contains(&x) && (partner == 0 || distance(x)? < distance(partner)?) {
                    partner = x;
                }
            }
            if partner == 0 {
                let helpers = mesh.helpers;
                return Err(format!("not enough active Tensix columns for {helpers} helper tiles a shard{extra_note}"));
            }
            mesh.helper_columns[chip][helper] = partner;
            group.push(partner);
        }
        // The strip chain runs worker -> helper 0 -> helper 1 ... in ring order from the worker, so that no hop goes
        // back round the whole ring: on NOC 0 east (+x) across chips, on NOC 1 west on one chip (the firmware), where
        // its hops then share no link with the DRAM read requests and responses that NOC 0 carries along the row.
        let mut ring = Vec::new();
        for &x in &mesh.helper_columns[chip][..mesh.helpers] {
            let t = translated_x(x)?;
            ring.push((if one_chip { (physical + 17 - t) % 17 } else { (t + 17 - physical) % 17 }, x));
        }
        ring.sort_by_key(|&(distance, _)| distance);
        for (helper, (_, x)) in ring.into_iter().enumerate() {
            mesh.helper_columns[chip][helper] = x;
        }
        if extra != 0 {
            let device = platform().info.device_ids[chip];
            eprintln!(
                "chip {chip} (device {device}): TTLAB_EXTRA_HARVEST mask 0x{extra:x}; workers in physical column \
                 {physical}"
            );
        }
        for local in 0..TILES_PER_CHIP {
            for &x in &group {
                let coord = (SHARD_ROWS[local] << 6) | x;
                let tile_physical = translated_x(x)?;
                configure_window(chip, 1, coord, REG_WINDOW_BASE)?;
                if reg(0x44)? & 4095 != (coord & !63) | tile_physical
                    || reg(0x148)? & 4095 != coord
                    || reg(0x108)? & (1 << tile_physical) != 0
                    || reg(0x110)? & (1 << (coord >> 6)) != 0
                {
                    return Err("worker placement failed physical/logical/harvesting verification".into());
                }
            }
        }
    }
    configure_tile_windows(mesh)
}

/// The open platform's tiles placed for `shards` shards (8 a chip; a valid count): the windows set up, the placement
/// as tt_backend.rs takes it.
pub fn place(shards: usize) -> Result<Mesh, String> {
    let info = &platform().info;
    let chips = shards / TILES_PER_CHIP;
    let mut mesh = Mesh {
        shards,
        chips,
        helpers: helpers(shards as u32) as usize,
        helper_runs: helper_runs()?,
        rows: SHARD_ROWS,
        channel_coords: CHANNEL_COORDS,
        shard_channels: SHARD_CHANNELS,
        shard_endpoints: SHARD_ENDPOINTS,
        worker_columns: [1; MAX_CHIPS],
        helper_columns: [[0; TT_MAX_HELPERS as usize]; MAX_CHIPS],
        peer_bars: info.peer_bars,
    };
    configure_tile_windows(&mesh)?;
    place_workers(&mut mesh)?;
    for chip in 0..chips {
        for (channel, &coord) in CHANNEL_COORDS.iter().enumerate() {
            write_tlb(chip, BAR4_FIRST_TLB + channel as u32, [0, coord, 0])?;
        }
    }
    Ok(mesh)
}

// The device protocol's primitives (tt_backend.rs's only way to the tiles; fwcheck's trusted layer for the host): a
// tile's L1 and registers unfenced, the fences (nothing on the simulator), the simulator's clock, the host's monotonic
// clock. An address outside the BARs panics.

pub fn l1_store(shard: usize, slot: usize, addr: u32, words: &[u32]) {
    // SAFETY: the words' bytes (every bit pattern is a u8).
    let bytes = unsafe { core::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4) };
    l1_store_bytes(shard, slot, addr, bytes)
}

pub fn l1_store_bytes(shard: usize, slot: usize, addr: u32, bytes: &[u8]) {
    assert!(write(platform(), l1_addr(shard, slot, addr), bytes));
}

pub fn reg_store(shard: usize, slot: usize, addr: u32, value: u32) {
    assert!(write(platform(), reg_addr(shard, slot, addr), &Word(value.to_ne_bytes()).0));
}

fn load(paddr: u64) -> u32 {
    let mut value = Word([0; 4]);
    assert!(read(platform(), paddr, &mut value.0));
    u32::from_ne_bytes(value.0)
}

pub fn reg_load(shard: usize, slot: usize, addr: u32) -> u32 {
    load(reg_addr(shard, slot, addr))
}

pub fn l1_load(shard: usize, slot: usize, addr: u32) -> u32 {
    load(l1_addr(shard, slot, addr))
}

pub fn fence_after_store() {
    if platform().info.silicon {
        fence_after_write();
    }
}

pub fn fence_before_load() {
    if platform().info.silicon {
        fence_before_read();
    }
}

pub fn fence_after_load() {
    if platform().info.silicon {
        fence_after_read();
    }
}

pub fn clock(cycles: u32) {
    if let Some(sim) = &platform().sim {
        // SAFETY: libttsim's clock.
        unsafe { (sim.clock)(cycles) }
    }
}

pub fn now_ns() -> u64 {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    ORIGIN.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

// -------------------------------------------------------------------------------------------------------------------
// The checkpoint's files (safetensors.rs).

/// A file mapped read-only and private: its pages are the page cache's, which the kernel can drop and read again (the
/// file must not change while it is mapped). Unmapped when dropped.
pub struct FileMapping(Mapping);

impl FileMapping {
    /// The first `size` (> 0) bytes of `file`.
    pub fn new(file: &File, size: usize) -> std::io::Result<FileMapping> {
        const PROT_READ: i32 = 1;
        const MAP_PRIVATE: i32 = 2;
        // SAFETY: a new private, read-only mapping of the file.
        let p = unsafe { mmap(core::ptr::null_mut(), size, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
        if p as isize == -1 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(FileMapping(Mapping { map: p as *mut u8, size: size as u64 }))
    }

    pub fn bytes(&self) -> &[u8] {
        // SAFETY: the mapping is readable for its size while it lives, and nothing writes it.
        unsafe { core::slice::from_raw_parts(self.0.map, self.0.size as usize) }
    }

    /// Drops bytes `begin`..`end`'s pages, rounded out to whole pages, from this process (MADV_DONTNEED): a later read
    /// faults the same bytes back in from the page cache or the file.
    pub fn release(&self, begin: usize, end: usize) -> std::io::Result<()> {
        const SC_PAGESIZE: i32 = 30;
        const MADV_DONTNEED: i32 = 4;
        // SAFETY: a query of the C library.
        let page = unsafe { sysconf(SC_PAGESIZE) } as usize;
        let base = self.0.map as usize;
        // The mapping starts on a page, so rounding down stays inside it.
        let first = (base + begin) & !(page - 1);
        let last = (base + self.0.size as usize).min((base + end + page - 1) & !(page - 1));
        // SAFETY: whole pages of this mapping, whose bytes read the same after (the file doesn't change).
        if unsafe { madvise(first as *mut c_void, last - first, MADV_DONTNEED) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }
}

// -------------------------------------------------------------------------------------------------------------------
// Prompts forked from the loaded simulator.

/// Called once the weights are loaded. With one prompt, returns 0. With several, forks a child per prompt, at most
/// `jobs` at a time, and returns the prompt's index in each child. The parent waits for every child, prints each one's
/// output in prompt order (children write to it directly when jobs is 1), and exits: 0 if every child did, 1 if not.
/// The message if a fork or wait failed.
pub fn fork_prompts(count: usize, jobs: usize) -> Result<usize, String> {
    if count == 1 {
        return Ok(0);
    }
    const SIGKILL: i32 = 9;
    const PR_SET_PDEATHSIG: i32 = 1;
    let mut pids = vec![0i32; count];
    // With jobs > 1, each child's stdout and stderr: memfds the parent prints once the child is done.
    let mut outputs: Vec<Option<[File; 2]>> = (0..count).map(|_| None).collect();
    let mut statuses: Vec<Option<ExitStatus>> = vec![None; count];
    let memfd = |name: &CStr| {
        // SAFETY: a NUL-terminated name.
        let fd = unsafe { memfd_create(name.as_ptr(), 0) };
        if fd < 0 {
            return Err(os_error("memfd_create failed", std::io::Error::last_os_error()));
        }
        // SAFETY: the new descriptor is this File's alone.
        Ok(unsafe { File::from_raw_fd(fd) })
    };
    // SAFETY: the C library's calls on the process and its children.
    unsafe {
        let parent = getpid();
        let (mut started, mut running, mut printed, mut failed) = (0, 0, 0, 0);
        flush_all();
        while printed < count {
            while running < jobs && started < count {
                if jobs > 1 {
                    outputs[started] = Some([memfd(c"stdout")?, memfd(c"stderr")?]);
                }
                let pid = fork();
                if pid < 0 {
                    return Err(os_error("fork failed", std::io::Error::last_os_error()));
                }
                if pid == 0 {
                    prctl(PR_SET_PDEATHSIG, SIGKILL as u64);
                    if getppid() != parent {
                        _exit(1);
                    }
                    if let Some([out, err]) = &outputs[started] {
                        dup2(out.as_raw_fd(), 1);
                        dup2(err.as_raw_fd(), 2);
                    }
                    return Ok(started);
                }
                pids[started] = pid;
                started += 1;
                running += 1;
            }
            let mut status = 0;
            let pid = waitpid(-1, &mut status, 0);
            if pid < 0 {
                let error = std::io::Error::last_os_error();
                if error.kind() == ErrorKind::Interrupted {
                    continue;
                }
                return Err(os_error("waitpid failed", error));
            }
            let Some(index) = pids[..started].iter().position(|&p| p == pid) else {
                continue;
            };
            statuses[index] = Some(ExitStatus::from_raw(status));
            running -= 1;
            while printed < started
                && let Some(status) = statuses[printed]
            {
                if let Some([out, err]) = outputs[printed].take() {
                    print_output(out, &mut std::io::stdout());
                    print_output(err, &mut std::io::stderr());
                }
                printed += 1;
                if status.success() {
                    continue;
                }
                failed += 1;
                match status.signal() {
                    Some(signal) => eprintln!("error: prompt {printed}: killed by signal {signal}"),
                    None => eprintln!("error: prompt {printed}: exit status {}", status.code().unwrap_or(0)),
                }
            }
        }
        if failed != 0 {
            eprintln!("error: {failed} of {count} prompts failed");
        }
        flush_all();
        _exit(if failed != 0 { 1 } else { 0 });
    }
}

/// The C library's output buffers and the standard library's.
fn flush_all() {
    let _ = std::io::stdout().flush();
    // SAFETY: fflush(NULL) flushes every C stream.
    unsafe { fflush(core::ptr::null_mut()) };
}

/// A child's whole output file to `to` (best effort: it stops at the first failure).
fn print_output(mut from: File, to: &mut impl Write) {
    let _ = from.seek(SeekFrom::Start(0)).and_then(|_| std::io::copy(&mut from, to)).and_then(|_| to.flush());
}

unsafe extern "C" {
    fn dlopen(path: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
    fn dlclose(handle: *mut c_void) -> i32;
    fn ioctl(fd: i32, request: u64, ...) -> i32;
    fn mmap(addr: *mut c_void, length: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> i32;
    fn madvise(addr: *mut c_void, length: usize, advice: i32) -> i32;
    fn sysconf(name: i32) -> i64;
    fn getpid() -> i32;
    fn getppid() -> i32;
    fn fork() -> i32;
    fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
    fn prctl(option: i32, ...) -> i32;
    fn memfd_create(name: *const c_char, flags: u32) -> i32;
    fn dup2(from: i32, to: i32) -> i32;
    fn fflush(stream: *mut c_void) -> i32;
    fn _exit(status: i32) -> !;
}
