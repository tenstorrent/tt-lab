// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! The host's side of the device protocol: the words the host writes to each tile's L1 before the firmware starts (the
//! mesh, the layer descriptors, the token config), the firmware's start and stop, and each command's words and
//! handshake. It reaches the tiles through platform.rs's primitives (a tile's BAR windows, the MMIO fences: fwcheck's
//! trusted layer for the host), and is written in the Rust subset tools/fwcheck reads, so the checker replays it beside
//! the firmware (docs/tools.md). Below it, the device proxy, a token through the model bit for bit as the device
//! computes it: the SFPU, BRISC and packer operations, the matvecs (on tt_matvec.rs's MVMUL), attention, the router's
//! selection and the layers (Proxy).

use crate::constants::*;
use crate::hf::DeviceWeights;
use crate::platform;
use crate::tt_matvec::{matvec_bf16, matvec_bfp8, mvmul_row_phase};

// -------------------------------------------------------------------------------------------------------------------
// A tile's L1 and registers as the protocol writes and reads them: every store fenced after, every load fenced
// around.

/// Words to a tile's L1, ordered before every later store and load of the host.
pub fn l1_write(shard: usize, slot: usize, addr: u32, words: &[u32]) {
    platform::l1_store(shard, slot, addr, words);
    platform::fence_after_store();
}

pub fn l1_write_bytes(shard: usize, slot: usize, addr: u32, bytes: &[u8]) {
    platform::l1_store_bytes(shard, slot, addr, bytes);
    platform::fence_after_store();
}

pub fn reg_write(shard: usize, slot: usize, addr: u32, value: u32) {
    platform::reg_store(shard, slot, addr, value);
    platform::fence_after_store();
}

pub fn reg_read(shard: usize, slot: usize, addr: u32) -> u32 {
    platform::fence_before_load();
    let value = platform::reg_load(shard, slot, addr);
    platform::fence_after_load();
    value
}

pub fn l1_write_word(shard: usize, slot: usize, addr: u32, value: u32) {
    let words = [value];
    l1_write(shard, slot, addr, &words);
}

/// A word of a tile's L1, read after every earlier store and load of the host and before every later one (host
/// memory the chip wrote before this word included).
pub fn l1_read(shard: usize, slot: usize, addr: u32) -> u32 {
    platform::fence_before_load();
    let value = platform::l1_load(shard, slot, addr);
    platform::fence_after_load();
    value
}

// -------------------------------------------------------------------------------------------------------------------
// The mesh as the firmware finds it in L1 when it starts: each tile's index and its peers' coordinates, a shard's
// helpers and the strip chain through them (worker, helper 0, helper 1, ...), and each courier's PCIe exchange
// block (fw/mesh.rs: courier p of chip c sends to chip c + p + 1 and receives from chip c - p - 1).

pub const MAX_CHIPS: usize = 4;
/// A chip's shards (its worker tiles, one a row).
pub const PEERS: usize = TT_MAX_SHARDS as usize;
pub const DRAM_CHANNELS: usize = 8;
const _: () = assert!(MAX_CHIPS - 1 <= PEERS); // a courier for every other chip
/// A BAR0 window: a chip's tiles through PCIe are pairs of windows (L1, registers) in local shard order.
const WINDOW_BYTES: u64 = 2 << 20;
/// The PCIe tile's NoC coordinate.
pub const PCIE_COORD: u32 = 19 | (24 << 6);
/// fw/mesh.rs's PcieExchange: its words, and the ones the host sets (the rest start at zero).
const EXCHANGE_WORDS: usize = 16;
const EXCHANGE_SEND_LO: usize = 0;
const EXCHANGE_SEND_HI: usize = 1;
const EXCHANGE_SOURCE_LO: usize = 2;
const EXCHANGE_SOURCE_HI: usize = 3;
const EXCHANGE_COORD: usize = 4;
const _: () = assert!(TT_PCIE_EXCHANGE_ADDR as usize + 4 * EXCHANGE_WORDS <= TT_PREFILL_TOKENS_L1_ADDR as usize);

/// Where the runtime placed the tiles and the windows it set up for them.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Mesh {
    pub shards: usize,
    pub chips: usize,
    pub helpers: usize,
    /// The helpers' threshold in runs (TT_L1_HELPER_RUNS_ADDR).
    pub helper_runs: u32,
    /// Each local shard's row; a shard's helpers are on its row.
    pub rows: [u32; PEERS],
    /// A chip's DRAM channels' NoC coordinates, each local shard's own channel, and the endpoint it reaches that
    /// channel through (on its row, keeping bulk responses on separate NoC rows).
    pub channel_coords: [u32; DRAM_CHANNELS],
    pub shard_channels: [u32; PEERS],
    pub shard_endpoints: [u32; PEERS],
    pub worker_columns: [u32; MAX_CHIPS],
    pub helper_columns: [[u32; TT_MAX_HELPERS as usize]; MAX_CHIPS],
    /// Each chip's address of each chip's tile windows over PCIe.
    pub peer_bars: [[u64; MAX_CHIPS]; MAX_CHIPS],
}
const _: () = assert!(size_of::<Mesh>() == 480);

impl Mesh {
    pub fn worker(&self, chip: usize, local: usize) -> u32 {
        (self.rows[local] << 6) | self.worker_columns[chip]
    }

    pub fn helper(&self, chip: usize, local: usize, helper: usize) -> u32 {
        (self.rows[local] << 6) | self.helper_columns[chip][helper]
    }
}

/// Every tile's mesh words, before the firmware starts.
pub fn configure_mesh(mesh: &Mesh) {
    for shard in 0..mesh.shards {
        let chip = shard / PEERS;
        let courier = shard % PEERS;
        l1_write_word(shard, 0, TT_L1_SHARD_INDEX_ADDR, shard as u32);
        l1_write_word(shard, 0, TT_L1_PEER_INDEX_ADDR, courier as u32);
        let mut exchange = [0u32; EXCHANGE_WORDS];
        if courier + 1 < mesh.chips {
            let offset = (courier * 2) as u64 * WINDOW_BYTES;
            let send = mesh.peer_bars[chip][(chip + courier + 1) % mesh.chips] + offset;
            let source = mesh.peer_bars[chip][(chip + mesh.chips - courier - 1) % mesh.chips] + offset;
            exchange[EXCHANGE_SEND_LO] = send as u32;
            exchange[EXCHANGE_SEND_HI] = (send >> 32) as u32;
            exchange[EXCHANGE_SOURCE_LO] = source as u32;
            exchange[EXCHANGE_SOURCE_HI] = (source >> 32) as u32;
            exchange[EXCHANGE_COORD] = PCIE_COORD;
        }
        l1_write(shard, 0, TT_PCIE_EXCHANGE_ADDR, &exchange);
        for peer in 0..PEERS {
            l1_write_word(shard, 0, TT_L1_SHARD_COORD_ADDR + 4 * peer as u32, mesh.worker(chip, peer));
        }
        l1_write_word(shard, 0, TT_L1_PARTNER_COORD_ADDR, mesh.helper(chip, courier, 0));
        l1_write_word(shard, 0, TT_L1_HELPER_RUNS_ADDR, mesh.helper_runs);
        l1_write_word(shard, 0, TT_L1_CHAIN_UP_ADDR, 0);
        l1_write_word(shard, 0, TT_L1_CHAIN_DOWN_ADDR, mesh.helper(chip, courier, 0));
        for helper in 0..mesh.helpers {
            let slot = 1 + helper;
            l1_write_word(shard, 0, TT_L1_HELPER_COORD_ADDR + 4 * helper as u32, mesh.helper(chip, courier, helper));
            l1_write_word(shard, slot, TT_L1_PARTNER_COORD_ADDR, mesh.worker(chip, courier));
            let index = (1 + helper) * TT_MAX_GLOBAL_SHARDS as usize + shard;
            l1_write_word(shard, slot, TT_L1_SHARD_INDEX_ADDR, index as u32);
            // Its peers: the same helper of each local peer (on one chip it gathers its expert pass groups with them).
            l1_write_word(shard, slot, TT_L1_PEER_INDEX_ADDR, courier as u32);
            for peer in 0..PEERS {
                l1_write_word(shard, slot, TT_L1_SHARD_COORD_ADDR + 4 * peer as u32, mesh.helper(chip, peer, helper));
            }
            l1_write_word(shard, slot, TT_L1_HELPER_RUNS_ADDR, mesh.helper_runs);
            let up = if helper == 0 { mesh.worker(chip, courier) } else { mesh.helper(chip, courier, helper - 1) };
            l1_write_word(shard, slot, TT_L1_CHAIN_UP_ADDR, up);
            let down = if helper + 1 < mesh.helpers { mesh.helper(chip, courier, helper + 1) } else { 0 };
            l1_write_word(shard, slot, TT_L1_CHAIN_DOWN_ADDR, down);
        }
    }
}

// -------------------------------------------------------------------------------------------------------------------
// Where the firmware finds what it reads: every layer's descriptor (each weight's NoC coordinate and address, its KV
// cache pieces) and the token config (the embedding, the output norm and weights, the logits' host address, the RoPE
// tables, the prefill staging, the layer count), written to every tile before the firmware starts.

const SHARDS: usize = TT_MAX_GLOBAL_SHARDS as usize;
const REFS: usize = TT_LAYER_REF_ATTENTION_CACHE as usize;
const DESC_WORDS: usize = TT_LAYER_DESC_WORDS as usize;

/// What a write returns.
pub const OK: u32 = 0;
/// A DRAM offset past 32 bits: the firmware's words can't hold it.
pub const OFFSET_TOO_LARGE: u32 = 1;
/// A shard's reference to another chip's DRAM.
pub const CROSSES_CHIPS: u32 = 2;
/// A KV cache piece past 32 bits (its values' offset).
pub const KV_PIECE_TOO_LARGE: u32 = 3;

/// Where one weight tensor is on each chip: a copy in an idle tile's L1 (l1_coord nonzero), a stripe a shard, or one
/// region a chip.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Weight {
    pub l1_coord: [u32; MAX_CHIPS],
    pub l1_addr: [u32; MAX_CHIPS],
    pub striped: u32,
    pub stripe_channels: [u32; SHARDS],
    pub region_channels: [u32; MAX_CHIPS],
    pub stripe_offsets: [u64; SHARDS],
    pub region_offsets: [u64; MAX_CHIPS],
}
const _: () = assert!(size_of::<Weight>() == 472);

/// One layer's weights (in TT_LAYER_REF_* order) and its KV cache: each shard's piece, the values' offset in a piece,
/// and how many pieces the layer's cache has (one per shard of a KV head group, or one the group shares).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Layer {
    pub weights: [Weight; REFS],
    pub kv_channels: [u32; SHARDS],
    pub kv_pieces: u32,
    pub kv_offsets: [u64; SHARDS],
    pub kv_value_offset: u64,
}
const _: () = assert!(size_of::<Layer>() == 9368);

/// What the token config points at besides the weights: the embedding's stripes (one chip reads it from DRAM), each
/// chip's host addresses of the embedding (several chips) and of the logits, each chip's RoPE tables and each shard's
/// prefill staging.
#[repr(C)]
pub struct TokenConfig {
    pub embeddings: Weight,
    pub output_norm: Weight,
    pub output: Weight,
    pub embedding_dma: [u64; MAX_CHIPS],
    pub logits_dma: [u64; MAX_CHIPS],
    pub rope_channels: [u32; MAX_CHIPS],
    pub stage_channels: [u32; SHARDS],
    pub layers: u32,
    pub rope_offsets: [u64; MAX_CHIPS],
    pub stage_offsets: [u64; SHARDS],
}
const _: () = assert!(size_of::<TokenConfig>() == 1920);

/// The NoC coordinate a shard reaches DRAM `channel` through (a global channel: chip * DRAM_CHANNELS + its own), at
/// words[at].
fn coord(mesh: &Mesh, channel: u32, shard: usize, words: &mut [u32], at: usize) -> u32 {
    if channel as usize / DRAM_CHANNELS != shard / PEERS {
        return CROSSES_CHIPS;
    }
    let local = shard % PEERS;
    let c = channel as usize % DRAM_CHANNELS;
    let own = c as u32 == mesh.shard_channels[local];
    words[at] = if own { mesh.shard_endpoints[local] } else { mesh.channel_coords[c] };
    OK
}

/// A DRAM reference (coordinate, offset) at words[at], words[at + 1].
fn dram_ref(mesh: &Mesh, channel: u32, offset: u64, shard: usize, words: &mut [u32], at: usize) -> u32 {
    if offset > 0xFFFF_FFFF {
        return OFFSET_TOO_LARGE;
    }
    let status = coord(mesh, channel, shard, words, at);
    words[at + 1] = offset as u32;
    status
}

/// A weight's reference (coordinate, address) for a shard, at words[at], words[at + 1].
fn weight_ref(mesh: &Mesh, weight: &Weight, shard: usize, words: &mut [u32], at: usize) -> u32 {
    let chip = shard / PEERS;
    if weight.l1_coord[chip] != 0 {
        words[at] = weight.l1_coord[chip];
        words[at + 1] = weight.l1_addr[chip];
        return OK;
    }
    if weight.striped != 0 {
        return dram_ref(mesh, weight.stripe_channels[shard], weight.stripe_offsets[shard], shard, words, at);
    }
    dram_ref(mesh, weight.region_channels[chip], weight.region_offsets[chip], shard, words, at)
}

fn fill_descriptor(mesh: &Mesh, layer: &Layer, shard: usize, desc: &mut [u32], base: usize) -> u32 {
    for r in 0..REFS {
        let status = weight_ref(mesh, &layer.weights[r], shard, desc, base + 2 * r);
        if status != OK {
            return status;
        }
    }
    let pieces = layer.kv_pieces as usize;
    let first = shard / pieces * pieces;
    for piece in 0..pieces {
        let s = first + piece;
        let status = dram_ref(mesh, layer.kv_channels[s], layer.kv_offsets[s], shard, desc, base + 2 * (REFS + piece));
        if status != OK {
            return status;
        }
    }
    if layer.kv_value_offset > 0xFFFF_FFFF {
        return KV_PIECE_TOO_LARGE;
    }
    desc[base + TT_LAYER_WORD_CACHE_VALUE_OFFSET as usize] = layer.kv_value_offset as u32;
    desc[base + TT_LAYER_WORD_CACHE_PIECES as usize] = layer.kv_pieces;
    OK
}

/// Every layer's descriptor to every shard and its helpers (which reach the shard's DRAM through the same endpoints).
pub fn write_descriptors(mesh: &Mesh, layers: &[Layer]) -> u32 {
    let mut desc = [0u32; DESC_WORDS * TT_GPT_OSS_MAX_LAYERS as usize];
    let words = layers.len() * DESC_WORDS;
    for shard in 0..mesh.shards {
        for i in 0..layers.len() {
            let status = fill_descriptor(mesh, &layers[i], shard, &mut desc, i * DESC_WORDS);
            if status != OK {
                return status;
            }
        }
        l1_write(shard, 0, TT_LAYER_DESC_L1_ADDR, &desc[..words]);
        for helper in 0..mesh.helpers {
            l1_write(shard, 1 + helper, TT_LAYER_DESC_L1_ADDR, &desc[..words]);
        }
    }
    OK
}

/// A two-word reference to a shard's L1 (coordinate, then address).
fn write_ref(shard: usize, coord_addr: u32, src_addr: u32, words: &[u32; 2]) {
    l1_write_word(shard, 0, coord_addr, words[0]);
    l1_write_word(shard, 0, src_addr, words[1]);
}

/// The token config to every shard, and the first command: a token.
pub fn write_token_config(mesh: &Mesh, config: &TokenConfig) -> u32 {
    let mut r = [0u32; 2];
    for shard in 0..mesh.shards {
        let chip = shard / PEERS;
        // One chip reads its embedding rows from DRAM, in stripes; several read them from the host.
        let stripes = if mesh.chips == 1 { mesh.shards } else { 0 };
        for stripe in 0..stripes {
            let addr = TT_L1_EMBEDDING_STRIPE_ADDR + 8 * stripe as u32;
            let status = coord(mesh, config.embeddings.stripe_channels[stripe], shard, &mut r, 0);
            if status != OK {
                return status;
            }
            l1_write_word(shard, 0, addr, r[0]);
            l1_write_word(shard, 0, addr + 4, config.embeddings.stripe_offsets[stripe] as u32);
        }
        let embedding = config.embedding_dma[chip];
        l1_write_word(shard, 0, TT_L1_EMBEDDING_DMA_ADDR, embedding as u32);
        l1_write_word(shard, 0, TT_L1_EMBEDDING_DMA_ADDR + 4, (embedding >> 32) as u32);
        let status = weight_ref(mesh, &config.output_norm, shard, &mut r, 0);
        if status != OK {
            return status;
        }
        write_ref(shard, TT_L1_TOKEN_OUTPUT_NORM_COORD_ADDR, TT_L1_TOKEN_OUTPUT_NORM_SRC_ADDR, &r);
        let status = weight_ref(mesh, &config.output, shard, &mut r, 0);
        if status != OK {
            return status;
        }
        write_ref(shard, TT_L1_TOKEN_OUTPUT_WEIGHT_COORD_ADDR, TT_L1_TOKEN_OUTPUT_WEIGHT_SRC_ADDR, &r);
        let logits = config.logits_dma[chip];
        l1_write_word(shard, 0, TT_L1_TOKEN_LOGITS_COORD_ADDR, PCIE_COORD);
        l1_write_word(shard, 0, TT_L1_TOKEN_LOGITS_SRC_ADDR, logits as u32);
        l1_write_word(shard, 0, TT_L1_TOKEN_LOGITS_MID_ADDR, (logits >> 32) as u32);
        let status = coord(mesh, config.rope_channels[chip], shard, &mut r, 0);
        if status != OK {
            return status;
        }
        l1_write_word(shard, 0, TT_L1_ROPE_COORD_ADDR, r[0]);
        l1_write_word(shard, 0, TT_L1_ROPE_SRC_ADDR, config.rope_offsets[chip] as u32);
        let status = coord(mesh, config.stage_channels[shard], shard, &mut r, 0);
        if status != OK {
            return status;
        }
        l1_write_word(shard, 0, TT_L1_PREFILL_STAGE_COORD_ADDR, r[0]);
        l1_write_word(shard, 0, TT_L1_PREFILL_STAGE_SRC_ADDR, config.stage_offsets[shard] as u32);
        l1_write_word(shard, 0, TT_L1_LAYER_COUNT_ADDR, config.layers);
        l1_write_word(shard, 0, TT_L1_COMMAND_ADDR, TT_COMMAND_TOKEN);
    }
    OK
}

// -------------------------------------------------------------------------------------------------------------------
// Starting and stopping the firmware on every tile (the shards', then their helpers', helper by helper): each RISC
// held in reset, the control words and counters the firmware expects at zero zeroed, the image loaded around the
// ARC firmware's scratch, and BRISC let go once every tile's stores have landed.

/// A tile's soft reset register, every RISC's reset bit, and BRISC's.
const SOFT_RESET: u32 = 0xFFB1_21B0;
const ALL_RISCV_RESET: u32 = 0x47800;
pub const BRISC_RESET: u32 = 0x800;

/// The image (its bytes from L1 address 0) on every tile, then BRISC out of reset on every tile, and the idle tiles
/// started (platform.rs's start_idle). With `resident`, the tiles' L1 still holds the image from an earlier start (a
/// rest keeps L1), and only its run-once code, which the matvec input overwrote, is written again.
pub fn start_firmware(mesh: &Mesh, image: &[u8], resident: bool) {
    let tiles = (1 + mesh.helpers) * mesh.shards;
    let scratch_end = (TT_L1_ARC_FW_SCRATCH_ADDR + TT_L1_ARC_FW_SCRATCH_SIZE) as usize;
    let counters = [0u32; TT_MAX_SHARDS as usize];
    let helper_words = [0u32; 2 + TT_HELPER_TASK_WORDS as usize];
    let prefill_words = [0u32; (TT_PREFILL_TASK_WORDS + TT_MAX_HELPERS) as usize];
    let chain_words = [0u32; 6];
    for tile in 0..tiles {
        let (shard, slot) = (tile % mesh.shards, tile / mesh.shards);
        l1_write_word(shard, slot, TT_L1_SENTINEL_ADDR, 0);
        l1_write_word(shard, slot, TT_L1_GO_ADDR, 0);
        reg_write(shard, slot, SOFT_RESET, ALL_RISCV_RESET);
        // Land the reset before the image overwrites code a BRISC left running may be executing.
        reg_read(shard, slot, SOFT_RESET);
        l1_write(shard, slot, TT_L1_ALLGATHER_ARRIVE_ADDR, &counters);
        l1_write(shard, slot, TT_L1_ALLGATHER_TARGET_ADDR, &counters);
        l1_write(shard, slot, TT_L1_HELPER_SEQUENCE_ADDR, &helper_words);
        l1_write(shard, slot, TT_L1_PREFILL_TASK_ADDR, &prefill_words);
        l1_write(shard, slot, TT_L1_CHAIN_ARRIVED_ADDR, &chain_words);
        if resident {
            l1_write_bytes(shard, slot, TT_MVMUL_B_L1_ADDR, &image[TT_MVMUL_B_L1_ADDR as usize..]);
        } else {
            l1_write_bytes(shard, slot, 0, &image[..TT_L1_ARC_FW_SCRATCH_ADDR as usize]);
            l1_write_bytes(shard, slot, scratch_end as u32, &image[scratch_end..]);
        }
        // What the boot code stores to SOFT_RESET_0: under ttsim the TRISCs stay held (TT_BOOT_SOFT_RESET_ADDR).
        let soft_reset = if platform::silicon() { 0x40000 } else { ALL_RISCV_RESET & !BRISC_RESET };
        l1_write_word(shard, slot, TT_BOOT_SOFT_RESET_ADDR, soft_reset);
    }
    for tile in 0..tiles {
        let (shard, slot) = (tile % mesh.shards, tile / mesh.shards);
        l1_read(shard, slot, TT_L1_GO_ADDR);
        reg_write(shard, slot, SOFT_RESET, ALL_RISCV_RESET & !BRISC_RESET);
    }
    platform::start_idle(image);
}

/// Every RISC of every tile back in reset, each reset landed (before a rest can gate the tile's clock).
pub fn stop_firmware(mesh: &Mesh) {
    for shard in 0..mesh.shards {
        for slot in 0..1 + mesh.helpers {
            reg_write(shard, slot, SOFT_RESET, ALL_RISCV_RESET);
            reg_read(shard, slot, SOFT_RESET);
        }
    }
    platform::stop_idle();
}

// -------------------------------------------------------------------------------------------------------------------
// A command: its words to every shard (the helpers take their work from their shards), then the handshake: shard
// 0's sentinel cleared, every shard's words landed, GO to every shard, then a wait for the sentinel.

// Flags, token and position are adjacent words: one write a shard (on silicon each write costs ~0.1 us).
const _: () = assert!(
    TT_L1_TOKEN_INDEX_ADDR == TT_L1_TOKEN_FLAGS_ADDR + 4 && TT_L1_LAYER_POSITION_ADDR == TT_L1_TOKEN_FLAGS_ADDR + 8
);

fn flags(logits: bool) -> u32 {
    if logits { TT_TOKEN_FLAG_LOGITS } else { 0 }
}

/// One decode step (or one prompt token): `token` at `position`, the logits written to the host if `logits`.
pub fn token(shards: usize, token: u32, position: u32, logits: bool) {
    let words = [flags(logits), token, position];
    for shard in 0..shards {
        l1_write(shard, 0, TT_L1_TOKEN_FLAGS_ADDR, &words);
    }
}

/// Prompt tokens from `position` on in one command (1 to TT_PREFILL_MAX_TOKENS of them), layer by layer; the last
/// one's logits if `logits`. Until `end_prefill`, every command the shards run is a prefill.
pub fn prefill(shards: usize, tokens: &[u32], position: u32, logits: bool) {
    let mut words = [0u32; TT_PREFILL_MAX_TOKENS as usize];
    let count = tokens.len();
    for i in 0..count {
        words[i] = tokens[i];
    }
    for shard in 0..shards {
        l1_write(shard, 0, TT_PREFILL_TOKENS_L1_ADDR, &words[..count]);
        l1_write_word(shard, 0, TT_L1_PREFILL_COUNT_ADDR, count as u32);
        l1_write_word(shard, 0, TT_L1_LAYER_POSITION_ADDR, position);
        l1_write_word(shard, 0, TT_L1_TOKEN_FLAGS_ADDR, flags(logits));
        l1_write_word(shard, 0, TT_L1_COMMAND_ADDR, TT_COMMAND_PREFILL);
    }
}

/// Back to token commands after a prefill.
pub fn end_prefill(shards: usize) {
    for shard in 0..shards {
        l1_write_word(shard, 0, TT_L1_COMMAND_ADDR, TT_COMMAND_TOKEN);
    }
}

/// Runs the command the shards' words describe and waits for its end (wait_done): false if it didn't finish.
pub fn issue(shards: usize, max_polls: usize, max_seconds: f64) -> bool {
    let begin = platform::now_ns();
    l1_write_word(0, 0, TT_L1_SENTINEL_ADDR, 0);
    // Every shard's words land before any shard's GO. Writes through one window can land out of order (the PCIe
    // tile sends them on dynamic NoC VCs), and a read through the window is answered only after them.
    for shard in 0..shards {
        l1_read(shard, 0, TT_L1_GO_ADDR);
    }
    // Shard 0 last: it finishes the command.
    for shard in (0..shards).rev() {
        l1_write_word(shard, 0, TT_L1_GO_ADDR, 1);
    }
    wait_done(shards, max_polls, max_seconds, begin)
}

/// Waits for the end of the command `issue` started (a primitive to fwcheck, which models the wait): shard 0's sentinel
/// TT_SENTINEL_TOKEN (true). False when a shard reports an error (0xBADxxxxx: shard 0 at any poll, the others every
/// 1024 polls), after `max_polls` polls of 100 simulator clocks each, or once `max_seconds` have passed since
/// `begin_ns` (platform::now_ns; 0: no limit).
fn wait_done(shards: usize, max_polls: usize, max_seconds: f64, begin_ns: u64) -> bool {
    for i in 0..max_polls {
        platform::clock(100);
        let result = l1_read(0, 0, TT_L1_SENTINEL_ADDR);
        if result == TT_SENTINEL_TOKEN {
            return true;
        }
        if result & 0xFFF0_0000 == 0xBAD0_0000 {
            return false;
        }
        // A shard that refused (an exchange that doesn't match its own: fw/mesh.rs, exchange_finish) stops there.
        if i % 1024 == 1023 {
            for shard in 1..shards {
                if l1_read(shard, 0, TT_L1_SENTINEL_ADDR) & 0xFFF0_0000 == 0xBAD0_0000 {
                    return false;
                }
            }
        }
        if max_seconds > 0.0 && (platform::now_ns() - begin_ns) as f64 / 1e9 > max_seconds {
            return false;
        }
    }
    false
}

// -------------------------------------------------------------------------------------------------------------------
// The weights' places, decided before the firmware starts: a cursor a DRAM channel (from offset 0 up), a matrix's
// stripes (each shard's rows on its own channel), the router's copies (at one offset on every shard's channel), the
// copies a chip (expert biases in idle tiles' L1), and the row bounds the shards split a matrix by. The caller (hf.rs)
// says what each tensor is and makes the copies `write` asks for, in order.

/// A channel's bytes the allocator hands out (of its 4 GiB window).
pub const CHANNEL_USABLE: u64 = 4080 << 20;

/// A DRAM allocation: a global channel (chip * DRAM_CHANNELS + its own), its offset and size.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Region {
    pub channel: u32,
    pub offset: u64,
    pub size: u64,
}

/// Why something has no place.
pub enum Refusal {
    ChannelOutsideMesh,
    ChipOutsideMesh,
    LargerThanChannel,
    /// `size` bytes don't fit in `channel`, which has `available` left.
    NoRoom {
        size: u64,
        channel: u32,
        available: u64,
    },
    /// No channel of the chip has room.
    ChipFull {
        chip: usize,
    },
    /// A place past 32 bits, which the firmware's words can't hold.
    PastAddressRange,
    /// The tensor's size isn't its items' blocks.
    BlockGeometry,
    ShardBounds,
}

/// Where a copy goes: a DRAM channel's offset, or an idle tile's L1 on a chip.
pub enum Dest {
    Dram { channel: u32, offset: u64 },
    L1 { chip: usize, coord: u32, addr: u32 },
}

fn align(value: u64, alignment: u64) -> u64 {
    (value + alignment - 1) & !(alignment - 1)
}

/// The device's DRAM: each channel's next free byte.
pub struct Dram {
    pub offsets: Vec<u64>,
}

impl Dram {
    pub fn new(chips: usize) -> Dram {
        Dram { offsets: vec![0; chips * DRAM_CHANNELS] }
    }

    /// `size` bytes at the next `alignment` boundary of `channel`.
    pub fn alloc_in_channel(&mut self, channel: u32, size: u64, alignment: u64) -> Result<Region, Refusal> {
        let c = channel as usize;
        if c >= self.offsets.len() {
            return Err(Refusal::ChannelOutsideMesh);
        }
        let offset = align(self.offsets[c], alignment);
        if size > CHANNEL_USABLE {
            return Err(Refusal::LargerThanChannel);
        }
        if offset > CHANNEL_USABLE || size > CHANNEL_USABLE - offset {
            let available = if offset < CHANNEL_USABLE { CHANNEL_USABLE - offset } else { 0 };
            return Err(Refusal::NoRoom { size, channel, available });
        }
        self.offsets[c] = offset + size;
        Ok(Region { channel, offset, size })
    }

    /// `size` bytes in the channel of `chip` whose next `alignment` boundary is lowest (the first of equals).
    pub fn alloc(&mut self, chip: usize, size: u64, alignment: u64) -> Result<Region, Refusal> {
        if chip >= self.offsets.len() / DRAM_CHANNELS {
            return Err(Refusal::ChipOutsideMesh);
        }
        if size > CHANNEL_USABLE {
            return Err(Refusal::LargerThanChannel);
        }
        let mut chosen = None;
        for channel in chip * DRAM_CHANNELS..(chip + 1) * DRAM_CHANNELS {
            let offset = align(self.offsets[channel], alignment);
            let lower = match chosen {
                Some((_, lowest)) => offset < lowest,
                None => true,
            };
            if offset <= CHANNEL_USABLE && size <= CHANNEL_USABLE - offset && lower {
                chosen = Some((channel, offset));
            }
        }
        match chosen {
            Some((channel, _)) => self.alloc_in_channel(channel as u32, size, alignment),
            None => Err(Refusal::ChipFull { chip }),
        }
    }
}

/// A shard's own DRAM channel (global).
pub fn shard_channel(mesh: &Mesh, shard: usize) -> u32 {
    (shard / PEERS * DRAM_CHANNELS) as u32 + mesh.shard_channels[shard % PEERS]
}

/// The local peers the router's rows are split over: one or more blocks of 16 experts each.
pub const fn router_shards(experts: u32, peers: u32) -> u32 {
    if experts / TT_MVMUL_TILE_DIM < peers { experts / TT_MVMUL_TILE_DIM } else { peers }
}

/// Q and K/V row blocks divide evenly for every supported shard count.
pub const fn attention_block_bound(blocks: u32, shard: u32, shards: u32) -> u32 {
    blocks / shards * shard
}

pub const fn logits_block_bound(shard: u32, shards: u32) -> u32 {
    TT_LOGITS_ROW_BLOCKS * shard / shards
}

/// Gate/up use single row blocks (22/23 per shard); SwiGLU handles partial groups.
pub const fn hidden_block_bound(index: u32, shards: u32) -> u32 {
    TT_DIM_ROW_BLOCKS * index / shards
}

/// Whole SFPU groups on one chip; 32-way stripes need single row blocks for balance.
pub const fn residual_block_bound(index: u32, shards: u32) -> u32 {
    if shards > TT_MAX_SHARDS { hidden_block_bound(index, shards) } else { TT_DIM_ROW_BLOCKS / 4 * index / shards * 4 }
}

/// An expert's gate or up rows on one shard: its first row block, its blocks, and the blocks of the shard's lower
/// experts before them in its DRAM stripe.
pub struct ExpertSlice {
    pub first: u32,
    pub count: u32,
    pub offset: u32,
}

/// The bounds give some shards one more row block than others. Gate and up rotate their rows among a chip's shards
/// from expert to expert, so every shard's stripe holds the same number of blocks: expert e on local shard l has the
/// rows hidden_block_bound gives local shard (l + e) % peers. (Down can't: its rows are the residual's.)
pub const fn expert_hidden_slice(expert: u32, shard: u32, shards: u32, peers: u32) -> ExpertSlice {
    let local = shard % peers;
    let chip_first = shard - local;
    let chip_blocks = hidden_block_bound(chip_first + peers, shards) - hidden_block_bound(chip_first, shards);
    let slot = chip_first + (local + expert) % peers;
    let first = hidden_block_bound(slot, shards);
    // Blocks of the chip's first n slots, counted around the chip as many times as n goes.
    let n = local + expert;
    let below = n / peers * chip_blocks + hidden_block_bound(chip_first + n % peers, shards);
    let before = hidden_block_bound(chip_first + local, shards);
    ExpertSlice { first, count: hidden_block_bound(slot + 1, shards) - first, offset: below - before }
}

/// The bounds and slices above, checked when this compiles: at 1, 8 and 32 shards every expert's gate/up slices cover
/// each chip's rows once, each shard's sit back to back in expert order, and every shard holds the same number of
/// blocks; at 8 shards the hidden and residual bounds (whole groups of four) are these.
const fn shard_bounds_hold() -> bool {
    let shard_counts = [1, 8, 32];
    let expert_counts = [TT_GPT_OSS_20B_EXPERTS, TT_GPT_OSS_120B_EXPERTS];
    let mut s = 0;
    while s < shard_counts.len() {
        let shards = shard_counts[s];
        let peers = if shards < TT_MAX_SHARDS { shards } else { TT_MAX_SHARDS };
        let mut e = 0;
        while e < expert_counts.len() {
            let experts = expert_counts[e];
            let mut offsets = [0u32; TT_MAX_GLOBAL_SHARDS as usize];
            let mut expert = 0;
            while expert <= experts {
                let mut owners = [0u32; TT_DIM_ROW_BLOCKS as usize];
                let mut shard = 0;
                while shard < shards {
                    let slice = expert_hidden_slice(expert, shard, shards, peers);
                    let chip_first = shard - shard % peers;
                    if slice.offset != offsets[shard as usize]
                        || (expert == experts && slice.offset != TT_DIM_ROW_BLOCKS * experts / shards)
                        || slice.first < hidden_block_bound(chip_first, shards)
                        || slice.first + slice.count > hidden_block_bound(chip_first + peers, shards)
                    {
                        return false;
                    }
                    offsets[shard as usize] += slice.count;
                    let mut block = slice.first;
                    while block < slice.first + slice.count {
                        owners[block as usize] += 1;
                        block += 1;
                    }
                    shard += 1;
                }
                let mut block = 0;
                while block < owners.len() {
                    if owners[block] != 1 {
                        return false;
                    }
                    block += 1;
                }
                expert += 1;
            }
            e += 1;
        }
        s += 1;
    }
    let hidden = [0, 22, 45, 67, 90, 112, 135, 157, 180];
    let residual = [0, 20, 44, 64, 88, 112, 132, 156, 180];
    let mut i = 0;
    while i <= TT_MAX_SHARDS as usize {
        if hidden_block_bound(i as u32, TT_MAX_SHARDS) != hidden[i]
            || residual_block_bound(i as u32, TT_MAX_SHARDS) != residual[i]
        {
            return false;
        }
        i += 1;
    }
    true
}
const _: () = assert!(TT_MAX_SHARDS == 8 && TT_MAX_GLOBAL_SHARDS == 32 && TT_DIM_ROW_BLOCKS == 180);
const _: () = assert!(shard_bounds_hold());
const _: () = assert!(
    router_shards(TT_GPT_OSS_20B_EXPERTS, 1) == 1
        && router_shards(TT_GPT_OSS_20B_EXPERTS, TT_MAX_SHARDS) == 2
        && router_shards(TT_GPT_OSS_120B_EXPERTS, 1) == 1
        && router_shards(TT_GPT_OSS_120B_EXPERTS, TT_MAX_SHARDS) == TT_MAX_SHARDS
);

/// A matrix the shards stripe: the experts' gate and up (rows rotated), their down (the residual's rows), the logits,
/// the attention output (the residual's rows), Q, and K or V.
#[derive(Clone, Copy, PartialEq)]
pub enum Stripes {
    Experts,
    ExpertsDown,
    Logits,
    AttentionOutput,
    Query,
    KeyValue,
}

impl Stripes {
    /// Its columns and row blocks (16 rows each).
    pub fn shape(self) -> (u32, u32) {
        match self {
            Stripes::Logits => (TT_GPT_OSS_DIM, TT_LOGITS_ROW_BLOCKS),
            Stripes::AttentionOutput => (TT_GPT_OSS_QUERY_WIDTH, TT_DIM_ROW_BLOCKS),
            Stripes::Query => (TT_GPT_OSS_DIM, TT_QUERY_ROW_BLOCKS),
            Stripes::KeyValue => (TT_GPT_OSS_DIM, TT_KV_ROW_BLOCKS),
            _ => (TT_GPT_OSS_DIM, TT_DIM_ROW_BLOCKS),
        }
    }
}

/// `data`, `items` matrices (experts; else 1) of `kind`'s row blocks, as stripes: each shard's blocks of every item
/// back to back on its own channel.
pub fn place_stripes(
    mesh: &Mesh,
    dram: &mut Dram,
    kind: Stripes,
    items: u32,
    data: &[u8],
    weight: &mut Weight,
    write: &mut impl FnMut(Dest, &[u8]),
) -> Result<(), Refusal> {
    let shards = mesh.shards as u32;
    let peers = mesh.shards.min(PEERS) as u32;
    let (columns, blocks) = kind.shape();
    let experts = kind == Stripes::Experts || kind == Stripes::ExpertsDown;
    let block_bytes = if experts {
        TT_BFP8_STRIP_BYTES as u64
    } else {
        (columns / TT_MVMUL_TILE_DIM) as u64 * TT_MVMUL_BF16_A_TILE_BYTES as u64
    };
    let bound = |shard: u32| match kind {
        Stripes::Experts => hidden_block_bound(shard, shards),
        Stripes::ExpertsDown | Stripes::AttentionOutput => residual_block_bound(shard, shards),
        Stripes::Logits => logits_block_bound(shard, shards),
        _ => attention_block_bound(blocks, shard, shards),
    };
    if items as u64 * blocks as u64 * block_bytes != data.len() as u64 || bound(0) != 0 || bound(shards) != blocks {
        return Err(Refusal::BlockGeometry);
    }
    let rotate = kind == Stripes::Experts;
    for shard in 0..shards {
        let (first, end) = (bound(shard), bound(shard + 1));
        if end <= first || end > blocks {
            return Err(Refusal::ShardBounds);
        }
        let count = end - first;
        let stripe_blocks =
            if rotate { expert_hidden_slice(items, shard, shards, peers).offset } else { items * count } as u64;
        let channel = shard_channel(mesh, shard as usize);
        let region = match dram.alloc_in_channel(channel, stripe_blocks * block_bytes, 64) {
            Ok(region) => region,
            Err(refusal) => return Err(refusal),
        };
        if region.offset + region.size > u32::MAX as u64 {
            return Err(Refusal::PastAddressRange);
        }
        for item in 0..items {
            let slice = if rotate {
                expert_hidden_slice(item, shard, shards, peers)
            } else {
                ExpertSlice { first, count, offset: item * count }
            };
            let from = ((item * blocks + slice.first) as u64 * block_bytes) as usize;
            let bytes = (slice.count as u64 * block_bytes) as usize;
            let offset = region.offset + slice.offset as u64 * block_bytes;
            write(Dest::Dram { channel: region.channel, offset }, &data[from..from + bytes]);
        }
        weight.stripe_channels[shard as usize] = region.channel;
        weight.stripe_offsets[shard as usize] = region.offset;
    }
    weight.striped = 1;
    Ok(())
}

/// The token embedding (`data`, TT_GPT_OSS_VOCAB rows of BF16) on one chip: each shard's share of the rows on its own
/// channel.
pub fn place_embedding(
    mesh: &Mesh,
    dram: &mut Dram,
    data: &[u8],
    weight: &mut Weight,
    write: &mut impl FnMut(Dest, &[u8]),
) -> Result<(), Refusal> {
    let stripe = (TT_GPT_OSS_VOCAB as usize / mesh.shards) * TT_GPT_OSS_DIM as usize * 2;
    for shard in 0..mesh.shards {
        let region = match dram.alloc_in_channel(shard_channel(mesh, shard), stripe as u64, 64) {
            Ok(region) => region,
            Err(refusal) => return Err(refusal),
        };
        let dest = Dest::Dram { channel: region.channel, offset: region.offset };
        write(dest, &data[shard * stripe..(shard + 1) * stripe]);
        weight.stripe_channels[shard] = region.channel;
        weight.stripe_offsets[shard] = region.offset;
    }
    weight.striped = 1;
    Ok(())
}

/// The router's weights (`experts` rows): split over router_shards local peers, each part on every shard of its
/// peer index, all at the same offset in their channels.
pub fn place_router(
    mesh: &Mesh,
    dram: &mut Dram,
    experts: u32,
    data: &[u8],
    weight: &mut Weight,
    write: &mut impl FnMut(Dest, &[u8]),
) -> Result<(), Refusal> {
    let parts = router_shards(experts, mesh.shards.min(PEERS) as u32) as usize;
    let bytes = data.len() / parts;
    let mut common = 0;
    for shard in 0..mesh.shards {
        common = common.max(align(dram.offsets[shard_channel(mesh, shard) as usize], 64));
    }
    for shard in 0..mesh.shards {
        let channel = shard_channel(mesh, shard);
        dram.offsets[channel as usize] = common;
        let region = match dram.alloc_in_channel(channel, bytes as u64, 64) {
            Ok(region) => region,
            Err(refusal) => return Err(refusal),
        };
        if region.offset + region.size > u32::MAX as u64 {
            return Err(Refusal::PastAddressRange);
        }
        weight.stripe_channels[shard] = region.channel;
        weight.stripe_offsets[shard] = region.offset;
        let part = shard % parts;
        write(Dest::Dram { channel: region.channel, offset: region.offset }, &data[part * bytes..(part + 1) * bytes]);
    }
    weight.striped = 1;
    Ok(())
}

/// The unharvested Tensix tiles no shard uses, a list a chip (each coordinate with its next free L1 byte), and the
/// tile each chip's next copy tries first.
pub struct IdleTiles {
    pub tiles: [Vec<(u32, u32)>; MAX_CHIPS],
    pub next: [usize; MAX_CHIPS],
}

/// `data` once a chip: in an idle tile's L1 (`idle`: one tensor a tile in turn, so per-token reads of it wait on no
/// DRAM channel a shard streams its experts from), or where idle tiles' L1 is full (many helpers leave few idle) or
/// without `idle`, a region of the chip's DRAM.
pub fn place_per_chip(
    mesh: &Mesh,
    dram: &mut Dram,
    mut idle: Option<&mut IdleTiles>,
    data: &[u8],
    weight: &mut Weight,
    write: &mut impl FnMut(Dest, &[u8]),
) -> Result<(), Refusal> {
    let bytes = data.len() as u64;
    for chip in 0..mesh.chips {
        if let Some(idle) = idle.as_deref_mut() {
            let tiles = &mut idle.tiles[chip];
            let next = &mut idle.next[chip];
            let mut tried = 0;
            while tried < tiles.len() && align(tiles[*next].1 as u64, 64) + bytes > TT_L1_BYTES as u64 {
                *next = (*next + 1) % tiles.len();
                tried += 1;
            }
            if tried < tiles.len() {
                let (coord, used) = tiles[*next];
                let at = align(used as u64, 64) as u32;
                write(Dest::L1 { chip, coord, addr: at }, data);
                weight.l1_coord[chip] = coord;
                weight.l1_addr[chip] = at;
                tiles[*next].1 = at + bytes as u32;
                *next = (*next + 1) % tiles.len();
                continue;
            }
        }
        let region = match dram.alloc(chip, bytes, 64) {
            Ok(region) => region,
            Err(refusal) => return Err(refusal),
        };
        weight.region_channels[chip] = region.channel;
        weight.region_offsets[chip] = region.offset;
        write(Dest::Dram { channel: region.channel, offset: region.offset }, data);
    }
    Ok(())
}

/// Layer `layer`'s KV cache for `positions` positions into `out`: a sliding-window layer (even) keeps only its window,
/// as a ring indexed by position modulo the window, one piece a KV head group on its first shard's channel; a
/// full-attention layer keeps every position, a piece on each shard's channel when its group has several shards. Whole
/// blocks of TT_ATTENTION_BLOCK_TOKENS rows (the firmware reads and writes the cache by block, dealing them to the
/// pieces TT_KV_SPREAD_BLOCKS at a time), a piece's keys then its values.
pub fn place_kv_cache(
    mesh: &Mesh,
    dram: &mut Dram,
    positions: usize,
    layer: usize,
    out: &mut Layer,
) -> Result<(), Refusal> {
    let heads = TT_GPT_OSS_KV_HEADS as usize;
    let shards_per_head = if mesh.shards / heads > 1 { mesh.shards / heads } else { 1 };
    let sliding = layer % 2 == 0;
    let window = TT_GPT_OSS_SLIDING_WINDOW as usize;
    let tokens = if sliding && window < positions { window } else { positions };
    let pieces = if sliding { 1 } else { shards_per_head };
    let block = TT_ATTENTION_BLOCK_TOKENS as u64;
    let blocks = align(tokens as u64, block) / block;
    let piece_blocks = align(blocks, (pieces * TT_KV_SPREAD_BLOCKS as usize) as u64) / pieces as u64;
    let bytes = piece_blocks * TT_ATTENTION_KEY_BLOCK_BYTES as u64;
    out.kv_pieces = pieces as u32;
    out.kv_value_offset = bytes;
    for shard in 0..mesh.shards {
        let owner = shard / shards_per_head * shards_per_head;
        // At 32 shards, four chip-local peers share one KV head: a sliding layer's ring is the first one's.
        if pieces == 1 && shard != owner {
            out.kv_channels[shard] = out.kv_channels[owner];
            out.kv_offsets[shard] = out.kv_offsets[owner];
            continue;
        }
        let region = match dram.alloc_in_channel(shard_channel(mesh, shard), 2 * bytes, 64) {
            Ok(region) => region,
            Err(refusal) => return Err(refusal),
        };
        out.kv_channels[shard] = region.channel;
        out.kv_offsets[shard] = region.offset;
    }
    Ok(())
}

/// A shard's prefill staging in DRAM (fw/prefill.rs's stage): a full command's norm outputs, down projection slices
/// (four a token, each in 128-byte steps) and residual slots.
pub const fn prefill_stage_bytes(shards: u32) -> u64 {
    let mut largest = 0;
    let mut shard = 0;
    while shard < shards {
        let blocks = residual_block_bound(shard + 1, shards) - residual_block_bound(shard, shards);
        if blocks > largest {
            largest = blocks;
        }
        shard += 1;
    }
    let down = (largest * TT_MVMUL_TILE_DIM * 2 + 32 + 127) & !127;
    TT_PREFILL_MAX_TOKENS as u64 * (TT_GPT_OSS_DIM * 2 + 4 * down + largest * TT_MVMUL_TILE_DIM * 4) as u64
}

// -------------------------------------------------------------------------------------------------------------------
// The device proxy's arithmetic (the bit-exact model of what the firmware computes): the SFPU's
// FP32 operations as Blackhole computes them, BRISC's FP32 as its fused multiply-add, the packer's conversions and L1
// accumulation, and the firmware's approximations built on them. Values are FP32 (and BF16) bits.

/// A denormal as a zero of its sign.
pub fn denormal_as_zero(value: u32) -> u32 {
    if (value & 0x7FFF_FFFF) < 0x80_0000 { value & 0x8000_0000 } else { value }
}

fn is_nan(value: u32) -> bool {
    (value & 0x7FFF_FFFF) > 0x7F80_0000
}

fn bits(value: f32) -> u32 {
    value.to_bits()
}

fn float(value: u32) -> f32 {
    f32::from_bits(value)
}

/// FP32 to BF16, nearest with ties to even (NaNs as they round).
pub fn fp32_to_bf16(value: f32) -> u16 {
    let b = bits(value);
    (b.wrapping_add(0x7FFF + ((b >> 16) & 1)) >> 16) as u16
}

pub fn bf16_to_fp32(value: u16) -> f32 {
    float((value as u32) << 16)
}

pub fn sfpu_mul(a: u32, b: u32) -> u32 {
    let a = denormal_as_zero(a);
    let b = denormal_as_zero(b);
    let ret = bits(float(a) * float(b));
    if is_nan(ret) {
        return 0x7FC0_0000;
    }
    let ret = denormal_as_zero(ret);
    let a_exp = (a >> 23) & 255;
    let b_exp = (b >> 23) & 255;
    if ret & 0x7FFF_FFFF == 0 && !(a_exp != 0 && b_exp != 0 && a_exp + b_exp >= 127) { 0 } else { ret }
}

pub fn sfpu_add(a: u32, b: u32) -> u32 {
    let ret = bits(float(denormal_as_zero(a)) + float(denormal_as_zero(b)));
    if is_nan(ret) { 0x7FC0_0000 } else { denormal_as_zero(ret) }
}

/// a * b + c, the product exact, the sum rounded once.
pub fn sfpu_mad(a: u32, b: u32, c: u32) -> u32 {
    let a_exp = (a >> 23) & 255;
    let b_exp = (b >> 23) & 255;
    let c_exp = (c >> 23) & 255;
    let product_sign = (a ^ b) & 0x8000_0000;
    let c_sign = c & 0x8000_0000;
    let product_exp = (a_exp + b_exp) as i32 - 127;

    if a_exp == 255 || b_exp == 255 || c_exp == 255 || product_exp >= 255 {
        let invalid_product = is_nan(a) || is_nan(b) || (a_exp == 255 && b_exp == 0) || (b_exp == 255 && a_exp == 0);
        let product_inf = a_exp == 255 || b_exp == 255;
        if invalid_product || is_nan(c) || (c_exp == 255 && product_inf && c_sign != product_sign) {
            return 0x7FC0_0000;
        }
        return if c_exp == 255 { c } else { product_sign | 0x7F80_0000 };
    }
    if a_exp == 0 || b_exp == 0 || product_exp < 0 {
        return if c_exp != 0 { c } else { c_sign & product_sign };
    }
    let product = (((a & 0x7F_FFFF) | 0x80_0000) as u64) * (((b & 0x7F_FFFF) | 0x80_0000) as u64);
    let mut product_man = (product >> 20) as u32 | ((product & 0xF_FFFF) != 0) as u32;

    let mut c_man = if c_exp != 0 { ((c & 0x7F_FFFF) | 0x80_0000) << 3 } else { 0 };
    let mut aligned_exp = product_exp;
    if product_exp < c_exp as i32 {
        let shift = c_exp - product_exp as u32;
        let original = product_man;
        product_man = if shift < 28 { product_man >> shift } else { 0 };
        if product_man != 0 {
            product_man |= ((product_man << shift) != original) as u32;
        }
        aligned_exp = c_exp as i32;
    } else if product_exp > c_exp as i32 {
        let shift = product_exp as u32 - c_exp;
        let original = c_man;
        c_man = if shift < 27 { c_man >> shift } else { 0 };
        if c_man != 0 {
            c_man |= ((c_man << shift) != original) as u32;
        }
    }

    let product_term = if product_sign != 0 { (product_man as i32).wrapping_neg() } else { product_man as i32 };
    let c_term = if c_sign != 0 { (c_man as i32).wrapping_neg() } else { c_man as i32 };
    let sum = product_term.wrapping_add(c_term);
    if sum == 0 {
        return product_sign & c_sign;
    }
    let result = (sum as f64).to_bits().wrapping_add((aligned_exp as u64).wrapping_sub(153) << 52);
    let ret = bits(f64::from_bits(result) as f32);
    if ret & 0x7F80_0000 != 0 { ret } else { ret & 0x8000_0000 }
}

/// The SFPU's minimum and maximum: sign-magnitude order, a tie to the first.
pub fn sfpu_min(a: u32, b: u32) -> u32 {
    if sfpu_order(a) <= sfpu_order(b) { a } else { b }
}

pub fn sfpu_max(a: u32, b: u32) -> u32 {
    if sfpu_order(a) >= sfpu_order(b) { a } else { b }
}

fn sfpu_order(a: u32) -> i32 {
    if a & 0x8000_0000 != 0 { (a ^ 0x7FFF_FFFF) as i32 } else { a as i32 }
}

/// SFPARECIP's approximate reciprocal: exponent and a 7-bit mantissa from a table.
pub fn sfpu_arecip(x: u32) -> u32 {
    const LUT: [u8; 128] = [
        127, 125, 123, 121, 119, 117, 116, 114, 112, 110, 109, 107, 105, 104, 102, 100, 99, 97, 96, 94, 93, 91, 90, 88,
        87, 85, 84, 83, 81, 80, 79, 77, 76, 75, 74, 72, 71, 70, 69, 68, 66, 65, 64, 63, 62, 61, 60, 59, 58, 57, 56, 55,
        54, 53, 52, 51, 50, 49, 48, 47, 46, 45, 44, 43, 42, 41, 40, 40, 39, 38, 37, 36, 35, 35, 34, 33, 32, 31, 31, 30,
        29, 28, 28, 27, 26, 25, 25, 24, 23, 23, 22, 21, 21, 20, 19, 19, 18, 17, 17, 16, 15, 15, 14, 14, 13, 12, 12, 11,
        11, 10, 9, 9, 8, 8, 7, 7, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0,
    ];
    let sign = x & 0x8000_0000;
    let x = x & 0x7FFF_FFFF;
    if x < 0x80_0000 {
        return sign | 0x7F80_0000;
    }
    if x < 0x7E80_0000 {
        return sign | ((253 - (x >> 23)) << 23) | ((LUT[((x >> 16) & 0x7F) as usize] as u32) << 16);
    }
    sign
}

/// The packer's Dst value (FP32 bits) to BF16: NaN as infinity, nearest with ties away, denormals as zero.
pub fn pack_dst_bf16(mut value: u32) -> u16 {
    if is_nan(value) {
        value = (value & 0x8000_0000) | 0x7F80_0000;
    }
    value = (value + 0x8000) >> 16;
    if (value & 0x7FFF) < 0x80 { 0 } else { value as u16 }
}

/// A value as packed to BF16 from Dst (an SFPU result).
pub fn pack_sfpu_bf16(value: u32) -> f32 {
    bf16_to_fp32(pack_dst_bf16(value))
}

/// The packer's FP32 L1 accumulation: the packed value added to the one in L1.
pub fn pack_l1_acc_fp32(l1_value: u32, packed_value: u32) -> u32 {
    sfpu_add(l1_value, packed_value)
}

/// The packer's BF16 L1 accumulation: the sum in double, rounded to BF16 nearest-even; NaNs as large finite values.
pub fn pack_l1_acc_bf16(l1_value: u16, packed_value: u16) -> u16 {
    if (l1_value == 0x7F80 && packed_value == 0xFF80) || (l1_value == 0xFF80 && packed_value == 0x7F80) {
        return 0x7FC0;
    }
    let l1_value = if (l1_value & 0x7FFF) < 0x80 { l1_value & 0x8000 } else { l1_value };
    let packed_value = if (packed_value & 0x7FFF) < 0x80 { packed_value & 0x8000 } else { packed_value };
    let mut l1_float = bf16_to_fp32(l1_value) as f64;
    if (l1_value & 0x7FFF) > 0x7F80 {
        l1_float = f64::from_bits((((l1_value & 0x8000) as u64) << 48) | ((0x7FF << 52) - 1));
    }
    let mut packed_float = bf16_to_fp32(packed_value) as f64;
    if (packed_value & 0x7FFF) > 0x7F80 {
        packed_float = f64::from_bits(
            (((packed_value & 0x8000) as u64) << 48)
                | (((255 - 127 + 1023) as u64) << 52)
                | (((packed_value & 0x7F) as u64) << (52 - 7)),
        );
    }
    let result = (l1_float + packed_float).to_bits();
    let sign = ((result >> 48) as u16) & 0x8000;
    let exponent = ((result >> 52) & 0x7FF) as i32 - 1023 + 127;
    let mantissa = result & ((1 << 52) - 1);
    if exponent <= 0 {
        return sign;
    }
    if exponent >= 255 {
        return sign | 0x7F80;
    }
    let rounded = (mantissa + (1 << (51 - 7)) - 1 + ((mantissa >> (52 - 7)) & 1)) >> (52 - 7);
    sign | ((exponent as u32) << 7).wrapping_add(rounded as u32) as u16
}

/// BRISC's FP32 operations, each one fused multiply-add as the firmware's.
pub fn brisc_fma(a: f32, b: f32, c: f32) -> f32 {
    float(sfpu_mad(bits(a), bits(b), bits(c)))
}

pub fn brisc_add(a: f32, b: f32) -> f32 {
    brisc_fma(a, 1.0, b)
}

pub fn brisc_sub(a: f32, b: f32) -> f32 {
    brisc_fma(a, 1.0, float(bits(b) ^ 0x8000_0000))
}

pub fn brisc_mul(a: f32, b: f32) -> f32 {
    brisc_fma(a, b, float((bits(a) ^ bits(b)) & 0x8000_0000))
}

pub fn brisc_fnmsub(a: f32, b: f32, c: f32) -> f32 {
    brisc_fma(float(bits(a) ^ 0x8000_0000), b, c)
}

/// ttsim's fp32_min_max: one NaN loses, two give the canonical NaN, +0 beats -0.
pub fn brisc_max(a: f32, b: f32) -> f32 {
    let (ab, bb) = (bits(a), bits(b));
    if is_nan(ab) {
        return if is_nan(bb) { float(0x7FC0_0000) } else { b };
    }
    if is_nan(bb) {
        return a;
    }
    if a == b {
        return float(ab & bb);
    }
    if a > b { a } else { b }
}

pub fn brisc_rsqrt_approx(x: f32) -> f32 {
    let mut y = float(0x5F37_59DFu32.wrapping_sub(bits(x) >> 1));
    for _ in 0..3 {
        let half_x = brisc_mul(-0.5, x);
        let yy = brisc_mul(y, y);
        y = brisc_mul(y, brisc_fma(half_x, yy, 1.5));
    }
    y
}

/// The firmware's exp(score - maximum) for SwiGLU and attention's corrections (exp_negative): separate SFPU adds and
/// multiplies, fused polynomial terms; 0 below -20.
pub fn exp_negative(score: f32, maximum: f32) -> f32 {
    let x = sfpu_add(bits(score), bits(maximum) ^ 0x8000_0000);
    let bound = sfpu_add(0x41A0_0000, x);
    if (bound.wrapping_sub(1) as i32) < 0 {
        return 0.0;
    }
    let t = sfpu_mul(x, 0x3FB8_AA3B);
    let rounded = sfpu_add(t, 0x4B40_0000);
    let n = sfpu_add(rounded, 0x4B40_0000 ^ 0x8000_0000);
    let reduced = sfpu_mul(n, 0x3F31_7218);
    let r = sfpu_add(x, reduced ^ 0x8000_0000);
    let r2 = sfpu_mul(r, r);
    let mut poly = sfpu_add(r, 0x3F80_0000);
    poly = sfpu_mad(r2, 0x3F00_0000, poly);
    let r3 = sfpu_mul(r, r2);
    poly = sfpu_mad(r3, 0x3E2A_AAAB, poly);
    let r4 = sfpu_mul(r2, r2);
    poly = sfpu_mad(r4, 0x3D2A_AAAB, poly);
    let r5 = sfpu_mul(r, r4);
    poly = sfpu_mad(r5, 0x3C08_8889, poly);
    let scale = (rounded.wrapping_add(127) & 0xFF) << 23;
    float(sfpu_mul(scale, poly))
}

/// sfpu_attention_exp_half's exp_attention: max(x, -88), the range reduction, degree-3 Horner, the exponent scale.
pub fn attention_p_exp(score: f32, maximum: f32) -> f32 {
    let difference = sfpu_add(bits(score), bits(maximum) ^ 0x8000_0000);
    let x = sfpu_max(difference, 0xC2B0_0000);
    let rounded = sfpu_add(sfpu_mul(x, 0x3FB8_AA3B), 0x4B40_0000);
    let n = sfpu_add(rounded, 0x4B40_0000 ^ 0x8000_0000);
    let r = sfpu_mad(n ^ 0x8000_0000, 0x3F31_7218, x);
    let mut poly = sfpu_mad(r, 0x3E2A_97C9, 0x3F01_0000);
    poly = sfpu_mad(poly, r, 0x3F80_0000);
    poly = sfpu_mad(poly, r, 0x3F80_0000);
    let scale = (rounded.wrapping_add(127) & 0xFF) << 23;
    float(sfpu_mul(scale, poly))
}

/// BRISC's exp for x <= 0 (0 at -20 and below): range reduction by ln 2 and a degree-5 polynomial.
pub fn attention_exp_approx(x: f32) -> f32 {
    const INV_LN2: f32 = 1.442_695_040_888_963_4;
    const LN2: f32 = 0.693_147_180_559_945_3;
    if x <= -20.0 {
        return 0.0;
    }
    let x = if x >= 0.0 { 0.0 } else { x };
    // Nearest, ties to even: exact for |t| < 2^22.
    let t = brisc_mul(x, INV_LN2);
    let n = ((t + 12_582_912.0) - 12_582_912.0) as i32;
    let r = brisc_sub(x, brisc_mul(n as f32, LN2));
    let r2 = brisc_mul(r, r);
    let poly1 = brisc_add(r, 1.0);
    let r3 = brisc_mul(r, r2);
    let poly2 = brisc_fma(r2, 0.5, poly1);
    let r4 = brisc_mul(r2, r2);
    let poly3 = brisc_fma(r3, 0.166_666_671_6, poly2);
    let r5 = brisc_mul(r, r4);
    let poly4 = brisc_fma(r4, 0.041_666_667_9, poly3);
    let poly5 = brisc_fma(r5, 0.008_333_333_8, poly4);
    if n < -126 {
        return 0.0;
    }
    brisc_mul(float(((n + 127) as u32) << 23), poly5)
}

/// BRISC's reciprocal: three Newton steps from a bit-level guess.
pub fn attention_recip_approx(x: f32) -> f32 {
    let mut y = float(0x7EF3_11C3u32.wrapping_sub(bits(x)));
    for _ in 0..3 {
        y = brisc_mul(y, brisc_fnmsub(x, y, 2.0));
    }
    y
}

/// SwiGLU as the firmware's SFPU computes it, from BF16-rounded gate and up: clamps, sigmoid by exp_negative and a
/// refined reciprocal, packed to BF16 by SFPSTOCHRND (nearest, ties away; exceptional values normalized).
pub fn swiglu_bf16(gate: f32, up: f32) -> u16 {
    let x = (fp32_to_bf16(gate) as u32) << 16;
    let y = (fp32_to_bf16(up) as u32) << 16;
    let y = sfpu_add(0x3F80_0000, sfpu_max(sfpu_min(y, 0x40E0_0000), 0xC0E0_0000));
    let x = sfpu_min(x, 0x40E0_0000);
    let z = sfpu_mul(x, 0x3FD9_DB23);
    let e = bits(exp_negative(float(z | 0x8000_0000), 0.0));
    let denominator = sfpu_add(0x3F80_0000, e);
    let reciprocal = sfpu_arecip(denominator);
    let reciprocal = sfpu_mul(reciprocal, sfpu_mad(denominator ^ 0x8000_0000, reciprocal, 0x4000_0000));
    let sigmoid = if x & 0x8000_0000 != 0 { sfpu_mul(e, reciprocal) } else { reciprocal };
    let value = denormal_as_zero(sfpu_mul(sfpu_mul(x, sigmoid), y));
    let exponent = (value >> 23) & 255;
    if exponent == 0 {
        0
    } else if exponent == 255 {
        ((value >> 16) & 0xFF80) as u16
    } else {
        ((value + 0x8000) >> 16) as u16
    }
}

/// A sum of squares as the firmware's SFPU forms it for one shard's part of the residual (count values from
/// input[first]): 32 lanes of fused squares over groups of TT_RMS_PARTIALS values, then the lanes added.
fn rms_partial(input: &[f32], first: usize, count: usize) -> f32 {
    let mut low = [0u32; 32];
    let mut high = [0u32; 32];
    let end = first + count;
    let mut base = first;
    while base < end {
        for lane in 0..32 {
            let i = base + (lane / 8) * 16 + (lane % 8) * 2;
            let a = if i < end { bits(input[i]) } else { 0 };
            let b = if i + 1 < end { bits(input[i + 1]) } else { 0 };
            low[lane] = sfpu_mad(a, a, low[lane]);
            high[lane] = sfpu_mad(b, b, high[lane]);
        }
        base += TT_RMS_PARTIALS as usize;
    }
    let mut lanes = [0u32; 32];
    for lane in 0..32 {
        lanes[lane] = sfpu_add(high[lane], low[lane]);
    }
    for column in 0..8 {
        let mut total = lanes[column];
        for row in 1..4 {
            total = sfpu_add(lanes[row * 8 + column], total);
        }
        for row in 0..4 {
            lanes[row * 8 + column] = total;
        }
    }
    for shift in [1, 2, 4] {
        let rotated = lanes;
        for lane in 0..32 {
            lanes[lane] = sfpu_add(rotated[(lane & !7) + ((lane.wrapping_sub(shift)) & 7)], lanes[lane]);
        }
    }
    float(lanes[0])
}

/// RMS norm as the firmware computes it: each shard's sum of squares over its part of the residual (bounds[shard] to
/// bounds[shard + 1]) added on BRISC, then each value times the reciprocal square root and its BF16 weight, packed to
/// BF16 from Dst.
pub fn rms_norm(input: &[f32], weights: &[u16], output: &mut [f32], bounds: &[usize]) {
    let mut sum = 0.0;
    for shard in 0..bounds.len() - 1 {
        sum = brisc_add(sum, rms_partial(input, bounds[shard], bounds[shard + 1] - bounds[shard]));
    }
    let variance = brisc_fma(sum, 1.0 / TT_GPT_OSS_DIM as f32, 1.0e-5);
    let scale = brisc_rsqrt_approx(variance);
    for i in 0..TT_GPT_OSS_DIM as usize {
        let value = sfpu_mul(bits(input[i]), bits(scale));
        output[i] = pack_sfpu_bf16(sfpu_mul(value, (weights[i] as u32) << 16));
    }
}

/// RoPE on `heads` heads of `vector` at `position` (the tables hold half a head of cosines and sines a position), on
/// the SFPU, each value packed to BF16.
pub fn rope(cosines: &[f32], sines: &[f32], vector: &mut [f32], heads: usize, position: usize) {
    const HALF: usize = TT_GPT_OSS_HEAD_SIZE as usize / 2;
    let cosines = &cosines[position * HALF..][..HALF];
    let sines = &sines[position * HALF..][..HALF];
    for head in 0..heads {
        let values = &mut vector[head * 2 * HALF..][..2 * HALF];
        for pair in 0..HALF {
            let (cosine, sine) = (bits(cosines[pair]), bits(sines[pair]));
            let (x, y) = (bits(values[pair]), bits(values[pair + HALF]));
            let x_cos = sfpu_mul(x, cosine);
            let y_cos = sfpu_mul(y, cosine);
            values[pair] = pack_sfpu_bf16(sfpu_mad(y ^ 0x8000_0000, sine, x_cos));
            values[pair + HALF] = pack_sfpu_bf16(sfpu_mad(x, sine, y_cos));
        }
    }
}

/// The four selected experts' down projections (BF16, TT_GPT_OSS_DIM each) weighted by their scales and summed on the
/// SFPU.
pub fn moe_reduce_down4(down4: &[u16], scales: &[f32; 4], output: &mut [f32]) {
    let dim = TT_GPT_OSS_DIM as usize;
    for i in 0..dim {
        let mut accum = sfpu_mul((down4[i] as u32) << 16, bits(scales[0]));
        for selected in 1..4 {
            accum = sfpu_mad((down4[selected * dim + i] as u32) << 16, bits(scales[selected]), accum);
        }
        output[i] = float(accum);
    }
}

/// SwiGLU over the residual's width.
pub fn swiglu(gate: &[f32], up: &[f32], output: &mut [f32]) {
    for i in 0..TT_GPT_OSS_DIM as usize {
        output[i] = bf16_to_fp32(swiglu_bf16(gate[i], up[i]));
    }
}

// -------------------------------------------------------------------------------------------------------------------
// The device proxy's matvecs: the weights (SrcA) against a vector (SrcB) on the Matrix Unit, a block of 16 output rows
// at a time, on tt_matvec.rs's MVMUL.

/// A vector as SrcB takes it: each value BF16 (nearest even) as 19-bit Src data.
fn matvec_b_values(input: &[f32], b_values: &mut [u32]) {
    for (b, &x) in b_values.iter_mut().zip(input) {
        *b = (fp32_to_bf16(x) as u32) << 3;
    }
}

/// A block's 16 rows in Dst (FP32 bits): its two accumulation chains added on the SFPU.
fn matvec_block(chains: &[[u32; 16]; 2]) -> [u32; 16] {
    core::array::from_fn(|row| sfpu_add(chains[0][row], chains[1][row]))
}

/// A BF16 matvec: `weight` holds rows / 16 blocks of columns / 16 tiles (columns / 16 a multiple of four), `input`
/// `columns` values; each block's rows through the BF16 MVMUL into Dst, out as FP32, each packed onto its `bias` (FP32)
/// by L1 accumulation when there is one. `b_values` holds `columns` values of scratch.
pub fn bf16_matvec_f32(
    weight: &[u8],
    columns: usize,
    rows: usize,
    bias: Option<&[f32]>,
    input: &[f32],
    b_values: &mut [u32],
    output: &mut [f32],
) {
    let k_tiles = columns / TILE;
    let block_bytes = k_tiles * TT_MVMUL_BF16_A_TILE_BYTES as usize;
    matvec_b_values(&input[..columns], &mut b_values[..columns]);
    for block in 0..rows / TILE {
        let mut chains = [[0; 16]; 2];
        matvec_bf16(&weight[block * block_bytes..][..block_bytes], &b_values[..columns], k_tiles, &mut chains);
        let dst = matvec_block(&chains);
        for i in 0..TILE {
            let row = block * TILE + i;
            output[row] = float(match bias {
                Some(bias) => pack_l1_acc_fp32(bits(bias[row]), dst[i]),
                None => dst[i],
            });
        }
    }
}

/// bf16_matvec_f32's matvec with each output packed to BF16 from Dst, then onto its bias (BF16) by L1 accumulation.
pub fn bf16_matvec(
    weight: &[u8],
    columns: usize,
    rows: usize,
    bias: Option<&[u16]>,
    input: &[f32],
    b_values: &mut [u32],
    output: &mut [f32],
) {
    let k_tiles = columns / TILE;
    let block_bytes = k_tiles * TT_MVMUL_BF16_A_TILE_BYTES as usize;
    matvec_b_values(&input[..columns], &mut b_values[..columns]);
    for block in 0..rows / TILE {
        let mut chains = [[0; 16]; 2];
        matvec_bf16(&weight[block * block_bytes..][..block_bytes], &b_values[..columns], k_tiles, &mut chains);
        let dst = matvec_block(&chains);
        for i in 0..TILE {
            let row = block * TILE + i;
            let value = pack_dst_bf16(dst[i]);
            output[row] = bf16_to_fp32(match bias {
                Some(bias) => pack_l1_acc_bf16(bias[row], value),
                None => value,
            });
        }
    }
}

/// One expert's BFP8 matvec over the residual's width: `strips` its TT_DIM_ROW_BLOCKS strips, each through the BFP8
/// MVMUL into Dst, packed to BF16, then onto `bias` (the expert's, BF16) by L1 accumulation; into `output` as BF16.
pub fn bfp8_matvec_bf16(strips: &[u8], bias: &[u16], input: &[f32], b_values: &mut [u32], output: &mut [u16]) {
    let dim = TT_GPT_OSS_DIM as usize;
    let strip_bytes = TT_BFP8_STRIP_BYTES as usize;
    matvec_b_values(&input[..dim], &mut b_values[..dim]);
    for block in 0..dim / TILE {
        let mut chains = [[0; 16]; 2];
        matvec_bfp8(&strips[block * strip_bytes..][..strip_bytes], &b_values[..dim], &mut chains);
        let dst = matvec_block(&chains);
        for i in 0..TILE {
            let row = block * TILE + i;
            output[row] = pack_l1_acc_bf16(bias[row], pack_dst_bf16(dst[i]));
        }
    }
}

/// bfp8_matvec_bf16 with its outputs widened to FP32.
pub fn bfp8_matvec(strips: &[u8], bias: &[u16], input: &[f32], b_values: &mut [u32], output: &mut [f32]) {
    let mut values = [0u16; TT_GPT_OSS_DIM as usize];
    bfp8_matvec_bf16(strips, bias, input, b_values, &mut values);
    for (out, &value) in output.iter_mut().zip(&values) {
        *out = bf16_to_fp32(value);
    }
}

// -------------------------------------------------------------------------------------------------------------------
// The device proxy's attention (attention_pass in the firmware): see attention().

const RUN: usize = (TT_KV_SPREAD_BLOCKS * TT_ATTENTION_BLOCK_TOKENS) as usize;
const GROUP: usize = (TT_GPT_OSS_QUERY_HEADS / TT_GPT_OSS_KV_HEADS) as usize;
const HEAD: usize = TT_GPT_OSS_HEAD_SIZE as usize;
const BLOCK: usize = TT_ATTENTION_BLOCK_TOKENS as usize;
const TILE: usize = TT_MVMUL_TILE_DIM as usize;
const TILES: usize = HEAD / TILE;
const PER_QUARTER: usize = TT_ATTENTION_SPANS_MAX as usize;
const MAX_PARTS: usize = TT_KV_MAX_PIECES as usize * PER_QUARTER;

/// What one layer's attention for one token reads besides its query: the layer and position, the cache's layout (the
/// pieces of a full-attention layer's cache, decode's halves, a prefill command's group of tiles and its batch's last
/// count, the helper's runs), the sinks (BF16, one a query head) and the key and value caches (FP32, a position's KV
/// heads in turn).
pub struct Attention<'a> {
    pub layer_index: usize,
    pub position: usize,
    pub pieces: usize,
    pub halves: bool,
    pub group_tiles: usize,
    pub split_count: usize,
    pub helper_runs: usize,
    pub sinks: &'a [u16],
    pub key_cache: &'a [f32],
    pub value_cache: &'a [f32],
}

/// The cache rows a token attends: the sliding window on even layers, every position before it on odd ones.
fn attention_window(layer_index: usize, position: usize) -> (usize, usize) {
    let window = TT_GPT_OSS_SLIDING_WINDOW as usize;
    let first = if layer_index % 2 == 0 && position + 1 > window { position + 1 - window } else { 0 };
    (first, position + 1 - first)
}

/// The query as SrcB takes it: BF16 scaled by 1/8, or a signed zero for an exponent of 3 or less (sfpu_rope).
fn attention_scale_query(x: u16) -> u16 {
    if (x & 0x7F80) > 0x0180 { x - 0x0180 } else { x & 0x8000 }
}

/// Cache row r's position: the ring of a full sliding window holds position p at row p % window.
fn attention_row_position(layer_index: usize, first: usize, row: usize) -> usize {
    let window = TT_GPT_OSS_SLIDING_WINDOW as usize;
    if layer_index % 2 == 0 { first + (row.wrapping_sub(first) & (window - 1)) } else { row }
}

/// The number of quarter `quarter`'s rows among cache rows 0..count-1 (attention_quarter_rows).
fn attention_quarter_rows(count: usize, quarter: usize, quarters: usize) -> usize {
    let rest = count % (RUN * quarters);
    count / (RUN * quarters) * RUN + RUN.min(rest - rest.min(quarter * RUN))
}

/// A quarter's first-half rows when a decode shard's helper takes the second (attention_first_half_rows).
fn attention_first_half_rows(rows: usize, helper_runs: usize) -> usize {
    if rows <= helper_runs * RUN { rows } else { rows.div_ceil(2 * RUN) * RUN }
}

/// Span `span` of `spans`' first row among `rows` (whole runs, as many to each span but the last).
fn attention_span_first(rows: usize, span: usize, spans: usize) -> usize {
    let runs = rows.div_ceil(RUN);
    let per = if spans != 0 { runs.div_ceil(spans) } else { 0 };
    runs.min(span * per) * RUN
}

/// A prefill token's spans over a group of `tiles` tiles: as many as the rows' runs pay for, up to the group.
fn attention_spans(rows: usize, tiles: usize) -> usize {
    let runs = rows.div_ceil(RUN);
    let most = tiles.min(TT_ATTENTION_SPANS_MAX as usize);
    let span_runs = TT_ATTENTION_SPAN_RUNS as usize;
    if most >= 8 && runs >= 64 * span_runs {
        8
    } else if most >= 4 && runs >= 16 * span_runs {
        4
    } else if most >= 2 && runs >= 4 * span_runs {
        2
    } else {
        1
    }
}

/// One query head group's parts: each part's running maximum and denominator per head, and its output (FP32 bits).
struct Parts {
    maximum: [[f32; GROUP]; MAX_PARTS],
    denominator: [[f32; GROUP]; MAX_PARTS],
    dst: [[[u32; HEAD]; GROUP]; MAX_PARTS],
}

impl Parts {
    /// Head `head` of the parts `part` combined in part order into the first, unnormalized (attention_combine_slots):
    /// the maximum, each part's correction, the fused denominator, the output by FP32 L1 accumulation.
    fn combine(&mut self, part: &[usize], head: usize) {
        let mut m = -f32::MAX;
        let mut correction = [0.0f32; MAX_PARTS];
        let mut d = 0.0;
        for &p in part {
            m = brisc_max(m, self.maximum[p][head]);
        }
        for (k, &p) in part.iter().enumerate() {
            correction[k] = attention_exp_approx(self.maximum[p][head] - m);
            d = brisc_fma(self.denominator[p][head], correction[k], d);
        }
        for dim in 0..HEAD {
            let mut sum = sfpu_mul(self.dst[part[0]][head][dim], bits(correction[0]));
            for (k, &p) in part.iter().enumerate().skip(1) {
                sum = pack_l1_acc_fp32(sum, sfpu_mul(self.dst[p][head][dim], bits(correction[k])));
            }
            self.dst[part[0]][head][dim] = sum;
        }
        self.maximum[part[0]][head] = m;
        self.denominator[part[0]][head] = d;
    }
}

/// The firmware's attention (attention_pass): a token attends cache rows 0..count-1 in blocks of 16, with an online
/// softmax over chunks of TT_ATTENTION_SCORE_CHUNK_TOKENS rows. Scores on the Matrix Unit: per block, fidelity phases
/// 0..3, each over the four 16-dimension tiles, BF16 keys (SrcA) against BF16 queries scaled by 1/8 (SrcB), in an FP32
/// Dst. Per chunk, the running maximum takes in the chunk's scores; the denominator and the output are scaled by
/// exp(old - new) (all on the SFPU); P on the SFPU; each head's 16 column sums of P accumulate over the chunk's blocks
/// in block order, then add to the denominator in column order (all on the SFPU). P.V on the Matrix Unit: per block,
/// phases 0 and 1 of the BF16 V (SrcA) against P packed to BF16 (SrcB), in an FP32 Dst. At the end the output times the
/// reciprocal on the SFPU, packed to BF16. The sink starts the maximum and the denominator. A full-attention layer
/// whose cache is spread over `pieces` pieces (32 tiles) attends a quarter of the rows per piece, piece q's rows being
/// those in runs of TT_KV_SPREAD_BLOCKS blocks dealt to the pieces in turn, each quarter with its own online softmax
/// (every quarter's maximum starts at the sink, only quarter 0's denominator has the sink's term). The quarters holding
/// any of the rows then combine: the maximum over them, each one's correction exp(its maximum - maximum), the
/// denominator as the corrected denominators fused in quarter order from zero (on BRISC), and the output as each
/// quarter's times its correction (SFPU), added in quarter order by packer FP32 L1 accumulation. With `halves` (a
/// decode token at 32 tiles, whose shards have helpers) each quarter of more than 8 runs is two parts, its first
/// ceil(runs / 2) runs and the rest (proxy_attention_first_half_rows), each with its own online softmax (only part 0's
/// denominator has the sink's term), combined over the used parts in part order as above. With `group_tiles` (a prefill
/// command's token, a shard's group of tiles; split_count the count of its batch's last token) a quarter (the whole
/// cache on one chip) whose last-token rows hold enough runs (attention_spans) is that many parts of whole runs
/// (attention_span_first), each with its own online softmax (only part 0's denominator has the sink's term). On one
/// chip the spans holding any rows combine as the quarters do above. Across chips a quarter's spans holding any rows,
/// when there are more than one, combine the same way but without normalizing (the maximum, denominator and FP32 output
/// are the quarter's), and the quarters then combine as above.
/// Into `output` (the query's width, each value BF16); `scores` holds a chunk's scores (TT_ATTENTION_SCORE_CHUNK_TOKENS
/// x GROUP). The Matrix Unit's products are tt_matvec.rs's MVMUL's.
pub fn attention(a: &Attention, query: &[f32], scores: &mut [f32], output: &mut [f32]) {
    const LOWEST: u32 = 0xFF7F_FFFF; // -FLT_MAX, the score of a position past the last
    let (first, count) = attention_window(a.layer_index, a.position);
    let full = a.layer_index % 2 != 0;
    let quarters = if full { a.pieces } else { 1 };
    let half_shift = quarters > 1 && a.halves;
    let mut quarter_spans = [0usize; TT_KV_MAX_PIECES as usize];
    for (quarter, spans) in quarter_spans.iter_mut().enumerate().take(quarters) {
        let split_rows = attention_quarter_rows(a.split_count, quarter, quarters);
        *spans = if full && a.group_tiles != 0 {
            attention_spans(split_rows, a.group_tiles)
        } else {
            1 << half_shift as usize
        };
    }
    let parts = quarters * PER_QUARTER;
    let mut p = Parts {
        maximum: [[0.0; GROUP]; MAX_PARTS],
        denominator: [[0.0; GROUP]; MAX_PARTS],
        dst: [[[0; HEAD]; GROUP]; MAX_PARTS],
    };
    for kv_head in 0..TT_GPT_OSS_KV_HEADS as usize {
        let head_base = kv_head * GROUP;
        let mut query_src = [[0u32; HEAD]; GROUP];
        p.dst = [[[0; HEAD]; GROUP]; MAX_PARTS];
        let mut part_rows = [0usize; MAX_PARTS];
        for (local_head, src) in query_src.iter_mut().enumerate() {
            for (dim, value) in src.iter_mut().enumerate() {
                let q = fp32_to_bf16(query[(head_base + local_head) * HEAD + dim]);
                *value = (attention_scale_query(q) as u32) << 3;
            }
        }
        for part in 0..parts {
            let quarter = part / PER_QUARTER;
            let sub = part % PER_QUARTER;
            let spans = quarter_spans[quarter];
            if sub >= spans {
                part_rows[part] = 0;
                continue;
            }
            let quarter_rows = attention_quarter_rows(count, quarter, quarters);
            let (mut skip, mut rows) = (0, quarter_rows);
            if spans > 1 && !half_shift {
                let split_rows = attention_quarter_rows(a.split_count, quarter, quarters);
                let span_first = attention_span_first(split_rows, sub, spans);
                let span_end = attention_span_first(split_rows, sub + 1, spans);
                skip = span_first;
                rows = if quarter_rows > span_first { quarter_rows.min(span_end) - span_first } else { 0 };
            } else if half_shift {
                let first_half = attention_first_half_rows(quarter_rows, a.helper_runs);
                skip = if sub != 0 { first_half } else { 0 };
                rows = (if sub != 0 { quarter_rows } else { first_half }) - skip;
            }
            // The quarter's row r is cache row (r / RUN * quarters + quarter) * RUN + r % RUN; the part's row r is
            // the quarter's skip + r.
            let cache_row = |row: usize| ((skip + row) / RUN * quarters + quarter) * RUN + (skip + row) % RUN;
            let cache_offset = |row: usize| {
                let token = attention_row_position(a.layer_index, first, cache_row(row));
                (token * TT_GPT_OSS_KV_HEADS as usize + kv_head) * HEAD
            };
            part_rows[part] = rows;
            for local_head in 0..GROUP {
                p.maximum[part][local_head] = bf16_to_fp32(a.sinks[head_base + local_head]);
                p.denominator[part][local_head] = if part == 0 { 1.0 } else { 0.0 }; // the sink's own term, exp(0)
            }
            let mut chunk = 0;
            while chunk < rows {
                let tokens = (rows - chunk).min(TT_ATTENTION_SCORE_CHUNK_TOKENS as usize);
                let blocks = tokens.div_ceil(BLOCK);
                let mut chunk_maximum = p.maximum[part];
                for block in 0..blocks {
                    let valid = BLOCK.min(tokens - block * BLOCK);
                    let mut key_src = [[[0u32; BLOCK]; TILE]; TILES];
                    for lane in 0..valid {
                        let key = &a.key_cache[cache_offset(chunk + block * BLOCK + lane)..][..HEAD];
                        for dim in 0..HEAD {
                            key_src[dim / TILE][dim % TILE][lane] = (fp32_to_bf16(key[dim]) as u32) << 3;
                        }
                    }
                    for local_head in 0..GROUP {
                        let mut dst = [0u32; BLOCK];
                        for phase in 0..4 {
                            for tile in 0..TILES {
                                let b: &[u32; TILE] = query_src[local_head][tile * TILE..][..TILE].try_into().unwrap();
                                mvmul_row_phase(&key_src[tile], b, phase, &mut dst);
                            }
                        }
                        for lane in 0..valid {
                            let score = float(dst[lane]);
                            scores[(block * BLOCK + lane) * GROUP + local_head] = score;
                            chunk_maximum[local_head] = brisc_max(chunk_maximum[local_head], score);
                        }
                    }
                }
                for local_head in 0..GROUP {
                    let alpha = exp_negative(p.maximum[part][local_head], chunk_maximum[local_head]);
                    let masked = attention_p_exp(float(LOWEST), chunk_maximum[local_head]);
                    p.maximum[part][local_head] = chunk_maximum[local_head];
                    let maximum = chunk_maximum[local_head];
                    let denominator = &mut p.denominator[part][local_head];
                    *denominator = float(sfpu_mul(bits(*denominator), bits(alpha)));
                    for token in 0..tokens {
                        let score = &mut scores[token * GROUP + local_head];
                        *score = attention_p_exp(*score, maximum);
                    }
                    let mut columns = [0u32; BLOCK];
                    for (column, sum) in columns.iter_mut().enumerate() {
                        for block in 0..blocks {
                            let token = block * BLOCK + column;
                            let weight = if token < tokens { scores[token * GROUP + local_head] } else { masked };
                            *sum = sfpu_add(*sum, bits(weight));
                        }
                    }
                    for sum in columns {
                        *denominator = float(sfpu_add(bits(*denominator), sum));
                    }
                    if chunk != 0 {
                        for value in p.dst[part][local_head].iter_mut() {
                            *value = sfpu_mul(*value, bits(alpha));
                        }
                    }
                }
                for block in 0..blocks {
                    let valid = BLOCK.min(tokens - block * BLOCK);
                    let mut value_src = [[[0u32; TILE]; BLOCK]; TILES];
                    for lane in 0..valid {
                        let value = &a.value_cache[cache_offset(chunk + block * BLOCK + lane)..][..HEAD];
                        for dim in 0..HEAD {
                            value_src[dim / TILE][lane][dim % TILE] = (fp32_to_bf16(value[dim]) as u32) << 3;
                        }
                    }
                    for local_head in 0..GROUP {
                        let mut weight_src = [0u32; BLOCK];
                        for lane in 0..valid {
                            let weight = pack_sfpu_bf16(bits(scores[(block * BLOCK + lane) * GROUP + local_head]));
                            weight_src[lane] = (bits(weight) >> 16) << 3;
                        }
                        for tile in 0..TILES {
                            for phase in 0..2 {
                                let dst: &mut [u32; TILE] =
                                    (&mut p.dst[part][local_head][tile * TILE..][..TILE]).try_into().unwrap();
                                mvmul_row_phase(&value_src[tile], &weight_src, phase, dst);
                            }
                        }
                    }
                }
                chunk += TT_ATTENTION_SCORE_CHUNK_TOKENS as usize;
            }
        }
        // The parts the last combine takes, in part order: with spans across chips each quarter's (its spans
        // combined first where more than one holds rows), otherwise every part holding rows.
        let spanned = !half_shift && quarter_spans[0] > 1;
        let mut final_part = [0usize; MAX_PARTS];
        let mut final_used = 0;
        for (quarter, &spans) in quarter_spans.iter().enumerate().take(quarters) {
            let base = quarter * PER_QUARTER;
            if !half_shift && quarters > 1 {
                let mut span_part = [0usize; PER_QUARTER];
                let mut used = 1;
                for sub in 0..spans {
                    span_part[sub] = base + sub;
                    if part_rows[base + sub] != 0 {
                        used = sub + 1;
                    }
                }
                if used > 1 {
                    for local_head in 0..GROUP {
                        p.combine(&span_part[..used], local_head);
                    }
                }
                if part_rows[base] != 0 {
                    final_part[final_used] = base;
                    final_used += 1;
                }
                continue;
            }
            for sub in 0..spans {
                if part_rows[base + sub] != 0 {
                    final_part[final_used] = base + sub;
                    final_used += 1;
                }
            }
        }
        for local_head in 0..GROUP {
            let query_base = (head_base + local_head) * HEAD;
            if quarters > 1 || spanned {
                p.combine(&final_part[..final_used], local_head); // into part 0, which always holds rows
            }
            let reciprocal = bits(attention_recip_approx(p.denominator[0][local_head]));
            for dim in 0..HEAD {
                output[query_base + dim] = pack_sfpu_bf16(sfpu_mul(p.dst[0][local_head][dim], reciprocal));
            }
        }
    }
}

/// One value and router index of the SFPSWAP network's registers: reg[register][subvector][column].
type SwapRegs = [[[(u32, usize); 8]; 4]; 4];

/// SFPSWAP of registers a and b in every subvector's columns: mode 1 keeps the larger in a, 2 the larger in a for
/// subvectors 0 and 1, 3 for the even subvectors; equal values order by sign.
fn sfpswap(reg: &mut SwapRegs, a: usize, b: usize, mode: u32) {
    for s in 0..4 {
        let a_max = mode == 1 || if mode == 2 { s < 2 } else { s & 1 == 0 };
        for c in 0..8 {
            let (av, bv) = (reg[a][s][c].0, reg[b][s][c].0);
            let ak = (av ^ (((av as i32) >> 30) as u32 >> 1)) as i32;
            let bk = (bv ^ (((bv as i32) >> 30) as u32 >> 1)) as i32;
            let smaller = ak < bk || (av == bv && av >> 31 != 0);
            if smaller == a_max {
                let t = reg[a][s][c];
                reg[a][s][c] = reg[b][s][c];
                reg[b][s][c] = t;
            }
        }
    }
}

/// Registers and subvectors exchanged.
fn swap_transpose(reg: &mut SwapRegs) {
    for r in 0..4 {
        for s in r + 1..4 {
            for c in 0..8 {
                let t = reg[r][s][c];
                reg[r][s][c] = reg[s][r][c];
                reg[s][r][c] = t;
            }
        }
    }
}

fn swap_merge4(reg: &mut SwapRegs, mode: u32) {
    sfpswap(reg, 0, 2, mode);
    sfpswap(reg, 1, 3, mode);
    sfpswap(reg, 0, 1, mode);
    sfpswap(reg, 2, 3, mode);
}

/// The router's top four experts as the firmware's SFPSWAP network finds them (32 or 128 experts; its handling of
/// equal values included), and their softmax weights on BRISC.
pub fn select_top4(router: &[f32], indices: &mut [usize; 4], weights: &mut [f32; 4]) {
    let mut reg: SwapRegs = [[[(0, 0); 8]; 4]; 4];
    for (r, register) in reg.iter_mut().enumerate() {
        for (s, subvector) in register.iter_mut().enumerate() {
            for (c, entry) in subvector.iter_mut().enumerate() {
                let i = (r / 2) * 64 + (r & 1) + 16 * s + 2 * c;
                *entry = (if i < router.len() { bits(router[i]) } else { 0 }, i);
            }
        }
    }
    let wide = router.len() == 128;
    if wide {
        sfpswap(&mut reg, 0, 1, 3);
        sfpswap(&mut reg, 2, 3, 3);
        sfpswap(&mut reg, 0, 2, 3);
        sfpswap(&mut reg, 1, 3, 3);
        sfpswap(&mut reg, 1, 2, 3);
        swap_transpose(&mut reg);
        sfpswap(&mut reg, 0, 1, 1);
        sfpswap(&mut reg, 2, 3, 1);
        swap_transpose(&mut reg);
        swap_merge4(&mut reg, 2);
        swap_transpose(&mut reg);
        sfpswap(&mut reg, 0, 2, 1);
        swap_transpose(&mut reg);
        swap_merge4(&mut reg, 1);
    } else {
        sfpswap(&mut reg, 0, 1, 3);
        swap_transpose(&mut reg);
        sfpswap(&mut reg, 0, 1, 1);
        swap_transpose(&mut reg);
        sfpswap(&mut reg, 0, 1, 1);
    }
    let candidate = |c: usize, rank: usize| if wide { reg[rank][0][c] } else { reg[rank & 1][rank / 2][c] };
    let mut position = [0usize; 8];
    for index in indices.iter_mut() {
        let mut best = 0;
        for c in 1..8 {
            if float(candidate(c, position[c]).0) > float(candidate(best, position[best]).0) {
                best = c;
            }
        }
        *index = candidate(best, position[best]).1;
        position[best] += 1;
    }
    let maximum = router[indices[0]];
    let mut exp_weights = [0.0f32; 4];
    let mut weight_sum = 0.0;
    for i in 0..4 {
        exp_weights[i] = attention_exp_approx(brisc_sub(router[indices[i]], maximum));
        weight_sum = brisc_add(weight_sum, exp_weights[i]);
    }
    let reciprocal = attention_recip_approx(weight_sum);
    for i in 0..4 {
        weights[i] = brisc_mul(exp_weights[i], reciprocal);
    }
}

// -------------------------------------------------------------------------------------------------------------------
// The device proxy's layers: a token through the model as the firmware computes it, on the operations above.

/// A BF16 weight as the matvecs take it: rows / 16 blocks of columns / 16 tiles.
pub struct Matrix<'a> {
    pub data: &'a [u8],
    pub columns: usize,
    pub rows: usize,
}

/// One layer's weights: the norms (BF16), the attention's projections with their biases (FP32 but V's, BF16) and its
/// sinks, the router (FP32 bias), and the experts' gate, up and down tensors (their records in ProxyModel's experts)
/// with their biases (BF16, TT_GPT_OSS_DIM an expert).
pub struct ProxyLayer<'a> {
    pub attention_norm: &'a [u16],
    pub post_attention_norm: &'a [u16],
    pub query: Matrix<'a>,
    pub query_bias: &'a [f32],
    pub key: Matrix<'a>,
    pub key_bias: &'a [f32],
    pub value: Matrix<'a>,
    pub value_bias: &'a [u16],
    pub attention_output: Matrix<'a>,
    pub attention_output_bias: &'a [f32],
    pub sinks: &'a [u16],
    pub router: Matrix<'a>,
    pub router_bias: &'a [f32],
    pub gate: usize,
    pub gate_bias: &'a [u16],
    pub up: usize,
    pub up_bias: &'a [u16],
    pub down: usize,
    pub down_bias: &'a [u16],
}

/// The model: the embeddings (BF16, TT_GPT_OSS_DIM a token), the output norm and projection, the RoPE tables (a row of
/// TT_GPT_OSS_HEAD_SIZE / 2 a position), the layers, and what the experts' strips are read from.
pub struct ProxyModel<'a> {
    pub embeddings: &'a [u16],
    pub output_norm: &'a [u16],
    pub output: Matrix<'a>,
    pub rope_cosines: &'a [f32],
    pub rope_sines: &'a [f32],
    pub layers: Vec<ProxyLayer<'a>>,
    pub experts: &'a DeviceWeights,
}

/// How the mesh splits a token's work: the RMS norm's shard bounds (element offsets, shards + 1 of them) and
/// attention's cache layout (see Attention).
pub struct ProxyLayout<'a> {
    pub norm_bounds: &'a [usize],
    pub pieces: usize,
    pub halves: bool,
    pub group_tiles: usize,
    pub split_count: usize,
    pub helper_runs: usize,
}

/// The proxy's state: each layer's KV cache (FP32, a position's KV heads in turn) and the vectors a token goes through.
pub struct Proxy<'a> {
    model: ProxyModel<'a>,
    key_caches: Vec<Vec<f32>>,
    value_caches: Vec<Vec<f32>>,
    x: Vec<f32>,
    normalized: Vec<f32>,
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    attended: Vec<f32>,
    projected: Vec<f32>,
    residual: Vec<f32>,
    router: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    hidden: Vec<f32>,
    down4: Vec<u16>,
    moe_output: Vec<f32>,
    logits: Vec<f32>,
    scores: Vec<f32>,
    b_values: Vec<u32>,
}

/// A residual add: one FP32 value packed with L1 accumulation onto another.
fn add_residual(a: f32, b: f32) -> f32 {
    float(pack_l1_acc_fp32(bits(a), bits(b)))
}

impl<'a> Proxy<'a> {
    /// The state for `token_capacity` positions of `model`, whose router has `experts` outputs.
    pub fn new(model: ProxyModel<'a>, token_capacity: usize, experts: usize) -> Self {
        let dim = TT_GPT_OSS_DIM as usize;
        let query_width = TT_GPT_OSS_QUERY_WIDTH as usize;
        let kv_width = (TT_GPT_OSS_KV_HEADS * TT_GPT_OSS_HEAD_SIZE) as usize;
        let layers = model.layers.len();
        Proxy {
            model,
            key_caches: vec![vec![0.0; token_capacity * kv_width]; layers],
            value_caches: vec![vec![0.0; token_capacity * kv_width]; layers],
            x: vec![0.0; dim],
            normalized: vec![0.0; dim],
            query: vec![0.0; query_width],
            key: vec![0.0; kv_width],
            value: vec![0.0; kv_width],
            attended: vec![0.0; query_width],
            projected: vec![0.0; dim],
            residual: vec![0.0; dim],
            router: vec![0.0; experts],
            gate: vec![0.0; dim],
            up: vec![0.0; dim],
            hidden: vec![0.0; dim],
            down4: vec![0; 4 * dim],
            moe_output: vec![0.0; dim],
            logits: vec![0.0; TT_GPT_OSS_VOCAB as usize],
            scores: vec![0.0; token_capacity * GROUP],
            b_values: vec![0; query_width],
        }
    }

    /// The last token's residual stream (after the layers run) and logits (after finish_logits).
    pub fn x(&self) -> &[f32] {
        &self.x
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    /// Layer `layer`'s key or value cache.
    pub fn cache(&self, layer: usize, values: bool) -> &[f32] {
        if values { &self.value_caches[layer] } else { &self.key_caches[layer] }
    }

    /// Token `token` (below TT_GPT_OSS_VOCAB) at `position` through the first `layer_limit` layers, into x.
    pub fn forward_token(&mut self, token: usize, position: usize, layer_limit: usize, layout: &ProxyLayout) {
        let dim = TT_GPT_OSS_DIM as usize;
        for (x, &value) in self.x.iter_mut().zip(&self.model.embeddings[token * dim..][..dim]) {
            *x = bf16_to_fp32(value);
        }
        for i in 0..layer_limit {
            self.attention_layer(i, position, layout);
            let layer = &self.model.layers[i];
            rms_norm(&self.residual, layer.post_attention_norm, &mut self.normalized, layout.norm_bounds);
            self.moe(i);
            for j in 0..dim {
                self.x[j] = add_residual(self.moe_output[j], self.residual[j]);
            }
        }
    }

    /// The attention half of layer i: the attention norm (left in normalized), Q/K/V, RoPE, the cache rows,
    /// attention, the output projection and the residual (into residual).
    fn attention_layer(&mut self, i: usize, position: usize, layout: &ProxyLayout) {
        let layer = &self.model.layers[i];
        let kv_width = self.key.len();
        rms_norm(&self.x, layer.attention_norm, &mut self.normalized, layout.norm_bounds);
        let (input, b) = (&self.normalized, &mut self.b_values);
        let q = &layer.query;
        bf16_matvec_f32(q.data, q.columns, q.rows, Some(layer.query_bias), input, b, &mut self.query);
        let k = &layer.key;
        bf16_matvec_f32(k.data, k.columns, k.rows, Some(layer.key_bias), input, b, &mut self.key);
        let v = &layer.value;
        bf16_matvec(v.data, v.columns, v.rows, Some(layer.value_bias), input, b, &mut self.value);
        let (cosines, sines) = (self.model.rope_cosines, self.model.rope_sines);
        rope(cosines, sines, &mut self.query, TT_GPT_OSS_QUERY_HEADS as usize, position);
        rope(cosines, sines, &mut self.key, TT_GPT_OSS_KV_HEADS as usize, position);
        self.key_caches[i][position * kv_width..][..kv_width].copy_from_slice(&self.key);
        self.value_caches[i][position * kv_width..][..kv_width].copy_from_slice(&self.value);
        let a = Attention {
            layer_index: i,
            position,
            pieces: layout.pieces,
            halves: layout.halves,
            group_tiles: layout.group_tiles,
            split_count: layout.split_count,
            helper_runs: layout.helper_runs,
            sinks: layer.sinks,
            key_cache: &self.key_caches[i],
            value_cache: &self.value_caches[i],
        };
        attention(&a, &self.query, &mut self.scores, &mut self.attended);
        let o = &layer.attention_output;
        let bias = Some(layer.attention_output_bias);
        bf16_matvec_f32(o.data, o.columns, o.rows, bias, &self.attended, &mut self.b_values, &mut self.projected);
        for j in 0..self.residual.len() {
            self.residual[j] = add_residual(self.x[j], self.projected[j]);
        }
    }

    /// Layer i's experts on normalized, into moe_output: the router, its top four, each one's gate, up, SwiGLU and
    /// down, and their weighted sum.
    fn moe(&mut self, i: usize) {
        let layer = &self.model.layers[i];
        let dim = TT_GPT_OSS_DIM as usize;
        let r = &layer.router;
        let bias = Some(layer.router_bias);
        bf16_matvec_f32(r.data, r.columns, r.rows, bias, &self.normalized, &mut self.b_values, &mut self.router);
        let mut indices = [0; 4];
        let mut weights = [0.0; 4];
        select_top4(&self.router, &mut indices, &mut weights);
        let experts = self.model.experts;
        for (selected, &expert) in indices.iter().enumerate() {
            let (input, b) = (&self.normalized, &mut self.b_values);
            let bias = &layer.gate_bias[expert * dim..][..dim];
            experts.with_expert_strips(layer.gate, expert, |s| bfp8_matvec(s, bias, input, b, &mut self.gate));
            let bias = &layer.up_bias[expert * dim..][..dim];
            experts.with_expert_strips(layer.up, expert, |s| bfp8_matvec(s, bias, input, b, &mut self.up));
            swiglu(&self.gate, &self.up, &mut self.hidden);
            let (bias, output) = (&layer.down_bias[expert * dim..][..dim], &mut self.down4[selected * dim..][..dim]);
            experts.with_expert_strips(layer.down, expert, |s| bfp8_matvec_bf16(s, bias, &self.hidden, b, output));
        }
        moe_reduce_down4(&self.down4, &weights, &mut self.moe_output);
    }

    /// The logits from x: the output norm and projection.
    pub fn finish_logits(&mut self, layout: &ProxyLayout) {
        rms_norm(&self.x, self.model.output_norm, &mut self.normalized, layout.norm_bounds);
        let o = &self.model.output;
        bf16_matvec_f32(o.data, o.columns, o.rows, None, &self.normalized, &mut self.b_values, &mut self.logits);
    }
}
