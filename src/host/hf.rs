// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! A Hugging Face gpt-oss checkpoint: its config.json, checked against the fixed shape tt-lab runs (gpt-oss-20b or
//! gpt-oss-120b), and its device weights as records with llama.cpp's tensor names ("blk.0.attn_q.weight"), in the
//! formats and order the device image takes (the order places them in DRAM). Payloads are converted on request from
//! the checkpoint's read-only mmaps (safetensors.rs), single-threaded. The CPU model reads the same records: matrices
//! as their BF16 values in place, the rest widened to F32. Untrusted input. requant.rs converts the experts; a BF16
//! matrix's tiles are transposed in AVX2 on x86-64 (mod x86).

use crate::constants::*;
use crate::json::{self, Error, Value};
use crate::platform;
use crate::requant::{self, STRIP_BYTES};
use crate::safetensors::{Checkpoint, Dtype};
use crate::tensor::Mxfp4;
use crate::tt_backend::{
    CHANNEL_USABLE, Dest, Dram, Mesh, Refusal, Region, Stripes, Weight, fp32_to_bf16, place_embedding, place_per_chip,
    place_router, place_stripes,
};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;
use std::time::Instant;

pub const FORMAT_BF16_LINEAR: u32 = 1;
pub const FORMAT_BF16_TENSIX: u32 = 2;
// Formats 3 (BFP4 strips) and 4 (output-row shared exponents) are retired. Format 5 transposes each 16x16 tile:
// exponents[k_tile * 16 + row], data[k_tile * 256 + row * 16 + column] (requant.rs).
pub const FORMAT_BFP8_STRIP: u32 = 5;
const TILE: usize = 16;
const DIM: usize = 2880;
const VOCAB: u64 = 201088;

/// What the rest of tt-lab takes from the config.
pub struct Config {
    pub layers: usize,
    pub experts: usize,
    pub eos_token_id: u32,
    pub vocab_size: usize,
}

/// A member that must be a number; an error names the file and the key.
fn number(value: &Value, key: &[u8], path: &[u8]) -> Result<f64, Error> {
    match *value.at(key)? {
        Value::Number(n, _) => Ok(n),
        _ => Err(json::error(&[path, b": ", key, b" is not a number"])),
    }
}

/// The config.json `text` (read from `path`), checked in this order.
pub fn config(path: &[u8], text: &[u8]) -> Result<Config, Error> {
    let config = json::parse_value(text, path)?;
    let rope = config.at(b"rope_scaling")?;
    let fixed = config.at(b"model_type")?.string()? == b"gpt_oss"
        && number(&config, b"hidden_size", path)? == 2880.0
        && number(&config, b"intermediate_size", path)? == 2880.0
        && number(&config, b"head_dim", path)? == 64.0
        && number(&config, b"num_attention_heads", path)? == 64.0
        && number(&config, b"num_key_value_heads", path)? == 8.0
        && number(&config, b"num_experts_per_tok", path)? == 4.0
        && number(&config, b"sliding_window", path)? == 128.0
        && number(&config, b"rope_theta", path)? == 150000.0
        && number(&config, b"rms_norm_eps", path)? == 1e-5
        && number(&config, b"swiglu_limit", path)? == 7.0
        && rope.at(b"rope_type")?.string()? == b"yarn"
        && number(rope, b"factor", path)? == 32.0
        && number(rope, b"beta_fast", path)? == 32.0
        && number(rope, b"beta_slow", path)? == 1.0
        && number(rope, b"original_max_position_embeddings", path)? == 4096.0
        && matches!(rope.at(b"truncate")?, Value::False)
        && config.at(b"quantization_config")?.at(b"quant_method")?.string()? == b"mxfp4";
    let layer_types = config.at(b"layer_types")?.items();
    for (i, layer_type) in layer_types.iter().enumerate() {
        let expected: &[u8] = if i % 2 == 1 { b"full_attention" } else { b"sliding_attention" };
        if layer_type.string()? != expected {
            return Err(json::error(&[path, b": layers must alternate sliding and full attention"]));
        }
    }
    let layers = config.at(b"num_hidden_layers")?.integer()? as usize;
    let experts = config.at(b"num_local_experts")?.integer()? as usize;
    let eos_token_id = config.at(b"eos_token_id")?.integer()? as u32;
    let vocab_size = config.at(b"vocab_size")?.integer()? as usize;
    let model = (layers == 24 && experts == 32) || (layers == 36 && experts == 128);
    if !fixed || !model || vocab_size != 201088 || layer_types.len() != layers {
        return Err(json::error(&[path, b": only gpt-oss-20b and gpt-oss-120b are supported"]));
    }
    Ok(Config { layers, experts, eos_token_id, vocab_size })
}

pub struct Record {
    pub name: String,
    pub format: u32,
    pub shape: Vec<u64>, // The contiguous dimension is first.
    pub size: u64,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Linear,
    Tensix,
    Experts,
}

/// Where a record's values come from: its rows x columns matrix's row r, column c is the checkpoint tensor's row
/// r * row_step + row_offset (per expert for experts), element c * column_step + column_offset.
struct Source {
    kind: Kind,
    values: usize, // BF16 or F32 values, or an expert matrix's code blocks (the checkpoint's tensor index).
    scales: Option<usize>, // Experts only.
    rows: usize,
    columns: usize,
    row_step: usize,
    row_offset: usize,
    column_step: usize,
    column_offset: usize,
}

pub struct Weights {
    pub config: Config,
    checkpoint: Checkpoint,
    pub records: Vec<Record>,
    index: HashMap<String, usize>, // the records by name
    sources: Vec<Source>,
    // The checkpoint tensors record i is the last to read and no record uses in place: convert(i) releases them.
    released_after: Vec<Vec<usize>>,
    f32_values: Vec<OnceLock<Box<[f32]>>>,
}

fn source(kind: Kind, values: usize, rows: usize, columns: usize) -> Source {
    Source { kind, values, scales: None, rows, columns, row_step: 1, row_offset: 0, column_step: 1, column_offset: 0 }
}

impl Weights {
    /// The checkpoint in `directory`: its config and its tensors, checked, as the device's records.
    pub fn open(directory: &str) -> Result<Weights, Error> {
        let config_path = format!("{directory}/config.json");
        let config = config(config_path.as_bytes(), &crate::read_file(&config_path)?)?;
        let checkpoint = Checkpoint::open(directory)?;
        let experts = config.experts;
        let (dim, vocab, e) = (DIM as u64, VOCAB, experts as u64);
        let require = |name: &str, shape: &[u64], codes: bool| {
            let found = checkpoint.find(name.as_bytes());
            let tensor = found.map(|i| checkpoint.tensor(i));
            match tensor {
                Some(t) if (t.dtype == Dtype::U8) == codes && t.shape == shape => Ok(found.unwrap()),
                _ => Err(format!("checkpoint tensor missing or of unexpected type or shape: {name}")),
            }
        };
        // A BF16 or F32 matrix of rows x columns, row-major (a vector with columns 1).
        let matrix = |kind, name: &str, rows: u64, columns: u64| -> Result<Source, Error> {
            Ok(if columns == 1 {
                source(kind, require(name, &[rows], false)?, 1, rows as usize)
            } else {
                source(kind, require(name, &[rows, columns], false)?, rows as usize, columns as usize)
            })
        };
        use Kind::{Linear, Tensix};
        let (linear, tensix, bfp8) = (FORMAT_BF16_LINEAR, FORMAT_BF16_TENSIX, FORMAT_BFP8_STRIP);
        let mut records = Vec::new();
        let mut sources = Vec::new();
        let mut add = |name: String, format: u32, shape: &[u64], source: Source| {
            let size = if source.kind == Kind::Experts {
                e * (dim / TILE as u64) * STRIP_BYTES as u64
            } else {
                (source.rows * source.columns * 2) as u64
            };
            records.push(Record { name, format, shape: shape.to_vec(), size });
            sources.push(source);
        };
        add("output.weight".into(), tensix, &[dim, vocab], matrix(Tensix, "lm_head.weight", vocab, dim)?);
        add("output_norm.weight".into(), linear, &[dim], matrix(Linear, "model.norm.weight", dim, 1)?);
        let embeddings = matrix(Linear, "model.embed_tokens.weight", vocab, dim)?;
        add("token_embd.weight".into(), linear, &[dim, vocab], embeddings);
        for layer in 0..config.layers {
            let g = |name: &str| format!("blk.{layer}.{name}");
            let h = |name: &str| format!("model.layers.{layer}.{name}");
            let attention = |name: &str| h(&format!("self_attn.{name}"));
            let mlp = |name: &str| h(&format!("mlp.experts.{name}"));
            // gate_up_proj interleaves the two: gate on even rows (and bias elements), up on odd ones.
            let gate_up_bias = |parity| -> Result<Source, Error> {
                let values = require(&mlp("gate_up_proj_bias"), &[e, 2 * dim], false)?;
                Ok(Source { column_step: 2, column_offset: parity, ..source(Linear, values, experts, DIM) })
            };
            let expert_matrix = |name: &str, step: u64, offset| -> Result<Source, Error> {
                let values = require(&mlp(&format!("{name}_blocks")), &[e, step * dim, dim / 32, 16], true)?;
                let scales = require(&mlp(&format!("{name}_scales")), &[e, step * dim, dim / 32], true)?;
                let matrix = source(Kind::Experts, values, DIM, DIM);
                Ok(Source { scales: Some(scales), row_step: step as usize, row_offset: offset, ..matrix })
            };
            let (per_expert, expert_weight) = ([dim, e], [dim, dim, e]);
            add(g("attn_k.bias"), linear, &[512], matrix(Linear, &attention("k_proj.bias"), 512, 1)?);
            add(g("attn_k.weight"), tensix, &[dim, 512], matrix(Tensix, &attention("k_proj.weight"), 512, dim)?);
            add(g("attn_norm.weight"), linear, &[dim], matrix(Linear, &h("input_layernorm.weight"), dim, 1)?);
            add(g("attn_output.bias"), linear, &[dim], matrix(Linear, &attention("o_proj.bias"), dim, 1)?);
            let o_proj = matrix(Tensix, &attention("o_proj.weight"), dim, 4096)?;
            add(g("attn_output.weight"), tensix, &[4096, dim], o_proj);
            add(g("attn_q.bias"), linear, &[4096], matrix(Linear, &attention("q_proj.bias"), 4096, 1)?);
            add(g("attn_q.weight"), tensix, &[dim, 4096], matrix(Tensix, &attention("q_proj.weight"), 4096, dim)?);
            add(g("attn_sinks.weight"), linear, &[64], matrix(Linear, &attention("sinks"), 64, 1)?);
            add(g("attn_v.bias"), linear, &[512], matrix(Linear, &attention("v_proj.bias"), 512, 1)?);
            add(g("attn_v.weight"), tensix, &[dim, 512], matrix(Tensix, &attention("v_proj.weight"), 512, dim)?);
            add(g("ffn_down_exps.bias"), linear, &per_expert, matrix(Linear, &mlp("down_proj_bias"), e, dim)?);
            add(g("ffn_down_exps.weight.bfp8"), bfp8, &expert_weight, expert_matrix("down_proj", 1, 0)?);
            add(g("ffn_gate_exps.bias"), linear, &per_expert, gate_up_bias(0)?);
            add(g("ffn_gate_exps.weight.bfp8"), bfp8, &expert_weight, expert_matrix("gate_up_proj", 2, 0)?);
            add(g("ffn_gate_inp.bias"), linear, &[e], matrix(Linear, &h("mlp.router.bias"), e, 1)?);
            add(g("ffn_gate_inp.weight"), tensix, &[dim, e], matrix(Tensix, &h("mlp.router.weight"), e, dim)?);
            add(g("ffn_up_exps.bias"), linear, &per_expert, gate_up_bias(1)?);
            add(g("ffn_up_exps.weight.bfp8"), bfp8, &expert_weight, expert_matrix("gate_up_proj", 2, 1)?);
            let post_norm = matrix(Linear, &h("post_attention_layernorm.weight"), dim, 1)?;
            add(g("post_attention_norm.weight"), linear, &[dim], post_norm);
        }
        let f32_values = records.iter().map(|_| OnceLock::new()).collect();
        let index = records.iter().enumerate().map(|(i, record)| (record.name.clone(), i)).collect();
        let released_after = Vec::new();
        let mut weights = Weights { config, checkpoint, records, index, sources, released_after, f32_values };

        // A load converts each record once, in this order, so a converted tensor's pages are dropped after its last
        // record and the load's footprint stays about one tensor. Tensors used in place stay mapped. The device
        // proxy's per-expert conversions read the expert tensors again later, from the page cache.
        let mut last_reader = HashMap::new();
        let mut in_place = HashSet::new();
        for (i, source) in weights.sources.iter().enumerate() {
            if weights.view(i).is_some() {
                in_place.insert(source.values);
                continue;
            }
            for tensor in [Some(source.values), source.scales].into_iter().flatten() {
                last_reader.insert(tensor, i);
            }
        }
        let released = |(i, source): (usize, &Source)| {
            let tensors = [Some(source.values), source.scales].into_iter().flatten();
            tensors.filter(|t| !in_place.contains(t) && last_reader[t] == i).collect()
        };
        weights.released_after = weights.sources.iter().enumerate().map(released).collect();
        Ok(weights)
    }

    /// Record i's payload as stored in the checkpoint (BF16 rows in the same order), or none if it must be converted.
    pub fn view(&self, i: usize) -> Option<&[u8]> {
        let source = &self.sources[i];
        if source.kind == Kind::Linear { self.as_stored(source) } else { None }
    }

    /// The source's values if they are its rows as stored, BF16.
    fn as_stored(&self, source: &Source) -> Option<&[u8]> {
        let values = self.checkpoint.tensor(source.values);
        let rows = source.row_step == 1 && source.columns as u64 == *values.shape.last().unwrap();
        (self.direct_rows(source) && rows).then(|| self.checkpoint.data(values))
    }

    /// Whether the source's rows are BF16 values as stored, its columns consecutive.
    fn direct_rows(&self, source: &Source) -> bool {
        self.checkpoint.tensor(source.values).dtype == Dtype::Bf16 && source.column_step == 1
    }

    /// The source's row `row` as stored, if its values are BF16 and its columns consecutive.
    fn stored_row(&self, source: &Source, row: usize) -> Option<&[u8]> {
        if !self.direct_rows(source) {
            return None;
        }
        let values = self.checkpoint.tensor(source.values);
        let first = (row * source.row_step + source.row_offset) * *values.shape.last().unwrap() as usize;
        Some(&self.checkpoint.data(values)[2 * (first + source.column_offset)..][..2 * source.columns])
    }

    /// The source's row `row` as BF16 values (little-endian bytes) at `out` (2 x its columns).
    fn bf16_row(&self, source: &Source, row: usize, out: &mut [u8]) {
        let out = &mut out[..2 * source.columns];
        if let Some(stored) = self.stored_row(source, row) {
            out.copy_from_slice(stored);
            return;
        }
        let values = self.checkpoint.tensor(source.values);
        let data = self.checkpoint.data(values);
        let first = (row * source.row_step + source.row_offset) * *values.shape.last().unwrap() as usize;
        for (c, value) in out.chunks_exact_mut(2).enumerate() {
            let index = first + source.column_offset + c * source.column_step;
            value.copy_from_slice(&if values.dtype == Dtype::Bf16 {
                [data[2 * index], data[2 * index + 1]]
            } else {
                fp32_to_bf16(f32::from_le_bytes(data[4 * index..][..4].try_into().unwrap())).to_le_bytes()
            });
        }
    }

    /// Record i's payload (its size) at `out`.
    pub fn convert(&self, i: usize, out: &mut [u8]) -> Result<(), Error> {
        let source = &self.sources[i];
        let row_bytes = 2 * source.columns;
        match source.kind {
            Kind::Experts => {
                for (expert, strips) in out.chunks_exact_mut(out.len() / self.config.experts).enumerate() {
                    self.convert_expert(i, expert, strips)?;
                }
            }
            Kind::Tensix => {
                // 16 rows at a time as Tensix tiles.
                if source.columns % TILE != 0 || source.rows % TILE != 0 {
                    return Err("BF16 Tensix rows and columns must be multiples of 16".into());
                }
                let mut group = vec![0u8; TILE * row_bytes];
                for (base, tiles) in out.chunks_exact_mut(TILE * row_bytes).enumerate() {
                    let rows: [&[u8]; TILE] = match self.stored_row(source, base * TILE) {
                        Some(_) => core::array::from_fn(|r| self.stored_row(source, base * TILE + r).unwrap()),
                        None => {
                            for (r, row) in group.chunks_exact_mut(row_bytes).enumerate() {
                                self.bf16_row(source, base * TILE + r, row);
                            }
                            core::array::from_fn(|r| &group[r * row_bytes..][..row_bytes])
                        }
                    };
                    bf16_tiles(&rows, tiles);
                }
            }
            Kind::Linear => {
                for (r, row) in out.chunks_exact_mut(row_bytes).enumerate() {
                    self.bf16_row(source, r, row);
                }
            }
        }
        for &tensor in &self.released_after[i] {
            self.checkpoint.release(self.checkpoint.tensor(tensor))?;
        }
        Ok(())
    }

    /// An expert record's matrices where the checkpoint stores their MXFP4 blocks.
    fn mxfp4(&self, i: usize) -> Result<Mxfp4<'_>, Error> {
        let source = &self.sources[i];
        let (Kind::Experts, Some(scales)) = (source.kind, source.scales) else {
            return Err(format!("not an expert record: {}", self.records[i].name));
        };
        let values = self.checkpoint.tensor(source.values);
        Ok(Mxfp4 {
            scales: self.checkpoint.data(self.checkpoint.tensor(scales)),
            codes: self.checkpoint.data(values),
            scale_row_bytes: source.columns / 32,
            code_row_bytes: source.columns / 32 * 16,
            scale_stride: 1,
            code_stride: 16,
            expert_rows: values.shape[1] as usize,
            row_step: source.row_step,
            row_offset: source.row_offset,
        })
    }

    /// One expert's BFP8 strips of expert record i at `out`.
    pub fn convert_expert(&self, i: usize, expert: usize, out: &mut [u8]) -> Result<(), Error> {
        if expert >= self.config.experts {
            return Err(format!("expert out of range: {}", self.records[i].name));
        }
        let matrix = self.mxfp4(i)?;
        for (strip, row_base) in out.chunks_exact_mut(STRIP_BYTES).zip((0..self.sources[i].rows).step_by(TILE)) {
            requant::pack_bfp8_strip(&matrix, expert, row_base, strip.try_into().unwrap())
                .map_err(|scale| format!("MXFP4 scale {scale} is outside 1..252, the range BFP8 holds exactly"))?;
        }
        Ok(())
    }

    pub fn find(&self, name: &str) -> Option<usize> {
        self.index.get(name).copied()
    }

    /// A record's values widened from the checkpoint's BF16 to F32 (the CPU model's biases, norms, sinks and router
    /// weights), built on first use; none if there is no such record.
    pub fn f32(&self, name: &str) -> Option<&[f32]> {
        let i = self.find(name)?;
        let source = &self.sources[i];
        if source.kind == Kind::Experts {
            return None;
        }
        Some(self.f32_values[i].get_or_init(|| {
            let mut bf16 = vec![0u8; 2 * source.columns];
            let mut values = Vec::with_capacity(source.rows * source.columns);
            for row in 0..source.rows {
                self.bf16_row(source, row, &mut bf16);
                let widen = |v: &[u8]| f32::from_bits(u32::from(u16::from_le_bytes([v[0], v[1]])) << 16);
                values.extend(bf16.chunks_exact(2).map(widen));
            }
            values.into_boxed_slice()
        }))
    }

    /// A matrix record's BF16 values where the checkpoint stores them; none if there is no such record.
    pub fn bf16(&self, name: &str) -> Result<Option<&[u8]>, Error> {
        let Some(i) = self.find(name) else { return Ok(None) };
        let source = &self.sources[i];
        match self.as_stored(source) {
            Some(values) if source.kind != Kind::Experts => Ok(Some(values)),
            _ => Err(format!("not a BF16 matrix in the checkpoint: {name}")),
        }
    }

    /// An expert weight record (name without ".bfp8") where the checkpoint stores its MXFP4 blocks.
    pub fn expert_matrix(&self, name: &str) -> Result<Mxfp4<'_>, Error> {
        let Some(i) = self.find(&format!("{name}.bfp8")) else {
            return Err(format!("missing expert weights {name}"));
        };
        self.mxfp4(i)
    }
}

/// 16 rows of BF16 values as Tensix tiles: tile k holds columns 16k to 16k + 15, column by column, each column's 16
/// rows in order.
#[cfg_attr(all(target_arch = "x86_64", target_feature = "avx2"), allow(dead_code))]
fn bf16_tiles_portable(rows: &[&[u8]; TILE], tiles: &mut [u8]) {
    for (c, column) in tiles.chunks_exact_mut(2 * TILE).enumerate() {
        for (r, row) in rows.iter().enumerate() {
            column[2 * r..2 * r + 2].copy_from_slice(&row[2 * c..2 * c + 2]);
        }
    }
}
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
use bf16_tiles_portable as bf16_tiles;
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use x86::bf16_tiles;

/// A 16 x 16 block of BF16 values transposed in AVX2 (unpacking 16-, 32- and 64-bit pairs, then 128-bit halves).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[allow(unsafe_code)]
mod x86 {
    use super::TILE;
    use core::arch::x86_64::*;

    pub fn bf16_tiles(rows: &[&[u8]; TILE], tiles: &mut [u8]) {
        for (k, tile) in tiles.chunks_exact_mut(2 * TILE * TILE).enumerate() {
            transpose(core::array::from_fn(|r| rows[r][32 * k..][..32].try_into().unwrap()), tile.try_into().unwrap());
        }
    }

    #[inline(always)]
    fn transpose(rows: [&[u8; 32]; TILE], tile: &mut [u8; 2 * TILE * TILE]) {
        // SAFETY: the build's target has AVX2 (the cfg); every load and store is of 32 bytes inside its array.
        unsafe {
            let a: [__m256i; TILE] = core::array::from_fn(|r| _mm256_loadu_si256(rows[r].as_ptr().cast()));
            // t[2p]: rows 2p and 2p + 1 interleaved, columns 0-3 (and 8-11 in the upper half); t[2p + 1]: 4-7, 12-15.
            let t: [__m256i; TILE] = core::array::from_fn(|i| {
                let (x, y) = (a[i & !1], a[i | 1]);
                if i & 1 == 0 { _mm256_unpacklo_epi16(x, y) } else { _mm256_unpackhi_epi16(x, y) }
            });
            // u[q][j]: rows 4q to 4q + 3, columns 2j and 2j + 1 (and 8 more).
            let u: [[__m256i; 4]; 4] = core::array::from_fn(|q| {
                core::array::from_fn(|j| {
                    let (x, y) = (t[4 * q + j / 2], t[4 * q + 2 + j / 2]);
                    if j % 2 == 0 { _mm256_unpacklo_epi32(x, y) } else { _mm256_unpackhi_epi32(x, y) }
                })
            });
            // v[g][c]: rows 8g to 8g + 7 of column c, and of column c + 8 in the upper half.
            let v: [[__m256i; 8]; 2] = core::array::from_fn(|g| {
                core::array::from_fn(|c| {
                    let (x, y) = (u[2 * g][c / 2], u[2 * g + 1][c / 2]);
                    if c % 2 == 0 { _mm256_unpacklo_epi64(x, y) } else { _mm256_unpackhi_epi64(x, y) }
                })
            });
            let out: *mut __m256i = tile.as_mut_ptr().cast();
            for c in 0..8 {
                _mm256_storeu_si256(out.add(c), _mm256_permute2x128_si256::<0x20>(v[0][c], v[1][c]));
                _mm256_storeu_si256(out.add(c + 8), _mm256_permute2x128_si256::<0x31>(v[0][c], v[1][c]));
            }
        }
    }
}

// -------------------------------------------------------------------------------------------------------------------
// The device's weights: each record's payload (as the checkpoint stores it, converted at load, or for expert strips
// converted when used), and once uploaded, each one's places in DRAM and idle tiles' L1 (tt_backend.rs decides them,
// platform.rs makes the copies).

/// Converted expert strips kept for the device proxy, which reuses them every token. Past this, an expert's strips
/// are converted again on each use, so a proxy check of all of 120b's layers stays bounded.
const EXPERT_CACHE_BYTES: u64 = 32 << 30;

/// Converted BF16 tensors stay in memory (~2.5 GB for 20b, ~3.1 GB for 120b; the embedding, norms and biases are
/// views of the checkpoint's read-only mmaps); expert strips are converted when used.
pub struct DeviceWeights {
    pub hf: Weights,
    converted: Vec<Option<Box<[u8]>>>,
    pub places: Vec<Weight>,
    pub loaded: Vec<bool>,
    strips: RefCell<ExpertCache>,
    pub dram: Dram,
    loaded_bytes: u64,
    loaded_channels: usize,
    load_seconds: f64,
}

#[derive(Default)]
struct ExpertCache {
    kept: HashMap<(usize, usize), Box<[u8]>>,
    used: u64,
    scratch: Vec<u8>,
}

fn is_fp32_bias(name: &str) -> bool {
    ["attn_q.bias", "attn_k.bias", "attn_output.bias", "ffn_gate_inp.bias"].iter().any(|end| name.ends_with(end))
}

/// The striped matrices (tt_backend.rs's Stripes) in the order they are placed (the experts' three as one class),
/// none for the rest.
fn stripes(record: &Record) -> Option<(usize, Stripes)> {
    let name = &record.name[..];
    let bfp8 = record.format == FORMAT_BFP8_STRIP;
    if bfp8 && name.ends_with("ffn_down_exps.weight.bfp8") {
        Some((0, Stripes::ExpertsDown))
    } else if bfp8 && (name.ends_with("ffn_gate_exps.weight.bfp8") || name.ends_with("ffn_up_exps.weight.bfp8")) {
        Some((0, Stripes::Experts))
    } else if name == "output.weight" {
        Some((1, Stripes::Logits))
    } else if name.ends_with("attn_output.weight") {
        Some((2, Stripes::AttentionOutput))
    } else if name.ends_with("attn_q.weight") {
        Some((3, Stripes::Query))
    } else if name.ends_with("attn_k.weight") || name.ends_with("attn_v.weight") {
        Some((3, Stripes::KeyValue))
    } else {
        None
    }
}

/// An expert record's BFP8 strips: whole 2880 x 16 strips, an expert's 180 each.
fn check_strips(record: &Record) -> Result<(), String> {
    let name = &record.name;
    let strip = u64::from(TT_BFP8_STRIP_BYTES);
    let dim = u64::from(TT_GPT_OSS_DIM);
    let experts = [u64::from(TT_GPT_OSS_20B_EXPERTS), u64::from(TT_GPT_OSS_120B_EXPERTS)];
    if record.format != FORMAT_BFP8_STRIP {
        return Ok(());
    }
    if record.size % strip != 0 {
        return Err(format!("BFP8 tensor is not a whole number of 2880x16 strips: {name}"));
    }
    let shape = &record.shape;
    if shape.len() != 3 || shape[0] != dim || shape[1] != dim || !experts.contains(&shape[2]) {
        return Err(format!("BFP8 tensor has unsupported silicon geometry: {name}"));
    }
    if record.size / strip != dim / u64::from(TT_MVMUL_TILE_DIM) * shape[2] {
        return Err(format!("BFP8 tensor has unexpected silicon strip count: {name}"));
    }
    Ok(())
}

/// A refusal of tt_backend.rs's placement, of `name`'s (a router's are replicated, the other matrices striped).
pub fn refusal_message(refusal: Refusal, name: &str, replicated: bool) -> String {
    match refusal {
        Refusal::ChannelOutsideMesh => "DRAM allocation channel is outside the mesh".into(),
        Refusal::ChipOutsideMesh => "DRAM allocation chip is outside the mesh".into(),
        Refusal::LargerThanChannel => "requested DRAM allocation is larger than one channel".into(),
        Refusal::NoRoom { size, channel, available } => format!(
            "DRAM allocation of {} MiB does not fit in channel {channel} ({} MiB free)",
            size >> 20,
            available >> 20
        ),
        Refusal::ChipFull { chip } => format!("DRAM allocations do not fit in chip {chip}"),
        Refusal::PastAddressRange => format!(
            "{} tensor offset exceeds firmware address range: {name}",
            if replicated { "replicated" } else { "striped" }
        ),
        Refusal::BlockGeometry => format!("striped weight size does not match its block geometry: {name}"),
        Refusal::ShardBounds => format!("striped weight has invalid shard boundaries: {name}"),
    }
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

impl DeviceWeights {
    /// The checkpoint in `directory`, its BF16 matrices converted; prints what the conversion took.
    pub fn open(directory: &str) -> Result<DeviceWeights, Error> {
        let begin = Instant::now();
        let hf = Weights::open(directory)?;
        let mut converted = Vec::new();
        let mut bytes = 0;
        for (i, record) in hf.records.iter().enumerate() {
            let mut payload = None;
            if record.format != FORMAT_BFP8_STRIP && hf.view(i).is_none() {
                let mut out = vec![0u8; record.size as usize].into_boxed_slice();
                hf.convert(i, &mut out)?;
                bytes += record.size;
                payload = Some(out);
            }
            converted.push(payload);
        }
        let seconds = begin.elapsed().as_secs_f64();
        eprintln!("converted HF BF16 tensors: {:.3} GiB, {seconds:.3} s", bytes as f64 / (1u64 << 30) as f64);
        let records = hf.records.len();
        Ok(DeviceWeights {
            hf,
            converted,
            places: vec![Weight::default(); records],
            loaded: vec![false; records],
            strips: RefCell::default(),
            dram: Dram::new(0),
            loaded_bytes: 0,
            loaded_channels: 0,
            load_seconds: 0.0,
        })
    }

    /// Record i's payload where it is in memory (all but the expert strips).
    pub fn payload(&self, i: usize) -> Option<&[u8]> {
        self.hf.view(i).or(self.converted[i].as_deref())
    }

    /// `use_` on record i's payload, expert strips converted into `scratch` (reused across calls).
    fn with_payload<R>(&self, i: usize, scratch: &mut Vec<u8>, use_: impl FnOnce(&[u8]) -> R) -> Result<R, Error> {
        if let Some(payload) = self.payload(i) {
            return Ok(use_(payload));
        }
        scratch.resize(self.hf.records[i].size as usize, 0);
        self.hf.convert(i, scratch)?;
        Ok(use_(scratch))
    }

    /// `f` on one expert's BFP8 strips of expert record i (the proxy's); a conversion's refusal panics.
    pub fn with_expert_strips<R>(&self, i: usize, expert: usize, f: impl FnOnce(&[u8]) -> R) -> R {
        let bytes = self.hf.records[i].size as usize / self.hf.config.experts;
        let convert =
            |out: &mut [u8]| self.hf.convert_expert(i, expert, out).unwrap_or_else(|message| panic!("{message}"));
        let cache = &mut *self.strips.borrow_mut();
        if let Some(found) = cache.kept.get(&(i, expert)) {
            return f(found);
        }
        if cache.used + bytes as u64 > EXPERT_CACHE_BYTES {
            cache.scratch.resize(bytes, 0);
            convert(&mut cache.scratch);
            return f(&cache.scratch);
        }
        let mut payload = vec![0u8; bytes].into_boxed_slice();
        convert(&mut payload);
        cache.used += bytes as u64;
        f(cache.kept.entry((i, expert)).or_insert(payload))
    }

    /// Every record the device reads into its DRAM (or for the experts' biases, idle tiles' L1) on the open platform,
    /// in the order that places them: the routers, the striped matrices by class, the norms widened to FP32, the rest
    /// a copy a chip (but the embedding, which several chips read from the host), then the FP32 biases.
    pub fn upload(&mut self, mesh: &Mesh) -> Result<(), String> {
        let begin = Instant::now();
        let mut dram = Dram::new(mesh.chips);
        let mut idle = platform::idle_tiles(mesh)?;
        let mut places = std::mem::take(&mut self.places);
        let mut scratch = Vec::new();
        // A copy's refusal stops the copies; done() returns it, or the placement's.
        let failed = RefCell::new(Ok(()));
        let mut write = |dest: Dest, bytes: &[u8]| {
            let mut failed = failed.borrow_mut();
            if failed.is_ok() {
                *failed = match dest {
                    Dest::Dram { channel, offset } => platform::write_dram(channel, offset, bytes),
                    Dest::L1 { chip, coord, addr } => platform::write_idle_l1(chip, coord, addr, bytes),
                };
            }
        };
        let done = |placed: Result<(), Refusal>, name: &str, replicated: bool| {
            placed.map_err(|refusal| refusal_message(refusal, name, replicated))?;
            failed.replace(Ok(()))
        };
        let (chips, shards) = (mesh.chips as u64, mesh.shards as u64);
        let experts = self.hf.config.experts;
        let records = &self.hf.records;
        let mut total = 0;
        for (i, record) in records.iter().enumerate() {
            let shape = &record.shape;
            if record.format != FORMAT_BF16_TENSIX || !record.name.ends_with("ffn_gate_inp.weight") {
                continue;
            }
            let dim = u64::from(TT_GPT_OSS_DIM);
            let wide = [u64::from(TT_GPT_OSS_20B_EXPERTS), u64::from(TT_GPT_OSS_120B_EXPERTS)];
            if shape.len() != 2 || shape[0] != dim || !wide.contains(&shape[1]) || record.size != dim * shape[1] * 2 {
                return Err(format!("router weight has unsupported geometry: {}", record.name));
            }
            let data = self.payload(i).unwrap();
            let placed = place_router(mesh, &mut dram, shape[1] as u32, data, &mut places[i], &mut write);
            done(placed, &record.name, true)?;
            self.loaded[i] = true;
            total += record.size * if experts == TT_GPT_OSS_120B_EXPERTS as usize { chips } else { shards };
        }
        for class in 0..4 {
            for (i, record) in records.iter().enumerate() {
                let Some((c, kind)) = stripes(record) else { continue };
                if c != class {
                    continue;
                }
                let (columns, blocks) = kind.shape();
                let mut items = 1;
                if class == 0 {
                    check_strips(record)?;
                    items = record.shape[2] as u32;
                } else if record.format != FORMAT_BF16_TENSIX
                    || record.shape != [u64::from(columns), u64::from(blocks * TT_MVMUL_TILE_DIM)]
                {
                    return Err(format!("striped weight has unsupported silicon geometry: {}", record.name));
                }
                let place = &mut places[i];
                let placed = self.with_payload(i, &mut scratch, |data| {
                    place_stripes(mesh, &mut dram, kind, items, data, place, &mut write)
                })?;
                done(placed, &record.name, false)?;
                self.loaded[i] = true;
                total += record.size;
            }
        }
        for (i, record) in records.iter().enumerate() {
            if record.format != FORMAT_BF16_LINEAR || !record.name.ends_with("_norm.weight") {
                continue;
            }
            let data = self.payload(i).unwrap();
            let widened: Vec<f32> = data
                .chunks_exact(2)
                .map(|v| f32::from_bits(u32::from(u16::from_le_bytes([v[0], v[1]])) << 16))
                .collect();
            let placed = place_per_chip(mesh, &mut dram, None, &f32_bytes(&widened), &mut places[i], &mut write);
            done(placed, &record.name, false)?;
            self.loaded[i] = true;
            total += record.size * 2 * chips;
        }
        for (i, record) in records.iter().enumerate() {
            if is_fp32_bias(&record.name) || self.loaded[i] {
                continue;
            }
            let data = self.payload(i);
            if record.name == "token_embd.weight" {
                if mesh.chips > 1 {
                    continue;
                }
                let row_bytes = u64::from(TT_GPT_OSS_DIM) * 2;
                if record.format != FORMAT_BF16_LINEAR
                    || record.shape != [u64::from(TT_GPT_OSS_DIM), u64::from(TT_GPT_OSS_VOCAB)]
                    || record.size != u64::from(TT_GPT_OSS_VOCAB) * row_bytes
                {
                    return Err("token embedding has unsupported geometry".into());
                }
                let placed = place_embedding(mesh, &mut dram, data.unwrap(), &mut places[i], &mut write);
                done(placed, &record.name, false)?;
                self.loaded[i] = true;
                total += record.size;
                continue;
            }
            check_strips(record)?;
            let to_l1 = if record.name.ends_with("_exps.bias") { Some(&mut idle) } else { None };
            let placed = self.with_payload(i, &mut scratch, |data| {
                place_per_chip(mesh, &mut dram, to_l1, data, &mut places[i], &mut write)
            })?;
            done(placed, &record.name, false)?;
            self.loaded[i] = true;
            total += record.size * chips;
        }
        // These records give the places only; their FP32 values are what the device reads, not the BF16 payloads.
        for (i, record) in records.iter().enumerate() {
            if !is_fp32_bias(&record.name) {
                continue;
            }
            let source = self.hf.f32(&record.name);
            if record.format != FORMAT_BF16_LINEAR || record.shape.len() != 1 || record.size != record.shape[0] * 2 {
                return Err(format!("FP32 bias has unsupported geometry: {}", record.name));
            }
            let Some(source) = source else {
                return Err(format!("FP32 bias has unsupported geometry: {}", record.name));
            };
            let placed = place_per_chip(mesh, &mut dram, None, &f32_bytes(source), &mut places[i], &mut write);
            done(placed, &record.name, false)?;
            self.loaded[i] = true;
            total += record.shape[0] * 4 * chips;
        }
        self.places = places;
        self.load_seconds = begin.elapsed().as_secs_f64();
        self.loaded_bytes = total;
        self.loaded_channels = dram.offsets.iter().filter(|&&offset| offset != 0).count();
        self.dram = dram;
        Ok(())
    }

    /// Prints the weights' load and the DRAM's fullest channel.
    pub fn report_dram(&self) {
        let offsets = &self.dram.offsets;
        let mut peak = 0;
        for (channel, &offset) in offsets.iter().enumerate() {
            if offset > offsets[peak] {
                peak = channel;
            }
        }
        eprintln!(
            "loaded weights into device DRAM: {:.3} GiB, {} channels, {:.3} s, peak {:.1} of {:.0} MiB (channel {})",
            self.loaded_bytes as f64 / (1u64 << 30) as f64,
            self.loaded_channels,
            self.load_seconds,
            offsets[peak] as f64 / (1u64 << 20) as f64,
            CHANNEL_USABLE as f64 / (1u64 << 20) as f64,
            peak,
        );
    }

    /// After the upload: `size` bytes of DRAM `channel` (global), or with none of `chip`'s emptiest channel, 64-byte
    /// aligned; the message if refused.
    pub fn alloc(&mut self, chip: usize, channel: Option<u32>, size: u64) -> Result<Region, String> {
        let region = match channel {
            Some(channel) => self.dram.alloc_in_channel(channel, size, 64),
            None => self.dram.alloc(chip, size, 64),
        };
        region.map_err(|refusal| refusal_message(refusal, "", false))
    }
}

/// A BF16 payload's values: its bytes in place where they are aligned for u16 (always, in a checkpoint's mapped files
/// and in converted payloads), else a copy.
#[allow(unsafe_code)]
pub fn bf16_values(bytes: &[u8]) -> std::borrow::Cow<'_, [u16]> {
    // SAFETY: every bit pattern is a u16.
    let (head, values, tail) = unsafe { bytes.align_to::<u16>() };
    if head.is_empty() && tail.is_empty() {
        return std::borrow::Cow::Borrowed(values);
    }
    std::borrow::Cow::Owned(bytes.chunks_exact(2).map(|v| u16::from_le_bytes([v[0], v[1]])).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tiles' transposition matches the portable code on random rows at every byte offset mod 32.
    #[test]
    fn tiles() {
        let columns = 64;
        let mut random = 7u32;
        let mut data = vec![0u8; TILE * 2 * columns + 32];
        for value in &mut data {
            random ^= random << 13;
            random ^= random >> 17;
            random ^= random << 5;
            *value = random as u8;
        }
        for offset in 0..32 {
            let rows: [&[u8]; TILE] = core::array::from_fn(|r| &data[offset + r * 2 * columns..][..2 * columns]);
            let (mut fast, mut portable) = (vec![0u8; TILE * 2 * columns], vec![0u8; TILE * 2 * columns]);
            bf16_tiles(&rows, &mut fast);
            bf16_tiles_portable(&rows, &mut portable);
            assert!(fast == portable, "the tiles differ");
            assert_eq!(portable[2 * (17 * TILE + 3)..][..2], rows[3][2 * 17..][..2], "column 17, row 3");
        }
    }

    /// FP32 to BF16 rounds to nearest even.
    #[test]
    fn rounding() {
        assert_eq!([1.0f32, 1.00390625, 1.005].map(fp32_to_bf16), [0x3f80, 0x3f80, 0x3f81]);
    }
}
