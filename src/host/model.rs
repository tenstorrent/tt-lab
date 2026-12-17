// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! gpt-oss on the CPU, the one reference: the checkpoint's arithmetic in FP32, a token at a
//! time (forward) or a prompt layer by layer (prefill, its matrix products batched), each step's tensors optionally
//! dumped: tensor.rs's kernels and elementary functions (correctly rounded, so the same on every host), every other
//! sum in a fixed order. In the crate with the standard library for files and sqrt.

use crate::constants::*;
use crate::hf;
use crate::tensor::{self, Matrix, Mxfp4};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;

pub const CONTEXT_LENGTH: usize = 131072;
const DIM: usize = TT_GPT_OSS_DIM as usize;
const VOCAB: usize = TT_GPT_OSS_VOCAB as usize;
const QUERY_HEADS: usize = TT_GPT_OSS_QUERY_HEADS as usize;
const KV_HEADS: usize = TT_GPT_OSS_KV_HEADS as usize;
const HEAD_SIZE: usize = TT_GPT_OSS_HEAD_SIZE as usize;
const QUERY_WIDTH: usize = TT_GPT_OSS_QUERY_WIDTH as usize;
const KV_WIDTH: usize = TT_GPT_OSS_KV_WIDTH as usize;
const EXPERTS_USED: usize = 4;
const HIDDEN: usize = tensor::MXFP4_ROWS;
const SLIDING_WINDOW: usize = TT_GPT_OSS_SLIDING_WINDOW as usize;
const NORM_EPSILON: f32 = 1.0e-5;
const ROPE_BASE: f32 = 150000.0;
const ROPE_SCALE: f32 = 1.0 / 32.0;
const ROPE_ORIGINAL_CONTEXT: usize = 4096;
const ROPE_BETA_FAST: f32 = 32.0;
const ROPE_BETA_SLOW: f32 = 1.0;
// Prefill runs an expert's selected tokens as matrix-vector products up to this many, else as one matrix product.
const MXFP4_MATVEC_SELECTED_MAX: usize = 4;

/// One layer's weights: the norms, biases, sinks and router FP32 (widened from the checkpoint), the attention matrices
/// BF16 as stored, the experts MXFP4 as stored (each bias every expert's).
pub struct Layer<'a> {
    pub attention_norm: &'a [f32],
    pub post_attention_norm: &'a [f32],
    pub query: &'a [u8],
    pub query_bias: &'a [f32],
    pub key: &'a [u8],
    pub key_bias: &'a [f32],
    pub value: &'a [u8],
    pub value_bias: &'a [f32],
    pub attention_output: &'a [u8],
    pub attention_output_bias: &'a [f32],
    pub sinks: &'a [f32],
    pub router: &'a [f32],
    pub router_bias: &'a [f32],
    pub gate: Mxfp4<'a>,
    pub gate_bias: &'a [f32],
    pub up: Mxfp4<'a>,
    pub up_bias: &'a [f32],
    pub down: Mxfp4<'a>,
    pub down_bias: &'a [f32],
}

/// The model's weights: the token embedding and LM head BF16, the output norm FP32, the layers.
pub struct Weights<'a> {
    pub embeddings: &'a [u8],
    pub output_norm: &'a [f32],
    pub output: &'a [u8],
    pub layers: Vec<Layer<'a>>,
    pub experts: usize,
}

/// --dump-tensors: a directory of one file per tensor and the manifest listing them.
struct Dump {
    directory: PathBuf,
    manifest: File,
}

/// A batch of `count` tokens' vectors, `width` floats each.
fn rows(values: &mut [f32], width: usize, count: usize) -> core::slice::ChunksExactMut<'_, f32> {
    values[..width * count].chunks_exact_mut(width)
}

/// a . b in order.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut result = 0.0f32;
    for (a, b) in a.iter().zip(b) {
        result += a * b;
    }
    result
}

/// b if it is larger (smaller), else a: a NaN b never wins, unlike f32::max (f32::min), which drops either NaN.
fn max(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

fn min(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

/// The experts' SwiGLU, gpt-oss's clamped form.
fn swiglu(gate: &[f32], up: &[f32], hidden: &mut [f32]) {
    for ((hidden, &gate), &up) in hidden.iter_mut().zip(gate).zip(up) {
        let x = min(gate, 7.0);
        let y = if up < -7.0 { -7.0 } else { min(up, 7.0) };
        *hidden = (x / (1.0 + tensor::exp(-1.702 * x))) * (y + 1.0);
    }
}

pub struct Model<'a> {
    weights: Weights<'a>,
    layer_count: usize,
    token_capacity: usize,
    batch_capacity: usize,
    dump: Option<Dump>,
    rope: Rope,
    key_cache: Vec<Vec<f32>>,
    value_cache: Vec<Vec<f32>>,
    logits: Vec<f32>,
    scores: Vec<f32>,
    // One token's vectors (forward), then a batch's (prefill).
    x: Vec<f32>,
    normalized: Vec<f32>,
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    attended: Vec<f32>,
    projected: Vec<f32>,
    residual: Vec<f32>,
    moe_output: Vec<f32>,
    router: Vec<f32>,
    expert_indices: Vec<usize>,
    expert_weights: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    hidden: Vec<f32>,
    down: Vec<f32>,
    order: Vec<usize>,
    x_sequence: Vec<f32>,
    normalized_sequence: Vec<f32>,
    query_sequence: Vec<f32>,
    key_sequence: Vec<f32>,
    value_sequence: Vec<f32>,
    attended_sequence: Vec<f32>,
    projected_sequence: Vec<f32>,
    residual_sequence: Vec<f32>,
    moe_sequence: Vec<f32>,
    router_sequence: Vec<f32>,
    expert_indices_sequence: Vec<usize>,
    expert_weights_sequence: Vec<f32>,
    gate_sequence: Vec<f32>,
    up_sequence: Vec<f32>,
    hidden_sequence: Vec<f32>,
    down_sequence: Vec<f32>,
    transposed: Vec<f32>,
    expert_token_counts: Vec<usize>,
    expert_token_buckets: Vec<usize>,
    expert_weight_buckets: Vec<f32>,
}

impl<'a> Model<'a> {
    /// The model over `weights` for up to `token_capacity` positions, prefill batches of up to `batch_capacity` tokens
    /// (0: token_capacity), each step's tensors dumped into `dump_directory` if not empty.
    pub fn new(
        weights: Weights<'a>,
        token_capacity: usize,
        dump_directory: &str,
        batch_capacity: usize,
    ) -> Result<Model<'a>, String> {
        if token_capacity > CONTEXT_LENGTH {
            return Err("token capacity exceeds model context".into());
        }
        let batch_capacity = if batch_capacity == 0 { token_capacity } else { batch_capacity };
        if batch_capacity > token_capacity {
            return Err("batch capacity exceeds token capacity".into());
        }
        let dump = if dump_directory.is_empty() { None } else { Some(Dump::open(dump_directory)?) };

        let (layer_count, experts) = (weights.layers.len(), weights.experts);
        let cache = |_| vec![0.0; token_capacity * KV_WIDTH];
        let batch = |width: usize| vec![0.0; batch_capacity * width];
        Ok(Model {
            weights,
            layer_count,
            token_capacity,
            batch_capacity,
            dump,
            rope: Rope::new(),
            key_cache: (0..layer_count).map(cache).collect(),
            value_cache: (0..layer_count).map(cache).collect(),
            logits: vec![0.0; VOCAB],
            scores: vec![0.0; token_capacity],
            x: vec![0.0; DIM],
            normalized: vec![0.0; DIM],
            query: vec![0.0; QUERY_WIDTH],
            key: vec![0.0; KV_WIDTH],
            value: vec![0.0; KV_WIDTH],
            attended: vec![0.0; QUERY_WIDTH],
            projected: vec![0.0; DIM],
            residual: vec![0.0; DIM],
            moe_output: vec![0.0; DIM],
            router: vec![0.0; experts],
            expert_indices: vec![0; EXPERTS_USED],
            expert_weights: vec![0.0; EXPERTS_USED],
            gate: vec![0.0; HIDDEN],
            up: vec![0.0; HIDDEN],
            hidden: vec![0.0; HIDDEN],
            down: vec![0.0; DIM],
            order: vec![0; experts],
            x_sequence: batch(DIM),
            normalized_sequence: batch(DIM),
            query_sequence: batch(QUERY_WIDTH),
            key_sequence: batch(KV_WIDTH),
            value_sequence: batch(KV_WIDTH),
            attended_sequence: batch(QUERY_WIDTH),
            projected_sequence: batch(DIM),
            residual_sequence: batch(DIM),
            moe_sequence: batch(DIM),
            router_sequence: batch(experts),
            expert_indices_sequence: vec![0; batch_capacity * EXPERTS_USED],
            expert_weights_sequence: batch(EXPERTS_USED),
            gate_sequence: batch(HIDDEN),
            up_sequence: batch(HIDDEN),
            hidden_sequence: batch(HIDDEN),
            down_sequence: batch(DIM),
            transposed: batch(QUERY_WIDTH),
            expert_token_counts: vec![0; experts],
            expert_token_buckets: vec![0; batch_capacity * experts],
            expert_weight_buckets: batch(experts),
        })
    }

    /// Runs only the first `count` layers (as --debug-layers does on the device), then the output norm and LM head.
    pub fn limit_layers(&mut self, count: usize) -> Result<(), String> {
        if count == 0 || count > self.layer_count {
            return Err("layer limit out of range".into());
        }
        self.layer_count = count;
        Ok(())
    }

    /// The prompt as a layer-major sequence pass; logits for its last token.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32], String> {
        let count = tokens.len();
        if count == 0 {
            return Err("prefill needs at least one token".into());
        }
        if count > self.batch_capacity {
            return Err("prefill exceeds startup batch capacity".into());
        }
        for (position, &token) in tokens.iter().enumerate() {
            if token as usize >= VOCAB {
                return Err("input token is out of range".into());
            }
            let x = &mut self.x_sequence[position * DIM..][..DIM];
            tensor::embedding(&self.weights.embeddings[token as usize * DIM * 2..][..DIM * 2], x);
            dump(&mut self.dump, position, 0, "embedding", x)?;
        }

        let rotations: Vec<_> = (0..count).map(|position| self.rope.at(position)).collect();
        for i in 0..self.layer_count {
            let layer = &self.weights.layers[i];
            for (position, (x, normalized)) in
                rows(&mut self.x_sequence, DIM, count).zip(rows(&mut self.normalized_sequence, DIM, count)).enumerate()
            {
                tensor::rms_norm(x, layer.attention_norm, NORM_EPSILON, normalized);
                dump(&mut self.dump, position, i, "attention_norm", normalized)?;
            }

            let (normalized, transposed) = (&self.normalized_sequence[..count * DIM], &mut self.transposed);
            let query = (Matrix::Bf16(layer.query), layer.query_bias, &mut self.query_sequence);
            let key = (Matrix::Bf16(layer.key), layer.key_bias, &mut self.key_sequence);
            let value = (Matrix::Bf16(layer.value), layer.value_bias, &mut self.value_sequence);
            for (matrix, bias, output) in [query, key, value] {
                tensor::matmul(matrix, bias, normalized, count, output, transposed);
            }

            let batch = rows(&mut self.query_sequence, QUERY_WIDTH, count)
                .zip(rows(&mut self.key_sequence, KV_WIDTH, count))
                .zip(rows(&mut self.value_sequence, KV_WIDTH, count));
            for (position, ((query, key), value)) in batch.enumerate() {
                apply_rope(&rotations[position], query);
                apply_rope(&rotations[position], key);
                dump(&mut self.dump, position, i, "query", query)?;
                dump(&mut self.dump, position, i, "key", key)?;
                dump(&mut self.dump, position, i, "value", value)?;
                self.key_cache[i][position * KV_WIDTH..][..KV_WIDTH].copy_from_slice(key);
                self.value_cache[i][position * KV_WIDTH..][..KV_WIDTH].copy_from_slice(value);
            }

            for (position, (query, attended)) in rows(&mut self.query_sequence, QUERY_WIDTH, count)
                .zip(rows(&mut self.attended_sequence, QUERY_WIDTH, count))
                .enumerate()
            {
                let caches = (&self.key_cache[i][..], &self.value_cache[i][..]);
                attention(layer, caches, &mut self.scores, i, position, query, attended);
            }

            let (output, bias) = (Matrix::Bf16(layer.attention_output), layer.attention_output_bias);
            let attended = &self.attended_sequence[..count * QUERY_WIDTH];
            tensor::matmul(output, bias, attended, count, &mut self.projected_sequence, &mut self.transposed);

            let batch = rows(&mut self.x_sequence, DIM, count)
                .zip(rows(&mut self.projected_sequence, DIM, count))
                .zip(rows(&mut self.residual_sequence, DIM, count))
                .zip(rows(&mut self.normalized_sequence, DIM, count));
            for (position, (((x, projected), residual), normalized)) in batch.enumerate() {
                for ((residual, x), projected) in residual.iter_mut().zip(&*x).zip(&*projected) {
                    *residual = x + projected;
                }
                dump(&mut self.dump, position, i, "attention_output", projected)?;
                tensor::rms_norm(residual, layer.post_attention_norm, NORM_EPSILON, normalized);
            }

            self.moe_batch(i, count)?;

            let batch = rows(&mut self.residual_sequence, DIM, count)
                .zip(rows(&mut self.moe_sequence, DIM, count))
                .zip(rows(&mut self.x_sequence, DIM, count));
            for (position, ((residual, moe), next)) in batch.enumerate() {
                for ((next, residual), moe) in next.iter_mut().zip(&*residual).zip(&*moe) {
                    *next = residual + moe;
                }
                dump(&mut self.dump, position, i, "output", next)?;
            }
        }

        let last = count - 1;
        let x = &self.x_sequence[last * DIM..][..DIM];
        tensor::rms_norm(x, self.weights.output_norm, NORM_EPSILON, &mut self.normalized);
        tensor::matvec_bf16(self.weights.output, None, &self.normalized, &mut self.logits);
        dump(&mut self.dump, last, self.layer_count, "logits", &self.logits)?;
        Ok(&self.logits)
    }

    /// The last pass's logits.
    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    /// One token at `position` through the model; logits for the next.
    pub fn forward(&mut self, token: u32, position: usize) -> Result<&[f32], String> {
        if position >= self.token_capacity {
            return Err("position exceeds startup token capacity".into());
        }
        if token as usize >= VOCAB {
            return Err("input token is out of range".into());
        }
        tensor::embedding(&self.weights.embeddings[token as usize * DIM * 2..][..DIM * 2], &mut self.x);
        dump(&mut self.dump, position, 0, "embedding", &self.x)?;

        let rotation = self.rope.at(position);
        for i in 0..self.layer_count {
            let layer = &self.weights.layers[i];
            tensor::rms_norm(&self.x, layer.attention_norm, NORM_EPSILON, &mut self.normalized);
            dump(&mut self.dump, position, i, "attention_norm", &self.normalized)?;
            tensor::matvec_bf16(layer.query, Some(layer.query_bias), &self.normalized, &mut self.query);
            tensor::matvec_bf16(layer.key, Some(layer.key_bias), &self.normalized, &mut self.key);
            tensor::matvec_bf16(layer.value, Some(layer.value_bias), &self.normalized, &mut self.value);
            apply_rope(&rotation, &mut self.query);
            apply_rope(&rotation, &mut self.key);
            dump(&mut self.dump, position, i, "query", &self.query)?;
            dump(&mut self.dump, position, i, "key", &self.key)?;
            dump(&mut self.dump, position, i, "value", &self.value)?;
            self.key_cache[i][position * KV_WIDTH..][..KV_WIDTH].copy_from_slice(&self.key);
            self.value_cache[i][position * KV_WIDTH..][..KV_WIDTH].copy_from_slice(&self.value);
            let caches = (&self.key_cache[i][..], &self.value_cache[i][..]);
            attention(layer, caches, &mut self.scores, i, position, &self.query, &mut self.attended);
            let bias = Some(layer.attention_output_bias);
            tensor::matvec_bf16(layer.attention_output, bias, &self.attended, &mut self.projected);
            for ((residual, x), projected) in self.residual.iter_mut().zip(&self.x).zip(&self.projected) {
                *residual = x + projected;
            }
            dump(&mut self.dump, position, i, "attention_output", &self.projected)?;
            tensor::rms_norm(&self.residual, layer.post_attention_norm, NORM_EPSILON, &mut self.normalized);
            self.moe(i, position)?;
            for ((x, residual), moe) in self.x.iter_mut().zip(&self.residual).zip(&self.moe_output) {
                *x = residual + moe;
            }
            dump(&mut self.dump, position, i, "output", &self.x)?;
        }

        tensor::rms_norm(&self.x, self.weights.output_norm, NORM_EPSILON, &mut self.normalized);
        tensor::matvec_bf16(self.weights.output, None, &self.normalized, &mut self.logits);
        dump(&mut self.dump, position, self.layer_count, "logits", &self.logits)?;
        Ok(&self.logits)
    }

    /// One token's experts (normalized to moe_output).
    fn moe(&mut self, i: usize, position: usize) -> Result<(), String> {
        let layer = &self.weights.layers[i];
        tensor::matvec_f32(layer.router, layer.router_bias, &self.normalized, &mut self.router);
        dump(&mut self.dump, position, i, "router", &self.router)?;
        select_experts(&self.router, &mut self.order, &mut self.expert_indices, &mut self.expert_weights);

        self.moe_output.fill(0.0);
        for (&expert, &weight) in self.expert_indices.iter().zip(&self.expert_weights) {
            tensor::matvec_mxfp4(&layer.gate, layer.gate_bias, &self.normalized, &mut self.gate, expert);
            tensor::matvec_mxfp4(&layer.up, layer.up_bias, &self.normalized, &mut self.up, expert);
            swiglu(&self.gate, &self.up, &mut self.hidden);
            tensor::matvec_mxfp4(&layer.down, layer.down_bias, &self.hidden, &mut self.down, expert);
            for (output, down) in self.moe_output.iter_mut().zip(&self.down) {
                *output += weight * down;
            }
        }
        Ok(())
    }

    /// A batch's experts (normalized_sequence to moe_sequence): each expert once for the tokens that chose it.
    fn moe_batch(&mut self, i: usize, count: usize) -> Result<(), String> {
        let (layer, experts) = (&self.weights.layers[i], self.weights.experts);
        let normalized = &self.normalized_sequence[..count * DIM];
        let router = Matrix::F32(layer.router);
        tensor::matmul(router, layer.router_bias, normalized, count, &mut self.router_sequence, &mut self.transposed);

        for position in 0..count {
            let router = &self.router_sequence[position * experts..][..experts];
            dump(&mut self.dump, position, i, "router", router)?;
            let indices = &mut self.expert_indices_sequence[position * EXPERTS_USED..][..EXPERTS_USED];
            let weights = &mut self.expert_weights_sequence[position * EXPERTS_USED..][..EXPERTS_USED];
            select_experts(router, &mut self.order, indices, weights);
        }

        self.moe_sequence[..count * DIM].fill(0.0);
        self.expert_token_counts.fill(0);
        for position in 0..count {
            for rank in 0..EXPERTS_USED {
                let expert = self.expert_indices_sequence[position * EXPERTS_USED + rank];
                let offset = expert * self.batch_capacity + self.expert_token_counts[expert];
                self.expert_token_buckets[offset] = position;
                self.expert_weight_buckets[offset] = self.expert_weights_sequence[position * EXPERTS_USED + rank];
                self.expert_token_counts[expert] += 1;
            }
        }

        for expert in 0..experts {
            let selected = self.expert_token_counts[expert];
            if selected == 0 {
                continue;
            }
            let tokens = &self.expert_token_buckets[expert * self.batch_capacity..][..selected];
            let weights = &self.expert_weight_buckets[expert * self.batch_capacity..][..selected];

            let (gate, up) = (&mut self.gate_sequence, &mut self.up_sequence);
            if selected <= MXFP4_MATVEC_SELECTED_MAX {
                for &position in tokens {
                    let input = &normalized[position * DIM..][..DIM];
                    let (gate, up) = (&mut gate[position * HIDDEN..][..HIDDEN], &mut up[position * HIDDEN..][..HIDDEN]);
                    tensor::matvec_mxfp4(&layer.gate, layer.gate_bias, input, gate, expert);
                    tensor::matvec_mxfp4(&layer.up, layer.up_bias, input, up, expert);
                }
            } else {
                tensor::transpose_selected(normalized, tokens, &mut self.transposed);
                tensor::matmul_mxfp4(&layer.gate, layer.gate_bias, &self.transposed, tokens, gate, expert);
                tensor::matmul_mxfp4(&layer.up, layer.up_bias, &self.transposed, tokens, up, expert);
            }

            for &position in tokens {
                let offset = position * HIDDEN;
                let hidden = &mut self.hidden_sequence[offset..][..HIDDEN];
                swiglu(&gate[offset..][..HIDDEN], &up[offset..][..HIDDEN], hidden);
            }

            let down = &mut self.down_sequence;
            if selected <= MXFP4_MATVEC_SELECTED_MAX {
                for &position in tokens {
                    let hidden = &self.hidden_sequence[position * HIDDEN..][..HIDDEN];
                    let output = &mut down[position * DIM..][..DIM];
                    tensor::matvec_mxfp4(&layer.down, layer.down_bias, hidden, output, expert);
                }
            } else {
                tensor::transpose_selected(&self.hidden_sequence, tokens, &mut self.transposed);
                tensor::matmul_mxfp4(&layer.down, layer.down_bias, &self.transposed, tokens, down, expert);
            }

            for (&position, &weight) in tokens.iter().zip(weights) {
                let output = &mut self.moe_sequence[position * DIM..][..DIM];
                for (output, down) in output.iter_mut().zip(&down[position * DIM..][..DIM]) {
                    *output += weight * down;
                }
            }
        }
        Ok(())
    }
}

/// gpt-oss's YaRN frequencies, one a pair of dimensions.
fn rope_frequencies() -> [f32; HEAD_SIZE / 2] {
    let head = HEAD_SIZE as f32;
    let pi = core::f32::consts::PI;
    let context = ROPE_ORIGINAL_CONTEXT as f32;
    let corr = head * tensor::ln(context / (ROPE_BETA_FAST * 2.0 * pi)) / (2.0 * tensor::ln(ROPE_BASE));
    let corr_slow = head * tensor::ln(context / (ROPE_BETA_SLOW * 2.0 * pi)) / (2.0 * tensor::ln(ROPE_BASE));
    // The correction range is not rounded to whole dimensions: rope_scaling.truncate is false in the checkpoints.
    let low = max(0.0, corr);
    let high = min((HEAD_SIZE - 1) as f32, corr_slow);
    let mut frequencies = [0.0; HEAD_SIZE / 2];
    for (pair, frequency) in frequencies.iter_mut().enumerate() {
        let dimension = pair * 2;
        let theta_extrap = tensor::pow(ROPE_BASE, -(dimension as f32) / head);
        let y = (pair as f32 - low) / max(0.001, high - low);
        let ramp = 1.0 - if y < 0.0 { 0.0 } else { min(y, 1.0) };
        *frequency = ROPE_SCALE * theta_extrap * (1.0 - ramp) + theta_extrap * ramp;
    }
    frequencies
}

/// gpt-oss's YaRN rotation: its frequencies and magnitude.
pub struct Rope {
    frequencies: [f32; HEAD_SIZE / 2],
    magnitude: f32,
}

impl Rope {
    pub fn new() -> Rope {
        Rope { frequencies: rope_frequencies(), magnitude: 1.0 + 0.1 * tensor::ln(1.0 / ROPE_SCALE) }
    }

    /// Each pair of dimensions' (cosine, sine) at `position`, times the magnitude.
    pub fn at(&self, position: usize) -> [(f32, f32); HEAD_SIZE / 2] {
        self.frequencies.map(|frequency| {
            let theta = position as f32 * frequency;
            let (sine, cosine) = tensor::sin_cos(theta);
            (cosine * self.magnitude, sine * self.magnitude)
        })
    }
}

/// The rotation of a position (Rope::at) applied to each head of `vector`.
fn apply_rope(rotation: &[(f32, f32); HEAD_SIZE / 2], vector: &mut [f32]) {
    for values in vector.chunks_exact_mut(HEAD_SIZE) {
        let (first, second) = values.split_at_mut(HEAD_SIZE / 2);
        for ((x, y), &(cosine, sine)) in first.iter_mut().zip(second).zip(rotation) {
            let (xv, yv) = (*x, *y);
            *x = xv * cosine - yv * sine;
            *y = xv * sine + yv * cosine;
        }
    }
}

/// One token's attention over the layer's cached keys and values up to `position` (every other layer a sliding
/// window): per query head, softmax with the head's sink in the denominator.
fn attention(
    layer: &Layer,
    (keys, values): (&[f32], &[f32]),
    scores: &mut [f32],
    i: usize,
    position: usize,
    query: &[f32],
    output: &mut [f32],
) {
    let first = if i % 2 == 0 && position + 1 > SLIDING_WINDOW { position + 1 - SLIDING_WINDOW } else { 0 };
    let scores = &mut scores[..position + 1 - first];
    let scale = 1.0 / (HEAD_SIZE as f32).sqrt();
    for (head, (q, result)) in query.chunks_exact(HEAD_SIZE).zip(output.chunks_exact_mut(HEAD_SIZE)).enumerate() {
        let kv_head = head / (QUERY_HEADS / KV_HEADS);
        let mut maximum = layer.sinks[head];
        for (j, score) in scores.iter_mut().enumerate() {
            let k = &keys[((first + j) * KV_HEADS + kv_head) * HEAD_SIZE..][..HEAD_SIZE];
            *score = dot(q, k) * scale;
            maximum = max(maximum, *score);
        }
        let mut denominator = tensor::exp(layer.sinks[head] - maximum);
        for score in scores.iter_mut() {
            *score = tensor::exp(*score - maximum);
            denominator += *score;
        }
        result.fill(0.0);
        for (j, &score) in scores.iter().enumerate() {
            let weight = score / denominator;
            let v = &values[((first + j) * KV_HEADS + kv_head) * HEAD_SIZE..][..HEAD_SIZE];
            for (result, v) in result.iter_mut().zip(v) {
                *result += weight * v;
            }
        }
    }
}

/// The router's EXPERTS_USED largest logits, ties to the lower index, into `experts` (a selection sort of `order`),
/// and their softmax into `weights`.
fn select_experts(router: &[f32], order: &mut [usize], experts: &mut [usize], weights: &mut [f32]) {
    for (i, index) in order.iter_mut().enumerate() {
        *index = i;
    }
    for i in 0..EXPERTS_USED {
        let mut best = i;
        for j in i + 1..order.len() {
            if router[order[j]] > router[order[best]] {
                best = j;
            }
        }
        order.swap(i, best);
        experts[i] = order[i];
    }
    let mut maximum = f32::NEG_INFINITY;
    for &expert in experts.iter() {
        maximum = max(maximum, router[expert]);
    }
    let mut weight_sum = 0.0f32;
    for (weight, &expert) in weights.iter_mut().zip(experts.iter()) {
        *weight = tensor::exp(router[expert] - maximum);
        weight_sum += *weight;
    }
    for weight in weights.iter_mut() {
        *weight /= weight_sum;
    }
}

impl Dump {
    fn open(directory: &str) -> Result<Dump, String> {
        std::fs::create_dir_all(directory)
            .map_err(|e| format!("cannot create tensor dump directory {directory}: {e}"))?;
        let directory = PathBuf::from(directory);
        let manifest = OpenOptions::new().append(true).create(true).open(directory.join("manifest.tsv"));
        let manifest =
            manifest.map_err(|e| format!("cannot open tensor dump manifest in {}: {e}", directory.display()))?;
        Ok(Dump { directory, manifest })
    }
}

/// A tensor's values to its own file (p<position>.blk<layer>.<name>.f32) and a manifest line, with --dump-tensors.
fn dump(dump: &mut Option<Dump>, position: usize, layer: usize, name: &str, values: &[f32]) -> Result<(), String> {
    let Some(dump) = dump else { return Ok(()) };
    let filename = format!("p{position:06}.blk{layer:02}.{name}.f32");
    let path = dump.directory.join(&filename);
    let mut file = File::create(&path).map_err(|e| format!("cannot create tensor dump {}: {e}", path.display()))?;
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
    file.write_all(&bytes).map_err(|e| format!("cannot write tensor dump {}: {e}", path.display()))?;
    let line = format!("{filename}\tf32\t{}\n", values.len());
    dump.manifest.write_all(line.as_bytes()).map_err(|e| format!("cannot update tensor dump manifest: {e}"))
}

impl<'a> Weights<'a> {
    /// The checkpoint's tensors as the model reads them (the records' shapes are the model's).
    pub fn from_hf(hf: &'a hf::Weights) -> Result<Weights<'a>, String> {
        let f32s = |name: &str| hf.f32(name).ok_or_else(|| format!("missing tensor {name}"));
        let bf16s = |name: &str| hf.bf16(name)?.ok_or_else(|| format!("missing tensor {name}"));
        let mxfp4 = |name: &str| hf.expert_matrix(name);
        let embeddings = bf16s("token_embd.weight")?;
        let output_norm = f32s("output_norm.weight")?;
        let output = bf16s("output.weight")?;
        let mut layers = Vec::new();
        for i in 0..hf.config.layers {
            let name = |name: &str| format!("blk.{i}.{name}");
            layers.push(Layer {
                attention_norm: f32s(&name("attn_norm.weight"))?,
                post_attention_norm: f32s(&name("post_attention_norm.weight"))?,
                query: bf16s(&name("attn_q.weight"))?,
                query_bias: f32s(&name("attn_q.bias"))?,
                key: bf16s(&name("attn_k.weight"))?,
                key_bias: f32s(&name("attn_k.bias"))?,
                value: bf16s(&name("attn_v.weight"))?,
                value_bias: f32s(&name("attn_v.bias"))?,
                attention_output: bf16s(&name("attn_output.weight"))?,
                attention_output_bias: f32s(&name("attn_output.bias"))?,
                sinks: f32s(&name("attn_sinks.weight"))?,
                router: f32s(&name("ffn_gate_inp.weight"))?,
                router_bias: f32s(&name("ffn_gate_inp.bias"))?,
                gate: mxfp4(&name("ffn_gate_exps.weight"))?,
                gate_bias: f32s(&name("ffn_gate_exps.bias"))?,
                up: mxfp4(&name("ffn_up_exps.weight"))?,
                up_bias: f32s(&name("ffn_up_exps.bias"))?,
                down: mxfp4(&name("ffn_down_exps.weight"))?,
                down_bias: f32s(&name("ffn_down_exps.bias"))?,
            });
        }
        Ok(Weights { embeddings, output_norm, output, layers, experts: hf.config.experts })
    }
}
