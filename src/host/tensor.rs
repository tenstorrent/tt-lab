// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! The CPU model's kernels: its matrix-vector and matrix products over the checkpoint's BF16 and MXFP4 weights, its RMS
//! norm, its greedy pick and its elementary functions (exp, ln, pow, sin and cos, correctly rounded). Every sum has a
//! fixed order (its lanes and trees are spelled out below), so results are the same bit for bit on every build;
//! nothing is fused but the MXFP4 products' explicit fma. Portable Rust, but for two MXFP4 pieces in x86-64 vector
//! code (mod avx2). In the crate with the standard library because core has no fma or sqrt.

/// Rows, columns and 32-column blocks of gpt-oss's MXFP4 expert matrices.
pub const MXFP4_ROWS: usize = 2880;
const MXFP4_COLUMNS: usize = 2880;
const MXFP4_BLOCKS: usize = MXFP4_COLUMNS / 32;

/// The FP32 value of BF16 bits.
fn bf16(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// BF16 value `i` of little-endian bytes.
fn bf16_at(bytes: &[u8], i: usize) -> f32 {
    bf16(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]))
}

/// A 32-column block of BF16 weights (64 bytes) as FP32.
#[inline(always)]
fn bf16_block(bytes: &[u8]) -> [f32; 32] {
    let bytes: &[u8; 64] = bytes[..64].try_into().unwrap();
    core::array::from_fn(|i| bf16_at(bytes, i))
}

/// E8M0 block scales: 2^(exponent - 128), so that one times an MXFP4 value doubled (below) is the element.
static MXFP4_SCALES: [f32; 256] = {
    let mut table = [0.0; 256];
    let mut exponent = 0;
    while exponent < 256 {
        let bits = if exponent < 2 { 0x0020_0000 << exponent } else { (exponent as u32 - 1) << 23 };
        table[exponent] = f32::from_bits(bits);
        exponent += 1;
    }
    table
};

/// MXFP4 (E2M1) codes' values doubled: 0, 1, 2, 3, 4, 6, 8, 12 and their negatives (code 8 is +0).
const MXFP4_VALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// A block's 32 values in element order: byte i of its 16 code bytes holds elements 2i (low nibble) and 2i + 1
/// (high).
#[inline(always)]
fn mxfp4_block(codes: &[u8]) -> [f32; 32] {
    let codes: &[u8; 16] = codes[..16].try_into().unwrap();
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    #[allow(unsafe_code)]
    {
        // SAFETY: the build's target has AVX2 (the cfg).
        unsafe { avx2::mxfp4_block(codes) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    {
        // Each value's bits from its code by arithmetic rather than a table lookup, so that LLVM keeps the block in
        // vectors.
        let mut values = [0.0f32; 32];
        for (pair, &byte) in values.chunks_exact_mut(2).zip(codes) {
            pair[0] = f32::from_bits(mxfp4_bits(byte & 15));
            pair[1] = f32::from_bits(mxfp4_bits(byte >> 4));
        }
        values
    }
}

/// The FP32 bits of MXFP4_VALUES[code]: E2M1's exponent and mantissa bits moved to FP32's (the exponent biased by
/// 127 rather than 126 doubles the value), its sign bit to FP32's; code 1 (the subnormal) is 1 and code 8 is +0.
const fn mxfp4_bits(code: u8) -> u32 {
    let (magnitude, sign) = ((code & 7) as u32, ((code & 8) as u32) << 28);
    match magnitude {
        0 => 0,
        1 => 0x3F80_0000 | sign,
        _ => ((magnitude << 22) + 0x3F80_0000) | sign,
    }
}

const _: () = {
    let mut code = 0;
    while code < 16 {
        assert!(mxfp4_bits(code as u8) == (MXFP4_VALUES[code] as f32).to_bits());
        code += 1;
    }
};

/// A stack of 2880 x 2880 MXFP4 expert matrices where they are stored (hf.rs's expert records): row r of expert e is
/// stored row e * expert_rows + r * row_step + row_offset; block b of stored row s has its scale at
/// scales[s * scale_row_bytes + b * scale_stride] and its 16 code bytes at codes[s * code_row_bytes + b * code_stride].
pub struct Mxfp4<'a> {
    pub scales: &'a [u8],
    pub codes: &'a [u8],
    pub scale_row_bytes: usize,
    pub code_row_bytes: usize,
    pub scale_stride: usize,
    pub code_stride: usize,
    pub expert_rows: usize,
    pub row_step: usize,
    pub row_offset: usize,
}

/// One row of an Mxfp4 matrix: its blocks' scales and codes.
struct Mxfp4Row<'a> {
    scales: &'a [u8],
    codes: &'a [u8],
    scale_stride: usize,
    code_stride: usize,
}

impl Mxfp4<'_> {
    fn row(&self, expert: usize, row: usize) -> Mxfp4Row<'_> {
        let stored = expert * self.expert_rows + row * self.row_step + self.row_offset;
        Mxfp4Row {
            scales: &self.scales[stored * self.scale_row_bytes..][..(MXFP4_BLOCKS - 1) * self.scale_stride + 1],
            codes: &self.codes[stored * self.code_row_bytes..][..(MXFP4_BLOCKS - 1) * self.code_stride + 16],
            scale_stride: self.scale_stride,
            code_stride: self.code_stride,
        }
    }
}

impl<'a> Mxfp4Row<'a> {
    /// The row's blocks in order: each one's scale and values (mxfp4_block).
    #[inline(always)]
    fn blocks(&self) -> impl Iterator<Item = (f32, [f32; 32])> + 'a {
        let scales = self.scales.iter().step_by(self.scale_stride);
        let codes = self.codes.chunks(self.code_stride);
        scales.zip(codes).map(|(&scale, codes)| (MXFP4_SCALES[scale as usize], mxfp4_block(codes)))
    }

    /// Block `block`: its scale and its values (mxfp4_block).
    #[inline(always)]
    fn block(&self, block: usize) -> (f32, [f32; 32]) {
        let scale = MXFP4_SCALES[self.scales[block * self.scale_stride] as usize];
        (scale, mxfp4_block(&self.codes[block * self.code_stride..]))
    }
}

/// The sum of 16 lanes, low half then high half, in lane order.
fn sum_in_order(low: [f32; 8], high: [f32; 8]) -> f32 {
    let mut sum = 0.0f32;
    for value in low.into_iter().chain(high) {
        sum += value;
    }
    sum
}

/// The sum of 16 lanes as a tree: halves, then quarters, then pairs (lanes i and i + 8, i and i + 4, ...).
fn sum_tree(low: [f32; 8], high: [f32; 8]) -> f32 {
    let eighths: [f32; 8] = core::array::from_fn(|i| high[i] + low[i]);
    let quarters: [f32; 4] = core::array::from_fn(|i| eighths[i + 4] + eighths[i]);
    (quarters[0] + quarters[2]) + (quarters[1] + quarters[3])
}

/// A row of a BF16 table (the token embedding) as FP32.
pub fn embedding(row: &[u8], output: &mut [f32]) {
    for (i, value) in output.iter_mut().enumerate() {
        *value = bf16_at(row, i);
    }
}

/// output = weights * input + bias for an FP32 matrix (the router's), `columns` inputs a row, each row's sum in column
/// order from its bias.
pub fn matvec_f32(weights: &[f32], bias: &[f32], input: &[f32], output: &mut [f32]) {
    let columns = input.len();
    for (row, value) in output.iter_mut().enumerate() {
        let mut sum = bias[row];
        for (w, x) in weights[row * columns..][..columns].iter().zip(input) {
            sum += w * x;
        }
        *value = sum;
    }
}

/// output = weights * input (+ bias) for a BF16 matrix stored row by row: each row's products in 32 lanes (column c in
/// lane c % 32), lane i + 16 added into lane i, then those 16 summed in order, then the bias added.
pub fn matvec_bf16(weights: &[u8], bias: Option<&[f32]>, input: &[f32], output: &mut [f32]) {
    let columns = input.len();
    for (row, value) in output.iter_mut().enumerate() {
        let data = &weights[row * columns * 2..][..columns / 32 * 64];
        let mut acc = [0.0f32; 32];
        for (data, x) in data.chunks_exact(64).zip(input.chunks_exact(32)) {
            let w = bf16_block(data);
            for i in 0..32 {
                acc[i] += w[i] * x[i];
            }
        }
        let low = core::array::from_fn(|i| acc[i] + acc[i + 16]);
        let high = core::array::from_fn(|i| acc[i + 8] + acc[i + 24]);
        let sum = sum_in_order(low, high);
        *value = match bias {
            Some(bias) => bias[row] + sum,
            None => sum,
        };
    }
}

/// output = expert's matrix * input + its bias (`bias` holds every expert's 2880): each row's products in 16 lanes,
/// element j of a block in lane j % 16 (in element order), fused into the lane as fma(value, input * scale, lane), the
/// lanes summed as a tree.
pub fn matvec_mxfp4(matrix: &Mxfp4, bias: &[f32], input: &[f32], output: &mut [f32], expert: usize) {
    let bias = &bias[expert * MXFP4_ROWS..][..MXFP4_ROWS];
    let input = &input[..MXFP4_COLUMNS];
    for (row, value) in output[..MXFP4_ROWS].iter_mut().enumerate() {
        let weights = matrix.row(expert, row);
        let mut acc = [0.0f32; 16];
        for ((scale, values), x) in weights.blocks().zip(input.chunks_exact(32)) {
            for lane in 0..16 {
                acc[lane] = values[lane].mul_add(x[lane] * scale, acc[lane]);
                acc[lane] = values[lane + 16].mul_add(x[lane + 16] * scale, acc[lane]);
            }
        }
        let (low, high) = (acc[..8].try_into().unwrap(), acc[8..].try_into().unwrap());
        *value = bias[row] + sum_tree(low, high);
    }
}

/// Selected tokens' rows of `input` (2880 columns a token) as columns: input column c of token tokens[s] at
/// transposed[c * tokens.len() + s].
pub fn transpose_selected(input: &[f32], tokens: &[usize], transposed: &mut [f32]) {
    let count = tokens.len();
    for (s, &token) in tokens.iter().enumerate() {
        for (column, &x) in input[token * MXFP4_COLUMNS..][..MXFP4_COLUMNS].iter().enumerate() {
            transposed[column * count + s] = x;
        }
    }
}

/// The selected tokens' rows of output = expert's matrix * input + bias, from transpose_selected's columns: per row
/// and token a sum from the bias, column by column (element j of each block, then j + 16, for j in order), each step
/// fma(value * scale, input, sum). Four rows and 16 tokens at a time.
pub fn matmul_mxfp4(
    matrix: &Mxfp4,
    bias: &[f32],
    transposed: &[f32],
    tokens: &[usize],
    output: &mut [f32],
    expert: usize,
) {
    let bias = &bias[expert * MXFP4_ROWS..][..MXFP4_ROWS];
    let selected = tokens.len();
    let transposed = &transposed[..MXFP4_COLUMNS * selected];
    for row in (0..MXFP4_ROWS).step_by(4) {
        let rows = [0, 1, 2, 3].map(|r| matrix.row(expert, row + r));
        for s in (0..selected).step_by(16) {
            let count = (selected - s).min(16);
            let sums = mxfp4_group(&rows, &bias[row..row + 4], transposed, selected, s);
            for (t, &token) in tokens[s..s + count].iter().enumerate() {
                for (r, lanes) in sums.iter().enumerate() {
                    output[token * MXFP4_ROWS + row + r] = lanes[t];
                }
            }
        }
    }
}

/// matmul_mxfp4's sums for four rows and the 16 tokens from `s` (or the rest): element j of each block, then j + 16,
/// for j in order, each step fma(value * scale, input, sum). On x86-64 with AVX2 and FMA (every build's baseline), in
/// 8-lane vectors, one for up to 8 tokens; LLVM's code from the portable loop varied two to four times in speed with
/// small changes around it.
#[inline(always)]
fn mxfp4_group(rows: &[Mxfp4Row; 4], bias: &[f32], transposed: &[f32], selected: usize, s: usize) -> [[f32; 16]; 4] {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    #[allow(unsafe_code)]
    {
        // SAFETY: the build's target has AVX2 and FMA (the cfg).
        unsafe {
            if selected - s <= 8 {
                avx2::mxfp4_group::<1>(rows, bias, transposed, selected, s)
            } else {
                avx2::mxfp4_group::<2>(rows, bias, transposed, selected, s)
            }
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    {
        let count = (selected - s).min(16);
        let whole = whole_columns(MXFP4_COLUMNS * selected, s + 16, selected) / 32;
        let mut sums = [0, 1, 2, 3].map(|r| [0.0 + bias[r]; 16]);
        let mut padded = [[0.0f32; 16]; 32];
        for block in 0..MXFP4_BLOCKS {
            // The four rows' weights (value times scale) of the block.
            let weights = [0, 1, 2, 3].map(|r| {
                let (scale, values) = rows[r].block(block);
                values.map(|value| 0.0 + scale * value)
            });
            // 16 lanes of each column where the input has them (lanes past the group's tokens are never written out),
            // else the tokens' and zeros copied once a block: whole loads in the loop, so that LLVM keeps the lanes in
            // vectors.
            if block >= whole {
                for (column, lanes) in padded.iter_mut().enumerate() {
                    lanes[..count].copy_from_slice(&transposed[(block * 32 + column) * selected + s..][..count]);
                }
            }
            for i in 0..16 {
                let x = [0, 16].map(|half| -> &[f32; 16] {
                    match block < whole {
                        true => transposed[(block * 32 + half + i) * selected + s..][..16].try_into().unwrap(),
                        false => &padded[half + i],
                    }
                });
                for (half, x) in x.into_iter().enumerate() {
                    for lane in 0..16 {
                        for (sums, weights) in sums.iter_mut().zip(&weights) {
                            sums[lane] = weights[16 * half + i].mul_add(x[lane], sums[lane]);
                        }
                    }
                }
            }
        }
        sums
    }
}

/// A matrix's weight at (row, column), stored row by row: FP32 (the router's) or BF16.
pub enum Matrix<'a> {
    F32(&'a [f32]),
    Bf16(&'a [u8]),
}

/// output = matrix * input + bias for `tokens` tokens (input token-major, its columns each; output token-major, a row
/// a bias), through `transposed` (columns x tokens): per row and token a sum from the bias, column by column (BF16 rows
/// a block of 32 columns at a time, none past the last whole block); four rows and 16 tokens at a time.
pub fn matmul(matrix: Matrix, bias: &[f32], input: &[f32], tokens: usize, output: &mut [f32], transposed: &mut [f32]) {
    let (columns, rows) = (input.len() / tokens, bias.len());
    // A token's row into its column of the transposed input. (A strided iterator: LLVM turns an indexed loop here
    // into AVX-512 gathers and scatters, several times slower.)
    for (token, row) in input.chunks_exact(columns).enumerate() {
        for (x, &value) in transposed[token..].iter_mut().step_by(tokens).zip(row) {
            *x = value;
        }
    }
    let transposed = &transposed[..columns * tokens];
    let used = match matrix {
        Matrix::F32(_) => columns,
        Matrix::Bf16(_) => columns / 32 * 32,
    };
    let dense = Dense { matrix, columns, used, tokens, transposed };
    for row in (0..rows / 4 * 4).step_by(4) {
        dense.rows::<4>(row, &bias[row..row + 4], rows, output);
    }
    for row in rows / 4 * 4..rows {
        dense.rows::<1>(row, &bias[row..row + 1], rows, output);
    }
}

/// How many of a 16-token group's columns (from token t) have all 16 lanes in the transposed input: lanes past the last
/// token are never written out, so a group reads them where they exist, then only its tokens'.
fn whole_group_columns(dense: &Dense, t: usize) -> usize {
    match (dense.tokens - t).min(16) {
        16 => dense.used,
        _ => whole_columns(dense.columns * dense.tokens, t + 16, dense.tokens).min(dense.used),
    }
}

/// How many columns (`stride` floats apart) of `len` have `lanes` floats from `first`.
fn whole_columns(len: usize, lanes: usize, stride: usize) -> usize {
    len.checked_sub(lanes).map_or(0, |last| last / stride + 1)
}

/// matmul's operands.
struct Dense<'a> {
    matrix: Matrix<'a>,
    columns: usize,
    used: usize,
    tokens: usize,
    transposed: &'a [f32],
}

impl Dense<'_> {
    /// Rows `row`.. (R of them) for every token, 16 tokens at a time. On x86-64 with AVX2 (every build's baseline) in
    /// its vector code: LLVM's from the portable loop below changed with the code around it, once to gathers and
    /// scatters across the rows, several times slower.
    #[inline(always)]
    fn rows<const R: usize>(&self, row: usize, bias: &[f32], rows: usize, output: &mut [f32]) {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        #[allow(unsafe_code)]
        // SAFETY: the build's target has AVX2 (the cfg).
        unsafe {
            avx2::dense_rows::<R>(self, row, bias, rows, output)
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
        self.portable_rows::<R>(row, bias, rows, output)
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    #[inline(always)]
    fn portable_rows<const R: usize>(&self, row: usize, bias: &[f32], rows: usize, output: &mut [f32]) {
        let (columns, tokens) = (self.columns, self.tokens);
        for t in (0..tokens).step_by(16) {
            let count = (tokens - t).min(16);
            let whole = whole_group_columns(self, t);
            let mut sums = [[0.0f32; 16]; R];
            for r in 0..R {
                sums[r] = [bias[r]; 16];
            }
            match self.matrix {
                Matrix::F32(weights) => {
                    let weights = &weights[row * columns..];
                    let weight = |column: usize| core::array::from_fn(|r| weights[r * columns + column]);
                    self.columns::<R, 16>(&mut sums, weight, 0..whole, t);
                    self.columns::<R, 0>(&mut sums, weight, whole..self.used, t);
                }
                Matrix::Bf16(weights) => {
                    for block in 0..self.used / 32 {
                        let mut w = [[0.0f32; 32]; R];
                        for r in 0..R {
                            w[r] = bf16_block(&weights[((row + r) * columns + block * 32) * 2..]);
                        }
                        let first = block * 32;
                        let split = whole.clamp(first, first + 32);
                        let weight = |column: usize| core::array::from_fn(|r| w[r][column - first]);
                        self.columns::<R, 16>(&mut sums, weight, first..split, t);
                        self.columns::<R, 0>(&mut sums, weight, split..first + 32, t);
                    }
                }
            }
            for r in 0..R {
                for (out, &sum) in output[t * rows + row + r..].iter_mut().step_by(rows).zip(&sums[r][..count]) {
                    *out = sum;
                }
            }
        }
    }

    /// sums[r] += weight(column)[r] * x over `columns`, x being 16 lanes of the column from token t (LANES 16) or only
    /// the tokens' (0; the rest zero).
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    #[inline(always)]
    fn columns<const R: usize, const LANES: usize>(
        &self,
        sums: &mut [[f32; 16]; R],
        weight: impl Fn(usize) -> [f32; R],
        columns: core::ops::Range<usize>,
        t: usize,
    ) {
        let count = (self.tokens - t).min(16);
        for column in columns {
            let input = &self.transposed[column * self.tokens + t..];
            let mut x = [0.0f32; 16];
            if LANES == 16 {
                x.copy_from_slice(&input[..16]);
            } else {
                x[..count].copy_from_slice(&input[..count]);
            }
            let w = weight(column);
            for r in 0..R {
                for lane in 0..16 {
                    sums[r][lane] += w[r] * x[lane];
                }
            }
        }
    }
}

/// output = input * (1 / sqrt(mean of squares + epsilon)) * weights, the squares summed in order.
pub fn rms_norm(input: &[f32], weights: &[f32], epsilon: f32, output: &mut [f32]) {
    let n = weights.len();
    let mut sum = 0.0f32;
    for x in &input[..n] {
        sum += x * x;
    }
    let scale = 1.0 / (sum / n as f32 + epsilon).sqrt();
    for ((value, x), w) in output[..n].iter_mut().zip(input).zip(weights) {
        *value = x * scale * w;
    }
}

/// The first index of the largest of `values` (at least one), as a scan that replaces its best only on a strictly
/// greater value: a NaN becomes the best only at index 0 (and then stays), and equal values, -0 and +0 included, keep
/// the first. Lanes seeded with values[0] keep the scan's best (a > b ? a : b never takes a NaN or an equal value);
/// the answer is the first index equal to the largest of them.
pub fn first_argmax(values: &[f32]) -> usize {
    let mut maximum = values[0];
    if maximum.is_nan() {
        return 0;
    }
    let mut lanes = [maximum; 16];
    let chunks = values.chunks_exact(16);
    let rest = chunks.remainder();
    for chunk in chunks {
        for (lane, &value) in lanes.iter_mut().zip(chunk) {
            *lane = if value > *lane { value } else { *lane };
        }
    }
    for value in lanes.into_iter().chain(rest.iter().copied()) {
        maximum = if value > maximum { value } else { maximum };
    }
    // The first group of 8 holding it (any lane equal, without an early exit inside the group), then its index.
    let group = values.chunks_exact(8).position(|group| group.iter().fold(false, |any, &v| any | (v == maximum)));
    let start = group.map_or(values.len() / 8 * 8, |g| g * 8);
    start + values[start..].iter().position(|&v| v == maximum).unwrap()
}

// The model's elementary functions: correctly rounded, in plain f64 arithmetic (no fma, no table), so their results
// are the same on every host and with every C library. The check that they round correctly (every FP32 input; the few
// whose f64 result lies too close to a halfway point resolved exactly) isn't part of the tests: it takes minutes.

/// ln 2 in two parts: the high one has 32 significant bits, so n times it is exact for any n here.
const LN2_HIGH: f64 = f64::from_bits(0x3FE6_2E42_FEE0_0000);
const LN2_LOW: f64 = f64::from_bits(0x3DEA_39EF_3579_3C76);
const INV_LN2: f64 = f64::from_bits(0x3FF7_1547_652B_82FE);
const HALF_PI: f64 = f64::from_bits(0x3FF9_21FB_5444_2D18);
/// 2/pi's first 256 bits, most significant first.
const TWO_OVER_PI: [u64; 4] =
    [0xA2F9_836E_4E44_1529, 0xFC27_57D1_F534_DDC0, 0xDB62_9599_3C43_9041, 0xFE51_63AB_DEBB_C561];

/// e^t for |t| <= 745 (the callers clamp): t = n ln2 + r with |r| <= ln2/2, e^r by its Taylor series to r^13
/// (truncation below 2^-57), times 2^n (in two steps, so a subnormal result is rounded once). Plain f64 arithmetic (no
/// fma), so the same on every host.
fn exp_f64(t: f64) -> f64 {
    let n = (t * INV_LN2).round_ties_even();
    let r = (t - n * LN2_HIGH) - n * LN2_LOW;
    // 1/k! from k = 13 down to 0.
    let mut p = 1.0 / 6227020800.0;
    for c in [479001600.0, 39916800.0, 3628800.0, 362880.0, 40320.0, 5040.0, 720.0, 120.0, 24.0, 6.0, 2.0, 1.0, 1.0] {
        p = p * r + 1.0 / c;
    }
    let power = |n: i64| f64::from_bits(((1023 + n) as u64) << 52);
    let n = n as i64;
    p * power(n / 2) * power(n - n / 2)
}

/// ln x for x > 0 normal (an f64's 2^-1022 and up): x = 2^e m with m in [sqrt(1/2), sqrt(2)), ln m = 2 atanh(s) for s = (m - 1)/(m + 1)
/// (|s| < 0.172) by its series to s^23 (truncation below 2^-58).
fn ln_f64(x: f64) -> f64 {
    let bits = x.to_bits();
    let mut e = ((bits >> 52) as i64) - 1023;
    let mut m = f64::from_bits((bits & ((1 << 52) - 1)) | (1023 << 52));
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let mut p = 1.0 / 23.0;
    for k in [21.0, 19.0, 17.0, 15.0, 13.0, 11.0, 9.0, 7.0, 5.0, 3.0, 1.0] {
        p = p * s2 + 1.0 / k;
    }
    let e = e as f64;
    e * LN2_HIGH + (e * LN2_LOW + 2.0 * s * p)
}

/// e^t in f64, relative error below 2^-50, the same on every host (--check's distributions).
pub fn exp_wide(t: f64) -> f64 {
    if t.is_nan() {
        t + t
    } else if t > 710.0 {
        f64::INFINITY
    } else if t < -746.0 {
        0.0
    } else {
        exp_f64(t)
    }
}

/// ln x in f64, relative error below 2^-50, the same on every host. Negative x and NaN give NaN, 0 minus infinity.
pub fn ln_wide(x: f64) -> f64 {
    if x.is_nan() {
        x + x
    } else if x < 0.0 {
        f64::NAN
    } else if x == 0.0 {
        f64::NEG_INFINITY
    } else if x == f64::INFINITY {
        x
    } else if x < f64::MIN_POSITIVE {
        ln_f64(x * f64::from_bits(0x4350_0000_0000_0000)) - 54.0 * core::f64::consts::LN_2 // x 2^54
    } else {
        ln_f64(x)
    }
}

/// e^x, correctly rounded (every FP32 input checked), the same on every host. NaN stays NaN.
pub fn exp(x: f32) -> f32 {
    if x.is_nan() {
        x + x
    } else if x > 89.0 {
        f32::INFINITY
    } else if x < -104.0 {
        0.0
    } else {
        exp_f64(f64::from(x)) as f32
    }
}

/// ln x, correctly rounded (every FP32 input checked), the same on every host. Negative x and NaN give NaN, 0 gives
/// minus infinity.
pub fn ln(x: f32) -> f32 {
    if x.is_nan() {
        x + x
    } else if x < 0.0 {
        f32::NAN
    } else if x == 0.0 {
        f32::NEG_INFINITY
    } else if x == f32::INFINITY {
        x
    } else {
        // The inputs whose f64 result is too close to a halfway point to round correctly, found by the check.
        match x.to_bits() {
            0x3C41_3D3A => f32::from_bits(0xC08E_158F),
            0x4117_8FEB => f32::from_bits(0x400F_E5E7),
            0x4C5D_65A5 => f32::from_bits(0x418F_034B),
            0x65D8_90D3 => f32::from_bits(0x4254_D1F9),
            0x6F31_A8EC => f32::from_bits(0x4284_5A89),
            _ => ln_f64(f64::from(x)) as f32,
        }
    }
}

/// x^y for x > 0 and |y ln x| <= 100 (rope_frequencies' powers of 150000): e^(y ln x) in f64, relative error below
/// 2^-45 before the rounding to FP32 (so correctly rounded but within 2^-45 of a halfway point; the model's are
/// checked). Anything else refused.
pub fn pow(x: f32, y: f32) -> f32 {
    assert!(x > 0.0 && x < f32::INFINITY, "pow({x}, {y}) is outside what it computes");
    let t = f64::from(y) * ln_f64(f64::from(x));
    assert!(t.abs() <= 100.0, "pow({x}, {y}) is outside what it computes");
    exp_f64(t) as f32
}

/// (sin x, cos x), each correctly rounded (every FP32 input checked), the same on every host: for |x| >= pi/4,
/// x = (n + f) pi/2 with |f| <= 1/2 from 2/pi's first 256 bits (f's error below 2^-120, and no FP32 x has |f| below
/// 2^-32); sin and cos of f pi/2 by their Taylor series to the 17th and 16th powers (truncation below 2^-62), the
/// quadrant from n. Infinity gives NaN.
pub fn sin_cos(x: f32) -> (f32, f32) {
    if !x.is_finite() {
        return if x.is_nan() { (x + x, x + x) } else { (f32::NAN, f32::NAN) };
    }
    if x == 0.0 {
        return (x, 1.0);
    }
    let (r, n) = if x.abs() < core::f32::consts::FRAC_PI_4 {
        (f64::from(x), 0)
    } else {
        // |x| = m 2^e with a 24-bit m, so |x| 2/pi = m (2/pi 2^256) 2^(e - 256): the product's bits from 256 - e up
        // are the integer part (n, mod 4), the 128 below them f.
        let bits = x.abs().to_bits();
        let m = u128::from((bits & 0x7F_FFFF) | 0x80_0000);
        let point = 256 + 150 - (bits >> 23) as usize; // 256 - e: 152 (the largest x) to 280 (pi/4)
        let mut product = [0u64; 5]; // little-endian 64-bit limbs
        let mut carry = 0u128;
        for (limb, &t) in product.iter_mut().zip(TWO_OVER_PI.iter().rev()) {
            let v = m * u128::from(t) + carry;
            *limb = v as u64;
            carry = v >> 64;
        }
        product[4] = carry as u64;
        let bits_at = |at: usize| -> u64 {
            let (limb, shift) = (at / 64, at % 64);
            let high = if shift == 0 || limb == 4 { 0 } else { product[limb + 1] << (64 - shift) };
            product[limb] >> shift | high
        };
        let fraction = u128::from(bits_at(point - 128)) | u128::from(bits_at(point - 64)) << 64;
        // f of 1/2 or more is the next quadrant's f - 1: the fraction's top bit as a sign.
        let n = (bits_at(point) + (fraction >> 127) as u64) % 4;
        let r = (fraction as i128) as f64 * f64::from_bits(0x37F0_0000_0000_0000) * HALF_PI; // 2^-128
        if x < 0.0 { (-r, (4 - n) % 4) } else { (r, n) }
    };
    // The series in r^2: sin r = r (1 - r^2/3! + ...), cos r = 1 - r^2/2! + ..., from the highest terms down.
    let r2 = r * r;
    let (mut sin, mut cos) = (1.0 / 355687428096000.0, 1.0 / 20922789888000.0);
    for (s, c) in [
        (1307674368000.0, 87178291200.0),
        (6227020800.0, 479001600.0),
        (39916800.0, 3628800.0),
        (362880.0, 40320.0),
        (5040.0, 720.0),
        (120.0, 24.0),
        (6.0, 2.0),
        (1.0, 1.0),
    ] {
        sin = sin * -r2 + 1.0 / s;
        cos = cos * -r2 + 1.0 / c;
    }
    let sin = r * sin;
    let (s, c) = match n {
        0 => (sin, cos),
        1 => (cos, -sin),
        2 => (-sin, -cos),
        _ => (-cos, sin),
    };
    // The inputs whose f64 results are too close to a halfway point to round correctly, found by the check.
    match x.abs().to_bits() {
        0x4619_9998 => (f32::from_bits(0xBEB1_FA5D).copysign(-x), c as f32),
        0x5F18_B878 => (s as f32, f32::from_bits(0x3F7F_14BB)),
        0x6115_CB11 => (s as f32, f32::from_bits(0x3F78_142F)),
        _ => (s as f32, c as f32),
    }
}

/// The kernels' x86-64 vector code (AVX2 and FMA), where LLVM's from the portable Rust is slower or unstable.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[allow(unsafe_code)]
mod avx2 {
    use super::{Dense, MXFP4_BLOCKS, MXFP4_COLUMNS, MXFP4_VALUES, Matrix, Mxfp4Row, bf16_block, whole_group_columns};
    use core::arch::x86_64::*;

    /// Dense::rows: R rows' sums of 16 tokens in two 8-lane vectors each.
    #[target_feature(enable = "avx2")]
    pub fn dense_rows<const R: usize>(dense: &Dense, row: usize, bias: &[f32], rows: usize, output: &mut [f32]) {
        let (columns, tokens) = (dense.columns, dense.tokens);
        for t in (0..tokens).step_by(16) {
            let count = (tokens - t).min(16);
            let whole = whole_group_columns(dense, t);
            let mut sums = [[_mm256_setzero_ps(); 2]; R];
            for r in 0..R {
                sums[r] = [_mm256_set1_ps(bias[r]); 2];
            }
            match dense.matrix {
                Matrix::F32(weights) => {
                    for column in 0..dense.used {
                        let mut w = [0.0; R];
                        for r in 0..R {
                            w[r] = weights[(row + r) * columns + column];
                        }
                        dense_column(&mut sums, &w, &dense.transposed[column * tokens + t..], count, column < whole);
                    }
                }
                Matrix::Bf16(weights) => {
                    for block in 0..dense.used / 32 {
                        let mut values = [[0.0f32; 32]; R];
                        for r in 0..R {
                            values[r] = bf16_block(&weights[((row + r) * columns + block * 32) * 2..]);
                        }
                        for i in 0..32 {
                            let mut w = [0.0; R];
                            for r in 0..R {
                                w[r] = values[r][i];
                            }
                            let column = block * 32 + i;
                            let x = &dense.transposed[column * tokens + t..];
                            dense_column(&mut sums, &w, x, count, column < whole);
                        }
                    }
                }
            }
            for r in 0..R {
                let mut lanes = [0.0f32; 16];
                for (k, sum) in sums[r].into_iter().enumerate() {
                    let out: &mut [f32; 8] = (&mut lanes[8 * k..8 * k + 8]).try_into().unwrap();
                    // SAFETY: out is 8 floats.
                    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), sum) };
                }
                for (out, &sum) in output[t * rows + row + r..].iter_mut().step_by(rows).zip(&lanes[..count]) {
                    *out = sum;
                }
            }
        }
    }

    /// sums[r] += w[r] * x, x a column's 16 lanes from `input` (whole), or its `count` tokens' and zeros.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn dense_column<const R: usize>(
        sums: &mut [[__m256; 2]; R],
        w: &[f32; R],
        input: &[f32],
        count: usize,
        whole: bool,
    ) {
        let mut padded = [0.0f32; 16];
        let lanes: &[f32] = if whole {
            &input[..16]
        } else {
            padded[..count].copy_from_slice(&input[..count]);
            &padded
        };
        let mut x = [_mm256_setzero_ps(); 2];
        for (k, x) in x.iter_mut().enumerate() {
            let lanes: &[f32; 8] = lanes[8 * k..8 * k + 8].try_into().unwrap();
            // SAFETY: lanes is 8 floats.
            *x = unsafe { _mm256_loadu_ps(lanes.as_ptr()) };
        }
        for r in 0..R {
            let w = _mm256_set1_ps(w[r]);
            for k in 0..2 {
                sums[r][k] = _mm256_add_ps(sums[r][k], _mm256_mul_ps(w, x[k]));
            }
        }
    }

    /// A block's 32 values in element order (super::mxfp4_block): the codes' nibbles in element order, through a
    /// 16-byte table of their values.
    #[target_feature(enable = "avx2")]
    pub fn mxfp4_block(codes: &[u8; 16]) -> [f32; 32] {
        let word = |i: usize| i64::from_le_bytes(codes[8 * i..8 * i + 8].try_into().unwrap());
        let bytes = _mm_set_epi64x(word(1), word(0));
        let nibble = _mm_set1_epi8(15);
        let (low, high) = (_mm_and_si128(bytes, nibble), _mm_and_si128(_mm_srli_epi16(bytes, 4), nibble));
        let half = |i: usize| i64::from_le_bytes(core::array::from_fn(|j| MXFP4_VALUES[8 * i + j] as u8));
        let table = _mm_set_epi64x(half(1), half(0));
        let mut values = [0.0f32; 32];
        for (half, codes) in [_mm_unpacklo_epi8(low, high), _mm_unpackhi_epi8(low, high)].into_iter().enumerate() {
            let lanes = _mm_shuffle_epi8(table, codes);
            for (part, lanes) in [lanes, _mm_srli_si128(lanes, 8)].into_iter().enumerate() {
                let floats = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lanes));
                let out: &mut [f32; 8] = (&mut values[16 * half + 8 * part..][..8]).try_into().unwrap();
                // SAFETY: out is 8 floats.
                unsafe { _mm256_storeu_ps(out.as_mut_ptr(), floats) };
            }
        }
        values
    }

    /// super::mxfp4_group in K 8-lane vectors a row: 8 K lanes of each column where the input has them (lanes past
    /// the group's tokens are never written out), then only the tokens' (the last columns).
    #[target_feature(enable = "avx2,fma")]
    pub fn mxfp4_group<const K: usize>(
        rows: &[Mxfp4Row; 4],
        bias: &[f32],
        transposed: &[f32],
        selected: usize,
        s: usize,
    ) -> [[f32; 16]; 4] {
        let count = (selected - s).min(8 * K);
        let whole = super::whole_columns(MXFP4_COLUMNS * selected, s + 8 * K, selected) / 32;
        let mut sums = [[_mm256_setzero_ps(); K]; 4];
        for r in 0..4 {
            sums[r] = [_mm256_set1_ps(0.0 + bias[r]); K];
        }
        for block in 0..MXFP4_BLOCKS {
            let blocks = [rows[0].block(block), rows[1].block(block), rows[2].block(block), rows[3].block(block)];
            for i in 0..16 {
                // Columns block * 32 + i and + 16.
                let mut x = [[_mm256_setzero_ps(); K]; 2];
                for (half, x) in x.iter_mut().enumerate() {
                    let column = &transposed[(block * 32 + 16 * half + i) * selected + s..];
                    let mut padded = [0.0f32; 16];
                    let lanes: &[f32] = if block < whole {
                        &column[..8 * K]
                    } else {
                        padded[..count].copy_from_slice(&column[..count]);
                        &padded
                    };
                    for (k, x) in x.iter_mut().enumerate() {
                        let lanes: &[f32; 8] = lanes[8 * k..8 * k + 8].try_into().unwrap();
                        // SAFETY: lanes is 8 floats.
                        *x = unsafe { _mm256_loadu_ps(lanes.as_ptr()) };
                    }
                }
                for (sums, (scale, values)) in sums.iter_mut().zip(&blocks) {
                    let weights = [values[i], values[i + 16]].map(|value| _mm256_set1_ps(0.0 + scale * value));
                    for k in 0..K {
                        sums[k] = _mm256_fmadd_ps(weights[0], x[0][k], sums[k]);
                        sums[k] = _mm256_fmadd_ps(weights[1], x[1][k], sums[k]);
                    }
                }
            }
        }
        let mut out = [[0.0f32; 16]; 4];
        for (out, sums) in out.iter_mut().zip(sums) {
            for (k, sum) in sums.into_iter().enumerate() {
                let out: &mut [f32; 8] = (&mut out[8 * k..8 * k + 8]).try_into().unwrap();
                // SAFETY: out is 8 floats.
                unsafe { _mm256_storeu_ps(out.as_mut_ptr(), sum) };
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Elementary functions: special values, the inputs whose rounding is fixed by hand and others near a halfway point
    /// (each correctly rounded result from a 120-digit evaluation), and rope_frequencies' powers.
    #[test]
    fn elementary() {
        let bits = |x: f32| x.to_bits();
        let f = f32::from_bits;
        assert!(exp(f32::NAN).is_nan() && ln(-1.0).is_nan() && sin_cos(f32::INFINITY).0.is_nan());
        assert_eq!(
            (exp(f32::NEG_INFINITY), exp(f32::INFINITY), exp(0.0), exp(89.0), exp(-104.0)),
            (0.0, f32::INFINITY, 1.0, f32::INFINITY, 0.0)
        );
        assert_eq!((ln(0.0), ln(1.0), ln(f32::INFINITY)), (f32::NEG_INFINITY, 0.0, f32::INFINITY));
        assert_eq!((bits(sin_cos(-0.0).0), sin_cos(-0.0).1), (0x8000_0000, 1.0));
        for (x, y) in [(0x337F_FFFF, 0x3F80_0000), (0xBA72_42A6, 0x3F7F_C376)] {
            assert_eq!(bits(exp(f(x))), y, "exp {x:08x}");
        }
        for (x, y) in [
            (0x3C41_3D3A, 0xC08E_158F),
            (0x4117_8FEB, 0x400F_E5E7),
            (0x4C5D_65A5, 0x418F_034B),
            (0x65D8_90D3, 0x4254_D1F9),
            (0x6F31_A8EC, 0x4284_5A89),
            (0x022A_E487, 0xC2A9_EFAA),
            (0x199E_FD2B, 0xC251_D97B),
            (0x64E2_7FA3, 0x424F_7453),
        ] {
            assert_eq!(bits(ln(f(x))), y, "ln {x:08x}");
        }
        for (x, y) in [
            (0x4619_9998, 0xBEB1_FA5D),
            (0xC619_9998, 0x3EB1_FA5D),
            (0x39E8_9768, 0x39E8_9768),
            (0x59C8_71DA, 0x3F4E_12F9),
            (0x7290_85EF, 0xBF34_8B3D),
            (0xC371_ADE3, 0xBE62_DA56),
            (0xF6EC_D5E5, 0x3EDD_6781),
        ] {
            assert_eq!(bits(sin_cos(f(x)).0), y, "sin {x:08x}");
        }
        for (x, y) in [
            (0x5F18_B878, 0x3F7F_14BB),
            (0xDF18_B878, 0x3F7F_14BB),
            (0x6115_CB11, 0x3F78_142F),
            (0xE115_CB11, 0x3F78_142F),
            (0x50E4_6DC7, 0xBED7_3C90),
            (0x7E82_FEA4, 0xBE0D_7DA7),
            (0xD04B_E581, 0x3DF8_DC9C),
            (0xFDBE_B31D, 0xBF4F_BAFD),
        ] {
            assert_eq!(bits(sin_cos(f(x)).1), y, "cos {x:08x}");
        }
        let powers = [
            0x3F80_0000,
            0x3F30_6535,
            0x3EF3_16A2,
            0x3EA7_7FAA,
            0x3E66_D3FA,
            0x3E1F_0CFD,
            0x3DDB_2F9F,
            0x3D97_0764,
            0x3D50_2195,
            0x3D0F_695F,
            0x3CC5_A247,
            0x3C88_2DB3,
            0x3C3B_AA82,
            0x3C01_4F6B,
            0x3BB2_3371,
            0x3B75_93A2,
            0x3B29_3696,
            0x3AE9_30D9,
            0x3AA0_ADC6,
            0x3A5D_6DFC,
            0x3A18_9328,
            0x39D2_42FA,
            0x3990_E12C,
            0x3947_A82B,
            0x3909_928C,
            0x38BD_9647,
            0x3882_A245,
            0x3834_0669,
            0x37F8_1728,
            0x37AA_F200,
            0x376B_93EA,
            0x3722_52D3,
        ];
        for (pair, &y) in powers.iter().enumerate() {
            assert_eq!(bits(pow(150000.0, -((pair * 2) as f32) / 64.0)), y, "pow {pair}");
        }
    }

    #[test]
    fn small() {
        assert_eq!(MXFP4_SCALES[127], 0.5);
        let mut output = [0.0; 2];
        matvec_f32(&[1.0, 2.0, 3.0, 4.0], &[10.0, 20.0], &[5.0, 6.0], &mut output);
        assert_eq!(output, [27.0, 59.0]);
        rms_norm(&[3.0, 4.0], &[2.0, 3.0], 0.0, &mut output);
        let scale = 1.0 / 12.5f32.sqrt();
        assert!((output[0] - 6.0 * scale).abs() <= 1e-6 && (output[1] - 12.0 * scale).abs() <= 1e-6);
    }

    /// NaNs (quiet, signaling, either sign), both zeros, infinities, +-1, denormals, 3e38 and ties, at lengths that end
    /// inside and past the lanes, each against the strictly-greater scan.
    #[test]
    fn argmax() {
        let scan = |values: &[f32]| {
            let mut best = 0;
            for (i, &value) in values.iter().enumerate().skip(1) {
                if value > values[best] {
                    best = i;
                }
            }
            best
        };
        let values = [
            0x7FC00000, 0xFFC00001, 0x7F800001, 0, 0x80000000, 0x7F800000, 0xFF800000, 0x3F800000, 0xBF800000, 1,
            0x80000001, 0x7F61B1E6,
        ]
        .map(f32::from_bits);
        let mut state = 1u64;
        for count in 1..=80 {
            let mut input = vec![0.0; count];
            for trial in 0..2000 {
                let alphabet = 1 + trial % values.len();
                for value in &mut input {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    *value = values[(state >> 33) as usize % alphabet];
                }
                assert_eq!(first_argmax(&input), scan(&input), "length {count}");
            }
        }
    }

    /// A stack of expert matrices stored row after row, `stack` stored rows an expert, row r at r * step + offset.
    fn matrix<'a>(scales: &'a [u8], codes: &'a [u8], stack: usize, step: usize, offset: usize) -> Mxfp4<'a> {
        Mxfp4 {
            scales,
            codes,
            scale_row_bytes: MXFP4_BLOCKS,
            code_row_bytes: MXFP4_BLOCKS * 16,
            scale_stride: 1,
            code_stride: 16,
            expert_rows: stack,
            row_step: step,
            row_offset: offset,
        }
    }

    #[test]
    fn mxfp4() {
        let n = MXFP4_ROWS;
        let mut scales = vec![0u8; 2 * n * MXFP4_BLOCKS];
        let mut codes = vec![0u8; 2 * n * MXFP4_BLOCKS * 16];
        scales[n * MXFP4_BLOCKS..].fill(127);
        codes[n * MXFP4_BLOCKS * 16..].fill(0x21);
        let matrix = matrix(&scales, &codes, n, 1, 0);
        let bias = vec![0.25; 2 * n];
        let mut output = vec![0.0; n];
        matvec_mxfp4(&matrix, &bias, &vec![0.5; n], &mut output, 1);
        assert!(output.iter().all(|&value| value == 1080.25));
        for count in [3, 16, 17] {
            let tokens: Vec<usize> = (0..count).map(|s| count - s).collect();
            let transposed: Vec<f32> = (0..n * count).map(|i| (i % count + 1) as f32 * 0.5).collect();
            let mut output = vec![-1.0; (count + 1) * n];
            matmul_mxfp4(&matrix, &bias, &transposed, &tokens, &mut output, 1);
            for row in 0..n {
                assert_eq!(output[row], -1.0, "an unselected token's row was written");
                for (s, token) in tokens.iter().enumerate() {
                    assert_eq!(output[token * n + row], 1080.0 * (s + 1) as f32 + 0.25);
                }
            }
        }
    }

    /// Random expert matrices as the checkpoint stores gate and up (each on alternate rows of a doubled stack): both
    /// kernels agree with the values decoded one by one, summed in double.
    #[test]
    fn mxfp4_random() {
        let n = MXFP4_ROWS;
        let tokens = 17;
        let mut scales = vec![0u8; 2 * 2 * n * MXFP4_BLOCKS];
        let mut codes = vec![0u8; 2 * 2 * n * MXFP4_BLOCKS * 16];
        let mut random = 3u32;
        for value in scales.iter_mut().chain(&mut codes) {
            random ^= random << 13;
            random ^= random >> 17;
            random ^= random << 5;
            *value = random as u8;
        }
        scales.iter_mut().for_each(|scale| *scale = 100 + *scale % 40);
        let bias = vec![0.5; 2 * n];
        let input: Vec<f32> = (0..tokens * n).map(|i| ((i % 23) as i32 - 11) as f32 * 0.125).collect();
        let selected: Vec<usize> = (0..tokens).collect();
        let mut transposed = vec![0.0; tokens * n];
        transpose_selected(&input, &selected, &mut transposed);
        let (mut a, mut b) = (vec![0.0; tokens * n], vec![0.0; tokens * n]);
        for offset in 0..2 {
            let matrix = matrix(&scales, &codes, 2 * n, 2, offset);
            matvec_mxfp4(&matrix, &bias, &input, &mut a, 1);
            matmul_mxfp4(&matrix, &bias, &transposed, &selected, &mut b, 1);
            for row in 0..n {
                let stored = 2 * n + 2 * row + offset;
                let (mut sum, mut magnitude) = (0.5f64, 0.5f64);
                for k in 0..n {
                    let byte = codes[stored * MXFP4_BLOCKS * 16 + k / 32 * 16 + k % 32 / 2];
                    let value = MXFP4_VALUES[(byte >> (4 * (k % 2)) & 15) as usize];
                    let product = f64::from(MXFP4_SCALES[scales[stored * MXFP4_BLOCKS + k / 32] as usize])
                        * f64::from(value)
                        * f64::from(input[k]);
                    sum += product;
                    magnitude += product.abs();
                }
                let tolerance = (magnitude * 1.0e-6) as f32;
                assert!((a[row] - sum as f32).abs() <= tolerance, "MXFP4 matvec row {row}");
                assert!((b[row] - sum as f32).abs() <= tolerance, "MXFP4 matmul row {row}");
            }
        }
    }
}
