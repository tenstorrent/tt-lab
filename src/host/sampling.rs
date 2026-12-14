// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! Sampling: draws tokens from softmax(logits / temperature), restricted by top_k and then top_p, with
//! the same token for the same (logits, settings, seed, step) on every host: weights by an exp of fixed arithmetic,
//! summed in eight lanes and then in a fixed order.

/// Values in a block summed as a lane group before the running total.
const BLOCK: usize = 256;
/// Weights below e^-87 are 0, so 2^n below stays a normal float.
const LOWEST_EXPONENT: f32 = -87.0;

/// e^x for x <= 0 (0 for x < -87 or NaN): x = n ln2 + r with |r| <= ln2/2 (Cody and Waite's split of ln2, whose
/// high part times any n here is exact), e^r by its Taylor series to r^7 (error below 2^-27), times 2^n.
pub fn exp_nonpositive(x: f32) -> f32 {
    // Clamped first, so NaN and far-negative x never reach the exponent bits.
    let clamped = if x >= LOWEST_EXPONENT { x } else { LOWEST_EXPONENT };
    // n = round(x / ln2) in the low bits of shifted (exact while |n| < 2^22), which then become 2^n's exponent field
    // with integer arithmetic only.
    let magic = 12582912.0f32; // 0x1.8p23
    let shifted = clamped * 1.44269504f32 + magic;
    let n = shifted - magic;
    let r = (clamped - n * 0.693359375f32) - n * -2.12194440e-4f32;
    let mut p = 1.0f32 / 5040.0;
    for c in [1.0f32 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
        p = p * r + c;
    }
    let bits = ((shifted.to_bits() as i32).wrapping_sub(magic.to_bits() as i32).wrapping_add(127)) << 23;
    let scaled = p * f32::from_bits(bits as u32);
    if x >= LOWEST_EXPONENT { scaled } else { 0.0 }
}

fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

/// The uniform draw in [0, 1) for (seed, step), a multiple of 2^-53.
pub fn uniform(seed: u64, step: u64) -> f64 {
    let golden = 0x9E3779B97F4A7C15u64;
    let bits = mix64(seed.wrapping_add(golden.wrapping_mul(mix64(step.wrapping_add(golden)) | 1)));
    (bits >> 11) as f64 * (1.0 / 9007199254740992.0)
}

/// What sample refuses.
pub enum Refusal {
    Settings,
    Infinite,
}

/// A sampler over a vocabulary (a positive multiple of 8 tokens) with its scratch space.
pub struct Sampler {
    weights: Vec<f32>,
    block_sums: Vec<f64>,
    candidates: Vec<u32>,
    vocabulary: usize,
}

impl Sampler {
    pub fn new(vocabulary: usize) -> Option<Sampler> {
        if vocabulary == 0 || vocabulary % 8 != 0 || vocabulary > u32::MAX as usize {
            return None;
        }
        let blocks = vocabulary.div_ceil(BLOCK);
        Some(Sampler {
            weights: vec![0.0; blocks * BLOCK],
            block_sums: vec![0.0; blocks],
            candidates: vec![0; vocabulary],
            vocabulary,
        })
    }

    /// The token drawn from `logits` for the settings, seed and step.
    pub fn sample(
        &mut self,
        logits: &[f32],
        temperature: f64,
        top_p: f64,
        top_k: usize,
        seed: u64,
        step: u64,
    ) -> Result<u32, Refusal> {
        if !(temperature == 0.0 || (1e-6..=1e6).contains(&temperature)) || !(top_p > 0.0 && top_p <= 1.0) {
            return Err(Refusal::Settings);
        }
        let n = self.vocabulary;
        let top = crate::tensor::first_argmax(&logits[..n]);
        if temperature == 0.0 || top_k == 1 {
            return Ok(top as u32);
        }
        let largest = logits[top];
        if !largest.is_finite() {
            return Err(Refusal::Infinite);
        }
        let scale = (1.0 / temperature) as f32;
        // Weights, and their sums by block: eight float lanes, then as doubles
        // ((0 + 1) + (2 + 3)) + ((4 + 5) + (6 + 7)).
        let mut total = 0.0f64;
        for b in 0..self.block_sums.len() {
            let mut lanes = [0.0f32; 8];
            for i in (b * BLOCK..n.min((b + 1) * BLOCK)).step_by(8) {
                for lane in 0..8 {
                    let w = exp_nonpositive((logits[i + lane] - largest) * scale);
                    self.weights[i + lane] = w;
                    lanes[lane] += w;
                }
            }
            let s = lanes.map(f64::from);
            self.block_sums[b] = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
            total += self.block_sums[b];
        }
        let u = uniform(seed, step);
        let weights = &self.weights;
        if top_k == 0 && top_p == 1.0 {
            let target = u * total;
            let mut running = 0.0f64;
            let mut b = 0;
            while b + 1 < self.block_sums.len() && running + self.block_sums[b] <= target {
                running += self.block_sums[b];
                b += 1;
            }
            let mut last = top;
            for (i, &w) in weights.iter().enumerate().take(n.min((b + 1) * BLOCK)).skip(b * BLOCK) {
                if w > 0.0 {
                    running += f64::from(w);
                    last = i;
                    if running > target {
                        return Ok(i as u32);
                    }
                }
            }
            return Ok(last as u32); // only when rounding leaves the block's sum short of target
        }
        // The likeliest tokens: the weighted ones with logits at or above a bound, lowered until they hold top_k tokens
        // or the nucleus. Any such set is a prefix of the likeliest-first order, so the bounds tried don't change the
        // result.
        let mut threshold = -4.0f64;
        loop {
            let all = threshold < f64::from(LOWEST_EXPONENT);
            let bound = (f64::from(largest) + threshold * temperature) as f32;
            threshold -= 4.0;
            let mut count = 0;
            for i in 0..n {
                if weights[i] > 0.0 && (all || logits[i] >= bound) {
                    self.candidates[count] = i as u32;
                    count += 1;
                }
            }
            if top_k != 0 && count < top_k && !all {
                continue;
            }
            let kept = if top_k != 0 { count.min(top_k) } else { count };
            let candidates = &mut self.candidates[..count];
            // Likelier first: the larger logit, then the lower index (a total order, so the first `kept` are the same
            // whatever sort finds them).
            let likelier = |a: &u32, b: &u32| {
                let (la, lb) = (logits[*a as usize], logits[*b as usize]);
                if la > lb || (la == lb && a < b) {
                    core::cmp::Ordering::Less
                } else if lb > la || (la == lb && b < a) {
                    core::cmp::Ordering::Greater
                } else {
                    core::cmp::Ordering::Equal
                }
            };
            if kept < count {
                candidates.select_nth_unstable_by(kept, likelier);
            }
            candidates[..kept].sort_unstable_by(likelier);
            let mut whole = total;
            if top_k != 0 {
                whole = candidates[..kept].iter().map(|&c| f64::from(weights[c as usize])).fold(0.0, |a, w| a + w);
            }
            let needed = top_p * whole;
            let mut nucleus_sum = 0.0f64;
            let mut nucleus = 0;
            while nucleus < kept && nucleus_sum < needed {
                nucleus_sum += f64::from(weights[candidates[nucleus] as usize]);
                nucleus += 1;
            }
            if nucleus_sum < needed && !all && top_k == 0 {
                continue;
            }
            let target = u * nucleus_sum;
            let mut running = 0.0f64;
            for &c in &candidates[..nucleus] {
                running += f64::from(weights[c as usize]);
                if running > target {
                    return Ok(c);
                }
            }
            return Ok(candidates[nucleus - 1]); // only when rounding leaves the sum short of target
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> u64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *state
    }

    /// Logits for the tests: a spread of values from an integer hash, so they are the same on every host.
    fn hashed_logits(count: usize, salt: u32) -> Vec<f32> {
        (0..count as u32)
            .map(|i| {
                let mut h = i.wrapping_mul(2654435761) ^ salt;
                h ^= h >> 15;
                h = h.wrapping_mul(2246822519);
                h ^= h >> 13;
                ((h % 30000) as i32 - 25000) as f32 / 1000.0
            })
            .collect()
    }

    /// The exp: within a few float ulps of the double one, 1 at 0, and 0 below -87 and for NaN.
    #[test]
    fn exp() {
        let mut state = 7;
        for _ in 0..1_000_000 {
            let x = -87.0 * (lcg(&mut state) >> 40) as f32 * (1.0 / 16777216.0);
            let expected = f64::from(x).exp();
            assert!((f64::from(exp_nonpositive(x)) - expected).abs() <= expected / 2097152.0, "exp is off at {x}");
        }
        assert_eq!(exp_nonpositive(0.0), 1.0);
        for x in [-87.5, f32::NEG_INFINITY, f32::NAN] {
            assert_eq!(exp_nonpositive(x), 0.0);
        }
    }

    #[test]
    fn sample() {
        // Greedy, and top_k 1, are first_argmax.
        let mut sampler = Sampler::new(201088).unwrap();
        let mut logits = hashed_logits(201088, 1);
        logits[777] = 10.0;
        logits[90000] = 10.0;
        for (temperature, top_k) in [(0.0, 0), (1.0, 1)] {
            assert_eq!(sampler.sample(&logits, temperature, 1.0, top_k, 0, 5).ok(), Some(777));
        }

        // The same tokens on every host for the same logits, settings, seed and step: (temperature, top_p, top_k,
        // seed) and the tokens of steps 0 to 5.
        logits[123456] = 9.5;
        logits[4] = 9.0;
        let cases = [
            ((1.0, 1.0, 0, 1), [165774, 777, 980, 129268, 28569, 15711]),
            ((0.7, 0.9, 0, 2), [96731, 13328, 777, 90436, 21932, 179933]),
            ((1.3, 1.0, 40, 3), [777, 22431, 123456, 131343, 777, 123456]),
            ((1.0, 0.5, 3, 4), [90000, 90000, 90000, 90000, 777, 777]),
            ((4.0, 1.0, 0, 5), [92253, 133832, 3690, 16215, 83207, 178526]),
        ];
        for ((temperature, top_p, top_k, seed), tokens) in cases {
            for (step, token) in tokens.into_iter().enumerate() {
                assert_eq!(sampler.sample(&logits, temperature, top_p, top_k, seed, step as u64).ok(), Some(token));
            }
        }

        for (temperature, top_p) in [(-1.0, 1.0), (f64::NAN, 1.0), (1e-9, 1.0), (1.0, 0.0), (1.0, 1.5)] {
            assert!(matches!(sampler.sample(&logits, temperature, top_p, 0, 0, 0), Err(Refusal::Settings)));
        }
    }

    /// Frequencies against softmax(logits / T) over a small vocabulary, then restricted to the 3 likeliest (top_k),
    /// then to the nucleus of top_p 0.7: {0: 2.0, 5: 1.5} under T = 1 hold 0.64 of the mass, so token 1 (1.0) joins
    /// them.
    #[test]
    fn frequencies() {
        let small = [2.0f32, 1.0, 0.0, -1.0, 0.5, 1.5, -3.0, 0.0];
        let mut sampler = Sampler::new(8).unwrap();
        let any = [true; 8];
        let top = [true, true, false, false, false, true, false, false];
        let draws = 400000;
        for ((temperature, top_p, top_k, seed), allowed) in
            [((0.7, 1.0, 0, 11), any), ((1.0, 1.0, 3, 12), top), ((1.0, 0.7, 0, 13), top)]
        {
            let weight = |i: usize| if allowed[i] { (f64::from(small[i]) / temperature).exp() } else { 0.0 };
            let sum: f64 = (0..8).map(weight).sum();
            let mut counts = [0usize; 8];
            for step in 0..draws {
                counts[sampler.sample(&small, temperature, top_p, top_k, seed, step).ok().unwrap() as usize] += 1;
            }
            for (i, &count) in counts.iter().enumerate() {
                let p = weight(i) / sum;
                let sigma = (p * (1.0 - p) / draws as f64).sqrt();
                assert!((count as f64 / draws as f64 - p).abs() <= 5.0 * sigma + 1e-9, "token {i}'s frequency is off");
            }
        }
    }
}
