// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! Token sampling and the random number generator behind it.
//!
//! Sampling runs on the host. The logits of one step are 1025 numbers, and
//! every step already reads its token back to test for the end of speech, so
//! nothing is gained by sampling on the accelerator. Host sampling also makes
//! a seed reproduce the same speech on libtorch and on MLX.

/// A small, fast generator (xoshiro256**) for sampling and for the noise the
/// decoders draw. Not for cryptography.
#[derive(Debug, Clone)]
pub struct Rng {
    state: [u64; 4],
}

impl Rng {
    /// A generator whose whole sequence is determined by `seed`.
    pub fn new(seed: u64) -> Self {
        // SplitMix64 spreads the seed over the state, as xoshiro's authors advise.
        let mut x = seed;
        let mut next = || {
            x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        Self {
            state: [next(), next(), next(), next()],
        }
    }

    /// A generator seeded from the clock, for callers that give no seed.
    pub fn from_entropy() -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0x5eed, |d| d.as_nanos() as u64);
        // Mix in an address so two generators made in the same instant differ.
        let marker = Box::new(0u8);
        Self::new(nanos ^ ((&*marker as *const u8 as u64).rotate_left(32)))
    }

    fn next_u64(&mut self) -> u64 {
        let s = &mut self.state;
        let result = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    /// A seed for an independent generator, drawn from this one.
    pub fn next_seed(&mut self) -> u64 {
        self.next_u64()
    }

    /// Uniform in the open interval (0, 1).
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    /// Standard exponential.
    pub fn exponential(&mut self) -> f64 {
        -self.uniform().ln()
    }

    /// `n` standard normal values (Box-Muller).
    pub fn normal(&mut self, n: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(n + 1);
        while out.len() < n {
            let radius = (-2.0 * self.uniform().ln()).sqrt();
            let angle = 2.0 * std::f64::consts::PI * self.uniform();
            out.push((radius * angle.cos()) as f32);
            out.push((radius * angle.sin()) as f32);
        }
        out.truncate(n);
        out
    }
}

/// How the next semantic token is drawn from the model's logits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    /// Keep only the `top_k` most likely tokens. 0 keeps all.
    pub top_k: usize,
    /// Keep the smallest set of tokens whose probability reaches `top_p`. 1 keeps all.
    pub top_p: f32,
    /// Divides the logits. Lower is more conservative.
    pub temperature: f32,
    /// Penalty on tokens already present in the prompt or the output. 1 disables it.
    pub repetition_penalty: f32,
}

impl Default for SamplingParams {
    /// The reference implementation's defaults.
    fn default() -> Self {
        Self {
            top_k: 15,
            top_p: 1.0,
            temperature: 1.0,
            repetition_penalty: 1.35,
        }
    }
}

fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best
}

/// Draw one token. Returns `(sampled, most_likely)`, where `most_likely` is
/// the argmax after the repetition penalty and before any filtering, which
/// is what the end-of-speech test looks at.
///
/// The steps and their order follow the reference `logits_to_probs`:
/// repetition penalty, top-p, temperature, top-k, softmax, sample.
pub fn sample(
    logits: &mut [f32],
    previous: &[i64],
    params: &SamplingParams,
    rng: &mut Rng,
) -> (usize, usize) {
    if params.repetition_penalty != 1.0 {
        let mut seen = vec![false; logits.len()];
        for &token in previous {
            let token = token as usize;
            if token < logits.len() && !seen[token] {
                seen[token] = true;
                let score = logits[token];
                logits[token] = if score < 0.0 {
                    score * params.repetition_penalty
                } else {
                    score / params.repetition_penalty
                };
            }
        }
    }
    let most_likely = argmax(logits);

    let mut filtered = logits.to_vec();
    if params.top_p < 1.0 {
        let mut order: Vec<usize> = (0..filtered.len()).collect();
        order.sort_by(|&a, &b| filtered[b].total_cmp(&filtered[a]));
        let max = filtered[order[0]];
        let total: f64 = filtered.iter().map(|&v| ((v - max) as f64).exp()).sum();
        let mut cumulative = 0.0;
        for (rank, &index) in order.iter().enumerate() {
            cumulative += ((filtered[index] - max) as f64).exp() / total;
            // The most likely token always stays.
            if rank > 0 && cumulative > params.top_p as f64 {
                filtered[index] = f32::NEG_INFINITY;
            }
        }
    }
    let temperature = params.temperature.max(1e-5);
    for v in &mut filtered {
        *v /= temperature;
    }
    if params.top_k > 0 && params.top_k < filtered.len() {
        let mut sorted = filtered.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let pivot = sorted[params.top_k - 1];
        for v in &mut filtered {
            if *v < pivot {
                *v = f32::NEG_INFINITY;
            }
        }
    }
    // Exponential race: argmax(p_i / E_i) is a draw from p. Same scheme as
    // the reference, and it needs no normalization.
    let max = filtered[argmax(&filtered)];
    let mut best = (0, f64::NEG_INFINITY);
    for (i, &v) in filtered.iter().enumerate() {
        if v == f32::NEG_INFINITY {
            continue;
        }
        let score = ((v - max) as f64).exp() / rng.exponential();
        if score > best.1 {
            best = (i, score);
        }
    }
    (best.0, most_likely)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_seed_fixes_the_sequence_and_values_stay_in_range() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        let mut c = Rng::new(43);
        let xs: Vec<f64> = (0..1000).map(|_| a.uniform()).collect();
        assert!(xs.iter().all(|&x| x > 0.0 && x < 1.0));
        assert_eq!(xs, (0..1000).map(|_| b.uniform()).collect::<Vec<_>>());
        assert_ne!(xs, (0..1000).map(|_| c.uniform()).collect::<Vec<_>>());
        let mean = xs.iter().sum::<f64>() / 1000.0;
        assert!((mean - 0.5).abs() < 0.05, "{mean}");
    }

    #[test]
    fn normal_values_have_unit_variance() {
        let values = Rng::new(7).normal(20001);
        assert_eq!(values.len(), 20001);
        let mean = values.iter().sum::<f32>() / values.len() as f32;
        let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / values.len() as f32;
        assert!(mean.abs() < 0.03, "{mean}");
        assert!((var - 1.0).abs() < 0.05, "{var}");
    }

    #[test]
    fn top_k_restricts_draws_and_frequencies_follow_the_probabilities() {
        let params = SamplingParams {
            top_k: 2,
            top_p: 1.0,
            temperature: 1.0,
            repetition_penalty: 1.0,
        };
        let mut rng = Rng::new(1);
        let mut counts = [0usize; 4];
        for _ in 0..4000 {
            // p(1) : p(3) = e : 1 within the top two.
            let mut logits = [0.0f32, 2.0, -1.0, 1.0];
            let (token, most_likely) = sample(&mut logits, &[], &params, &mut rng);
            assert_eq!(most_likely, 1);
            counts[token] += 1;
        }
        assert_eq!(counts[0] + counts[2], 0);
        let share = counts[1] as f64 / 4000.0;
        let expected = std::f64::consts::E / (1.0 + std::f64::consts::E);
        assert!((share - expected).abs() < 0.03, "{share} vs {expected}");
    }

    #[test]
    fn repetition_penalty_applies_once_per_token_and_moves_the_argmax() {
        let params = SamplingParams {
            top_k: 1,
            top_p: 1.0,
            temperature: 1.0,
            repetition_penalty: 2.0,
        };
        let mut rng = Rng::new(3);
        let mut logits = [3.0f32, 2.0, -1.0];
        let (token, most_likely) = sample(&mut logits, &[0, 0, 2, 0], &params, &mut rng);
        // 3.0 is halved once, not three times; -1.0 is doubled.
        assert_eq!(logits, [1.5, 2.0, -2.0]);
        assert_eq!((token, most_likely), (1, 1));
    }

    #[test]
    fn top_p_keeps_the_most_likely_token_even_below_the_threshold() {
        let params = SamplingParams {
            top_k: 0,
            top_p: 0.1,
            temperature: 1.0,
            repetition_penalty: 1.0,
        };
        let mut rng = Rng::new(5);
        for _ in 0..50 {
            let mut logits = [1.0f32, 1.2, 0.8];
            assert_eq!(sample(&mut logits, &[], &params, &mut rng).0, 1);
        }
    }
}
