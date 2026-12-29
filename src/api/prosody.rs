// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! Delivery controls of the speech endpoint, with the field names of the
//! qwen3_tts_rs API.
//!
//! GPT-SoVITS takes its delivery from the reference voice and has no style
//! prompt, so `expressive` is accepted only to be rejected with a clear
//! message. `max_pause_ms` is signal processing and works with every model.

/// Opt-in delivery controls, flattened into the JSON request.
#[derive(Clone, Copy, Debug, Default, serde::Deserialize)]
pub struct Prosody {
    /// Per-sentence style cues. Not available with GPT-SoVITS.
    #[serde(default)]
    pub expressive: bool,

    /// Limit long pauses in milliseconds (absent or 0 disables).
    pub max_pause_ms: Option<u32>,
}

impl Prosody {
    /// The pause limit in milliseconds, 0 when disabled.
    pub fn pause_limit_ms(self) -> u32 {
        self.max_pause_ms.unwrap_or(0)
    }

    /// Shorten only sustained quiet intervals. Each edge gets half the pause
    /// budget so adjacent chunks can be emitted independently, including SSE.
    pub fn limit_pauses(self, samples: &mut Vec<f32>, sample_rate: u32) {
        let ms = self.pause_limit_ms();
        if ms == 0 || samples.is_empty() {
            return;
        }
        let limit = (u64::from(sample_rate) * u64::from(ms) / 1000) as usize;
        let frame = (sample_rate as usize / 100).max(1); // 10 ms
        let mut quiet_start = 0;
        let mut copy_from = 0;
        let mut output = Vec::new();
        for (i, block) in samples.chunks(frame).enumerate() {
            // Mean-square threshold equivalent to -50 dBFS.
            if block.iter().map(|x| x * x).sum::<f32>() < 1e-5 * block.len() as f32 {
                continue;
            }
            let end = i * frame;
            if quiet_start == 0 {
                copy_from = end.saturating_sub(limit / 2);
            } else if end - quiet_start > limit {
                // Crossfade the quiet middle over up to 5 ms, leaving the
                // onset and release of the neighboring words untouched.
                let fade = (frame / 2).min(limit / 2);
                let left = quiet_start + (limit - fade) / 2;
                let right = left + (end - quiet_start - limit);
                output.extend_from_slice(&samples[copy_from..left]);
                for j in 0..fade {
                    let t = (j + 1) as f32 / (fade + 1) as f32;
                    output.push(samples[left + j] * (1.0 - t) + samples[right + j] * t);
                }
                copy_from = right + fade;
            }
            quiet_start = end + block.len();
        }
        let end = samples.len().min(quiet_start + limit / 2);
        if output.is_empty() {
            samples.truncate(end);
            samples.drain(..copy_from.min(end));
        } else {
            output.extend_from_slice(&samples[copy_from..end]);
            *samples = output;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 32_000;

    fn tone(seconds: f64) -> Vec<f32> {
        (0..(RATE as f64 * seconds) as usize)
            .map(|i| 0.3 * (i as f32 * 0.05).sin())
            .collect()
    }

    fn silence(seconds: f64) -> Vec<f32> {
        vec![0.0; (RATE as f64 * seconds) as usize]
    }

    #[test]
    fn long_pauses_are_shortened_and_short_ones_kept() {
        let limit = Prosody {
            expressive: false,
            max_pause_ms: Some(200),
        };
        // 0.5 s lead-in, speech, a 1 s pause, speech, a 0.1 s pause, speech, 0.5 s tail.
        let mut samples = [
            silence(0.5),
            tone(0.4),
            silence(1.0),
            tone(0.4),
            silence(0.1),
            tone(0.4),
            silence(0.5),
        ]
        .concat();
        limit.limit_pauses(&mut samples, RATE);
        // Edges keep half the budget, the long pause the whole budget, the
        // short pause its own length: 0.1 + 0.4 + 0.2 + 0.4 + 0.1 + 0.4 + 0.1.
        let seconds = samples.len() as f64 / RATE as f64;
        assert!((seconds - 1.7).abs() < 0.03, "{seconds}");
        // Speech is untouched: still three bursts at full level.
        let loud = samples.iter().filter(|s| s.abs() > 0.2).count();
        let before = tone(1.2).iter().filter(|s| s.abs() > 0.2).count();
        assert!((loud as f64 - before as f64).abs() < before as f64 * 0.02);
    }

    #[test]
    fn disabled_or_silent_input_is_handled() {
        let mut samples = [tone(0.2), silence(2.0), tone(0.2)].concat();
        let length = samples.len();
        Prosody::default().limit_pauses(&mut samples, RATE);
        assert_eq!(samples.len(), length);
        // An all-quiet piece (the gap between sentences) keeps half the budget.
        let mut gap = silence(0.3);
        Prosody {
            expressive: false,
            max_pause_ms: Some(100),
        }
        .limit_pauses(&mut gap, RATE);
        assert_eq!(gap.len(), RATE as usize / 20);
        let mut empty = Vec::new();
        Prosody {
            expressive: false,
            max_pause_ms: Some(100),
        }
        .limit_pauses(&mut empty, RATE);
        assert!(empty.is_empty());
    }
}
