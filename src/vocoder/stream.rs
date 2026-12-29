// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! Audio for a sentence while its semantic tokens are still being generated.
//!
//! The SoVITS encoders attend over the whole sentence, so there is no exact
//! incremental decode. The stream decodes the tokens received so far each
//! time enough new ones have arrived, emits the audio it has not emitted
//! yet, and holds back the last few tokens, whose audio still changes most
//! when more context arrives. Two measures keep the joins inaudible: every
//! frame keeps the same prior noise across decodes, and consecutive pieces
//! are crossfaded over a few milliseconds.
//!
//! The flow-matching versions generate a mel spectrogram for a whole chunk
//! at once and are decoded when the sentence is complete.

use super::{DecodeOptions, Sovits, VoiceReference};
use crate::error::Result;
use crate::inference::Rng;

/// When pieces of audio are released.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamConfig {
    /// New tokens needed before the first piece (25 tokens are one second).
    pub first_chunk_tokens: usize,
    /// New tokens needed before each later piece.
    pub chunk_tokens: usize,
    /// Newest tokens whose audio is held back until more context arrives.
    pub lookahead_tokens: usize,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            first_chunk_tokens: 20,
            chunk_tokens: 40,
            lookahead_tokens: 8,
        }
    }
}

/// Prior noise for the VITS decoders, drawn one frame (a block of latent
/// channels) at a time. A frame therefore keeps its noise when the sequence
/// grows, and a sentence decoded in pieces ends on exactly the audio it would
/// get decoded whole.
pub(crate) struct FrameNoise {
    channels: usize,
    /// `values[frame * channels + channel]`
    values: Vec<f32>,
    rng: Rng,
}

impl FrameNoise {
    pub(crate) fn new(channels: usize, rng: Rng) -> Self {
        Self {
            channels,
            values: Vec::new(),
            rng,
        }
    }

    /// `count` values for a `[channels, frames]` tensor in row-major order.
    pub(crate) fn draw(&mut self, count: usize) -> Vec<f32> {
        let frames = count / self.channels;
        if self.values.len() < count {
            let more = self.rng.normal(count - self.values.len());
            self.values.extend(more);
        }
        let mut out = vec![0f32; count];
        for frame in 0..frames {
            for channel in 0..self.channels {
                out[channel * frames + frame] = self.values[frame * self.channels + channel];
            }
        }
        out
    }
}

/// Crossfade between consecutive pieces, in seconds.
const CROSSFADE_SECONDS: f64 = 0.008;

/// Incremental decoder for one sentence.
pub struct StreamDecoder<'a> {
    sovits: &'a Sovits,
    reference: &'a VoiceReference,
    phones: Vec<i64>,
    options: DecodeOptions,
    config: StreamConfig,
    tokens: Vec<i64>,
    /// Tokens whose audio has been emitted.
    emitted_tokens: usize,
    /// Samples emitted so far.
    emitted_samples: usize,
    /// What the previous decode had right after the emitted audio; the next
    /// piece fades in over it.
    tail: Vec<f32>,
    noise: FrameNoise,
}

impl<'a> StreamDecoder<'a> {
    /// Start a sentence with phoneme ids `phones`. `rng` supplies the
    /// decoder's noise.
    pub fn new(
        sovits: &'a Sovits,
        reference: &'a VoiceReference,
        phones: &[i64],
        options: DecodeOptions,
        config: StreamConfig,
        rng: Rng,
    ) -> Self {
        Self {
            sovits,
            reference,
            phones: phones.to_vec(),
            options,
            config,
            tokens: Vec::new(),
            emitted_tokens: 0,
            emitted_samples: 0,
            tail: Vec::new(),
            noise: FrameNoise::new(sovits.config().inter_channels as usize, rng),
        }
    }

    /// Whether this model can release audio before the sentence is complete.
    pub fn is_incremental(&self) -> bool {
        self.sovits.version().is_vits()
    }

    /// Add one generated token. Returns a piece of audio when one is ready.
    pub fn push(&mut self, token: i64) -> Result<Option<Vec<f32>>> {
        self.tokens.push(token);
        if !self.is_incremental() {
            return Ok(None);
        }
        let needed = if self.emitted_tokens == 0 {
            self.config.first_chunk_tokens
        } else {
            self.config.chunk_tokens
        };
        let ready = self
            .tokens
            .len()
            .saturating_sub(self.config.lookahead_tokens);
        if ready < self.emitted_tokens + needed.max(1) {
            return Ok(None);
        }
        self.decode(ready).map(Some)
    }

    /// The sentence is complete: return the remaining audio.
    pub fn finish(mut self) -> Result<Vec<f32>> {
        if self.tokens.is_empty() {
            return Ok(Vec::new());
        }
        if !self.is_incremental() {
            return self.sovits.synthesize(
                &self.tokens,
                &self.phones,
                self.reference,
                &self.options,
                &mut self.noise.rng,
            );
        }
        let all = self.tokens.len();
        self.decode(all)
    }

    /// Decode everything received and return the audio of the tokens from
    /// the last emitted one up to `upto`.
    fn decode(&mut self, upto: usize) -> Result<Vec<f32>> {
        let wav = self
            .sovits
            .decode_vits(
                &self.tokens,
                &self.phones,
                &self.reference.style,
                self.options.speed,
                self.options.noise_scale,
                &mut |count| self.noise.draw(count),
            )?
            .to_vec_f32();

        // Speed changes the length, so positions are taken proportionally.
        let last = upto == self.tokens.len();
        let end = if last {
            wav.len()
        } else {
            wav.len() * upto / self.tokens.len()
        };
        let start = self.emitted_samples.min(end);
        let mut piece = wav[start..end].to_vec();
        for (i, (new, old)) in piece.iter_mut().zip(&self.tail).enumerate() {
            let t = (i + 1) as f32 / (self.tail.len() + 1) as f32;
            *new = *new * t + old * (1.0 - t);
        }
        let fade = (self.sovits.sample_rate() as f64 * CROSSFADE_SECONDS) as usize;
        self.tail = wav[end..(end + fade).min(wav.len())].to_vec();
        self.emitted_samples = end;
        self.emitted_tokens = upto;
        Ok(piece)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_keeps_its_noise_when_the_sequence_grows() {
        let mut noise = FrameNoise::new(3, Rng::new(9));
        let short = noise.draw(3 * 2);
        let long = noise.draw(3 * 5);
        // Row-major [channel][frame]: frame f of channel c is at c * frames + f.
        for channel in 0..3 {
            for frame in 0..2 {
                assert_eq!(short[channel * 2 + frame], long[channel * 5 + frame]);
            }
        }
        // Asking again for the same length gives the same values.
        assert_eq!(noise.draw(3 * 5), long);
        // The values follow the generator's order frame by frame.
        let direct = Rng::new(9).normal(15);
        assert_eq!(long[0], direct[0]);
        assert_eq!(long[5], direct[1]);
        assert_eq!(long[1], direct[3]);
    }
}
