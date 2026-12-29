// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! Types passed between the high-level API and its callers.

use crate::tensor::Tensor;
use crate::vocoder::VoiceReference;

pub use crate::config::ModelVersion;
pub use crate::tokenizer::{Language, Readings};

/// A reference voice, prepared once and reused for any number of sentences.
///
/// Created by
/// [`GptSovitsModel::create_voice_clone_prompt`](crate::model::GptSovitsModel::create_voice_clone_prompt)
/// from a 3 to 10 second clip and its transcript.
pub struct VoiceClonePrompt {
    /// The transcript as it was read (after normalization).
    pub ref_text: String,
    /// Phoneme ids of the transcript.
    pub ref_phones: Vec<i64>,
    /// BERT features of the transcript, `[1024, phones]`.
    pub ref_bert: Tensor,
    /// Semantic tokens of the reference audio (25 per second).
    pub ref_codes: Vec<i64>,
    /// Style vector and, for the flow-matching versions, the mel prompt.
    pub reference: VoiceReference,
    /// The standard the transcript was read by, which is also how this
    /// voice reads Chinese unless a request says otherwise.
    pub readings: Readings,
}

/// Generation output from the TTS model.
#[derive(Debug, Clone)]
pub struct GenerationOutput {
    /// Generated waveforms as float32 samples.
    pub waveforms: Vec<Vec<f32>>,

    /// Output sample rate in Hz.
    pub sample_rate: u32,
}

impl GenerationOutput {
    /// Get the first waveform (convenience method for single-item generation).
    pub fn waveform(&self) -> Option<&[f32]> {
        self.waveforms.first().map(|v| v.as_slice())
    }

    /// Get number of generated waveforms.
    pub fn len(&self) -> usize {
        self.waveforms.len()
    }

    /// Check if output is empty.
    pub fn is_empty(&self) -> bool {
        self.waveforms.is_empty()
    }

    /// Length of the first waveform in seconds.
    pub fn duration_seconds(&self) -> f64 {
        self.waveform()
            .map_or(0.0, |w| w.len() as f64 / self.sample_rate as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_reports_its_first_waveform_and_duration() {
        let output = GenerationOutput {
            waveforms: vec![vec![0.0; 16000], vec![0.0; 10]],
            sample_rate: 32000,
        };
        assert_eq!(output.len(), 2);
        assert_eq!(output.waveform().unwrap().len(), 16000);
        assert_eq!(output.duration_seconds(), 0.5);
        let empty = GenerationOutput {
            waveforms: vec![],
            sample_rate: 32000,
        };
        assert!(empty.is_empty());
        assert_eq!(empty.duration_seconds(), 0.0);
    }
}
