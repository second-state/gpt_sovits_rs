// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! Model configuration.
//!
//! GPT-SoVITS checkpoints carry their own hyper-parameters in a `config`
//! entry. The structs here are read from that entry, so one code path serves
//! the pretrained models and fine-tuned ones.

use crate::error::{GptSovitsError, Result};
use crate::weights::Checkpoint;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The SoVITS generations this crate runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelVersion {
    /// VITS decoder with a speaker-verification embedding, 32 kHz.
    #[serde(rename = "v2Pro")]
    V2Pro,
    /// `V2Pro` with a wider waveform generator.
    #[serde(rename = "v2ProPlus")]
    V2ProPlus,
    /// Flow-matching mel decoder (32 steps) and HiFi-GAN vocoder, 48 kHz.
    #[serde(rename = "v4")]
    V4,
    /// V5 with classifier-free guidance, 32 steps, 48 kHz.
    #[serde(rename = "v5dev")]
    V5Dev,
    /// V5 distilled to 4 steps without guidance, 48 kHz.
    #[serde(rename = "v5turbo")]
    V5Turbo,
}

impl ModelVersion {
    /// Every supported version.
    pub const ALL: [ModelVersion; 5] = [
        ModelVersion::V2Pro,
        ModelVersion::V2ProPlus,
        ModelVersion::V4,
        ModelVersion::V5Dev,
        ModelVersion::V5Turbo,
    ];

    /// The name upstream uses.
    pub fn as_str(self) -> &'static str {
        match self {
            ModelVersion::V2Pro => "v2Pro",
            ModelVersion::V2ProPlus => "v2ProPlus",
            ModelVersion::V4 => "v4",
            ModelVersion::V5Dev => "v5dev",
            ModelVersion::V5Turbo => "v5turbo",
        }
    }

    /// Parse a version name, ignoring case.
    pub fn parse(name: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|v| v.as_str().eq_ignore_ascii_case(name))
            .ok_or_else(|| {
                GptSovitsError::Config(format!(
                    "unknown model version '{name}' (supported: v2Pro, v2ProPlus, v4, v5dev, v5turbo)"
                ))
            })
    }

    /// Whether the decoder is the VITS one (as opposed to flow matching).
    pub fn is_vits(self) -> bool {
        matches!(self, ModelVersion::V2Pro | ModelVersion::V2ProPlus)
    }

    /// Whether this is a V5 model.
    pub fn is_v5(self) -> bool {
        matches!(self, ModelVersion::V5Dev | ModelVersion::V5Turbo)
    }

    /// Sample rate of the synthesized audio.
    pub fn sample_rate(self) -> u32 {
        if self.is_vits() {
            32000
        } else {
            48000
        }
    }

    /// Output samples per semantic token (25 tokens per second).
    pub fn samples_per_token(self) -> usize {
        self.sample_rate() as usize / 25
    }

    /// Default number of flow-matching steps. `None` for the VITS decoders.
    pub fn default_steps(self) -> Option<usize> {
        match self {
            ModelVersion::V4 | ModelVersion::V5Dev => Some(32),
            ModelVersion::V5Turbo => Some(4),
            _ => None,
        }
    }

    /// Default classifier-free guidance rate.
    pub fn default_cfg_rate(self) -> f64 {
        if self == ModelVersion::V5Dev {
            1.3
        } else {
            0.0
        }
    }

    /// The version bytes that fine-tuned checkpoints carry in place of the
    /// zip signature.
    fn from_head(head: [u8; 2]) -> Option<Self> {
        match &head {
            b"05" => Some(ModelVersion::V2Pro),
            b"06" => Some(ModelVersion::V2ProPlus),
            b"04" => Some(ModelVersion::V4),
            b"07" => Some(ModelVersion::V5Dev),
            b"08" => Some(ModelVersion::V5Turbo),
            _ => None,
        }
    }

    /// Work out which version a SoVITS checkpoint is.
    ///
    /// Fine-tuned files say so in their first two bytes. Pretrained files do
    /// not, so the tensors decide where they can. V5 dev and turbo have the
    /// same tensors and are told apart by their file name or `info` string;
    /// when neither names a variant the caller has to.
    pub fn detect(checkpoint: &Checkpoint, file_name: &str) -> Result<Self> {
        if let Some(head) = checkpoint.head {
            if let Some(version) = Self::from_head(head) {
                return Ok(version);
            }
            return Err(GptSovitsError::Unsupported(format!(
                "SoVITS checkpoint version tag '{}' (v1, v2 and v3 models are not supported)",
                String::from_utf8_lossy(&head)
            )));
        }
        let has = |name: &str| checkpoint.tensors.contains_key(name);
        if has("sv_emb.weight") {
            let width = checkpoint.tensors["dec.conv_pre.weight"].shape[0];
            return Ok(if width == 768 {
                ModelVersion::V2ProPlus
            } else {
                ModelVersion::V2Pro
            });
        }
        if !checkpoint.tensors.keys().any(|k| k.starts_with("cfm.")) {
            return Err(GptSovitsError::Unsupported(
                "SoVITS v1/v2 checkpoints (no speaker embedding) are not supported; use v2Pro or later".into(),
            ));
        }
        if has("cfm.estimator.d_embed.time_mlp.0.weight") {
            return Ok(ModelVersion::V4);
        }
        if checkpoint.tensors["cfm.estimator.proj_out.weight"].shape[0] != 100 {
            return Err(GptSovitsError::Unsupported(
                "this flow-matching checkpoint does not produce 100-bin mels".into(),
            ));
        }
        let hint = format!(
            "{} {}",
            file_name.to_ascii_lowercase(),
            checkpoint
                .info
                .as_deref()
                .unwrap_or("")
                .to_ascii_lowercase()
        );
        if hint.contains("turbo") {
            Ok(ModelVersion::V5Turbo)
        } else if hint.contains("v5dev") || hint.contains("v5_dev") {
            Ok(ModelVersion::V5Dev)
        } else {
            Err(GptSovitsError::Config(format!(
                "'{file_name}' is a V5 checkpoint, but dev and turbo cannot be told apart from its contents; pass the version explicitly"
            )))
        }
    }
}

impl std::fmt::Display for ModelVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

fn field<T: serde::de::DeserializeOwned>(value: &Value, section: &str, key: &str) -> Result<T> {
    let entry = &value[section][key];
    if entry.is_null() {
        return Err(GptSovitsError::Config(format!(
            "checkpoint config has no {section}.{key}"
        )));
    }
    serde_json::from_value(entry.clone())
        .map_err(|e| GptSovitsError::Config(format!("checkpoint config {section}.{key}: {e}")))
}

/// Hyper-parameters of the text-to-semantic transformer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct T2SConfig {
    /// Transformer layers.
    pub n_layer: usize,
    /// Model width.
    pub hidden_dim: i64,
    /// Attention heads.
    pub head: i64,
    /// Semantic vocabulary including the end token.
    pub vocab_size: i64,
    /// Number of phoneme symbols.
    pub phoneme_vocab_size: i64,
    /// The end-of-speech token.
    pub eos: i64,
    /// Longest utterance the model was trained on, in seconds.
    pub max_sec: f64,
}

impl Default for T2SConfig {
    /// The values of the published `s1v3` model.
    fn default() -> Self {
        Self {
            n_layer: 24,
            hidden_dim: 512,
            head: 16,
            vocab_size: 1025,
            phoneme_vocab_size: 732,
            eos: 1024,
            max_sec: 57.0,
        }
    }
}

impl T2SConfig {
    /// Read the configuration a text-to-semantic checkpoint carries.
    pub fn from_checkpoint(config: &Value) -> Result<Self> {
        Ok(Self {
            n_layer: field(config, "model", "n_layer")?,
            hidden_dim: field(config, "model", "hidden_dim")?,
            head: field(config, "model", "head")?,
            vocab_size: field(config, "model", "vocab_size")?,
            phoneme_vocab_size: field(config, "model", "phoneme_vocab_size")?,
            eos: field(config, "model", "EOS")?,
            max_sec: field(config, "data", "max_sec").unwrap_or(57.0),
        })
    }
}

/// Hyper-parameters of a SoVITS model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SovitsConfig {
    /// Which generation the checkpoint is.
    pub version: ModelVersion,
    /// Latent channels of the prior and the flow.
    pub inter_channels: i64,
    /// Width of the text encoder.
    pub hidden_channels: i64,
    /// Width of the feed-forward layers in the text encoder.
    pub filter_channels: i64,
    /// Attention heads in the text encoder.
    pub n_heads: i64,
    /// Layers of the phoneme encoder (the other encoders use half).
    pub n_layers: usize,
    /// Kernel of the feed-forward convolutions.
    pub kernel_size: i64,
    /// Kernels of the waveform generator's residual blocks.
    pub resblock_kernel_sizes: Vec<i64>,
    /// Dilations of the waveform generator's residual blocks.
    pub resblock_dilation_sizes: Vec<Vec<i64>>,
    /// Upsampling factors of the waveform generator.
    pub upsample_rates: Vec<i64>,
    /// Channels entering the first upsampling stage.
    pub upsample_initial_channel: i64,
    /// Kernels of the transposed convolutions.
    pub upsample_kernel_sizes: Vec<i64>,
    /// Width of the speaker conditioning vector.
    pub gin_channels: i64,
    /// Sample rate of the reference spectrogram.
    pub sampling_rate: u32,
    /// FFT size of the reference spectrogram.
    pub filter_length: usize,
    /// Hop of the reference spectrogram.
    pub hop_length: usize,
    /// Window of the reference spectrogram.
    pub win_length: usize,
}

impl SovitsConfig {
    /// Read the configuration a SoVITS checkpoint carries.
    pub fn from_checkpoint(config: &Value, version: ModelVersion) -> Result<Self> {
        Ok(Self {
            version,
            inter_channels: field(config, "model", "inter_channels")?,
            hidden_channels: field(config, "model", "hidden_channels")?,
            filter_channels: field(config, "model", "filter_channels")?,
            n_heads: field(config, "model", "n_heads")?,
            n_layers: field(config, "model", "n_layers")?,
            kernel_size: field(config, "model", "kernel_size")?,
            resblock_kernel_sizes: field(config, "model", "resblock_kernel_sizes")?,
            resblock_dilation_sizes: field(config, "model", "resblock_dilation_sizes")?,
            upsample_rates: field(config, "model", "upsample_rates")?,
            upsample_initial_channel: field(config, "model", "upsample_initial_channel")?,
            upsample_kernel_sizes: field(config, "model", "upsample_kernel_sizes")?,
            gin_channels: field(config, "model", "gin_channels")?,
            sampling_rate: field(config, "data", "sampling_rate")?,
            filter_length: field(config, "data", "filter_length")?,
            hop_length: field(config, "data", "hop_length")?,
            win_length: field(config, "data", "win_length")?,
        })
    }
}

/// The 48 kHz HiFi-GAN vocoder that follows the flow-matching decoders.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VocoderConfig {
    /// Mel bins.
    pub mel_channels: i64,
    /// Upsampling factors; their product is the hop in output samples.
    pub upsample_rates: Vec<i64>,
    /// Kernels of the transposed convolutions.
    pub upsample_kernel_sizes: Vec<i64>,
    /// Channels entering the first upsampling stage.
    pub upsample_initial_channel: i64,
    /// Kernels of the residual blocks.
    pub resblock_kernel_sizes: Vec<i64>,
    /// Dilations of the residual blocks.
    pub resblock_dilation_sizes: Vec<Vec<i64>>,
}

impl Default for VocoderConfig {
    /// The vocoder published with v4 and V5 (the file carries no config).
    fn default() -> Self {
        Self {
            mel_channels: 100,
            upsample_rates: vec![10, 6, 2, 2, 2],
            upsample_kernel_sizes: vec![20, 12, 4, 4, 4],
            upsample_initial_channel: 512,
            resblock_kernel_sizes: vec![3, 7, 11],
            resblock_dilation_sizes: vec![vec![1, 3, 5]; 3],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::HostTensor;

    fn checkpoint(names: &[(&str, &[i64])], head: Option<[u8; 2]>, info: &str) -> Checkpoint {
        let mut c = Checkpoint {
            head,
            info: Some(info.to_string()),
            ..Default::default()
        };
        for (name, shape) in names {
            let n: i64 = shape.iter().product();
            c.tensors.insert(
                name.to_string(),
                HostTensor::new(vec![0.0; n as usize], shape),
            );
        }
        c
    }

    #[test]
    fn version_names_round_trip_and_reject_unknown_ones() {
        for v in ModelVersion::ALL {
            assert_eq!(ModelVersion::parse(v.as_str()).unwrap(), v);
        }
        assert_eq!(
            ModelVersion::parse("V5TURBO").unwrap(),
            ModelVersion::V5Turbo
        );
        assert!(ModelVersion::parse("v3").is_err());
        assert_eq!(ModelVersion::V2Pro.samples_per_token(), 1280);
        assert_eq!(ModelVersion::V5Dev.samples_per_token(), 1920);
    }

    #[test]
    fn detection_prefers_the_tag_then_the_tensors_then_the_name() {
        let pro = [
            ("sv_emb.weight", &[2, 2][..]),
            ("dec.conv_pre.weight", &[512, 1, 1][..]),
        ];
        let plus = [
            ("sv_emb.weight", &[2, 2][..]),
            ("dec.conv_pre.weight", &[768, 1, 1][..]),
        ];
        let v5 = [("cfm.estimator.proj_out.weight", &[100, 2][..])];
        let v4 = [
            ("cfm.estimator.proj_out.weight", &[100, 2][..]),
            ("cfm.estimator.d_embed.time_mlp.0.weight", &[1, 1][..]),
        ];
        let detect = |c: &Checkpoint, name: &str| ModelVersion::detect(c, name);
        assert_eq!(
            detect(&checkpoint(&pro, None, ""), "x.pth").unwrap(),
            ModelVersion::V2Pro
        );
        assert_eq!(
            detect(&checkpoint(&plus, None, ""), "x.pth").unwrap(),
            ModelVersion::V2ProPlus
        );
        assert_eq!(
            detect(&checkpoint(&v4, None, ""), "x.pth").unwrap(),
            ModelVersion::V4
        );
        assert_eq!(
            detect(&checkpoint(&v5, None, ""), "s2Gv5turbo.pth").unwrap(),
            ModelVersion::V5Turbo
        );
        assert_eq!(
            detect(&checkpoint(&v5, None, ""), "s2Gv5dev.pth").unwrap(),
            ModelVersion::V5Dev
        );
        // The tag wins over a misleading file name.
        assert_eq!(
            detect(&checkpoint(&v5, Some(*b"07"), ""), "turbo.pth").unwrap(),
            ModelVersion::V5Dev
        );
        // Ambiguous and unsupported files are errors, not guesses.
        assert!(detect(&checkpoint(&v5, None, ""), "model.pth").is_err());
        assert!(detect(&checkpoint(&pro, Some(*b"02"), ""), "x.pth").is_err());
        assert!(detect(
            &checkpoint(&[("dec.conv_pre.weight", &[512, 1, 1][..])], None, ""),
            "x.pth"
        )
        .is_err());
    }

    #[test]
    fn t2s_config_reads_the_checkpoint_layout_and_reports_missing_fields() {
        let json = serde_json::json!({
            "model": {"vocab_size": 1025, "phoneme_vocab_size": 732, "hidden_dim": 512,
                      "head": 16, "n_layer": 24, "EOS": 1024},
            "data": {"max_sec": 57}
        });
        assert_eq!(
            T2SConfig::from_checkpoint(&json).unwrap(),
            T2SConfig::default()
        );
        let err = T2SConfig::from_checkpoint(&serde_json::json!({"model": {}})).unwrap_err();
        assert!(err.to_string().contains("model.n_layer"), "{err}");
    }
}
