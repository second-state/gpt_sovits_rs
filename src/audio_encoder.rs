// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! The self-supervised audio encoder (`chinese-hubert-base`).
//!
//! GPT-SoVITS describes the reference audio by the hidden states of a HuBERT
//! model: 768 numbers for every 20 ms of 16 kHz audio. The SoVITS model then
//! quantizes them into the semantic tokens the text-to-semantic transformer
//! continues (that part lives with the SoVITS weights, not here).
//!
//! The network is the Hugging Face `HubertModel` layout: seven strided
//! convolutions over the raw waveform, a projection to the model width, a
//! convolutional position embedding, and twelve post-norm transformer
//! layers. The waveform goes in as it is; the reference implementation
//! applies no feature-extractor normalization.

use crate::error::{GptSovitsError, Result};
use crate::layers::{Conv1d, ConvConfig, LayerNorm, Linear};
use crate::tensor::Tensor;
use crate::weights::Weights;

/// Epsilon of the group normalization after the first convolution.
const GROUP_NORM_EPS: f64 = 1e-5;

/// Hyper-parameters of the HuBERT encoder that the weights do not reveal.
#[derive(Debug, Clone, PartialEq)]
pub struct HubertConfig {
    /// Stride of each feature-extractor convolution.
    pub conv_stride: Vec<i64>,
    /// Attention heads per transformer layer.
    pub num_attention_heads: i64,
    /// Groups of the position-embedding convolution.
    pub num_conv_pos_embedding_groups: i64,
    /// Epsilon of every layer normalization.
    pub layer_norm_eps: f64,
}

impl Default for HubertConfig {
    /// The values of `chinese-hubert-base`.
    fn default() -> Self {
        Self {
            conv_stride: vec![5, 2, 2, 2, 2, 2, 2],
            num_attention_heads: 12,
            num_conv_pos_embedding_groups: 16,
            layer_norm_eps: 1e-5,
        }
    }
}

/// One post-norm transformer layer.
struct EncoderLayer {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    norm: LayerNorm,
    intermediate: Linear,
    output: Linear,
    final_norm: LayerNorm,
    heads: i64,
}

impl EncoderLayer {
    fn load(w: &mut Weights, prefix: &str, config: &HubertConfig) -> Result<Self> {
        Ok(Self {
            q: Linear::load(w, &format!("{prefix}.attention.q_proj"))?,
            k: Linear::load(w, &format!("{prefix}.attention.k_proj"))?,
            v: Linear::load(w, &format!("{prefix}.attention.v_proj"))?,
            out: Linear::load(w, &format!("{prefix}.attention.out_proj"))?,
            norm: LayerNorm::load(w, &format!("{prefix}.layer_norm"), config.layer_norm_eps)?,
            intermediate: Linear::load(w, &format!("{prefix}.feed_forward.intermediate_dense"))?,
            output: Linear::load(w, &format!("{prefix}.feed_forward.output_dense"))?,
            final_norm: LayerNorm::load(
                w,
                &format!("{prefix}.final_layer_norm"),
                config.layer_norm_eps,
            )?,
            heads: config.num_attention_heads,
        })
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        let size = x.size();
        let (len, dim) = (size[1], size[2]);
        let split = |t: Tensor| {
            t.view(&[1, len, self.heads, dim / self.heads])
                .transpose(1, 2)
        };
        let attention = Tensor::attention(
            &split(self.q.forward(x)),
            &split(self.k.forward(x)),
            &split(self.v.forward(x)),
            None,
        )
        .transpose(1, 2)
        .reshape(&[1, len, dim]);
        let x = self.norm.forward(&(x + self.out.forward(&attention)));
        let feed_forward = self
            .output
            .forward(&self.intermediate.forward(&x).gelu_erf());
        self.final_norm.forward(&(&x + feed_forward))
    }
}

/// The HuBERT encoder.
pub struct CnHubert {
    convs: Vec<Conv1d>,
    /// Group normalization after the first convolution, one group per
    /// channel: `[1, C, 1]` scale and shift.
    group_norm: (Tensor, Tensor),
    projection_norm: LayerNorm,
    projection: Linear,
    position_conv: Conv1d,
    encoder_norm: LayerNorm,
    layers: Vec<EncoderLayer>,
    config: HubertConfig,
}

impl CnHubert {
    /// Sample rate of the waveform the encoder expects.
    pub const SAMPLE_RATE: u32 = 16000;

    /// Build `chinese-hubert-base` from the tensors of its
    /// `pytorch_model.bin`.
    pub fn load(w: &mut Weights) -> Result<Self> {
        Self::load_with_config(w, HubertConfig::default())
    }

    /// Build a HuBERT encoder with explicit hyper-parameters. The number of
    /// convolutions and transformer layers follows the weights.
    pub fn load_with_config(w: &mut Weights, config: HubertConfig) -> Result<Self> {
        // Only used for masked pre-training.
        w.discard("masked_spec_embed");

        let mut convs = Vec::new();
        for (index, &stride) in config.conv_stride.iter().enumerate() {
            convs.push(Conv1d::load(
                w,
                &format!("feature_extractor.conv_layers.{index}.conv"),
                ConvConfig {
                    stride,
                    ..ConvConfig::default()
                },
            )?);
        }
        let channels = |t: Tensor| {
            let n = t.size()[0];
            t.view(&[1, n, 1])
        };
        let group_norm = (
            channels(w.tensor("feature_extractor.conv_layers.0.layer_norm.weight")?),
            channels(w.tensor("feature_extractor.conv_layers.0.layer_norm.bias")?),
        );

        let projection_norm =
            LayerNorm::load(w, "feature_projection.layer_norm", config.layer_norm_eps)?;
        let projection = Linear::load(w, "feature_projection.projection")?;

        let kernel = w
            .shape("encoder.pos_conv_embed.conv.weight_v")
            .or_else(|| w.shape("encoder.pos_conv_embed.conv.parametrizations.weight.original1"))
            .or_else(|| w.shape("encoder.pos_conv_embed.conv.weight"))
            .map(|shape| shape[2])
            .ok_or_else(|| {
                GptSovitsError::ModelLoad(
                    "HuBERT checkpoint has no position-embedding convolution".into(),
                )
            })?;
        let position_conv = Conv1d::load(
            w,
            "encoder.pos_conv_embed.conv",
            ConvConfig {
                padding: kernel / 2,
                groups: config.num_conv_pos_embedding_groups,
                ..ConvConfig::default()
            },
        )?;
        let encoder_norm = LayerNorm::load(w, "encoder.layer_norm", config.layer_norm_eps)?;

        let mut layers = Vec::new();
        while w.contains(&format!(
            "encoder.layers.{}.attention.q_proj.weight",
            layers.len()
        )) {
            let prefix = format!("encoder.layers.{}", layers.len());
            layers.push(EncoderLayer::load(w, &prefix, &config)?);
        }
        if layers.is_empty() {
            return Err(GptSovitsError::ModelLoad(
                "HuBERT checkpoint has no encoder layers".into(),
            ));
        }
        Ok(Self {
            convs,
            group_norm,
            projection_norm,
            projection,
            position_conv,
            encoder_norm,
            layers,
            config,
        })
    }

    /// Number of output frames for a waveform of `samples` samples (one per
    /// 320 samples once the first 400 are in), or 0 if it is too short.
    pub fn frames(&self, samples: usize) -> usize {
        let mut len = samples as i64;
        for (conv, &stride) in self.convs.iter().zip(&self.config.conv_stride) {
            if len < conv.kernel_size() {
                return 0;
            }
            len = (len - conv.kernel_size()) / stride + 1;
        }
        len as usize
    }

    /// The convolutional feature extractor: `[1, T]` waveform to
    /// `[1, 512, frames]`.
    pub fn extract_features(&self, wav16k: &Tensor) -> Tensor {
        let mut x = wav16k.unsqueeze(1);
        for (index, conv) in self.convs.iter().enumerate() {
            x = conv.forward(&x);
            if index == 0 {
                // Each channel is normalized over time.
                let mean = x.mean_dim(&[2], true);
                let var = x.var_dim(&[2], false, true);
                let normalized = (&x - mean) * (var + GROUP_NORM_EPS).rsqrt();
                x = normalized * &self.group_norm.0 + &self.group_norm.1;
            }
            x = x.gelu_erf();
        }
        x
    }

    /// The feature projection: `[1, 512, frames]` to `[1, frames, 768]`.
    pub fn project(&self, features: &Tensor) -> Tensor {
        let x = self.projection_norm.forward(&features.transpose(1, 2));
        self.projection.forward(&x)
    }

    /// The transformer: `[1, frames, 768]` projected features to
    /// `[1, frames, 768]` hidden states.
    pub fn encode(&self, projected: &Tensor) -> Tensor {
        let frames = projected.size()[1];
        // The even kernel yields one position too many; it is dropped.
        let positions = self
            .position_conv
            .forward(&projected.transpose(1, 2))
            .narrow(2, 0, frames)
            .gelu_erf()
            .transpose(1, 2);
        let mut x = self.encoder_norm.forward(&(projected + positions));
        for (i, layer) in self.layers.iter().enumerate() {
            x = layer.forward(&x);
            // As in `BertEncoder::forward`: bounds the widened weights.
            if i % 4 == 3 {
                x.eval();
            }
        }
        x
    }

    /// Hidden states of the last layer for a `[1, T]` waveform at 16 kHz,
    /// as `[1, 768, frames]`.
    ///
    /// The waveform needs at least 400 samples (see [`CnHubert::frames`]).
    pub fn forward(&self, wav16k: &Tensor) -> Tensor {
        let features = self.extract_features(wav16k);
        self.encode(&self.project(&features)).transpose(1, 2)
    }
}
