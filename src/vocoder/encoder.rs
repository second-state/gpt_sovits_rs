// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! The conditioning side of SoVITS: the encoder that fuses semantic tokens
//! with phonemes and the speaker style, and the reference style encoder.
//!
//! Everything here runs one utterance at a time, so the padding masks of the
//! reference implementation are all ones and are left out.

use crate::error::Result;
use crate::layers::{Conv1d, ConvConfig, Embedding, LayerNorm, Linear};
use crate::tensor::Tensor;
use crate::weights::Weights;

/// Relative positions the self-attention layers distinguish on each side.
const WINDOW: i64 = 4;

/// Multi-head attention built from 1x1 convolutions over `[1, C, T]`, with
/// optional learned relative-position terms for self-attention.
struct Attention {
    q: Conv1d,
    k: Conv1d,
    v: Conv1d,
    o: Conv1d,
    /// `[1, 2 * WINDOW + 1, head_dim]` each, shared by the heads.
    relative: Option<(Tensor, Tensor)>,
    heads: i64,
}

impl Attention {
    fn load(w: &mut Weights, prefix: &str, heads: i64, relative: bool) -> Result<Self> {
        let conv = |w: &mut Weights, name: &str| {
            Conv1d::load(w, &format!("{prefix}.{name}"), ConvConfig::default())
        };
        Ok(Self {
            q: conv(w, "conv_q")?,
            k: conv(w, "conv_k")?,
            v: conv(w, "conv_v")?,
            o: conv(w, "conv_o")?,
            relative: if relative {
                Some((
                    w.tensor(&format!("{prefix}.emb_rel_k"))?,
                    w.tensor(&format!("{prefix}.emb_rel_v"))?,
                ))
            } else {
                None
            },
            heads,
        })
    }

    /// `x` attends to `c`. With relative terms the two must be the same sequence.
    fn forward(&self, x: &Tensor, c: &Tensor) -> Tensor {
        let (channels, t_q) = (x.size()[1], x.size()[2]);
        let t_k = c.size()[2];
        let dim = channels / self.heads;
        // [1, C, T] -> [1, heads, T, dim]
        let split = |t: Tensor, len: i64| t.reshape(&[1, self.heads, dim, len]).transpose(2, 3);
        let q = split(self.q.forward(x), t_q) * (1.0 / (dim as f64).sqrt());
        let k = split(self.k.forward(c), t_k);
        let v = split(self.v.forward(c), t_k);

        let mut scores = q.matmul(&k.transpose(2, 3));
        if let Some((rel_k, _)) = &self.relative {
            // Only offsets within the window have an embedding, so the
            // product is taken over those and padded out to all offsets.
            let (emb, pad) = window_embeddings(rel_k, t_q);
            let logits = q
                .matmul(&emb.unsqueeze(0).transpose(2, 3))
                .constant_pad_nd(&[pad, pad]);
            scores += relative_to_absolute(&logits);
        }
        let p = scores.softmax(-1);
        let mut out = p.matmul(&v);
        if let Some((_, rel_v)) = &self.relative {
            let (emb, pad) = window_embeddings(rel_v, t_q);
            let weights = absolute_to_relative(&p);
            let used = weights.size()[3] - 2 * pad;
            out += weights.narrow(3, pad, used).matmul(&emb.unsqueeze(0));
        }
        self.o
            .forward(&out.transpose(2, 3).reshape(&[1, channels, t_q]))
    }
}

/// The embeddings for the offsets that exist in a sequence of `len`, and how
/// many offsets on each side lie outside the window.
fn window_embeddings(emb: &Tensor, len: i64) -> (Tensor, i64) {
    let pad = (len - (WINDOW + 1)).max(0);
    let start = ((WINDOW + 1) - len).max(0);
    let count = (2 * len - 1).min(2 * WINDOW + 1);
    (emb.narrow(1, start, count), pad)
}

/// `[1, h, l, 2l-1]` indexed by offset -> `[1, h, l, l]` indexed by position.
fn relative_to_absolute(x: &Tensor) -> Tensor {
    let size = x.size();
    let (h, l) = (size[1], size[2]);
    let flat = x
        .constant_pad_nd(&[0, 1])
        .reshape(&[1, h, l * 2 * l])
        .constant_pad_nd(&[0, l - 1]);
    flat.reshape(&[1, h, l + 1, 2 * l - 1])
        .narrow(2, 0, l)
        .narrow(3, l - 1, l)
}

/// `[1, h, l, l]` indexed by position -> `[1, h, l, 2l-1]` indexed by offset.
fn absolute_to_relative(x: &Tensor) -> Tensor {
    let size = x.size();
    let (h, l) = (size[1], size[2]);
    let flat = x
        .constant_pad_nd(&[0, l - 1])
        .reshape(&[1, h, l * (2 * l - 1)])
        .constant_pad_nd(&[l, 0]);
    flat.reshape(&[1, h, l, 2 * l]).narrow(3, 1, 2 * l - 1)
}

struct EncoderLayer {
    attention: Attention,
    norm1: LayerNorm,
    conv1: Conv1d,
    conv2: Conv1d,
    norm2: LayerNorm,
}

/// A stack of post-norm self-attention layers with convolutional feed-forward.
pub(crate) struct AttentionEncoder {
    layers: Vec<EncoderLayer>,
}

impl AttentionEncoder {
    pub(crate) fn load(
        w: &mut Weights,
        prefix: &str,
        layers: usize,
        heads: i64,
        kernel: i64,
    ) -> Result<Self> {
        let norm = |w: &mut Weights, name: &str, i: usize| {
            LayerNorm::load_named(
                w,
                &format!("{prefix}.{name}.{i}.gamma"),
                &format!("{prefix}.{name}.{i}.beta"),
                1e-5,
            )
        };
        let layers = (0..layers)
            .map(|i| {
                Ok(EncoderLayer {
                    attention: Attention::load(
                        w,
                        &format!("{prefix}.attn_layers.{i}"),
                        heads,
                        true,
                    )?,
                    norm1: norm(w, "norm_layers_1", i)?,
                    conv1: Conv1d::load(
                        w,
                        &format!("{prefix}.ffn_layers.{i}.conv_1"),
                        ConvConfig::same(kernel, 1),
                    )?,
                    conv2: Conv1d::load(
                        w,
                        &format!("{prefix}.ffn_layers.{i}.conv_2"),
                        ConvConfig::same(kernel, 1),
                    )?,
                    norm2: norm(w, "norm_layers_2", i)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self { layers })
    }

    pub(crate) fn forward(&self, x: &Tensor) -> Tensor {
        let mut x = x.shallow_clone();
        for layer in &self.layers {
            let y = layer.attention.forward(&x, &x);
            x = layer.norm1.forward_channels(&(&x + y));
            let y = layer.conv2.forward(&layer.conv1.forward(&x).relu());
            x = layer.norm2.forward_channels(&(&x + y));
        }
        x
    }
}

/// Linear interpolation along the last axis to `out` entries, with the
/// sampling grid of `F.interpolate(mode="linear", align_corners=False)`.
pub(crate) fn interpolate_linear(x: &Tensor, out: i64) -> Tensor {
    let n = *x.size().last().expect("tensor has a last axis");
    if n == out {
        return x.shallow_clone();
    }
    let scale = n as f64 / out as f64;
    let (mut lo, mut hi, mut frac) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..out {
        let src = ((i as f64 + 0.5) * scale - 0.5).max(0.0);
        let left = (src.floor() as i64).min(n - 1);
        lo.push(left);
        hi.push((left + 1).min(n - 1));
        frac.push((src - left as f64) as f32);
    }
    let device = x.device();
    let last = x.dim() as i64 - 1;
    let index = |v: &[i64]| Tensor::from_i64(v, &[out]).to_device(device);
    let frac = Tensor::from_f32(&frac, &[out])
        .to_device(device)
        .to_dtype(x.kind());
    let a = x.index_select(last, &index(&lo));
    let b = x.index_select(last, &index(&hi));
    &a + (b - &a) * frac
}

/// What [`TextEncoder::forward`] returns.
pub(crate) struct Encoded {
    /// Hidden sequence `[1, 192, T]`, the input of the flow-matching bridge.
    pub hidden: Tensor,
    /// Mean of the prior, `[1, 192, T]`.
    pub mean: Tensor,
    /// Log standard deviation of the prior, `[1, 192, T]`.
    pub log_std: Tensor,
}

/// `enc_p`: semantic tokens and phonemes in, prior statistics out.
pub(crate) struct TextEncoder {
    ssl_proj: Conv1d,
    encoder_ssl: AttentionEncoder,
    text_embedding: Embedding,
    encoder_text: AttentionEncoder,
    c_pre: Conv1d,
    text_pre: Conv1d,
    cross_attention: Attention,
    c_post: Conv1d,
    encoder2: AttentionEncoder,
    proj: Conv1d,
    out_channels: i64,
}

impl TextEncoder {
    pub(crate) fn load(
        w: &mut Weights,
        prefix: &str,
        layers: usize,
        heads: i64,
        kernel: i64,
        out_channels: i64,
    ) -> Result<Self> {
        let conv = |w: &mut Weights, name: &str| {
            Conv1d::load(w, &format!("{prefix}.{name}"), ConvConfig::default())
        };
        Ok(Self {
            ssl_proj: conv(w, "ssl_proj")?,
            encoder_ssl: AttentionEncoder::load(
                w,
                &format!("{prefix}.encoder_ssl"),
                layers / 2,
                heads,
                kernel,
            )?,
            text_embedding: Embedding::load(w, &format!("{prefix}.text_embedding"))?,
            encoder_text: AttentionEncoder::load(
                w,
                &format!("{prefix}.encoder_text"),
                layers,
                heads,
                kernel,
            )?,
            c_pre: conv(w, "mrte.c_pre")?,
            text_pre: conv(w, "mrte.text_pre")?,
            cross_attention: Attention::load(
                w,
                &format!("{prefix}.mrte.cross_attention"),
                4,
                false,
            )?,
            c_post: conv(w, "mrte.c_post")?,
            encoder2: AttentionEncoder::load(
                w,
                &format!("{prefix}.encoder2"),
                layers / 2,
                heads,
                kernel,
            )?,
            proj: conv(w, "proj")?,
            out_channels,
        })
    }

    /// Number of phoneme symbols the embedding knows.
    pub(crate) fn phoneme_count(&self) -> i64 {
        self.text_embedding.weight().size()[0]
    }

    /// `quantized`: `[1, 768, T]` codebook vectors at 50 Hz. `phones`:
    /// `[1, N]` ids. `style`: `[1, 512, 1]`. A `speed` other than 1 resamples
    /// the hidden sequence to `T / speed + 1` frames.
    pub(crate) fn forward(
        &self,
        quantized: &Tensor,
        phones: &Tensor,
        style: &Tensor,
        speed: f64,
    ) -> Encoded {
        let y = self.encoder_ssl.forward(&self.ssl_proj.forward(quantized));
        let text = self
            .encoder_text
            .forward(&self.text_embedding.forward(phones).transpose(1, 2));
        // Multi-reference timbre encoder: content attends to the phonemes,
        // and the style vector is added to every frame.
        let content = self.c_pre.forward(&y);
        let attended = self
            .cross_attention
            .forward(&content, &self.text_pre.forward(&text));
        let y = self.c_post.forward(&(attended + content + style));
        let mut y = self.encoder2.forward(&y);
        if speed != 1.0 {
            let frames = (y.size()[2] as f64 / speed) as i64 + 1;
            y = interpolate_linear(&y, frames);
        }
        let stats = self.proj.forward(&y);
        Encoded {
            mean: stats.narrow(1, 0, self.out_channels),
            log_std: stats.narrow(1, self.out_channels, self.out_channels),
            hidden: y,
        }
    }
}

/// `ref_enc`: a linear spectrogram of the reference in, one style vector out.
pub(crate) struct StyleEncoder {
    spectral: [Linear; 2],
    temporal: [Conv1d; 2],
    w_q: Linear,
    w_k: Linear,
    w_v: Linear,
    attention_out: Linear,
    out: Linear,
    hidden: i64,
}

impl StyleEncoder {
    const HEADS: i64 = 2;

    pub(crate) fn load(w: &mut Weights, prefix: &str) -> Result<Self> {
        let linear = |w: &mut Weights, name: &str| Linear::load(w, &format!("{prefix}.{name}"));
        let conv = |w: &mut Weights, i: usize| {
            Conv1d::load(
                w,
                &format!("{prefix}.temporal.{i}.conv1.conv"),
                ConvConfig::same(5, 1),
            )
        };
        let spectral = [linear(w, "spectral.0.fc")?, linear(w, "spectral.3.fc")?];
        let hidden = spectral[0].weight().size()[0];
        Ok(Self {
            spectral,
            temporal: [conv(w, 0)?, conv(w, 1)?],
            w_q: linear(w, "slf_attn.w_qs")?,
            w_k: linear(w, "slf_attn.w_ks")?,
            w_v: linear(w, "slf_attn.w_vs")?,
            attention_out: linear(w, "slf_attn.fc")?,
            out: linear(w, "fc.fc")?,
            hidden,
        })
    }

    /// Spectrogram bins the encoder reads (the lowest ones).
    pub(crate) fn input_bins(&self) -> i64 {
        self.spectral[0].weight().size()[1]
    }

    /// `spec`: `[1, bins, T]` with exactly [`Self::input_bins`] bins.
    /// Returns `[1, style_dim, 1]`.
    pub(crate) fn forward(&self, spec: &Tensor) -> Tensor {
        let mut x = spec.transpose(1, 2);
        for layer in &self.spectral {
            x = layer.forward(&x).mish();
        }
        // Gated convolutions with a residual connection.
        let mut x = x.transpose(1, 2);
        for conv in &self.temporal {
            let y = conv.forward(&x);
            let gated =
                y.narrow(1, 0, self.hidden) * y.narrow(1, self.hidden, self.hidden).sigmoid();
            x += gated;
        }
        let x = x.transpose(1, 2);

        let frames = x.size()[1];
        let dim = self.hidden / Self::HEADS;
        let split = |t: Tensor| t.reshape(&[1, frames, Self::HEADS, dim]).transpose(1, 2);
        let q = split(self.w_q.forward(&x));
        let k = split(self.w_k.forward(&x));
        let v = split(self.w_v.forward(&x));
        // The reference divides by sqrt(model width), not sqrt(head width).
        let scores = q.matmul(&k.transpose(2, 3)) * (1.0 / (self.hidden as f64).sqrt());
        let attended =
            scores
                .softmax(-1)
                .matmul(&v)
                .transpose(1, 2)
                .reshape(&[1, frames, self.hidden]);
        let x = self.attention_out.forward(&attended) + x;
        self.out.forward(&x).mean_dim(&[1], false).unsqueeze(-1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Device;

    fn device() -> Device {
        Device::select("cpu").unwrap()
    }

    #[test]
    fn skewing_moves_each_offset_to_its_position_and_back() {
        let _ = device();
        let l = 3i64;
        // Entry (row i, offset o) holds 10 * i + o, with o = j - i + (l - 1).
        let mut data = Vec::new();
        for i in 0..l {
            for o in 0..2 * l - 1 {
                data.push((10 * i + o) as f32);
            }
        }
        let rel = Tensor::from_f32(&data, &[1, 1, l, 2 * l - 1]);
        let abs = relative_to_absolute(&rel);
        assert_eq!(abs.size(), [1, 1, l, l]);
        let got = abs.to_vec_f32();
        for i in 0..l {
            for j in 0..l {
                let want = (10 * i + (j - i + l - 1)) as f32;
                assert_eq!(got[(i * l + j) as usize], want, "({i}, {j})");
            }
        }
        // Going back fills the offsets that fall outside the sequence with 0.
        let back = absolute_to_relative(&abs).to_vec_f32();
        for i in 0..l {
            for o in 0..2 * l - 1 {
                let j = o + i - (l - 1);
                let want = if (0..l).contains(&j) {
                    data[(i * (2 * l - 1) + o) as usize]
                } else {
                    0.0
                };
                assert_eq!(back[(i * (2 * l - 1) + o) as usize], want, "({i}, {o})");
            }
        }
    }

    #[test]
    fn window_embeddings_cover_short_and_long_sequences() {
        let _ = device();
        let emb = Tensor::from_f32(&(0..9).map(|v| v as f32).collect::<Vec<_>>(), &[1, 9, 1]);
        // Longer than the window: all nine offsets, the rest is padding.
        let (used, pad) = window_embeddings(&emb, 7);
        assert_eq!((used.size(), pad), (vec![1, 9, 1], 2));
        // Shorter: only offsets -1, 0, 1 exist, centered on the table.
        let (used, pad) = window_embeddings(&emb, 2);
        assert_eq!(pad, 0);
        assert_eq!(used.to_vec_f32(), [3.0, 4.0, 5.0]);
    }

    #[test]
    fn linear_interpolation_uses_half_pixel_centers() {
        let _ = device();
        let x = Tensor::from_f32(&[0.0, 10.0, 20.0, 30.0], &[1, 1, 4]);
        // Downsampling 4 -> 2 samples the midpoints 0.5 and 2.5.
        assert_eq!(interpolate_linear(&x, 2).to_vec_f32(), [5.0, 25.0]);
        // Upsampling 4 -> 8 clamps at both ends.
        let up = interpolate_linear(&x, 8).to_vec_f32();
        let want = [0.0, 2.5, 7.5, 12.5, 17.5, 22.5, 27.5, 30.0];
        for (a, b) in up.iter().zip(want) {
            assert!((a - b).abs() < 1e-5, "{up:?}");
        }
        assert_eq!(interpolate_linear(&x, 4).to_vec_f32(), x.to_vec_f32());
    }
}
