// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! Neural network layers shared by the GPT-SoVITS modules.
//!
//! Every layer is backend-agnostic: it holds [`Tensor`]s and loads them from
//! a [`Weights`] set by the parameter names of the original PyTorch modules.
//! Weight normalization and batch normalization are folded into plain
//! weights at load time, on the host.

use crate::error::Result;
use crate::tensor::Tensor;
use crate::weights::{HostTensor, Weights};

/// Fully connected layer.
pub struct Linear {
    weight: Tensor,
    bias: Option<Tensor>,
}

impl Linear {
    /// Load `{prefix}.weight` and, if present, `{prefix}.bias`.
    pub fn load(w: &mut Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            weight: w.tensor(&format!("{prefix}.weight"))?,
            bias: w.optional(&format!("{prefix}.bias")),
        })
    }

    /// Build from tensors already on the compute device.
    pub fn from_tensors(weight: Tensor, bias: Option<Tensor>) -> Self {
        Self { weight, bias }
    }

    /// `x @ W^T + b` over the last axis.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        x.linear(&self.weight, self.bias.as_ref())
    }

    /// The weight matrix, `[out, in]`.
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    /// The bias, if the layer has one.
    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }
}

/// Token embedding table.
pub struct Embedding {
    weight: Tensor,
}

impl Embedding {
    /// Load `{prefix}.weight`.
    pub fn load(w: &mut Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            weight: w.tensor(&format!("{prefix}.weight"))?,
        })
    }

    /// Rows of the table for integer `ids`.
    pub fn forward(&self, ids: &Tensor) -> Tensor {
        Tensor::embedding(&self.weight, ids)
    }

    /// The table, `[entries, dim]`.
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }
}

/// Layer normalization over the last axis.
pub struct LayerNorm {
    weight: Tensor,
    bias: Tensor,
    eps: f64,
}

impl LayerNorm {
    /// Load `{prefix}.weight` and `{prefix}.bias`.
    pub fn load(w: &mut Weights, prefix: &str, eps: f64) -> Result<Self> {
        Self::load_named(
            w,
            &format!("{prefix}.weight"),
            &format!("{prefix}.bias"),
            eps,
        )
    }

    /// Load from explicit parameter names (VITS calls them `gamma` and `beta`).
    pub fn load_named(w: &mut Weights, weight: &str, bias: &str, eps: f64) -> Result<Self> {
        Ok(Self {
            weight: w.tensor(weight)?,
            bias: w.tensor(bias)?,
            eps,
        })
    }

    /// Normalize the last axis.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let dim = self.weight.size()[0];
        x.layer_norm(&[dim], Some(&self.weight), Some(&self.bias), self.eps)
    }

    /// Normalize the channel axis of a `[B, C, T]` tensor.
    pub fn forward_channels(&self, x: &Tensor) -> Tensor {
        self.forward(&x.transpose(1, 2)).transpose(1, 2)
    }
}

/// Hyperparameters of a 1D convolution.
#[derive(Debug, Clone, Copy)]
pub struct ConvConfig {
    /// Step between kernel positions.
    pub stride: i64,
    /// Zeros added on both sides.
    pub padding: i64,
    /// Spacing between kernel taps.
    pub dilation: i64,
    /// Channel groups.
    pub groups: i64,
}

impl Default for ConvConfig {
    fn default() -> Self {
        Self {
            stride: 1,
            padding: 0,
            dilation: 1,
            groups: 1,
        }
    }
}

impl ConvConfig {
    /// Padding that keeps the length for an odd `kernel` at this dilation.
    pub fn same(kernel: i64, dilation: i64) -> Self {
        Self {
            padding: (kernel * dilation - dilation) / 2,
            dilation,
            ..Self::default()
        }
    }

    /// Stride 1 with explicit padding.
    pub fn padded(padding: i64) -> Self {
        Self {
            padding,
            ..Self::default()
        }
    }
}

/// 1D convolution over `[B, C, T]`.
pub struct Conv1d {
    weight: Tensor,
    bias: Option<Tensor>,
    config: ConvConfig,
}

impl Conv1d {
    /// Load `{prefix}.weight` (plain or weight-normalized) and `{prefix}.bias`.
    pub fn load(w: &mut Weights, prefix: &str, config: ConvConfig) -> Result<Self> {
        Ok(Self {
            weight: w.weight(prefix)?,
            bias: w.optional(&format!("{prefix}.bias")),
            config,
        })
    }

    /// Build from tensors already on the compute device.
    pub fn from_tensors(weight: Tensor, bias: Option<Tensor>, config: ConvConfig) -> Self {
        Self {
            weight,
            bias,
            config,
        }
    }

    /// Apply the convolution.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        x.conv1d(
            &self.weight,
            self.bias.as_ref(),
            &[self.config.stride],
            &[self.config.padding],
            &[self.config.dilation],
            self.config.groups,
        )
    }

    /// Number of output channels.
    pub fn out_channels(&self) -> i64 {
        self.weight.size()[0]
    }

    /// Kernel length.
    pub fn kernel_size(&self) -> i64 {
        self.weight.size()[2]
    }
}

/// 1D transposed convolution over `[B, C, T]`.
pub struct ConvTranspose1d {
    weight: Tensor,
    bias: Option<Tensor>,
    stride: i64,
    padding: i64,
}

impl ConvTranspose1d {
    /// Load `{prefix}.weight` (plain or weight-normalized) and `{prefix}.bias`.
    pub fn load(w: &mut Weights, prefix: &str, stride: i64, padding: i64) -> Result<Self> {
        Ok(Self {
            weight: w.weight(prefix)?,
            bias: w.optional(&format!("{prefix}.bias")),
            stride,
            padding,
        })
    }

    /// Apply the transposed convolution.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        x.conv_transpose1d(
            &self.weight,
            self.bias.as_ref(),
            &[self.stride],
            &[self.padding],
            &[0],
            1,
            &[1],
        )
    }
}

/// 2D convolution over `[B, C, H, W]`.
pub struct Conv2d {
    weight: Tensor,
    bias: Option<Tensor>,
    stride: [i64; 2],
    padding: [i64; 2],
}

impl Conv2d {
    /// Load `{prefix}.weight` and, if present, `{prefix}.bias`.
    pub fn load(
        w: &mut Weights,
        prefix: &str,
        stride: [i64; 2],
        padding: [i64; 2],
    ) -> Result<Self> {
        Ok(Self {
            weight: w.tensor(&format!("{prefix}.weight"))?,
            bias: w.optional(&format!("{prefix}.bias")),
            stride,
            padding,
        })
    }

    /// Load a convolution followed by batch normalization as one convolution.
    pub fn load_with_norm(
        w: &mut Weights,
        conv: &str,
        norm: &str,
        stride: [i64; 2],
        padding: [i64; 2],
    ) -> Result<Self> {
        let weight = w.host(&format!("{conv}.weight"))?;
        let bias = if w.contains(&format!("{conv}.bias")) {
            Some(w.host(&format!("{conv}.bias"))?)
        } else {
            None
        };
        let (scale, shift) = batch_norm_affine(w, norm)?;
        let (weight, bias) = fold_affine(&weight, bias.as_ref(), &scale, &shift);
        Ok(Self {
            weight: w.upload(&weight),
            bias: Some(w.upload(&bias)),
            stride,
            padding,
        })
    }

    /// Apply the convolution.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        x.conv2d(
            &self.weight,
            self.bias.as_ref(),
            self.stride,
            self.padding,
            [1, 1],
            1,
        )
    }
}

/// Batch normalization in inference mode: one scale and shift per channel.
pub struct BatchNorm {
    scale: Tensor,
    shift: Tensor,
}

impl BatchNorm {
    /// Load `{prefix}.{weight,bias,running_mean,running_var}` for inputs with
    /// `trailing` axes after the channel axis (1 for `[B, C, T]`, 2 for
    /// `[B, C, H, W]`, 0 for `[B, C]`).
    pub fn load(w: &mut Weights, prefix: &str, trailing: usize) -> Result<Self> {
        let (scale, shift) = batch_norm_affine(w, prefix)?;
        let mut shape = vec![1, scale.len() as i64];
        shape.extend(std::iter::repeat_n(1, trailing));
        Ok(Self {
            scale: w.upload(&HostTensor::new(scale, &shape)),
            shift: w.upload(&HostTensor::new(shift, &shape)),
        })
    }

    /// Normalize with the stored running statistics.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        x * &self.scale + &self.shift
    }
}

/// The per-channel `(scale, shift)` that an inference-mode batch
/// normalization applies. Claims its four tensors and drops
/// `num_batches_tracked`.
pub fn batch_norm_affine(w: &mut Weights, prefix: &str) -> Result<(Vec<f32>, Vec<f32>)> {
    const EPS: f64 = 1e-5;
    let mean = w.host(&format!("{prefix}.running_mean"))?;
    let var = w.host(&format!("{prefix}.running_var"))?;
    let channels = mean.numel();
    let read = |w: &mut Weights, name: &str, default: f32| -> Vec<f32> {
        match w.host(&format!("{prefix}.{name}")) {
            Ok(t) => t.f32().into_owned(),
            Err(_) => vec![default; channels],
        }
    };
    let gamma = read(w, "weight", 1.0);
    let beta = read(w, "bias", 0.0);
    w.discard(&format!("{prefix}.num_batches_tracked"));
    let (mean, var) = (mean.f32(), var.f32());
    let scale: Vec<f32> = (0..channels)
        .map(|c| (gamma[c] as f64 / (var[c] as f64 + EPS).sqrt()) as f32)
        .collect();
    let shift: Vec<f32> = (0..channels)
        .map(|c| beta[c] - mean[c] * scale[c])
        .collect();
    Ok((scale, shift))
}

/// Fold a per-output-channel affine map into a convolution's weight and bias.
pub fn fold_affine(
    weight: &HostTensor,
    bias: Option<&HostTensor>,
    scale: &[f32],
    shift: &[f32],
) -> (HostTensor, HostTensor) {
    let out = weight.shape[0] as usize;
    let per = weight.numel() / out;
    let values = weight.f32();
    let folded: Vec<f32> = values
        .iter()
        .enumerate()
        .map(|(i, &x)| x * scale[i / per])
        .collect();
    let bias: Vec<f32> = (0..out)
        .map(|c| bias.map_or(0.0, |b| b.f32()[c]) * scale[c] + shift[c])
        .collect();
    (
        HostTensor::new(folded, &weight.shape),
        HostTensor::new(bias, &[out as i64]),
    )
}

/// Snake activation: `x + sin(alpha * x)^2 / alpha`.
pub fn snake_activation(x: &Tensor, alpha: &Tensor) -> Tensor {
    let sin_sq = (x * alpha).sin().pow_scalar(2.0);
    x + (sin_sq / alpha)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{DType, Device};
    use std::collections::HashMap;

    fn weights(entries: &[(&str, Vec<f32>, &[i64])]) -> Weights {
        let device = Device::select("cpu").unwrap();
        let map: HashMap<String, HostTensor> = entries
            .iter()
            .map(|(name, data, shape)| (name.to_string(), HostTensor::new(data.clone(), shape)))
            .collect();
        Weights::new(map, device, DType::Float32, "test")
    }

    fn close(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= tol, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn linear_applies_weight_then_bias() {
        let mut w = weights(&[
            ("fc.weight", vec![1., 2., 3., 4., 5., 6.], &[2, 3]),
            ("fc.bias", vec![0.5, -0.5], &[2]),
        ]);
        let fc = Linear::load(&mut w, "fc").unwrap();
        w.finish().unwrap();
        let x = Tensor::from_f32(&[1., 0., -1.], &[1, 3]);
        assert_eq!(fc.forward(&x).to_vec_f32(), [-1.5, -2.5]);
    }

    #[test]
    fn conv1d_matches_a_hand_computed_result_on_this_backend() {
        // Two output channels, one input channel, kernel 3, padding 1.
        let mut w = weights(&[
            ("c.weight", vec![1., 0., -1., 0.5, 0.5, 0.5], &[2, 1, 3]),
            ("c.bias", vec![0., 1.], &[2]),
        ]);
        let conv = Conv1d::load(&mut w, "c", ConvConfig::padded(1)).unwrap();
        let x = Tensor::from_f32(&[1., 2., 4., 8.], &[1, 1, 4]);
        let y = conv.forward(&x);
        assert_eq!(y.size(), [1, 2, 4]);
        close(
            &y.to_vec_f32(),
            &[-2., -3., -6., 4., 2.5, 4.5, 8., 7.],
            1e-6,
        );
    }

    #[test]
    fn transposed_convolution_upsamples_by_its_stride() {
        // PyTorch layout [C_in, C_out, K]: one input channel, two outputs.
        let mut w = weights(&[("u.weight", vec![1., 2., 10., 20.], &[1, 2, 2])]);
        let up = ConvTranspose1d::load(&mut w, "u", 2, 0).unwrap();
        let x = Tensor::from_f32(&[1., 3.], &[1, 1, 2]);
        let y = up.forward(&x);
        assert_eq!(y.size(), [1, 2, 4]);
        close(&y.to_vec_f32(), &[1., 2., 3., 6., 10., 20., 30., 60.], 1e-6);
    }

    #[test]
    fn conv2d_keeps_the_pytorch_channel_layout() {
        // [C_out=1, C_in=2, 1, 2]: sums channel 0 and twice channel 1 over a width-2 window.
        let mut w = weights(&[("c.weight", vec![1., 1., 2., 2.], &[1, 2, 1, 2])]);
        let conv = Conv2d::load(&mut w, "c", [1, 1], [0, 0]).unwrap();
        let x = Tensor::from_f32(&[1., 2., 3., 10., 20., 30.], &[1, 2, 1, 3]);
        let y = conv.forward(&x);
        assert_eq!(y.size(), [1, 1, 1, 2]);
        close(&y.to_vec_f32(), &[63., 105.], 1e-5);
    }

    #[test]
    fn batch_norm_folds_into_the_preceding_convolution() {
        let entries: &[(&str, Vec<f32>, &[i64])] = &[
            ("c.weight", vec![1., -1., 2., 0.5], &[2, 2, 1, 1]),
            ("n.weight", vec![2., 0.5], &[2]),
            ("n.bias", vec![0.1, -0.2], &[2]),
            ("n.running_mean", vec![1., -1.], &[2]),
            ("n.running_var", vec![4., 0.25], &[2]),
            ("n.num_batches_tracked", vec![7.], &[]),
        ];
        let x = Tensor::from_f32(&[3., 5.], &[1, 2, 1, 1]);
        let mut w = weights(entries);
        let conv = Conv2d::load(&mut w, "c", [1, 1], [0, 0]).unwrap();
        let norm = BatchNorm::load(&mut w, "n", 2).unwrap();
        w.finish().unwrap();
        let separate = norm.forward(&conv.forward(&x)).to_vec_f32();
        let mut w = weights(entries);
        let fused = Conv2d::load_with_norm(&mut w, "c", "n", [1, 1], [0, 0]).unwrap();
        w.finish().unwrap();
        close(&fused.forward(&x).to_vec_f32(), &separate, 1e-5);
        // (3 - 5 - 1) / 2 * 2 + 0.1 and (6 + 2.5 + 1) / 0.5 * 0.5 - 0.2
        close(&separate, &[-2.9, 9.3], 1e-3);
    }

    #[test]
    fn layer_norm_over_channels_matches_the_last_axis_form() {
        let mut w = weights(&[
            ("n.gamma", vec![1., 2.], &[2]),
            ("n.beta", vec![0., 1.], &[2]),
        ]);
        let norm = LayerNorm::load_named(&mut w, "n.gamma", "n.beta", 1e-5).unwrap();
        let x = Tensor::from_f32(&[1., 2., 3., 5.], &[1, 2, 2]);
        // Columns (1, 3) and (2, 5) normalize to (-1, 1), then scale and shift.
        close(
            &norm.forward_channels(&x).to_vec_f32(),
            &[-1., -1., 3., 3.],
            1e-3,
        );
    }

    #[test]
    fn test_snake_activation() {
        Device::select("cpu").unwrap();
        let x = Tensor::from_slice_f32(&[0.0f32, 1.0, 2.0]);
        let alpha = Tensor::from_slice_f32(&[1.0f32, 1.0, 1.0]);
        let result = snake_activation(&x, &alpha);
        close(
            &result.to_vec_f32(),
            &[0., 1. + 1f32.sin().powi(2), 2. + 2f32.sin().powi(2)],
            1e-6,
        );
    }
}
