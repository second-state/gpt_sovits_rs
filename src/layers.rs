// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! Neural network layers shared by the GPT-SoVITS modules.
//!
//! Every layer is backend-agnostic: it holds [`Tensor`]s and loads them from
//! a [`Weights`] set by the parameter names of the original PyTorch modules.
//! Weight normalization and batch normalization are folded into plain
//! weights at load time, on the host.

use crate::error::Result;
use crate::tensor::{DType, Tensor};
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
    dtype: DType,
}

impl Embedding {
    /// Load `{prefix}.weight`.
    pub fn load(w: &mut Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            weight: w.tensor(&format!("{prefix}.weight"))?,
            dtype: w.dtype,
        })
    }

    /// Rows of the table for integer `ids`, in the model's floating point
    /// type (the table may be kept narrower, see [`Weights::keep_half`]).
    pub fn forward(&self, ids: &Tensor) -> Tensor {
        Tensor::embedding(&self.weight, ids).to_dtype(self.dtype)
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

/// Axis of the channels in the layout a backend's convolutions run in
/// without copies: `[B, C, T]` for libtorch, `[B, T, C]` for MLX.
pub const CHANNEL_AXIS: i64 = if cfg!(feature = "mlx") { 2 } else { 1 };

/// `[B, C, T]` to the backend's convolution layout.
pub fn to_native(x: &Tensor) -> Tensor {
    if cfg!(feature = "mlx") {
        x.transpose(1, 2)
    } else {
        x.shallow_clone()
    }
}

/// The backend's convolution layout back to `[B, C, T]`.
pub fn from_native(x: &Tensor) -> Tensor {
    to_native(x)
}

/// The channel count a convolution is given on this backend. MLX runs a
/// convolution without first unfolding its input into a `K * C` times larger
/// buffer only when the channel counts are small or multiples of 16, so a
/// layer of another width is padded with channels that stay zero.
pub fn conv_width(channels: i64) -> i64 {
    if cfg!(feature = "mlx") && channels > 4 && channels % 16 != 0 {
        (channels / 16 + 1) * 16
    } else {
        channels
    }
}

/// Zero-pad the first two axes of a `[A, B, K]` weight to `[a, b, K]`.
fn pad_weight(weight: HostTensor, a: i64, b: i64) -> HostTensor {
    let (a0, b0, k) = (weight.shape[0], weight.shape[1], weight.shape[2]);
    if (a0, b0) == (a, b) {
        return weight;
    }
    let values = weight.f32();
    let mut data = vec![0f32; (a * b * k) as usize];
    for i in 0..a0 {
        for j in 0..b0 {
            let from = ((i * b0 + j) * k) as usize;
            let to = ((i * b + j) * k) as usize;
            data[to..to + k as usize].copy_from_slice(&values[from..from + k as usize]);
        }
    }
    HostTensor::new(data, &[a, b, k])
}

/// Claim `{prefix}.bias`, if the layer has one, zero-padded to `channels`.
fn padded_bias(w: &mut Weights, prefix: &str, channels: i64) -> Result<Option<Tensor>> {
    let name = format!("{prefix}.bias");
    if !w.contains(&name) {
        return Ok(None);
    }
    let bias = w.host(&name)?;
    let mut data = bias.f32().into_owned();
    data.resize(channels as usize, 0.0);
    Ok(Some(w.upload(&HostTensor::new(data, &[channels]))))
}

/// Reorder the axes of a three-dimensional host tensor.
#[cfg(feature = "mlx")]
fn permute(weight: &HostTensor, order: [usize; 3]) -> HostTensor {
    let from: Vec<usize> = weight.shape.iter().map(|&d| d as usize).collect();
    let to = [from[order[0]], from[order[1]], from[order[2]]];
    let values = weight.f32();
    let mut data = vec![0f32; values.len()];
    let mut index = [0usize; 3];
    for (flat, slot) in data.iter_mut().enumerate() {
        index[order[0]] = flat / (to[1] * to[2]);
        index[order[1]] = flat / to[2] % to[1];
        index[order[2]] = flat % to[2];
        *slot = values[(index[0] * from[1] + index[1]) * from[2] + index[2]];
    }
    HostTensor::new(data, &[to[0] as i64, to[1] as i64, to[2] as i64])
}

/// 1D convolution over `[B, C, T]`.
pub struct Conv1d {
    /// In the backend's layout: `[O, C, K]` for libtorch, `[O, K, C]` for MLX.
    weight: Tensor,
    bias: Option<Tensor>,
    config: ConvConfig,
    out_channels: i64,
    kernel: i64,
}

impl Conv1d {
    /// Load `{prefix}.weight` (plain or weight-normalized) and `{prefix}.bias`.
    pub fn load(w: &mut Weights, prefix: &str, config: ConvConfig) -> Result<Self> {
        Self::load_wide(w, prefix, config, false, false)
    }

    /// [`Conv1d::load`] with the input channels, the output channels or both
    /// widened to [`conv_width`]. The added channels have zero weights and
    /// biases, so a widened layer gives the same values in the original
    /// channels as long as the added input channels are zero.
    pub fn load_wide(
        w: &mut Weights,
        prefix: &str,
        config: ConvConfig,
        widen_in: bool,
        widen_out: bool,
    ) -> Result<Self> {
        let weight = w.weight_host(prefix)?;
        let width = |channels: i64, widen: bool| match widen {
            true => conv_width(channels),
            false => channels,
        };
        let out = width(weight.shape[0], widen_out);
        let per_group = match config.groups {
            1 => width(weight.shape[1], widen_in),
            _ => weight.shape[1],
        };
        let weight = pad_weight(weight, out, per_group);
        let kernel = weight.shape[2];
        #[cfg(feature = "mlx")]
        let weight = permute(&weight, [0, 2, 1]);
        Ok(Self {
            weight: w.upload(&weight),
            bias: padded_bias(w, prefix, out)?,
            config,
            out_channels: out,
            kernel,
        })
    }

    /// Build from tensors already on the compute device, the weight in
    /// PyTorch's `[O, C, K]` layout.
    pub fn from_tensors(weight: Tensor, bias: Option<Tensor>, config: ConvConfig) -> Self {
        let size = weight.size();
        #[cfg(feature = "mlx")]
        let weight = weight.transpose(1, 2).packed();
        Self {
            weight,
            bias,
            config,
            out_channels: size[0],
            kernel: size[2],
        }
    }

    fn convolve(&self, x: &Tensor) -> Tensor {
        x.conv1d_native(
            &self.weight,
            self.config.stride,
            self.config.padding,
            self.config.dilation,
            self.config.groups,
        )
    }

    /// The bias shaped to broadcast over the backend's layout.
    #[cfg(feature = "tch-backend")]
    fn bias_native(bias: &Tensor) -> Tensor {
        bias.view(&[1, -1, 1])
    }

    /// Apply the convolution to `[B, C, T]`.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        from_native(&self.forward_native(&to_native(x)))
    }

    /// Apply the convolution to a tensor in the backend's layout (see
    /// [`to_native`]) and return the result in that layout.
    pub fn forward_native(&self, x: &Tensor) -> Tensor {
        let y = self.convolve(x);
        match &self.bias {
            #[cfg(feature = "tch-backend")]
            Some(bias) => y + Self::bias_native(bias),
            #[cfg(feature = "mlx")]
            Some(bias) => &y + bias,
            None => y,
        }
    }

    /// [`Conv1d::forward_native`] followed by a leaky ReLU.
    pub fn forward_native_leaky_relu(&self, x: &Tensor, slope: f64) -> Tensor {
        #[cfg(feature = "mlx")]
        if let Some(bias) = &self.bias {
            return self.convolve(x).bias_leaky_relu(bias, slope);
        }
        self.forward_native(x).leaky_relu(slope)
    }

    /// [`Conv1d::forward_native`] plus `residual`, a tensor of the output's shape.
    pub fn forward_native_plus(&self, x: &Tensor, residual: &Tensor) -> Tensor {
        #[cfg(feature = "mlx")]
        if let Some(bias) = &self.bias {
            return self.convolve(x).bias_add(bias, residual);
        }
        self.forward_native(x) + residual
    }

    /// Number of output channels.
    pub fn out_channels(&self) -> i64 {
        self.out_channels
    }

    /// Kernel length.
    pub fn kernel_size(&self) -> i64 {
        self.kernel
    }
}

/// 1D transposed convolution over `[B, C, T]`.
pub struct ConvTranspose1d {
    /// libtorch: PyTorch's `[C_in, C_out, K]`. MLX: the weight of the
    /// equivalent plain convolution (see [`ConvTranspose1d::load_wide`]), or
    /// `[C_out, K, C_in]` where there is none.
    weight: Tensor,
    bias: Option<Tensor>,
    stride: i64,
    padding: i64,
    kernel: i64,
    out_channels: i64,
}

impl ConvTranspose1d {
    /// Load `{prefix}.weight` (plain or weight-normalized) and `{prefix}.bias`.
    pub fn load(w: &mut Weights, prefix: &str, stride: i64, padding: i64) -> Result<Self> {
        Self::load_wide(w, prefix, stride, padding, false, false)
    }

    /// [`ConvTranspose1d::load`] with channels widened as in
    /// [`Conv1d::load_wide`].
    ///
    /// MLX computes a transposed convolution by spreading the input out with
    /// zeros and unfolding the result, which is slow and needs a buffer
    /// `K * C` times the output. When the kernel length is a multiple of the
    /// stride `s`, the same result comes from a plain convolution with `K / s`
    /// taps that writes the `s` output samples of every input frame as `s`
    /// groups of channels. On MLX the weight is stored in that form:
    /// `w2[r * O + o, t, c] = w[c, o, r + (K / s - 1 - t) * s]`.
    pub fn load_wide(
        w: &mut Weights,
        prefix: &str,
        stride: i64,
        padding: i64,
        widen_in: bool,
        widen_out: bool,
    ) -> Result<Self> {
        let weight = w.weight_host(prefix)?;
        let width = |channels: i64, widen: bool| match widen {
            true => conv_width(channels),
            false => channels,
        };
        let (inputs, out) = (
            width(weight.shape[0], widen_in),
            width(weight.shape[1], widen_out),
        );
        let weight = pad_weight(weight, inputs, out);
        let kernel = weight.shape[2];
        #[cfg(feature = "mlx")]
        let weight = if kernel % stride == 0 {
            sub_pixel_weight(&weight, stride)
        } else {
            permute(&weight, [1, 2, 0])
        };
        Ok(Self {
            weight: w.upload(&weight),
            bias: padded_bias(w, prefix, out)?,
            stride,
            padding,
            kernel,
            out_channels: out,
        })
    }

    /// Apply the transposed convolution to `[B, C, T]`.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        from_native(&self.forward_native(&to_native(x)))
    }

    /// Apply the transposed convolution in the backend's layout (see
    /// [`to_native`]).
    #[cfg(feature = "tch-backend")]
    pub fn forward_native(&self, x: &Tensor) -> Tensor {
        let _ = (self.kernel, self.out_channels);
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

    /// Apply the transposed convolution in the backend's layout (see
    /// [`to_native`]).
    #[cfg(feature = "mlx")]
    pub fn forward_native(&self, x: &Tensor) -> Tensor {
        let y = if self.kernel % self.stride == 0 {
            let (s, taps) = (self.stride, self.kernel / self.stride);
            // [B, L + taps - 1, s * O]: the s samples of each frame side by
            // side, which in memory is already the upsampled sequence.
            let z = x.conv1d_native(&self.weight, 1, taps - 1, 1, 1);
            let size = z.size();
            let length = (x.size()[1] - 1) * s - 2 * self.padding + self.kernel;
            z.reshape(&[size[0], size[1] * s, self.out_channels])
                .narrow(1, self.padding, length)
        } else {
            x.conv_transpose1d_native(&self.weight, self.stride, self.padding)
        };
        match &self.bias {
            Some(bias) => &y + bias,
            None => y,
        }
    }
}

/// The weight of the plain convolution that equals a transposed convolution
/// of stride `s` whose kernel length is a multiple of `s`: PyTorch's
/// `[C_in, C_out, K]` to MLX's `[s * C_out, K / s, C_in]`.
#[cfg(feature = "mlx")]
fn sub_pixel_weight(weight: &HostTensor, stride: i64) -> HostTensor {
    let (inputs, out, kernel) = (
        weight.shape[0] as usize,
        weight.shape[1] as usize,
        weight.shape[2] as usize,
    );
    let s = stride as usize;
    let taps = kernel / s;
    let values = weight.f32();
    let mut data = vec![0f32; s * out * taps * inputs];
    for phase in 0..s {
        for o in 0..out {
            for tap in 0..taps {
                let k = phase + (taps - 1 - tap) * s;
                let row = ((phase * out + o) * taps + tap) * inputs;
                for c in 0..inputs {
                    data[row + c] = values[(c * out + o) * kernel + k];
                }
            }
        }
    }
    HostTensor::new(data, &[(s * out) as i64, taps as i64, inputs as i64])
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
