// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! The waveform side of SoVITS: the WaveNet stack, the normalizing flow that
//! maps the prior to the decoder's latent, and the HiFi-GAN generator.

use crate::error::{GptSovitsError, Result};
use crate::layers::{from_native, to_native, Conv1d, ConvConfig, ConvTranspose1d};
use crate::tensor::Tensor;
use crate::weights::Weights;

/// Slope of the leaky ReLUs inside the generator.
const LRELU_SLOPE: f64 = 0.1;

/// A non-causal WaveNet: gated dilated convolutions with skip connections,
/// conditioned on a global vector.
pub(crate) struct WaveNet {
    in_layers: Vec<Conv1d>,
    res_skip_layers: Vec<Conv1d>,
    cond_layer: Conv1d,
    hidden: i64,
}

impl WaveNet {
    pub(crate) fn load(w: &mut Weights, prefix: &str, kernel: i64, layers: usize) -> Result<Self> {
        let in_layers = (0..layers)
            .map(|i| {
                Conv1d::load(
                    w,
                    &format!("{prefix}.in_layers.{i}"),
                    ConvConfig::same(kernel, 1),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let res_skip_layers = (0..layers)
            .map(|i| {
                Conv1d::load(
                    w,
                    &format!("{prefix}.res_skip_layers.{i}"),
                    ConvConfig::default(),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let hidden = res_skip_layers[layers - 1].out_channels();
        Ok(Self {
            in_layers,
            res_skip_layers,
            cond_layer: Conv1d::load(w, &format!("{prefix}.cond_layer"), ConvConfig::default())?,
            hidden,
        })
    }

    /// `x`: `[1, hidden, T]`, `g`: `[1, gin, 1]`. `mask` (`[1, 1, T]`) zeroes
    /// frames past the nominal length where the reference does.
    pub(crate) fn forward(&self, x: &Tensor, g: &Tensor, mask: Option<&Tensor>) -> Tensor {
        let masked = |t: Tensor| match mask {
            Some(m) => t * m,
            None => t,
        };
        let h = self.hidden;
        let g = self.cond_layer.forward(g);
        let last = self.in_layers.len() - 1;
        let mut x = x.shallow_clone();
        let mut output: Option<Tensor> = None;
        for (i, (in_layer, res_skip)) in
            self.in_layers.iter().zip(&self.res_skip_layers).enumerate()
        {
            let acts = in_layer.forward(&x) + g.narrow(1, i as i64 * 2 * h, 2 * h);
            let acts = acts.narrow(1, 0, h).tanh() * acts.narrow(1, h, h).sigmoid();
            let res_skip = res_skip.forward(&acts);
            let skip = if i < last {
                x = masked(x + res_skip.narrow(1, 0, h));
                res_skip.narrow(1, h, h)
            } else {
                res_skip
            };
            output = Some(match output {
                Some(sum) => sum + skip,
                None => skip,
            });
        }
        masked(output.expect("WaveNet has at least one layer"))
    }
}

/// One mean-only coupling layer of the flow.
struct Coupling {
    pre: Conv1d,
    enc: WaveNet,
    post: Conv1d,
}

/// The normalizing flow, run in the generative direction.
pub(crate) struct Flow {
    couplings: Vec<Coupling>,
}

impl Flow {
    /// Coupling layers sit at the even indices of `{prefix}.flows`; the odd
    /// ones are channel flips without parameters.
    pub(crate) fn load(w: &mut Weights, prefix: &str, count: usize) -> Result<Self> {
        let couplings = (0..count)
            .map(|i| {
                let p = format!("{prefix}.flows.{}", 2 * i);
                Ok(Coupling {
                    pre: Conv1d::load(w, &format!("{p}.pre"), ConvConfig::default())?,
                    enc: WaveNet::load(w, &format!("{p}.enc"), 5, 4)?,
                    post: Conv1d::load(w, &format!("{p}.post"), ConvConfig::default())?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self { couplings })
    }

    /// Map a sample of the prior, `[1, C, T]`, to the decoder's latent.
    pub(crate) fn reverse(&self, z: &Tensor, g: &Tensor) -> Tensor {
        let half = z.size()[1] / 2;
        let mut x = z.shallow_clone();
        for coupling in self.couplings.iter().rev() {
            x = x.flip(1);
            let x0 = x.narrow(1, 0, half);
            let h = coupling.enc.forward(&coupling.pre.forward(&x0), g, None);
            let x1 = x.narrow(1, half, half) - coupling.post.forward(&h);
            x = Tensor::cat(&[x0, x1], 1);
        }
        x
    }
}

/// Three dilated convolution pairs with residual connections.
struct ResBlock {
    convs1: Vec<Conv1d>,
    convs2: Vec<Conv1d>,
}

impl ResBlock {
    fn load(w: &mut Weights, prefix: &str, kernel: i64, dilations: &[i64]) -> Result<Self> {
        let mut convs1 = Vec::new();
        let mut convs2 = Vec::new();
        for (i, &dilation) in dilations.iter().enumerate() {
            convs1.push(Conv1d::load_wide(
                w,
                &format!("{prefix}.convs1.{i}"),
                ConvConfig::same(kernel, dilation),
                true,
                true,
            )?);
            convs2.push(Conv1d::load_wide(
                w,
                &format!("{prefix}.convs2.{i}"),
                ConvConfig::same(kernel, 1),
                true,
                true,
            )?);
        }
        Ok(Self { convs1, convs2 })
    }

    /// `x` in the backend's convolution layout and `active`, its leaky ReLU,
    /// which every block of a stage starts from.
    fn forward(&self, x: &Tensor, active: &Tensor) -> Tensor {
        let mut x = x.shallow_clone();
        let mut active = active.shallow_clone();
        let last = self.convs1.len() - 1;
        for (i, (c1, c2)) in self.convs1.iter().zip(&self.convs2).enumerate() {
            let y = c1.forward_native_leaky_relu(&active, LRELU_SLOPE);
            x = c2.forward_native_plus(&y, &x);
            if i < last {
                active = x.leaky_relu(LRELU_SLOPE);
            }
        }
        x
    }
}

/// Shape of a [`Generator`].
pub(crate) struct GeneratorConfig<'a> {
    pub upsample_rates: &'a [i64],
    pub upsample_kernel_sizes: &'a [i64],
    pub resblock_kernel_sizes: &'a [i64],
    pub resblock_dilation_sizes: &'a [Vec<i64>],
    /// Whether a global conditioning vector is added after the first layer.
    pub conditioned: bool,
}

/// HiFi-GAN: latent or mel frames in, waveform out.
pub(crate) struct Generator {
    conv_pre: Conv1d,
    cond: Option<Conv1d>,
    ups: Vec<ConvTranspose1d>,
    resblocks: Vec<ResBlock>,
    conv_post: Conv1d,
    kernels: usize,
    hop: i64,
}

impl Generator {
    pub(crate) fn load(w: &mut Weights, prefix: &str, config: &GeneratorConfig) -> Result<Self> {
        let name = |part: &str| {
            if prefix.is_empty() {
                part.to_string()
            } else {
                format!("{prefix}.{part}")
            }
        };
        if config.upsample_rates.len() != config.upsample_kernel_sizes.len()
            || config.resblock_kernel_sizes.len() != config.resblock_dilation_sizes.len()
        {
            return Err(GptSovitsError::Config(
                "generator: upsample and resblock lists differ in length".into(),
            ));
        }
        let mut ups = Vec::new();
        let mut resblocks = Vec::new();
        for (i, (&rate, &kernel)) in config
            .upsample_rates
            .iter()
            .zip(config.upsample_kernel_sizes)
            .enumerate()
        {
            // A stage whose width MLX handles badly runs wider, with the
            // added channels zero from the upsampling layer that feeds it to
            // the layer that reads it.
            ups.push(ConvTranspose1d::load_wide(
                w,
                &name(&format!("ups.{i}")),
                rate,
                (kernel - rate) / 2,
                i > 0,
                true,
            )?);
            for (j, (&k, dilations)) in config
                .resblock_kernel_sizes
                .iter()
                .zip(config.resblock_dilation_sizes)
                .enumerate()
            {
                let index = i * config.resblock_kernel_sizes.len() + j;
                resblocks.push(ResBlock::load(
                    w,
                    &name(&format!("resblocks.{index}")),
                    k,
                    dilations,
                )?);
            }
        }
        Ok(Self {
            conv_pre: Conv1d::load(w, &name("conv_pre"), ConvConfig::padded(3))?,
            cond: if config.conditioned {
                Some(Conv1d::load(w, &name("cond"), ConvConfig::default())?)
            } else {
                None
            },
            ups,
            resblocks,
            conv_post: Conv1d::load_wide(
                w,
                &name("conv_post"),
                ConvConfig::padded(3),
                true,
                false,
            )?,
            kernels: config.resblock_kernel_sizes.len(),
            hop: config.upsample_rates.iter().product(),
        })
    }

    /// Output samples per input frame.
    pub(crate) fn hop(&self) -> i64 {
        self.hop
    }

    /// `x`: `[1, C, T]`. `g`: `[1, gin, 1]` for a conditioned generator.
    /// Returns `[1, 1, T * hop]` in `[-1, 1]`.
    pub(crate) fn forward(&self, x: &Tensor, g: Option<&Tensor>) -> Tensor {
        // Everything between the first and the last layer stays in the
        // backend's convolution layout.
        let mut x = self.conv_pre.forward_native(&to_native(x));
        if let (Some(cond), Some(g)) = (&self.cond, g) {
            x += cond.forward_native(&to_native(g));
        }
        // The last activation uses PyTorch's default slope, not LRELU_SLOPE.
        let last = self.ups.len().saturating_sub(1);
        let mut active = x.leaky_relu(if self.ups.is_empty() {
            0.01
        } else {
            LRELU_SLOPE
        });
        for (i, up) in self.ups.iter().enumerate() {
            x = up.forward_native(&active);
            let start = x.leaky_relu(LRELU_SLOPE);
            let outputs: Vec<Tensor> = self.resblocks[i * self.kernels..(i + 1) * self.kernels]
                .iter()
                .map(|block| {
                    // Each block is computed before the next is recorded.
                    // The arrays grow from stage to stage and MLX holds
                    // every intermediate result of what it has recorded, so
                    // this keeps those of only one block in memory.
                    let y = block.forward(&x, &start);
                    y.eval();
                    y
                })
                .collect();
            let slope = if i < last { LRELU_SLOPE } else { 0.01 };
            active = Tensor::mean_leaky_relu(&outputs, slope);
        }
        from_native(&self.conv_post.forward_native(&active).tanh())
    }
}
