// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! The speaker verification network of v2Pro (ERes2NetV2).
//!
//! v2Pro and v2ProPlus add a speaker embedding to the style vector of the
//! SoVITS decoder. It comes from a 3D-Speaker ERes2NetV2 model run on Kaldi
//! filterbank features of the reference audio at 16 kHz. GPT-SoVITS does not
//! use the network's final pooled embedding; it takes the last feature map
//! averaged over time (`forward3` upstream), 20480 numbers.
//!
//! The network is a Res2Net: four stages of bottleneck blocks whose middle
//! convolution is split into four chained branches. In the last two stages
//! the branches are merged by attentional feature fusion instead of a sum,
//! and the outputs of stages three and four are fused the same way.
//!
//! Batch normalization is folded into the preceding convolution at load.

use crate::audio::features::{kaldi_fbank, FBANK_BINS};
use crate::error::{GptSovitsError, Result};
use crate::layers::Conv2d;
use crate::tensor::{DType, Device, Tensor};
use crate::weights::Weights;

/// Blocks per stage.
const NUM_BLOCKS: [usize; 4] = [3, 4, 6, 3];
/// Stride of the first block of each stage.
const STRIDES: [i64; 4] = [1, 2, 2, 2];
/// Branches of the split convolution.
const SCALE: usize = 4;
/// The network's ReLU is clipped at this value.
const RELU_MAX: f64 = 20.0;
/// Length of the embedding: 2048 channels by 10 frequency bins.
pub const EMBEDDING_DIM: i64 = 20480;

/// Attentional feature fusion: a learned, per-position blend of two maps.
struct Fusion {
    squeeze: Conv2d,
    expand: Conv2d,
}

impl Fusion {
    fn load(w: &mut Weights, prefix: &str) -> Result<Self> {
        let conv = |w: &mut Weights, conv: usize, norm: usize| {
            Conv2d::load_with_norm(
                w,
                &format!("{prefix}.local_att.{conv}"),
                &format!("{prefix}.local_att.{norm}"),
                [1, 1],
                [0, 0],
            )
        };
        Ok(Self {
            squeeze: conv(w, 0, 1)?,
            expand: conv(w, 3, 4)?,
        })
    }

    fn forward(&self, x: &Tensor, y: &Tensor) -> Tensor {
        let both = Tensor::cat(&[x.shallow_clone(), y.shallow_clone()], 1);
        let attention = self
            .expand
            .forward(&self.squeeze.forward(&both).silu())
            .tanh()
            + 1.0;
        // x * a + y * (2 - a)
        x * &attention + y * (attention * -1.0 + 2.0)
    }
}

/// One Res2Net bottleneck block.
struct Block {
    reduce: Conv2d,
    branches: Vec<Conv2d>,
    /// Present in the stages that fuse branches by attention.
    fusions: Vec<Fusion>,
    expand: Conv2d,
    shortcut: Option<Conv2d>,
}

impl Block {
    fn load(w: &mut Weights, prefix: &str, stride: i64) -> Result<Self> {
        let folded = |w: &mut Weights, conv: &str, norm: &str, stride: i64, padding: i64| {
            Conv2d::load_with_norm(
                w,
                &format!("{prefix}.{conv}"),
                &format!("{prefix}.{norm}"),
                [stride, stride],
                [padding, padding],
            )
        };
        let reduce = folded(w, "conv1", "bn1", stride, 0)?;
        let branches = (0..SCALE)
            .map(|i| folded(w, &format!("convs.{i}"), &format!("bns.{i}"), 1, 1))
            .collect::<Result<Vec<_>>>()?;
        let mut fusions = Vec::new();
        if w.contains(&format!("{prefix}.fuse_models.0.local_att.0.weight")) {
            for i in 0..SCALE - 1 {
                fusions.push(Fusion::load(w, &format!("{prefix}.fuse_models.{i}"))?);
            }
        }
        let expand = folded(w, "conv3", "bn3", 1, 0)?;
        let shortcut = if w.contains(&format!("{prefix}.shortcut.0.weight")) {
            Some(folded(w, "shortcut.0", "shortcut.1", stride, 0)?)
        } else {
            None
        };
        Ok(Self {
            reduce,
            branches,
            fusions,
            expand,
            shortcut,
        })
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        let out = self.reduce.forward(x).clamp(0.0, RELU_MAX);
        let width = out.size()[1] / SCALE as i64;
        let mut outputs: Vec<Tensor> = Vec::with_capacity(SCALE);
        for (i, branch) in self.branches.iter().enumerate() {
            let part = out.narrow(1, i as i64 * width, width);
            // Every branch after the first also sees the previous branch's output.
            let input = match (outputs.last(), self.fusions.get(i.wrapping_sub(1))) {
                (None, _) => part,
                (Some(previous), Some(fusion)) => fusion.forward(previous, &part),
                (Some(previous), None) => previous + part,
            };
            outputs.push(branch.forward(&input).clamp(0.0, RELU_MAX));
        }
        let out = self.expand.forward(&Tensor::cat(&outputs, 1));
        let residual = match &self.shortcut {
            Some(conv) => conv.forward(x),
            None => x.shallow_clone(),
        };
        (out + residual).clamp(0.0, RELU_MAX)
    }
}

/// The ERes2NetV2 speaker network (base width 24, scale 4, expansion 4).
pub struct SpeakerEncoder {
    stem: Conv2d,
    stages: Vec<Vec<Block>>,
    downsample: Conv2d,
    fusion: Fusion,
    device: Device,
    dtype: DType,
}

impl SpeakerEncoder {
    /// Sample rate of the audio [`SpeakerEncoder::embed`] expects.
    pub const SAMPLE_RATE: u32 = 16000;

    /// Build the network from the tensors of
    /// `pretrained_eres2netv2w24s4ep4.ckpt`.
    pub fn load(w: &mut Weights) -> Result<Self> {
        // The classification head is not part of the embedding path.
        w.discard("seg_1.");
        w.discard("seg_bn_1.");
        w.discard("seg_2.");

        let stem = Conv2d::load_with_norm(w, "conv1", "bn1", [1, 1], [1, 1])?;
        let mut stages = Vec::with_capacity(NUM_BLOCKS.len());
        for (stage, (&blocks, &stride)) in NUM_BLOCKS.iter().zip(&STRIDES).enumerate() {
            let blocks = (0..blocks)
                .map(|i| {
                    let stride = if i == 0 { stride } else { 1 };
                    Block::load(w, &format!("layer{}.{i}", stage + 1), stride)
                })
                .collect::<Result<Vec<_>>>()?;
            stages.push(blocks);
        }
        let downsample = Conv2d::load(w, "layer3_ds", [2, 2], [1, 1])?;
        let fusion = Fusion::load(w, "fuse34")?;
        Ok(Self {
            stem,
            stages,
            downsample,
            fusion,
            device: w.device,
            dtype: w.dtype,
        })
    }

    /// The speaker embedding, `[1, 20480]`, for `[frames, 80]` Kaldi
    /// filterbank features.
    pub fn forward(&self, fbank: &Tensor) -> Tensor {
        // [frames, 80] -> [1, 1, 80, frames]
        let x = fbank.transpose(0, 1).unsqueeze(0).unsqueeze(0);
        let mut x = self.stem.forward(&x).relu();
        let mut third = None;
        for (index, stage) in self.stages.iter().enumerate() {
            for block in stage {
                x = block.forward(&x);
            }
            if index == 2 {
                third = Some(x.shallow_clone());
            }
        }
        let third = third.expect("the network has four stages");
        let fused = self.fusion.forward(&x, &self.downsample.forward(&third));
        // [1, 2048, 10, T] -> [1, 20480, T] -> mean over time
        let size = fused.size();
        fused
            .reshape(&[1, size[1] * size[2], size[3]])
            .mean_dim(&[2], false)
    }

    /// The speaker embedding, `[1, 20480]` on this network's device, for
    /// mono audio at 16 kHz in `[-1, 1]`.
    pub fn embed(&self, wav16k: &[f32]) -> Result<Tensor> {
        let fbank = kaldi_fbank(wav16k)?;
        debug_assert_eq!(fbank.bins, FBANK_BINS);
        // Three stride-2 stages need at least 8 frames to leave one.
        if fbank.frames < 8 {
            return Err(GptSovitsError::InvalidInput(format!(
                "reference audio is too short for a speaker embedding ({} samples at 16 kHz)",
                wav16k.len()
            )));
        }
        let fbank = fbank
            .to_tensor()
            .to_device(self.device)
            .to_dtype(self.dtype);
        Ok(self.forward(&fbank))
    }
}
