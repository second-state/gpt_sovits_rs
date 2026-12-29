// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! The flow-matching mel decoder of GPT-SoVITS v4 and V5.
//!
//! A diffusion transformer (DiT, from F5-TTS) predicts the velocity that
//! carries noise to a mel spectrogram. It is conditioned on frame-level
//! features from the SoVITS text encoder and on the mel of the reference
//! audio, which occupies the first frames of every run and is continued by
//! the model. [`Cfm::sample`] integrates the velocity with Euler steps;
//! [`Cfm::synthesize`] cuts a long utterance into chunks the way each model
//! version expects.
//!
//! The three supported versions share the network and differ in sampling:
//!
//! | | steps | guidance | noise scale | step-size embedding |
//! |---|---|---|---|---|
//! | v4 | 32 | none | 1.0 | yes |
//! | v5dev | 32 | 1.3 | 0.875 | no |
//! | v5turbo | 4 | none | 0.875 | no |
//!
//! Everything that does not change between steps is computed once per run:
//! the text embedding, the projection of the conditioning, and the rotary
//! tables. With guidance, the conditional and unconditional passes run as
//! one batch of two.

use crate::config::ModelVersion;
use crate::error::{GptSovitsError, Result};
use crate::inference::Rng;
use crate::layers::{Conv1d, ConvConfig, LayerNorm, Linear};
use crate::tensor::{DType, Device, Tensor};
use crate::weights::{HostTensor, Weights};

const PREFIX: &str = "cfm.estimator";

/// Longest reference prompt, in mel frames.
const REFERENCE_FRAMES: usize = 500;
/// Reference plus target frames in one sampling run.
const TOTAL_CHUNK_FRAMES: usize = 1000;
/// V5: most target frames in one run.
const V5_MAX_TARGET_FRAMES: usize = 640;
/// V5: frames of the previous chunk that replace the end of the reference.
const V5_ROLLING_TAIL_FRAMES: usize = 32;
/// V5: scale of the starting noise.
const V5_TEMPERATURE: f64 = 0.875;
/// Guidance rates at or below this run no unconditional pass.
const CFG_OFF: f64 = 1e-5;
/// The text embedding's position table ends here; later frames reuse the last row.
const TEXT_MAX_POSITIONS: usize = 4096;

fn invalid(message: String) -> GptSovitsError {
    GptSovitsError::InvalidInput(message)
}

/// Sinusoidal embedding of one scalar: `dim / 2` sines, then as many cosines.
///
/// Kept in f32 throughout, as the reference computes it.
fn sinus_embedding(value: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let rate = -((10000f64).ln() / (half as f64 - 1.0)) as f32;
    let scaled = 1000.0 * value;
    let mut out = vec![0f32; half * 2];
    for i in 0..half {
        let angle = scaled * (i as f32 * rate).exp();
        out[i] = angle.sin();
        out[half + i] = angle.cos();
    }
    out
}

/// Rows `0..frames` of the text position table: `dim / 2` cosines, then as
/// many sines, `[frames, dim]`.
fn text_positions(frames: usize, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let rates: Vec<f32> = (0..half)
        .map(|i| 1.0 / 10000f32.powf((2 * i) as f32 / dim as f32))
        .collect();
    let mut out = vec![0f32; frames * dim];
    for frame in 0..frames {
        let position = frame.min(TEXT_MAX_POSITIONS - 1) as f32;
        let row = &mut out[frame * dim..(frame + 1) * dim];
        for (i, rate) in rates.iter().enumerate() {
            let angle = position * rate;
            row[i] = angle.cos();
            row[half + i] = angle.sin();
        }
    }
    out
}

/// The last `n` entries along the time axis of `[1, C, T]` (all of them when
/// there are fewer).
fn tail(x: &Tensor, n: usize) -> Tensor {
    let len = x.size()[2];
    let n = (n as i64).min(len);
    x.narrow(2, len - n, n)
}

/// How many reference frames a run uses and how many target frames it
/// generates, from the frames the reference offers.
fn chunk_plan(version: ModelVersion, reference_frames: usize) -> (usize, usize) {
    let reference = reference_frames.min(REFERENCE_FRAMES);
    let target = TOTAL_CHUNK_FRAMES - reference;
    if version.is_v5() {
        (reference, target.min(V5_MAX_TARGET_FRAMES))
    } else {
        (reference, target)
    }
}

/// The scalar-to-vector embedding used for the time and for the step size.
struct TimestepEmbedding {
    first: Linear,
    second: Linear,
    freq_dim: usize,
}

impl TimestepEmbedding {
    fn load(w: &mut Weights, prefix: &str) -> Result<Self> {
        let first = Linear::load(w, &format!("{prefix}.time_mlp.0"))?;
        let freq_dim = first.weight().size()[1] as usize;
        Ok(Self {
            first,
            second: Linear::load(w, &format!("{prefix}.time_mlp.2"))?,
            freq_dim,
        })
    }

    /// `[1, dim]`.
    fn forward(&self, value: f64, device: Device, dtype: DType) -> Tensor {
        let hidden = Tensor::from_f32(
            &sinus_embedding(value as f32, self.freq_dim),
            &[1, self.freq_dim as i64],
        )
        .to_device(device)
        .to_dtype(dtype);
        self.second.forward(&self.first.forward(&hidden).silu())
    }
}

/// ConvNeXt-V2 block of the text embedding, over `[1, T, C]`.
struct ConvNextBlock {
    dwconv: Conv1d,
    norm: LayerNorm,
    expand: Linear,
    gamma: Tensor,
    beta: Tensor,
    project: Linear,
}

impl ConvNextBlock {
    fn load(w: &mut Weights, prefix: &str) -> Result<Self> {
        let name = format!("{prefix}.dwconv.weight");
        let shape = w
            .shape(&name)
            .ok_or_else(|| GptSovitsError::ModelLoad(format!("no tensor named {name}")))?;
        let (groups, kernel) = (shape[0] / shape[1], shape[2]);
        Ok(Self {
            dwconv: Conv1d::load(
                w,
                &format!("{prefix}.dwconv"),
                ConvConfig {
                    groups,
                    ..ConvConfig::same(kernel, 1)
                },
            )?,
            norm: LayerNorm::load(w, &format!("{prefix}.norm"), 1e-6)?,
            expand: Linear::load(w, &format!("{prefix}.pwconv1"))?,
            gamma: w.tensor(&format!("{prefix}.grn.gamma"))?,
            beta: w.tensor(&format!("{prefix}.grn.beta"))?,
            project: Linear::load(w, &format!("{prefix}.pwconv2"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        let h = self.dwconv.forward(&x.transpose(1, 2)).transpose(1, 2);
        let h = self.expand.forward(&self.norm.forward(&h)).gelu_erf();
        // Global response normalization: each channel's energy over time,
        // relative to the mean energy of all channels.
        let energy = (&h * &h).sum_dim(&[1], true).sqrt();
        let relative = &energy / &(energy.mean_dim(&[-1], true) + 1e-6);
        let h = &self.gamma * &(&h * &relative) + &self.beta + &h;
        x + self.project.forward(&h)
    }
}

/// Rotary position tables for one sequence length.
///
/// The reference builds the rotary embedding for one attention head
/// (`dim_head` channels) but applies it to the query and key before they are
/// split into heads, so only the first `dim_head` channels, which become the
/// first head, are rotated. The models were trained that way.
struct Rope {
    /// `[1, T, rot]`.
    cos: Tensor,
    /// `[1, T, rot]`, with the sign of the pair rotation folded in.
    sin: Tensor,
    /// Swaps the two entries of every pair, `[rot]`.
    swap: Tensor,
    rot: i64,
}

impl Rope {
    fn apply(&self, x: &Tensor) -> Tensor {
        let width = x.size()[2];
        let head = x.narrow(2, 0, self.rot);
        let rotated = &head * &self.cos + head.index_select(2, &self.swap) * &self.sin;
        if width == self.rot {
            rotated
        } else {
            Tensor::cat(&[rotated, x.narrow(2, self.rot, width - self.rot)], 2)
        }
    }
}

/// One DiT block: self-attention and a feed-forward layer, each modulated by
/// the time embedding.
struct DitBlock {
    modulation: Linear,
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Linear,
    ff_in: Linear,
    ff_out: Linear,
}

impl DitBlock {
    fn load(w: &mut Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            modulation: Linear::load(w, &format!("{prefix}.attn_norm.linear"))?,
            to_q: Linear::load(w, &format!("{prefix}.attn.to_q"))?,
            to_k: Linear::load(w, &format!("{prefix}.attn.to_k"))?,
            to_v: Linear::load(w, &format!("{prefix}.attn.to_v"))?,
            to_out: Linear::load(w, &format!("{prefix}.attn.to_out.0"))?,
            ff_in: Linear::load(w, &format!("{prefix}.ff.ff.0.0"))?,
            ff_out: Linear::load(w, &format!("{prefix}.ff.ff.2"))?,
        })
    }

    /// `x`: `[B, T, dim]`, `time`: SiLU of the time embedding, `[1, dim]`.
    fn forward(&self, x: &Tensor, time: &Tensor, rope: &Rope, heads: i64) -> Tensor {
        let size = x.size();
        let (batch, frames, dim) = (size[0], size[1], size[2]);
        let modulation = self.modulation.forward(time);
        let part = |i: i64| modulation.narrow(1, i * dim, dim).view(&[dim]);
        let (shift_attn, scale_attn, gate_attn) = (part(0), part(1), part(2));
        let (shift_ff, scale_ff, gate_ff) = (part(3), part(4), part(5));

        // The norm has no parameters of its own, so the modulation takes
        // their place: norm(x) * (1 + scale) + shift.
        let h = x.layer_norm(&[dim], Some(&(scale_attn + 1.0)), Some(&shift_attn), 1e-6);
        let split = |t: Tensor| t.view(&[batch, frames, heads, dim / heads]).transpose(1, 2);
        let q = split(rope.apply(&self.to_q.forward(&h)));
        let k = split(rope.apply(&self.to_k.forward(&h)));
        let v = split(self.to_v.forward(&h));
        let attention = Tensor::attention(&q, &k, &v, None)
            .transpose(1, 2)
            .reshape(&[batch, frames, dim]);
        let x = x + self.to_out.forward(&attention) * &gate_attn;

        let h = x.layer_norm(&[dim], Some(&(scale_ff + 1.0)), Some(&shift_ff), 1e-6);
        let ff = self
            .ff_out
            .forward(&self.ff_in.forward(&h).gelu_tanh_fused());
        &x + ff * &gate_ff
    }
}

/// The flow-matching mel decoder: DiT velocity estimator and Euler sampler.
pub struct Cfm {
    version: ModelVersion,
    time_embed: TimestepEmbedding,
    step_embed: Option<TimestepEmbedding>,
    text_blocks: Vec<ConvNextBlock>,
    proj_x: Linear,
    proj_cond: Linear,
    proj_text: Linear,
    conv_pos: [Conv1d; 2],
    inv_freq: Vec<f32>,
    blocks: Vec<DitBlock>,
    norm_out: Linear,
    proj_out: Linear,
    heads: i64,
    mel: i64,
    text: i64,
    device: Device,
    dtype: DType,
}

impl Cfm {
    /// Build the decoder from a SoVITS v4/V5 checkpoint. Claims every
    /// `cfm.estimator.*` tensor; one left over is an error.
    ///
    /// Sizes come from the tensors, so a model of another width or depth
    /// loads as long as it has the same structure.
    pub fn load(w: &mut Weights, version: ModelVersion) -> Result<Self> {
        if version.is_vits() {
            return Err(GptSovitsError::Unsupported(format!(
                "{version} has no flow-matching decoder"
            )));
        }
        let name = |suffix: &str| format!("{PREFIX}.{suffix}");
        let has_step_embed = w.contains(&name("d_embed.time_mlp.0.weight"));
        if has_step_embed != (version == ModelVersion::V4) {
            return Err(GptSovitsError::ModelLoad(format!(
                "checkpoint {} a step-size embedding, which does not fit {version}",
                if has_step_embed { "has" } else { "lacks" }
            )));
        }

        let proj_out = Linear::load(w, &name("proj_out"))?;
        let (mel, dim) = (proj_out.weight().size()[0], proj_out.weight().size()[1]);

        // The input projection reads [noisy mel, reference mel, text]. Split
        // by input so the last two, which are fixed during a run, are
        // projected once.
        let proj = w.host(&name("input_embed.proj.weight"))?;
        let bias = w.tensor(&name("input_embed.proj.bias"))?;
        let width = proj.shape[1];
        let text = width - 2 * mel;
        if proj.shape[0] != dim || text <= 0 {
            return Err(GptSovitsError::ModelLoad(format!(
                "input projection is {:?}, expected [{dim}, 2 * {mel} + text]",
                proj.shape
            )));
        }
        let values = proj.f32();
        let columns = |start: i64, len: i64| {
            let mut out = Vec::with_capacity((dim * len) as usize);
            for row in 0..dim {
                let begin = (row * width + start) as usize;
                out.extend_from_slice(&values[begin..begin + len as usize]);
            }
            w.upload(&HostTensor::new(out, &[dim, len]))
        };
        let proj_x = Linear::from_tensors(columns(0, mel), None);
        let proj_cond = Linear::from_tensors(columns(mel, mel), None);
        let proj_text = Linear::from_tensors(columns(2 * mel, text), Some(bias));

        let conv_pos = |w: &mut Weights, index: usize| -> Result<Conv1d> {
            let prefix = name(&format!("input_embed.conv_pos_embed.conv1d.{index}"));
            let shape = w.shape(&format!("{prefix}.weight")).ok_or_else(|| {
                GptSovitsError::ModelLoad(format!("no tensor named {prefix}.weight"))
            })?;
            let config = ConvConfig {
                groups: shape[0] / shape[1],
                ..ConvConfig::same(shape[2], 1)
            };
            Conv1d::load(w, &prefix, config)
        };
        let conv_pos = [conv_pos(w, 0)?, conv_pos(w, 2)?];

        let inv_freq = w.host(&name("rotary_embed.inv_freq"))?.f32().into_owned();
        let dim_head = 2 * inv_freq.len() as i64;
        if dim_head == 0 || dim % dim_head != 0 {
            return Err(GptSovitsError::ModelLoad(format!(
                "rotary table for {dim_head} channels does not divide the model width {dim}"
            )));
        }

        let mut text_blocks = Vec::new();
        while w.contains(&name(&format!(
            "text_embed.text_blocks.{}.dwconv.weight",
            text_blocks.len()
        ))) {
            let prefix = name(&format!("text_embed.text_blocks.{}", text_blocks.len()));
            text_blocks.push(ConvNextBlock::load(w, &prefix)?);
        }
        let mut blocks = Vec::new();
        while w.contains(&name(&format!(
            "transformer_blocks.{}.attn.to_q.weight",
            blocks.len()
        ))) {
            let prefix = name(&format!("transformer_blocks.{}", blocks.len()));
            blocks.push(DitBlock::load(w, &prefix)?);
        }
        if blocks.is_empty() {
            return Err(GptSovitsError::ModelLoad(
                "checkpoint has no cfm.estimator.transformer_blocks".into(),
            ));
        }

        let model = Self {
            version,
            time_embed: TimestepEmbedding::load(w, &name("time_embed"))?,
            step_embed: if has_step_embed {
                Some(TimestepEmbedding::load(w, &name("d_embed"))?)
            } else {
                None
            },
            text_blocks,
            proj_x,
            proj_cond,
            proj_text,
            conv_pos,
            inv_freq,
            blocks,
            norm_out: Linear::load(w, &name("norm_out.linear"))?,
            proj_out,
            heads: dim / dim_head,
            mel,
            text,
            device: w.device,
            dtype: w.dtype,
        };
        let mut unclaimed: Vec<&str> = w
            .names()
            .filter(|n| n.starts_with(&format!("{PREFIX}.")))
            .collect();
        if !unclaimed.is_empty() {
            unclaimed.sort_unstable();
            return Err(GptSovitsError::ModelLoad(format!(
                "{} cfm.estimator tensors were not used, starting with {}",
                unclaimed.len(),
                unclaimed[0]
            )));
        }
        Ok(model)
    }

    /// The model version this decoder samples for.
    pub fn version(&self) -> ModelVersion {
        self.version
    }

    /// Mel bins the decoder produces (100).
    pub fn mel_channels(&self) -> i64 {
        self.mel
    }

    /// Channels of the conditioning features (512).
    pub fn feature_channels(&self) -> i64 {
        self.text
    }

    /// Number of transformer blocks (22).
    pub fn depth(&self) -> usize {
        self.blocks.len()
    }

    /// Scale applied to the starting noise.
    pub fn temperature(&self) -> f64 {
        if self.version.is_v5() {
            V5_TEMPERATURE
        } else {
            1.0
        }
    }

    fn on_device(&self, x: &Tensor) -> Tensor {
        x.to_device(self.device).to_dtype(self.dtype)
    }

    /// Check a `[1, channels, T]` input and return `T`.
    fn frames(&self, what: &str, x: &Tensor, channels: i64) -> Result<usize> {
        let size = x.size();
        if size.len() != 3 || size[0] != 1 || size[1] != channels {
            return Err(invalid(format!(
                "{what} is {size:?}, expected [1, {channels}, frames]"
            )));
        }
        Ok(size[2] as usize)
    }

    fn rope(&self, frames: usize) -> Rope {
        let rot = 2 * self.inv_freq.len();
        let mut cos = vec![0f32; frames * rot];
        let mut sin = vec![0f32; frames * rot];
        for frame in 0..frames {
            for (i, rate) in self.inv_freq.iter().enumerate() {
                let angle = frame as f32 * rate;
                let at = frame * rot + 2 * i;
                cos[at] = angle.cos();
                cos[at + 1] = angle.cos();
                // (a, b) -> (a cos - b sin, b cos + a sin)
                sin[at] = -angle.sin();
                sin[at + 1] = angle.sin();
            }
        }
        let swap: Vec<i64> = (0..rot as i64).map(|i| i ^ 1).collect();
        let shape = [1, frames as i64, rot as i64];
        Rope {
            cos: self.on_device(&Tensor::from_f32(&cos, &shape)),
            sin: self.on_device(&Tensor::from_f32(&sin, &shape)),
            swap: Tensor::from_i64(&swap, &[rot as i64]).to_device(self.device),
            rot: rot as i64,
        }
    }

    /// The text embedding of `[1, T, text]` features, or of no text at all.
    fn text_embed(&self, features: Option<&Tensor>, frames: usize) -> Tensor {
        let positions = self.on_device(&Tensor::from_f32(
            &text_positions(frames, self.text as usize),
            &[1, frames as i64, self.text],
        ));
        let mut x = match features {
            Some(features) => features + positions,
            None => positions,
        };
        for block in &self.text_blocks {
            x = block.forward(&x);
        }
        x
    }

    /// What one sampling run conditions on, projected to the model width:
    /// `[1, T, dim]`, or `[2, T, dim]` with the unconditional row second
    /// when the run is guided. The unconditional row has no reference mel
    /// and, if `drop_text`, no text either.
    ///
    /// `features`: `[1, T, text]`, `reference`: `[1, T, mel]` (zero past the prompt).
    fn condition(
        &self,
        features: &Tensor,
        reference: &Tensor,
        frames: usize,
        guided: bool,
        drop_text: bool,
    ) -> Tensor {
        let text = self
            .proj_text
            .forward(&self.text_embed(Some(features), frames));
        let positive = &text + self.proj_cond.forward(reference);
        if !guided {
            return positive;
        }
        let negative = if drop_text {
            self.proj_text.forward(&self.text_embed(None, frames))
        } else {
            text
        };
        Tensor::cat(&[positive, negative], 0)
    }

    /// The time embedding for one step, after its SiLU, `[1, dim]`.
    fn time(&self, t: f64, step: Option<&Tensor>) -> Tensor {
        let embedding = self.time_embed.forward(t, self.device, self.dtype);
        match step {
            Some(step) => (embedding + step).silu(),
            None => embedding.silu(),
        }
    }

    /// Velocity for `x` (`[B, T, mel]`) given its projected conditioning
    /// (`[B, T, dim]`), `[B, T, mel]`.
    fn velocity(&self, x: &Tensor, condition: &Tensor, time: &Tensor, rope: &Rope) -> Tensor {
        let h = self.proj_x.forward(x) + condition;
        let mut position = h.transpose(1, 2);
        for conv in &self.conv_pos {
            position = conv.forward(&position).mish();
        }
        let mut h = position.transpose(1, 2) + h;
        for block in &self.blocks {
            h = block.forward(&h, time, rope, self.heads);
        }
        let dim = h.size()[2];
        let modulation = self.norm_out.forward(time);
        let scale = modulation.narrow(1, 0, dim).view(&[dim]);
        let shift = modulation.narrow(1, dim, dim).view(&[dim]);
        let h = h.layer_norm(&[dim], Some(&(scale + 1.0)), Some(&shift), 1e-6);
        self.proj_out.forward(&h)
    }

    /// One call of the velocity estimator, as the reference's `DiT.forward`
    /// makes it. Meant for checking the network against the original;
    /// [`Cfm::sample`] is the way to generate.
    ///
    /// `x` and `cond` are `[1, mel, T]`, `mu` is `[1, text, T]`, `t` is the
    /// flow time in `[0, 1]`. `step` is the step size and is required by v4
    /// only. `drop_audio_cond` and `drop_text` select the unconditional pass.
    /// Returns the velocity, `[1, T, mel]`, and the text embedding,
    /// `[1, T, text]`.
    #[allow(clippy::too_many_arguments)]
    pub fn estimate(
        &self,
        x: &Tensor,
        cond: &Tensor,
        mu: &Tensor,
        t: f64,
        step: Option<f64>,
        drop_audio_cond: bool,
        drop_text: bool,
    ) -> Result<(Tensor, Tensor)> {
        let _guard = Tensor::no_grad_guard();
        let frames = self.frames("x", x, self.mel)?;
        if self.frames("cond", cond, self.mel)? != frames
            || self.frames("mu", mu, self.text)? != frames
        {
            return Err(invalid(
                "x, cond and mu must have the same number of frames".into(),
            ));
        }
        let step = self.step_tensor(step)?;
        let features = self.on_device(mu).transpose(1, 2);
        let reference = self.on_device(cond).transpose(1, 2);
        let x = self.on_device(x).transpose(1, 2);
        let rope = self.rope(frames);
        let time = self.time(t, step.as_ref());
        let text_embed = self.text_embed((!drop_text).then_some(&features), frames);
        let mut condition = self.proj_text.forward(&text_embed);
        if !drop_audio_cond {
            condition += self.proj_cond.forward(&reference);
        }
        Ok((self.velocity(&x, &condition, &time, &rope), text_embed))
    }

    fn step_tensor(&self, step: Option<f64>) -> Result<Option<Tensor>> {
        match (&self.step_embed, step) {
            (Some(embed), Some(step)) => Ok(Some(embed.forward(step, self.device, self.dtype))),
            (Some(_), None) => Err(invalid(format!(
                "{} needs the step size for its step embedding",
                self.version
            ))),
            (None, _) => Ok(None),
        }
    }

    /// One sampling run.
    ///
    /// `mu` is `[1, 512, T]`: the features of the reference followed by the
    /// features of the target. `prompt` is the normalized reference mel,
    /// `[1, 100, P]` with `P < T`. `noise` holds `100 * T` standard normal
    /// values in `[1, 100, T]` row-major order; the version's noise scale is
    /// applied here. `cfg_rate` at or below zero disables guidance.
    ///
    /// Returns the generated part, `[1, 100, T - P]`.
    pub fn sample(
        &self,
        mu: &Tensor,
        prompt: &Tensor,
        steps: usize,
        cfg_rate: f64,
        noise: &[f32],
    ) -> Result<Tensor> {
        let _guard = Tensor::no_grad_guard();
        let frames = self.frames("mu", mu, self.text)?;
        let prompt_frames = self.frames("prompt", prompt, self.mel)?;
        if prompt_frames >= frames {
            return Err(invalid(format!(
                "the prompt has {prompt_frames} frames and leaves nothing to generate in {frames}"
            )));
        }
        if steps == 0 {
            return Err(invalid("sampling needs at least one step".into()));
        }
        if noise.len() != self.mel as usize * frames {
            return Err(invalid(format!(
                "{} noise values for {} mel bins x {frames} frames",
                noise.len(),
                self.mel
            )));
        }
        let (t_len, p_len) = (frames as i64, prompt_frames as i64);
        let guided = cfg_rate > CFG_OFF;

        // The run works on [B, T, mel]. Prompt frames of the state stay zero:
        // the model reads the prompt from the conditioning instead.
        let features = self.on_device(mu).transpose(1, 2);
        let reference = Tensor::cat(
            &[
                self.on_device(prompt).transpose(1, 2),
                Tensor::zeros(&[1, t_len - p_len, self.mel], self.dtype, self.device),
            ],
            1,
        );
        let keep: Vec<f32> = (0..frames)
            .map(|i| if i < prompt_frames { 0.0 } else { 1.0 })
            .collect();
        let keep = self.on_device(&Tensor::from_f32(&keep, &[1, t_len, 1]));
        let noise = self.on_device(&Tensor::from_f32(noise, &[1, self.mel, t_len]));
        let mut x = noise.transpose(1, 2) * self.temperature() * &keep;

        // v4 was trained to drop the text in the unconditional pass, V5 to keep it.
        let drop_text = !self.version.is_v5();
        let condition = self.condition(&features, &reference, frames, guided, drop_text);
        let rope = self.rope(frames);
        Tensor::start(&[&condition, &x]);

        let d = 1.0 / steps as f64;
        let step = self.step_tensor(Some(d))?;
        // v4 takes the running sum of the step size as its time; V5 takes
        // step * size. They differ in the last bits, as in the reference.
        let mut running = 0.0;
        for index in 0..steps {
            let t = if self.step_embed.is_some() {
                running
            } else {
                index as f64 * d
            };
            let time = self.time(t, step.as_ref());
            let velocity = if guided {
                let both = self.velocity(
                    &Tensor::cat(&[x.clone(), x.clone()], 0),
                    &condition,
                    &time,
                    &rope,
                );
                let positive = both.narrow(0, 0, 1);
                let negative = both.narrow(0, 1, 1);
                &positive + (&positive - negative) * cfg_rate
            } else {
                self.velocity(&x, &condition, &time, &rope)
            };
            x = (x + velocity * d) * &keep;
            running += d;
            // MLX only builds a graph until asked; run each step now so the
            // graph stays one step deep.
            Tensor::start(&[&x]);
        }
        Ok(x.narrow(1, p_len, t_len - p_len).transpose(1, 2))
    }

    /// Generate the mel for a whole utterance, drawing noise from `rng`.
    ///
    /// `fea_ref` and `fea_todo` are the encoder features of the reference
    /// and of the text to speak, `[1, 512, T]`. `mel_ref` is the normalized
    /// mel of the reference audio, `[1, 100, T]`. `steps` and `cfg_rate`
    /// default to the version's values
    /// ([`ModelVersion::default_steps`], [`ModelVersion::default_cfg_rate`]).
    ///
    /// Returns the normalized mel, `[1, 100, fea_todo frames]`.
    pub fn synthesize(
        &self,
        fea_ref: &Tensor,
        fea_todo: &Tensor,
        mel_ref: &Tensor,
        steps: Option<usize>,
        cfg_rate: Option<f64>,
        rng: &mut Rng,
    ) -> Result<Tensor> {
        let mel = self.mel as usize;
        self.synthesize_with(fea_ref, fea_todo, mel_ref, steps, cfg_rate, &mut |frames| {
            rng.normal(mel * frames)
        })
    }

    /// [`Cfm::synthesize`] with the caller supplying the noise.
    ///
    /// `noise` is called once per chunk with the number of frames `T` of
    /// that sampling run (prompt plus target) and returns `100 * T` standard
    /// normal values in `[1, 100, T]` row-major order.
    ///
    /// The utterance is cut as the reference does it. The prompt is the last
    /// 500 frames of the reference. V5 generates up to 640 frames per run
    /// and, from the second run on, replaces the last 32 prompt frames with
    /// the end of the previous chunk. v4 fills the run up to 1000 frames
    /// and continues from the end of the previous chunk alone.
    pub fn synthesize_with(
        &self,
        fea_ref: &Tensor,
        fea_todo: &Tensor,
        mel_ref: &Tensor,
        steps: Option<usize>,
        cfg_rate: Option<f64>,
        noise: &mut dyn FnMut(usize) -> Vec<f32>,
    ) -> Result<Tensor> {
        let steps = steps
            .or(self.version.default_steps())
            .ok_or_else(|| invalid("no step count given".into()))?;
        let cfg_rate = cfg_rate.unwrap_or(self.version.default_cfg_rate());
        let offered = self
            .frames("mel_ref", mel_ref, self.mel)?
            .min(self.frames("fea_ref", fea_ref, self.text)?);
        let target_frames = self.frames("fea_todo", fea_todo, self.text)?;
        if offered == 0 {
            return Err(invalid("the reference audio is empty".into()));
        }
        if target_frames == 0 {
            return Err(invalid("there are no frames to synthesize".into()));
        }
        let (reference, chunk) = chunk_plan(self.version, offered);
        // Align the two reference streams, then keep their end.
        let original_mel = tail(&mel_ref.narrow(2, 0, offered as i64), reference);
        let original_fea = tail(&fea_ref.narrow(2, 0, offered as i64), reference);

        let mut prompt = original_mel.clone();
        let mut features = original_fea.clone();
        let mut parts = Vec::new();
        for start in (0..target_frames).step_by(chunk) {
            let len = chunk.min(target_frames - start);
            let target = fea_todo.narrow(2, start as i64, len as i64);
            let mu = Tensor::cat(&[features.clone(), target.clone()], 2);
            let generated = self.sample(
                &mu,
                &prompt,
                steps,
                cfg_rate,
                &noise(prompt.size()[2] as usize + len),
            )?;
            if self.version.is_v5() {
                let tail_frames = V5_ROLLING_TAIL_FRAMES.min(reference).min(len);
                let prefix = (reference - tail_frames) as i64;
                prompt = Tensor::cat(
                    &[
                        original_mel.narrow(2, 0, prefix),
                        tail(&generated, tail_frames),
                    ],
                    2,
                );
                features = Tensor::cat(
                    &[
                        original_fea.narrow(2, 0, prefix),
                        tail(&target, tail_frames),
                    ],
                    2,
                );
            } else {
                prompt = tail(&generated, reference);
                features = tail(&target, reference);
            }
            parts.push(generated);
        }
        Ok(Tensor::cat(&parts, 2))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn sinus_embedding_matches_the_closed_form() {
        let e = sinus_embedding(0.25, 256);
        assert_eq!(e.len(), 256);
        // Rate 0 is 1, so the first entries are sin(250) and cos(250).
        assert!((e[0] - 250f32.sin()).abs() < 1e-6);
        assert!((e[128] - 250f32.cos()).abs() < 1e-6);
        // The last rate is 1 / 10000.
        assert!((e[127] - 0.025f32.sin()).abs() < 1e-6);
        assert!((e[255] - 0.025f32.cos()).abs() < 1e-6);
        // Time zero embeds as zeros and ones.
        let zero = sinus_embedding(0.0, 8);
        assert_eq!(zero, [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn text_positions_put_cosines_first_and_stop_at_the_table_end() {
        let table = text_positions(3, 8);
        assert_eq!(&table[..8], &[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        // Row 2: rates 1, 0.1, 0.01, 0.001.
        assert!((table[16] - 2f32.cos()).abs() < 1e-6);
        assert!((table[17] - 0.2f32.cos()).abs() < 1e-6);
        assert!((table[20] - 2f32.sin()).abs() < 1e-6);
        assert!((table[23] - 0.002f32.sin()).abs() < 1e-6);
        let long = text_positions(TEXT_MAX_POSITIONS + 2, 4);
        let last = &long[(TEXT_MAX_POSITIONS - 1) * 4..TEXT_MAX_POSITIONS * 4];
        assert_eq!(last, &long[(TEXT_MAX_POSITIONS + 1) * 4..]);
        assert_ne!(
            last,
            &long[(TEXT_MAX_POSITIONS - 2) * 4..(TEXT_MAX_POSITIONS - 1) * 4]
        );
    }

    #[test]
    fn chunk_plan_follows_each_version() {
        // A long reference is cut to 500 frames; the run then holds 500 more.
        assert_eq!(chunk_plan(ModelVersion::V5Dev, 847), (500, 500));
        assert_eq!(chunk_plan(ModelVersion::V4, 847), (500, 500));
        // A short reference leaves room, which only v4 uses in full.
        assert_eq!(chunk_plan(ModelVersion::V5Turbo, 200), (200, 640));
        assert_eq!(chunk_plan(ModelVersion::V4, 200), (200, 800));
        assert_eq!(chunk_plan(ModelVersion::V5Turbo, 360), (360, 640));
        assert_eq!(chunk_plan(ModelVersion::V5Turbo, 361), (361, 639));
    }

    /// A random model small enough to run in a unit test: width 16 in two
    /// heads, two blocks, four mel bins, six feature channels.
    fn tiny(version: ModelVersion) -> Cfm {
        #[cfg(feature = "mlx")]
        crate::backend::mlx::stream::init_mlx(false);
        let (dim, mel, text) = (16i64, 4i64, 6i64);
        let mut rng = Rng::new(11);
        let mut tensors = HashMap::new();
        let mut add = |name: &str, shape: &[i64]| {
            let n: i64 = shape.iter().product();
            let data: Vec<f32> = rng.normal(n as usize).iter().map(|v| v * 0.2).collect();
            tensors.insert(format!("{PREFIX}.{name}"), HostTensor::new(data, shape));
        };
        let mut embeds = vec!["time_embed"];
        if version == ModelVersion::V4 {
            embeds.push("d_embed");
        }
        for embed in embeds {
            add(&format!("{embed}.time_mlp.0.weight"), &[dim, 8]);
            add(&format!("{embed}.time_mlp.0.bias"), &[dim]);
            add(&format!("{embed}.time_mlp.2.weight"), &[dim, dim]);
            add(&format!("{embed}.time_mlp.2.bias"), &[dim]);
        }
        let block = "text_embed.text_blocks.0";
        add(&format!("{block}.dwconv.weight"), &[text, 1, 7]);
        add(&format!("{block}.dwconv.bias"), &[text]);
        add(&format!("{block}.norm.weight"), &[text]);
        add(&format!("{block}.norm.bias"), &[text]);
        add(&format!("{block}.pwconv1.weight"), &[2 * text, text]);
        add(&format!("{block}.pwconv1.bias"), &[2 * text]);
        add(&format!("{block}.grn.gamma"), &[1, 1, 2 * text]);
        add(&format!("{block}.grn.beta"), &[1, 1, 2 * text]);
        add(&format!("{block}.pwconv2.weight"), &[text, 2 * text]);
        add(&format!("{block}.pwconv2.bias"), &[text]);
        add("input_embed.proj.weight", &[dim, 2 * mel + text]);
        add("input_embed.proj.bias", &[dim]);
        for index in [0, 2] {
            let conv = format!("input_embed.conv_pos_embed.conv1d.{index}");
            add(&format!("{conv}.weight"), &[dim, dim / 4, 5]);
            add(&format!("{conv}.bias"), &[dim]);
        }
        for index in 0..2 {
            let block = format!("transformer_blocks.{index}");
            add(&format!("{block}.attn_norm.linear.weight"), &[6 * dim, dim]);
            add(&format!("{block}.attn_norm.linear.bias"), &[6 * dim]);
            for layer in ["to_q", "to_k", "to_v", "to_out.0"] {
                add(&format!("{block}.attn.{layer}.weight"), &[dim, dim]);
                add(&format!("{block}.attn.{layer}.bias"), &[dim]);
            }
            add(&format!("{block}.ff.ff.0.0.weight"), &[2 * dim, dim]);
            add(&format!("{block}.ff.ff.0.0.bias"), &[2 * dim]);
            add(&format!("{block}.ff.ff.2.weight"), &[dim, 2 * dim]);
            add(&format!("{block}.ff.ff.2.bias"), &[dim]);
        }
        add("norm_out.linear.weight", &[2 * dim, dim]);
        add("norm_out.linear.bias", &[2 * dim]);
        add("proj_out.weight", &[mel, dim]);
        add("proj_out.bias", &[mel]);
        tensors.insert(
            format!("{PREFIX}.rotary_embed.inv_freq"),
            HostTensor::new(vec![1.0, 0.1, 0.01, 0.001], &[4]),
        );
        let mut w = Weights::new(tensors, Device::Cpu, DType::Float32, "tiny");
        let model = Cfm::load(&mut w, version).unwrap();
        w.finish().unwrap();
        model
    }

    fn random(seed: u64, shape: &[i64]) -> Tensor {
        let n: i64 = shape.iter().product();
        Tensor::from_f32(&Rng::new(seed).normal(n as usize), shape)
    }

    fn close(a: &Tensor, b: &Tensor, tolerance: f32) {
        assert_eq!(a.size(), b.size());
        for (x, y) in a.to_vec_f32().iter().zip(b.to_vec_f32()) {
            assert!((x - y).abs() <= tolerance, "{x} vs {y}");
        }
    }

    #[test]
    fn load_reads_sizes_from_the_tensors_and_rejects_a_wrong_version() {
        let model = tiny(ModelVersion::V5Turbo);
        assert_eq!((model.mel_channels(), model.feature_channels()), (4, 6));
        assert_eq!((model.depth(), model.heads), (2, 2));
        assert_eq!(model.temperature(), 0.875);
        assert_eq!(tiny(ModelVersion::V4).temperature(), 1.0);

        // A v4 checkpoint has the step embedding, a V5 one must not.
        let mut tensors = HashMap::new();
        tensors.insert(
            format!("{PREFIX}.d_embed.time_mlp.0.weight"),
            HostTensor::new(vec![0.0; 4], &[2, 2]),
        );
        let mut w = Weights::new(tensors, Device::Cpu, DType::Float32, "bad");
        assert!(Cfm::load(&mut w, ModelVersion::V5Dev).is_err());
        assert!(Cfm::load(&mut w, ModelVersion::V2Pro).is_err());
    }

    #[test]
    fn rotation_turns_each_pair_of_the_first_head_and_leaves_the_rest() {
        let model = tiny(ModelVersion::V5Turbo);
        let rope = model.rope(3);
        let x = random(5, &[1, 3, 16]);
        let got = rope.apply(&x).to_vec_f32();
        let x = x.to_vec_f32();
        for frame in 0..3 {
            for (pair, rate) in [1.0f32, 0.1, 0.01, 0.001].iter().enumerate() {
                let (a, b) = (x[frame * 16 + 2 * pair], x[frame * 16 + 2 * pair + 1]);
                let (sin, cos) = (frame as f32 * rate).sin_cos();
                assert!((got[frame * 16 + 2 * pair] - (a * cos - b * sin)).abs() < 1e-6);
                assert!((got[frame * 16 + 2 * pair + 1] - (b * cos + a * sin)).abs() < 1e-6);
            }
            assert_eq!(
                &got[frame * 16 + 8..(frame + 1) * 16],
                &x[frame * 16 + 8..(frame + 1) * 16]
            );
        }
    }

    #[test]
    fn one_guided_step_equals_two_separate_estimator_calls() {
        for version in [ModelVersion::V5Dev, ModelVersion::V4] {
            let model = tiny(version);
            let (frames, prompt_frames) = (9usize, 3usize);
            let mu = random(1, &[1, 6, frames as i64]);
            let prompt = random(2, &[1, 4, prompt_frames as i64]);
            let noise = Rng::new(3).normal(4 * frames);
            let cfg = 1.3;
            let got = model.sample(&mu, &prompt, 1, cfg, &noise).unwrap();
            assert_eq!(got.size(), [1, 4, 6]);

            // The same step by hand: scaled noise, prompt frames cleared.
            let mut x = noise.clone();
            for bin in 0..4 {
                for frame in 0..frames {
                    let v = &mut x[bin * frames + frame];
                    *v = if frame < prompt_frames {
                        0.0
                    } else {
                        *v * model.temperature() as f32
                    };
                }
            }
            let x = Tensor::from_f32(&x, &[1, 4, frames as i64]);
            let cond = Tensor::cat(
                &[
                    prompt.clone(),
                    Tensor::zeros(&[1, 4, 6], DType::Float32, Device::Cpu),
                ],
                2,
            );
            let step = (version == ModelVersion::V4).then_some(1.0);
            let (positive, _) = model
                .estimate(&x, &cond, &mu, 0.0, step, false, false)
                .unwrap();
            let drop_text = version == ModelVersion::V4;
            let (negative, _) = model
                .estimate(&x, &cond, &mu, 0.0, step, true, drop_text)
                .unwrap();
            let velocity = &positive + (&positive - &negative) * cfg;
            let want = (x.transpose(1, 2) + velocity)
                .narrow(1, 3, 6)
                .transpose(1, 2);
            close(&got, &want, 2e-5);
            // The guidance must have had something to do.
            let gap = (&positive - &negative).abs().to_vec_f32();
            assert!(gap.iter().cloned().fold(0f32, f32::max) > 1e-3);
        }
    }

    #[test]
    fn sample_rejects_inputs_that_do_not_fit() {
        let model = tiny(ModelVersion::V5Turbo);
        let mu = random(1, &[1, 6, 8]);
        let prompt = random(2, &[1, 4, 3]);
        let noise = vec![0.0; 32];
        assert!(model.sample(&mu, &prompt, 2, 0.0, &noise).is_ok());
        assert!(model.sample(&mu, &prompt, 0, 0.0, &noise).is_err());
        assert!(model.sample(&mu, &prompt, 2, 0.0, &noise[..31]).is_err());
        assert!(model
            .sample(&mu, &random(2, &[1, 4, 8]), 2, 0.0, &noise)
            .is_err());
        assert!(model
            .sample(&random(1, &[1, 5, 8]), &prompt, 2, 0.0, &noise)
            .is_err());
        // v4 cannot embed a step it is not given.
        let v4 = tiny(ModelVersion::V4);
        let x = random(4, &[1, 4, 8]);
        assert!(v4.estimate(&x, &x, &mu, 0.5, None, false, false).is_err());
        assert!(v4
            .estimate(&x, &x, &mu, 0.5, Some(0.25), false, false)
            .is_ok());
    }

    #[test]
    fn synthesize_is_reproducible_and_covers_every_target_frame() {
        let model = tiny(ModelVersion::V5Turbo);
        let fea_ref = random(1, &[1, 6, 12]);
        let mel_ref = random(2, &[1, 4, 10]);
        let fea_todo = random(3, &[1, 6, 7]);
        let run = |seed| {
            model
                .synthesize(
                    &fea_ref,
                    &fea_todo,
                    &mel_ref,
                    Some(2),
                    None,
                    &mut Rng::new(seed),
                )
                .unwrap()
        };
        let a = run(1);
        assert_eq!(a.size(), [1, 4, 7]);
        close(&a, &run(1), 0.0);
        assert!(a.to_vec_f32() != run(2).to_vec_f32());
        // The reference streams are aligned to the shorter one: 10 prompt
        // frames, so the run has 17.
        let mut asked = Vec::new();
        model
            .synthesize_with(
                &fea_ref,
                &fea_todo,
                &mel_ref,
                Some(1),
                None,
                &mut |frames| {
                    asked.push(frames);
                    vec![0.0; 4 * frames]
                },
            )
            .unwrap();
        assert_eq!(asked, [17]);
        assert!(model
            .synthesize(
                &fea_ref,
                &fea_todo.narrow(2, 0, 0),
                &mel_ref,
                None,
                None,
                &mut Rng::new(1)
            )
            .is_err());
    }
}
