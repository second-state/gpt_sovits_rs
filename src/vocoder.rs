// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! SoVITS: semantic tokens, phonemes and a reference voice in, waveform out.
//!
//! Two decoder families share the front half (the codebook, the encoder
//! `enc_p` and the style encoder `ref_enc`):
//!
//! - **v2Pro / v2ProPlus** sample a latent from the encoder's prior, pass it
//!   through a normalizing flow and a HiFi-GAN generator. 32 kHz.
//! - **v4 / v5dev / v5turbo** turn the encoder's hidden sequence into
//!   conditioning features, generate a mel spectrogram by flow matching with
//!   the reference mel as an in-context prompt ([`cfm`]), and run a separate
//!   HiFi-GAN vocoder. 48 kHz.

pub mod cfm;
mod encoder;
mod generator;
pub mod stream;

use crate::config::{ModelVersion, SovitsConfig, VocoderConfig};
use crate::error::{GptSovitsError, Result};
use crate::inference::Rng;
use crate::layers::{Conv1d, ConvConfig, Linear};
use crate::tensor::{DType, Device, Tensor};
use crate::weights::Weights;
use cfm::Cfm;
use encoder::{StyleEncoder, TextEncoder};
use generator::{Flow, Generator, GeneratorConfig, WaveNet};

/// Standard deviation multiplier of the VITS prior sample.
pub const DEFAULT_NOISE_SCALE: f64 = 0.5;

/// The semantic codebook: HuBERT features to tokens and tokens to vectors.
struct Quantizer {
    ssl_proj: Conv1d,
    /// `[1024, 768]`
    codebook: Tensor,
    /// Squared norm of every code, `[1024]`.
    code_norms: Tensor,
}

impl Quantizer {
    fn load(w: &mut Weights) -> Result<Self> {
        let prefix = "quantizer.vq.layers.0._codebook";
        let codebook = w.tensor(&format!("{prefix}.embed"))?;
        // Training statistics of the codebook.
        for unused in ["inited", "cluster_size", "embed_avg"] {
            w.discard(&format!("{prefix}.{unused}"));
        }
        Ok(Self {
            // 50 Hz features to 25 Hz tokens.
            ssl_proj: Conv1d::load(
                w,
                "ssl_proj",
                ConvConfig {
                    stride: 2,
                    ..ConvConfig::default()
                },
            )?,
            code_norms: codebook.pow_scalar(2.0).sum_dim(&[1], false),
            codebook,
        })
    }

    /// Nearest code for every projected frame of `ssl` (`[1, 768, T]`).
    fn encode(&self, ssl: &Tensor) -> Vec<i64> {
        let x = self.ssl_proj.forward(ssl).transpose(1, 2);
        // argmin |x - e|^2 = argmax 2 x.e - |e|^2
        let score = x.matmul(&self.codebook.tr()) * 2.0 - &self.code_norms;
        score.argmax(-1, false).to_vec_i64()
    }

    /// Code vectors for `codes`, `[1, 768, len]`.
    fn decode(&self, codes: &Tensor) -> Tensor {
        Tensor::embedding(&self.codebook, codes).transpose(1, 2)
    }
}

/// The parts only the VITS decoders have.
struct VitsDecoder {
    flow: Flow,
    dec: Generator,
    sv_emb: Linear,
    ge_to512: Linear,
    /// PReLU slopes, `[1, gin, 1]`.
    prelu: Tensor,
}

/// The parts only the flow-matching decoders have.
struct FlowDecoder {
    bridge: Conv1d,
    wns1_pre: Conv1d,
    wns1: WaveNet,
    wns1_proj: Conv1d,
    cfm: Cfm,
    vocoder: Generator,
}

enum Decoder {
    Vits(Box<VitsDecoder>),
    Flow(Box<FlowDecoder>),
}

/// The voice to imitate, prepared once per reference clip.
pub struct VoiceReference {
    /// Style vector `[1, gin, 1]`.
    pub style: Tensor,
    /// Flow-matching prompt (v4/V5 only).
    pub prompt: Option<FlowPrompt>,
}

/// The in-context prompt of the flow-matching decoders.
pub struct FlowPrompt {
    /// Conditioning features of the reference, `[1, 512, T]`.
    pub features: Tensor,
    /// Normalized mel of the reference, `[1, 100, T]`.
    pub mel: Tensor,
}

/// How one utterance is decoded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodeOptions {
    /// Speaking rate; 1 is the model's natural rate.
    pub speed: f64,
    /// Standard deviation multiplier of the prior sample (v2Pro family).
    pub noise_scale: f64,
    /// Flow-matching steps; `None` uses the version's default.
    pub steps: Option<usize>,
    /// Classifier-free guidance rate; `None` uses the version's default.
    pub cfg_rate: Option<f64>,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            speed: 1.0,
            noise_scale: DEFAULT_NOISE_SCALE,
            steps: None,
            cfg_rate: None,
        }
    }
}

/// A SoVITS model of any supported version.
pub struct Sovits {
    config: SovitsConfig,
    quantizer: Quantizer,
    enc_p: TextEncoder,
    ref_enc: StyleEncoder,
    decoder: Decoder,
    device: Device,
    dtype: DType,
}

impl Sovits {
    /// Build the model from a SoVITS checkpoint. The flow-matching versions
    /// also need the tensors of their vocoder checkpoint.
    pub fn load(
        w: &mut Weights,
        config: SovitsConfig,
        vocoder: Option<&mut Weights>,
    ) -> Result<Self> {
        let version = config.version;
        let quantizer = Quantizer::load(w)?;
        let enc_p = TextEncoder::load(
            w,
            "enc_p",
            config.n_layers,
            config.n_heads,
            config.kernel_size,
            config.inter_channels,
        )?;
        let ref_enc = StyleEncoder::load(w, "ref_enc")?;
        // The posterior encoder is only used in training.
        w.discard("enc_q.");

        let decoder = if version.is_vits() {
            let dec = Generator::load(
                w,
                "dec",
                &GeneratorConfig {
                    upsample_rates: &config.upsample_rates,
                    upsample_kernel_sizes: &config.upsample_kernel_sizes,
                    resblock_kernel_sizes: &config.resblock_kernel_sizes,
                    resblock_dilation_sizes: &config.resblock_dilation_sizes,
                    conditioned: true,
                },
            )?;
            Decoder::Vits(Box::new(VitsDecoder {
                flow: Flow::load(w, "flow", 4)?,
                dec,
                sv_emb: Linear::load(w, "sv_emb")?,
                ge_to512: Linear::load(w, "ge_to512")?,
                prelu: w.tensor("prelu.weight")?.reshape(&[1, -1, 1]),
            }))
        } else {
            let vocoder = vocoder.ok_or_else(|| {
                GptSovitsError::ModelLoad(format!("{version} needs its vocoder checkpoint"))
            })?;
            let shape = VocoderConfig::default();
            // A mel reconstruction head used as a training loss.
            w.discard("linear_mel.");
            Decoder::Flow(Box::new(FlowDecoder {
                bridge: Conv1d::load(w, "bridge.0", ConvConfig::default())?,
                wns1_pre: Conv1d::load(w, "wns1.pre", ConvConfig::default())?,
                wns1: WaveNet::load(w, "wns1.enc", 5, 8)?,
                wns1_proj: Conv1d::load(w, "wns1.proj", ConvConfig::default())?,
                cfm: Cfm::load(w, version)?,
                vocoder: Generator::load(
                    vocoder,
                    "",
                    &GeneratorConfig {
                        upsample_rates: &shape.upsample_rates,
                        upsample_kernel_sizes: &shape.upsample_kernel_sizes,
                        resblock_kernel_sizes: &shape.resblock_kernel_sizes,
                        resblock_dilation_sizes: &shape.resblock_dilation_sizes,
                        conditioned: false,
                    },
                )?,
            }))
        };
        let model = Self {
            config,
            quantizer,
            enc_p,
            ref_enc,
            decoder,
            device: w.device,
            dtype: w.dtype,
        };
        let hop = match &model.decoder {
            Decoder::Vits(d) => d.dec.hop() * 2,
            Decoder::Flow(d) => d.vocoder.hop() * 4,
        };
        if hop as usize != version.samples_per_token() {
            return Err(GptSovitsError::Config(format!(
                "{version}: generator produces {hop} samples per token, expected {}",
                version.samples_per_token()
            )));
        }
        Ok(model)
    }

    /// The model's version.
    pub fn version(&self) -> ModelVersion {
        self.config.version
    }

    /// The model's configuration.
    pub fn config(&self) -> &SovitsConfig {
        &self.config
    }

    /// Sample rate of the synthesized audio.
    pub fn sample_rate(&self) -> u32 {
        self.config.version.sample_rate()
    }

    /// Whether the style vector includes a speaker-verification embedding.
    pub fn needs_speaker_embedding(&self) -> bool {
        matches!(self.decoder, Decoder::Vits(_))
    }

    /// Number of phoneme symbols the model knows.
    pub fn phoneme_count(&self) -> i64 {
        self.enc_p.phoneme_count()
    }

    fn ids(&self, values: &[i64]) -> Tensor {
        Tensor::from_i64(values, &[1, values.len() as i64]).to_device(self.device)
    }

    fn input(&self, t: &Tensor) -> Tensor {
        t.to_device(self.device).to_dtype(self.dtype)
    }

    fn check_ids(&self, codes: &[i64], phones: &[i64]) -> Result<()> {
        if codes.is_empty() || phones.is_empty() {
            return Err(GptSovitsError::InvalidInput(
                "decoding needs at least one semantic token and one phoneme".into(),
            ));
        }
        let code_count = self.quantizer.codebook.size()[0];
        if let Some(bad) = codes.iter().find(|&&c| c < 0 || c >= code_count) {
            return Err(GptSovitsError::InvalidInput(format!(
                "semantic token {bad} outside the {code_count}-entry codebook"
            )));
        }
        let phone_count = self.phoneme_count();
        if let Some(bad) = phones.iter().find(|&&p| p < 0 || p >= phone_count) {
            return Err(GptSovitsError::InvalidInput(format!(
                "phoneme id {bad} outside the model's {phone_count} phonemes"
            )));
        }
        Ok(())
    }

    /// Semantic tokens (25 per second) for HuBERT features `[1, 768, T]`.
    pub fn extract_latent(&self, ssl: &Tensor) -> Vec<i64> {
        self.quantizer.encode(&self.input(ssl))
    }

    /// The style vector for a reference: `spec` is its linear spectrogram
    /// `[1, bins, T]` and `speaker` its speaker-verification embedding
    /// `[1, 20480]`, required exactly when
    /// [`Self::needs_speaker_embedding`] says so.
    pub fn style(&self, spec: &Tensor, speaker: Option<&Tensor>) -> Result<Tensor> {
        let bins = self.ref_enc.input_bins();
        if spec.dim() != 3 || spec.size()[1] < bins || spec.size()[2] == 0 {
            return Err(GptSovitsError::InvalidInput(format!(
                "reference spectrogram is {:?}, expected [1, >={bins}, frames]",
                spec.size()
            )));
        }
        let style = self.ref_enc.forward(&self.input(spec).narrow(1, 0, bins));
        match (&self.decoder, speaker) {
            (Decoder::Vits(d), Some(speaker)) => {
                let x = style + d.sv_emb.forward(&self.input(speaker)).unsqueeze(-1);
                // PReLU
                let positive = x.relu();
                Ok(&positive + (&x - &positive) * &d.prelu)
            }
            (Decoder::Vits(_), None) => Err(GptSovitsError::InvalidInput(format!(
                "{} needs a speaker embedding for the reference",
                self.version()
            ))),
            (Decoder::Flow(_), _) => Ok(style),
        }
    }

    /// Prepare a reference voice. The flow-matching versions also need the
    /// reference's own semantic tokens and phonemes, and its normalized mel
    /// `[1, 100, T]`.
    pub fn reference(
        &self,
        spec: &Tensor,
        speaker: Option<&Tensor>,
        prompt: Option<(&[i64], &[i64], &Tensor)>,
    ) -> Result<VoiceReference> {
        let style = self.style(spec, speaker)?;
        let prompt = match (&self.decoder, prompt) {
            (Decoder::Vits(_), _) => None,
            (Decoder::Flow(_), Some((codes, phones, mel))) => Some(FlowPrompt {
                features: self.features(codes, phones, &style, 1.0)?,
                mel: self.input(mel),
            }),
            (Decoder::Flow(_), None) => {
                return Err(GptSovitsError::InvalidInput(format!(
                    "{} needs the reference's tokens, transcript and mel",
                    self.version()
                )))
            }
        };
        Ok(VoiceReference { style, prompt })
    }

    /// Encode tokens and phonemes: the 50 Hz code vectors through `enc_p`.
    fn encode(
        &self,
        codes: &[i64],
        phones: &[i64],
        style512: &Tensor,
        speed: f64,
    ) -> Result<encoder::Encoded> {
        self.check_ids(codes, phones)?;
        if !(speed.is_finite() && speed > 0.0) {
            return Err(GptSovitsError::InvalidInput(format!(
                "speed {speed} must be positive"
            )));
        }
        let quantized = self.quantizer.decode(&self.ids(codes)).repeat_last(2);
        Ok(self
            .enc_p
            .forward(&quantized, &self.ids(phones), style512, speed))
    }

    /// Conditioning features `[1, 512, T]` for the flow-matching decoder
    /// (four frames per token at speed 1).
    pub fn features(
        &self,
        codes: &[i64],
        phones: &[i64],
        style: &Tensor,
        speed: f64,
    ) -> Result<Tensor> {
        let Decoder::Flow(d) = &self.decoder else {
            return Err(GptSovitsError::Unsupported(format!(
                "{} has no flow-matching decoder",
                self.version()
            )));
        };
        let hidden = self.encode(codes, phones, style, speed)?.hidden;
        let fea = d.bridge.forward(&hidden).leaky_relu(0.01).repeat_last(2);
        // The reference masks to a nominal length that can be one frame
        // short of the actual one when the speed is not 1.
        let frames = fea.size()[2];
        let nominal = if speed == 1.0 {
            codes.len() as i64 * 4
        } else {
            (codes.len() as f64 * 4.0 / speed) as i64 + 1
        };
        let mask = (nominal < frames).then(|| {
            let values: Vec<f32> = (0..frames).map(|i| (i < nominal) as i32 as f32).collect();
            self.input(&Tensor::from_f32(&values, &[1, 1, frames]))
        });
        let masked = |t: Tensor| match &mask {
            Some(m) => t * m,
            None => t,
        };
        let x = masked(d.wns1_pre.forward(&fea));
        let x = d.wns1.forward(&x, style, mask.as_ref());
        Ok(masked(d.wns1_proj.forward(&x)))
    }

    /// Decode with the VITS path, with the prior noise supplied by the
    /// caller: `noise` receives the number of values to draw (standard
    /// normal, in `[1, C, T]` order).
    pub fn decode_vits(
        &self,
        codes: &[i64],
        phones: &[i64],
        style: &Tensor,
        speed: f64,
        noise_scale: f64,
        noise: &mut dyn FnMut(usize) -> Vec<f32>,
    ) -> Result<Tensor> {
        let Decoder::Vits(d) = &self.decoder else {
            return Err(GptSovitsError::Unsupported(format!(
                "{} has no VITS decoder",
                self.version()
            )));
        };
        let style512 = d.ge_to512.forward(&style.transpose(1, 2)).transpose(1, 2);
        let encoded = self.encode(codes, phones, &style512, speed)?;
        let shape = encoded.mean.size();
        let count = shape.iter().product::<i64>() as usize;
        let drawn = noise(count);
        if drawn.len() != count {
            return Err(GptSovitsError::Generation(format!(
                "noise source returned {} values, expected {count}",
                drawn.len()
            )));
        }
        let eps = self.input(&Tensor::from_f32(&drawn, &shape));
        let z_p = encoded.mean + eps * encoded.log_std.exp() * noise_scale;
        let z = d.flow.reverse(&z_p, style);
        Ok(d.dec.forward(&z, Some(style)))
    }

    /// Decode with the flow-matching path: mel by flow matching, then the vocoder.
    fn decode_flow(
        &self,
        codes: &[i64],
        phones: &[i64],
        reference: &VoiceReference,
        options: &DecodeOptions,
        rng: &mut Rng,
    ) -> Result<Tensor> {
        let Decoder::Flow(d) = &self.decoder else {
            unreachable!("caller checked the decoder family");
        };
        let prompt = reference.prompt.as_ref().ok_or_else(|| {
            GptSovitsError::InvalidInput("voice reference has no flow-matching prompt".into())
        })?;
        let target = self.features(codes, phones, &reference.style, options.speed)?;
        let mel = d.cfm.synthesize(
            &prompt.features,
            &target,
            &prompt.mel,
            options.steps,
            options.cfg_rate,
            rng,
        )?;
        self.vocode(&mel)
    }

    /// Run the 48 kHz vocoder on a normalized mel `[1, 100, T]`.
    pub fn vocode(&self, mel: &Tensor) -> Result<Tensor> {
        let Decoder::Flow(d) = &self.decoder else {
            return Err(GptSovitsError::Unsupported(format!(
                "{} has no separate vocoder",
                self.version()
            )));
        };
        // Undo the [-1, 1] normalization of the log-mel range [-12, 2].
        let mel = (self.input(mel) + 1.0) * 7.0 + (-12.0);
        Ok(d.vocoder.forward(&mel, None))
    }

    /// Synthesize one utterance: `codes` are its semantic tokens and `phones`
    /// its phoneme ids. Returns mono samples at [`Self::sample_rate`].
    pub fn synthesize(
        &self,
        codes: &[i64],
        phones: &[i64],
        reference: &VoiceReference,
        options: &DecodeOptions,
        rng: &mut Rng,
    ) -> Result<Vec<f32>> {
        let _guard = Tensor::no_grad_guard();
        let wav = match &self.decoder {
            Decoder::Vits(_) => {
                // Drawn frame by frame, so that streaming decodes of the same
                // sentence end on the same audio.
                let channels = self.config.inter_channels as usize;
                let mut noise = stream::FrameNoise::new(channels, Rng::new(rng.next_seed()));
                self.decode_vits(
                    codes,
                    phones,
                    &reference.style,
                    options.speed,
                    options.noise_scale,
                    &mut |n| noise.draw(n),
                )?
            }
            Decoder::Flow(_) => self.decode_flow(codes, phones, reference, options, rng)?,
        };
        Ok(wav.to_vec_f32())
    }
}
