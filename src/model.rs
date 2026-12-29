// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! High-level GPT-SoVITS API: load the models once, prepare a reference
//! voice, then speak any text in that voice.
//!
//! The pipeline for one sentence:
//!
//! 1. the text front end turns the sentence into phonemes and BERT features;
//! 2. the text-to-semantic model continues the reference's semantic tokens
//!    with tokens for the new sentence;
//! 3. SoVITS turns those tokens into audio in the reference's voice.

use crate::audio::features::{mel_spectrogram, norm_mel, spectrogram, MelConfig};
use crate::audio::{load_audio_native, resample, resample_with, AudioInput, ResampleFilter};
use crate::audio_encoder::CnHubert;
use crate::config::{ModelVersion, SovitsConfig, T2SConfig};
use crate::error::{GptSovitsError, Result};
use crate::inference::{Rng, SamplingParams, T2SModel, T2SStream, MAX_TOKENS};
use crate::speaker_encoder::SpeakerEncoder;
use crate::tensor::{DType, Device, Precision, Tensor};
use crate::tokenizer::{Language, Readings, TextFrontend};
use crate::types::{GenerationOutput, VoiceClonePrompt};
use crate::vocoder::stream::{StreamConfig, StreamDecoder};
use crate::vocoder::{DecodeOptions, Sovits, DEFAULT_NOISE_SCALE};
use crate::weights::{load_checkpoint, Checkpoint, Weights};
use std::path::{Path, PathBuf};

/// Shortest reference clip the models accept, in seconds.
pub const MIN_REFERENCE_SECONDS: f64 = 3.0;
/// Longest reference clip the models accept, in seconds.
pub const MAX_REFERENCE_SECONDS: f64 = 10.0;

/// Sample rate of the HuBERT and speaker-verification inputs.
const SSL_SAMPLE_RATE: u32 = 16000;
/// Sample rate of the reference spectrogram and mel.
const REFERENCE_SAMPLE_RATE: u32 = 32000;
/// Silence appended to the reference before HuBERT, in samples (0.3 s at
/// the 32 kHz the reference implementation counts in).
const SSL_TAIL_SAMPLES: usize = 9600;

/// Freed buffers MLX may keep for reuse. Without a limit the cache grows with
/// every new sentence length. This much holds the small buffers the token
/// loop asks for again and again; more was measured to add memory and no
/// speed.
#[cfg(feature = "mlx")]
const MLX_BUFFER_CACHE_BYTES: usize = 64 << 20;

/// Sentences are grouped into pieces of at most this many characters (words
/// for English text) that are synthesized one at a time.
pub const MAX_SENTENCE_LENGTH: usize = 50;

/// Punctuation that ends a clause, in any of the supported languages.
const SPLITS: &str = "，。？！,.?!~:：—…";

/// Where each model file lives.
///
/// [`ModelFiles::pretrained`] fills in the layout of the upstream
/// `pretrained_models` directory (the `lj1995/GPT-SoVITS` repository on
/// Hugging Face). Replace `t2s` and `sovits` to use fine-tuned weights.
#[derive(Debug, Clone)]
pub struct ModelFiles {
    /// SoVITS generation to run.
    pub version: ModelVersion,
    /// Text-to-semantic checkpoint (`s1v3.ckpt` or a fine-tuned `.ckpt`).
    pub t2s: PathBuf,
    /// SoVITS checkpoint (`s2G*.pth` or a fine-tuned `.pth`).
    pub sovits: PathBuf,
    /// Vocoder checkpoint, for the flow-matching versions.
    pub vocoder: Option<PathBuf>,
    /// CNHuBERT weights (`pytorch_model.bin`).
    pub hubert: PathBuf,
    /// Speaker-verification weights, for v2Pro and v2ProPlus.
    pub speaker: Option<PathBuf>,
    /// Directory holding the text models (BERT, g2pW, English g2p).
    pub text: PathBuf,
}

impl ModelFiles {
    /// The files of a pretrained model in the upstream directory layout.
    pub fn pretrained(model_dir: impl AsRef<Path>, version: ModelVersion) -> Self {
        let dir = model_dir.as_ref();
        let (sovits, vocoder) = match version {
            ModelVersion::V2Pro => ("v2Pro/s2Gv2Pro.pth", None),
            ModelVersion::V2ProPlus => ("v2Pro/s2Gv2ProPlus.pth", None),
            ModelVersion::V4 => (
                "gsv-v4-pretrained/s2Gv4.pth",
                Some("gsv-v4-pretrained/vocoder.pth"),
            ),
            ModelVersion::V5Dev => (
                "gsv-v5-pretrained/s2Gv5dev.pth",
                Some("gsv-v5-pretrained/vocoder.pth"),
            ),
            ModelVersion::V5Turbo => (
                "gsv-v5-pretrained/s2Gv5turbo.pth",
                Some("gsv-v5-pretrained/vocoder.pth"),
            ),
        };
        Self {
            version,
            t2s: dir.join("s1v3.ckpt"),
            sovits: dir.join(sovits),
            vocoder: vocoder.map(|v| dir.join(v)),
            hubert: dir.join("chinese-hubert-base/pytorch_model.bin"),
            speaker: version
                .is_vits()
                .then(|| dir.join("sv/pretrained_eres2netv2w24s4ep4.ckpt")),
            text: dir.to_path_buf(),
        }
    }

    /// Use a fine-tuned text-to-semantic checkpoint.
    pub fn with_t2s(mut self, path: impl Into<PathBuf>) -> Self {
        self.t2s = path.into();
        self
    }

    /// Use a fine-tuned SoVITS checkpoint. It must be of [`Self::version`].
    pub fn with_sovits(mut self, path: impl Into<PathBuf>) -> Self {
        self.sovits = path.into();
        self
    }
}

/// How speech is generated. The defaults are the reference implementation's.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerationParams {
    /// Sample among the `top_k` most likely semantic tokens.
    pub top_k: usize,
    /// Nucleus sampling threshold (1 disables it).
    pub top_p: f32,
    /// Sampling temperature.
    pub temperature: f32,
    /// Penalty on semantic tokens that already occurred.
    pub repetition_penalty: f32,
    /// Speaking rate (1 is the model's natural rate).
    pub speed: f64,
    /// Variation of the v2Pro decoders' prior sample.
    pub noise_scale: f64,
    /// Flow-matching steps (v4/V5). `None` uses the version's default.
    pub sample_steps: Option<usize>,
    /// Classifier-free guidance rate (V5). `None` uses the version's default.
    pub cfg_rate: Option<f64>,
    /// Seed for sampling and decoder noise. `None` draws one from the clock.
    pub seed: Option<u64>,
    /// Most semantic tokens per sentence (25 are one second).
    pub max_new_tokens: usize,
    /// Silence inserted after each sentence, in seconds.
    pub fragment_interval: f64,
    /// Whose readings Chinese words take. `None` uses the voice's.
    pub readings: Option<Readings>,
}

impl Default for GenerationParams {
    fn default() -> Self {
        let sampling = SamplingParams::default();
        Self {
            top_k: sampling.top_k,
            top_p: sampling.top_p,
            temperature: sampling.temperature,
            repetition_penalty: sampling.repetition_penalty,
            speed: 1.0,
            noise_scale: DEFAULT_NOISE_SCALE,
            sample_steps: None,
            cfg_rate: None,
            seed: None,
            max_new_tokens: MAX_TOKENS,
            fragment_interval: 0.3,
            readings: None,
        }
    }
}

impl GenerationParams {
    /// The default parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set top-k sampling.
    pub fn top_k(mut self, top_k: usize) -> Self {
        self.top_k = top_k;
        self
    }

    /// Set the nucleus sampling threshold.
    pub fn top_p(mut self, top_p: f32) -> Self {
        self.top_p = top_p;
        self
    }

    /// Set the sampling temperature.
    pub fn temperature(mut self, temperature: f32) -> Self {
        self.temperature = temperature;
        self
    }

    /// Set the repetition penalty.
    pub fn repetition_penalty(mut self, penalty: f32) -> Self {
        self.repetition_penalty = penalty;
        self
    }

    /// Set the speaking rate.
    pub fn speed(mut self, speed: f64) -> Self {
        self.speed = speed;
        self
    }

    /// Read Chinese words by this standard instead of the voice's own.
    pub fn readings(mut self, readings: Readings) -> Self {
        self.readings = Some(readings);
        self
    }

    /// Set the number of flow-matching steps.
    pub fn sample_steps(mut self, steps: usize) -> Self {
        self.sample_steps = Some(steps);
        self
    }

    /// Set the classifier-free guidance rate.
    pub fn cfg_rate(mut self, rate: f64) -> Self {
        self.cfg_rate = Some(rate);
        self
    }

    /// Fix the seed, which makes the output reproducible.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Set the most semantic tokens generated per sentence.
    pub fn max_new_tokens(mut self, max_tokens: usize) -> Self {
        self.max_new_tokens = max_tokens;
        self
    }

    fn sampling(&self) -> SamplingParams {
        SamplingParams {
            top_k: self.top_k,
            top_p: self.top_p,
            temperature: self.temperature,
            repetition_penalty: self.repetition_penalty,
        }
    }

    fn decode(&self) -> DecodeOptions {
        DecodeOptions {
            speed: self.speed,
            noise_scale: self.noise_scale,
            steps: self.sample_steps,
            cfg_rate: self.cfg_rate,
        }
    }

    fn rng(&self) -> Rng {
        self.seed.map_or_else(Rng::from_entropy, Rng::new)
    }

    fn validate(&self) -> Result<()> {
        let bad = |what: &str| Err(GptSovitsError::InvalidInput(what.to_string()));
        if !(self.speed.is_finite() && (0.25..=4.0).contains(&self.speed)) {
            return bad("speed must be between 0.25 and 4");
        }
        if !(self.temperature.is_finite() && self.temperature > 0.0) {
            return bad("temperature must be positive");
        }
        if !(self.top_p > 0.0 && self.top_p <= 1.0) {
            return bad("top_p must be in (0, 1]");
        }
        if !(self.repetition_penalty.is_finite() && self.repetition_penalty > 0.0) {
            return bad("repetition_penalty must be positive");
        }
        if self.sample_steps == Some(0) {
            return bad("sample_steps must be at least 1");
        }
        if !(self.fragment_interval.is_finite() && (0.0..=10.0).contains(&self.fragment_interval)) {
            return bad("fragment_interval must be between 0 and 10 seconds");
        }
        Ok(())
    }
}

/// The loaded GPT-SoVITS models.
pub struct GptSovitsModel {
    frontend: TextFrontend,
    hubert: CnHubert,
    speaker: Option<SpeakerEncoder>,
    t2s: T2SModel,
    sovits: Sovits,
    device: Device,
    dtype: DType,
}

fn open(path: &Path) -> Result<Checkpoint> {
    tracing::info!("loading {}", path.display());
    load_checkpoint(path)
}

fn source(path: &Path) -> String {
    path.display().to_string()
}

impl GptSovitsModel {
    /// Load a pretrained model from a directory in the upstream layout, on
    /// the best available device.
    pub fn from_pretrained(model_dir: &str, version: ModelVersion) -> Result<Self> {
        let device =
            Device::select("auto").map_err(|e| GptSovitsError::Unsupported(e.to_string()))?;
        Self::from_pretrained_with_device(model_dir, version, device, Precision::Auto)
    }

    /// Load a pretrained model on a chosen device and precision.
    pub fn from_pretrained_with_device(
        model_dir: &str,
        version: ModelVersion,
        device: Device,
        precision: Precision,
    ) -> Result<Self> {
        Self::from_files(
            &ModelFiles::pretrained(model_dir, version),
            device,
            precision,
        )
    }

    /// Load the models from explicit files.
    pub fn from_files(files: &ModelFiles, device: Device, precision: Precision) -> Result<Self> {
        precision.check(device)?;
        let dtype = precision.resolve(device).dtype();
        let _guard = Tensor::no_grad_guard();
        // MLX keeps freed buffers for reuse, by default almost without
        // limit. Sentences differ in length, so few are reused and the
        // process grows by gigabytes. Set the limit before loading.
        #[cfg(feature = "mlx")]
        crate::backend::mlx::stream::set_cache_limit(MLX_BUFFER_CACHE_BYTES);
        // The models keep the half precision their checkpoints have and
        // widen it as they compute (`Weights::keep_half`): the same results
        // in much less memory.
        let weights = |c: Checkpoint, path: &Path| {
            Weights::new(c.tensors, device, dtype, source(path)).keep_half()
        };

        let c = open(&files.t2s)?;
        let config = T2SConfig::from_checkpoint(&c.config)?;
        let mut w = weights(c, &files.t2s);
        let t2s = T2SModel::load(&mut w, config)?;
        w.finish()?;

        let c = open(&files.sovits)?;
        if c.lora_rank.is_some() {
            return Err(GptSovitsError::Unsupported(format!(
                "{} is a LoRA fine-tune; merge it into the base model first",
                files.sovits.display()
            )));
        }
        let name = files
            .sovits
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        // The requested version decides only what the file cannot say itself.
        match ModelVersion::detect(&c, name) {
            Ok(found) if found != files.version => {
                return Err(GptSovitsError::Config(format!(
                    "{} is a {found} checkpoint, but {} was requested",
                    files.sovits.display(),
                    files.version
                )));
            }
            Ok(_) | Err(GptSovitsError::Config(_)) => {}
            Err(e) => return Err(e),
        }
        let config = SovitsConfig::from_checkpoint(&c.config, files.version)?;
        let mut w = weights(c, &files.sovits);
        let sovits = match &files.vocoder {
            Some(path) if !files.version.is_vits() => {
                let mut v = weights(open(path)?, path);
                let model = Sovits::load(&mut w, config, Some(&mut v))?;
                v.finish()?;
                model
            }
            _ => Sovits::load(&mut w, config, None)?,
        };
        w.finish()?;

        let mut w = weights(open(&files.hubert)?, &files.hubert);
        let hubert = CnHubert::load(&mut w)?;
        w.finish()?;

        let speaker = if sovits.needs_speaker_embedding() {
            let path = files.speaker.as_ref().ok_or_else(|| {
                GptSovitsError::ModelLoad(format!(
                    "{} needs the speaker-verification weights",
                    files.version
                ))
            })?;
            let mut w = weights(open(path)?, path);
            let encoder = SpeakerEncoder::load(&mut w)?;
            w.finish()?;
            Some(encoder)
        } else {
            None
        };

        let frontend = TextFrontend::load(&files.text, device, dtype)?;
        // Return what loading allocated and released (the host copies of
        // the weights) to the system.
        #[cfg(feature = "mlx")]
        crate::backend::mlx::stream::clear_cache();
        Ok(Self {
            frontend,
            hubert,
            speaker,
            t2s,
            sovits,
            device,
            dtype,
        })
    }

    /// The SoVITS version in use.
    pub fn version(&self) -> ModelVersion {
        self.sovits.version()
    }

    /// Sample rate of the generated audio.
    pub fn sample_rate(&self) -> u32 {
        self.sovits.sample_rate()
    }

    /// The device the models run on.
    pub fn device(&self) -> Device {
        self.device
    }

    /// The text front end.
    pub fn frontend(&self) -> &TextFrontend {
        &self.frontend
    }

    /// The text-to-semantic model.
    pub fn t2s(&self) -> &T2SModel {
        &self.t2s
    }

    /// The SoVITS model.
    pub fn sovits(&self) -> &Sovits {
        &self.sovits
    }

    fn tensor(&self, samples: &[f32]) -> Tensor {
        Tensor::from_f32(samples, &[1, samples.len() as i64])
            .to_device(self.device)
            .to_dtype(self.dtype)
    }

    /// Prepare a reference voice from a clip of 3 to 10 seconds and its
    /// transcript.
    pub fn create_voice_clone_prompt(
        &self,
        ref_audio: AudioInput,
        ref_text: &str,
        ref_language: Language,
    ) -> Result<VoiceClonePrompt> {
        self.create_voice_clone_prompt_as(ref_audio, ref_text, ref_language, Readings::default())
    }

    /// As [`Self::create_voice_clone_prompt`], for a voice that reads
    /// Chinese by the standard of `readings`: its transcript is read that
    /// way, and so is what it speaks unless the parameters say otherwise.
    pub fn create_voice_clone_prompt_as(
        &self,
        ref_audio: AudioInput,
        ref_text: &str,
        ref_language: Language,
        readings: Readings,
    ) -> Result<VoiceClonePrompt> {
        let _guard = Tensor::no_grad_guard();
        let (samples, rate) = load_audio_native(ref_audio)?;
        let seconds = samples.len() as f64 / rate as f64;
        if !(MIN_REFERENCE_SECONDS..=MAX_REFERENCE_SECONDS).contains(&seconds) {
            return Err(GptSovitsError::InvalidInput(format!(
                "reference audio is {seconds:.1} s; it must be between {MIN_REFERENCE_SECONDS} and {MAX_REFERENCE_SECONDS} seconds"
            )));
        }
        let ref_text = ref_text.trim();
        if ref_text.is_empty() {
            return Err(GptSovitsError::InvalidInput(
                "the reference transcript is empty".into(),
            ));
        }
        let ref_text = end_with_punctuation(ref_text, ref_language);
        let text = self.frontend.encode_as(&ref_text, ref_language, readings)?;

        // Semantic tokens of the clip.
        let mut wav16k = resample(&samples, rate, SSL_SAMPLE_RATE)?;
        wav16k.resize(wav16k.len() + SSL_TAIL_SAMPLES, 0.0);
        let ssl = self.hubert.forward(&self.tensor(&wav16k));
        let ref_codes = self.sovits.extract_latent(&ssl);

        // Style vector from the linear spectrogram.
        // The reference resamples this path with torchaudio's Hann filter.
        let hann = ResampleFilter::TorchaudioHann;
        let wav32k = resample_with(&samples, rate, REFERENCE_SAMPLE_RATE, hann)?;
        let mut scaled = wav32k.clone();
        let peak = scaled.iter().fold(0f32, |m, s| m.max(s.abs()));
        if peak > 1.0 {
            let divisor = peak.min(2.0);
            scaled.iter_mut().for_each(|s| *s /= divisor);
        }
        let config = self.sovits.config();
        let spec = spectrogram(
            &scaled,
            config.filter_length,
            config.hop_length,
            config.win_length,
        )?
        .to_tensor();
        let speaker = match &self.speaker {
            Some(encoder) => {
                let wav16k = resample_with(&scaled, REFERENCE_SAMPLE_RATE, SSL_SAMPLE_RATE, hann)?;
                Some(encoder.embed(&wav16k)?)
            }
            None => None,
        };

        let reference = if self.version().is_vits() {
            self.sovits.reference(&spec, speaker.as_ref(), None)?
        } else {
            let mut mel = mel_spectrogram(&wav32k, &MelConfig::v4())?;
            norm_mel(&mut mel.data);
            self.sovits.reference(
                &spec,
                None,
                Some((&ref_codes, &text.phones, &mel.to_tensor())),
            )?
        };
        Ok(VoiceClonePrompt {
            ref_text: text.norm_text,
            ref_phones: text.phones,
            ref_bert: text.bert,
            ref_codes,
            reference,
            readings,
        })
    }

    /// Prepare every voice in `dir`: each `<name>.wav` with a transcript in
    /// `<name>.txt` becomes the voice `<name>`, spelled as the file is (the
    /// voice ids of other services are mixed-case). Clips that cannot be
    /// used are skipped with a warning.
    ///
    /// An optional `<name>.lang` holds the voice's language tag. It
    /// replaces `language` for the transcript, and `zh-TW` makes the voice
    /// read Chinese the Taiwanese way (see [`Readings`]).
    pub fn load_voices(
        &self,
        dir: &Path,
        language: Language,
    ) -> Result<std::collections::BTreeMap<String, VoiceClonePrompt>> {
        let mut voices = std::collections::BTreeMap::new();
        let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("wav")))
            .collect();
        entries.sort();
        for wav in entries {
            let Some(name) = wav.file_stem().and_then(|n| n.to_str()) else {
                continue;
            };
            let transcript = match std::fs::read_to_string(wav.with_extension("txt")) {
                Ok(text) => text,
                Err(_) => {
                    tracing::warn!("voice '{name}' skipped: no {name}.txt transcript");
                    continue;
                }
            };
            let tag = std::fs::read_to_string(wav.with_extension("lang")).unwrap_or_default();
            let tag = tag.trim();
            let (language, readings) = if tag.is_empty() {
                (language, Readings::default())
            } else {
                match Language::parse(tag) {
                    Ok(language) => (language, Readings::of_tag(tag).unwrap_or_default()),
                    Err(e) => {
                        tracing::warn!("voice '{name}' skipped: {name}.lang: {e}");
                        continue;
                    }
                }
            };
            let audio = AudioInput::FilePath(wav.display().to_string());
            match self.create_voice_clone_prompt_as(audio, &transcript, language, readings) {
                Ok(prompt) => {
                    voices.insert(name.to_string(), prompt);
                }
                Err(e) => tracing::warn!("voice '{name}' skipped: {e}"),
            }
        }
        Ok(voices)
    }

    /// Split `text` into the sentences that are synthesized one at a time.
    pub fn split_sentences(&self, text: &str, language: Language) -> Vec<String> {
        split_sentences(text, language)
    }

    /// Phonemes and BERT features of `prompt` followed by `sentence`, and
    /// the sentence's own phonemes.
    fn sentence_inputs(
        &self,
        sentence: &str,
        language: Language,
        prompt: &VoiceClonePrompt,
        params: &GenerationParams,
    ) -> Result<(Vec<i64>, Tensor, Vec<i64>)> {
        let readings = params.readings.unwrap_or(prompt.readings);
        let text = self.frontend.encode_as(sentence, language, readings)?;
        if text.phones.is_empty() {
            return Err(GptSovitsError::Tokenization(format!(
                "nothing pronounceable in '{sentence}'"
            )));
        }
        let mut phones = prompt.ref_phones.clone();
        phones.extend_from_slice(&text.phones);
        let bert = Tensor::cat(&[prompt.ref_bert.shallow_clone(), text.bert], 1);
        Ok((phones, bert, text.phones))
    }

    /// Synthesize one sentence. Returns samples at [`Self::sample_rate`].
    pub fn generate_sentence(
        &self,
        sentence: &str,
        language: Language,
        prompt: &VoiceClonePrompt,
        params: &GenerationParams,
        rng: &mut Rng,
    ) -> Result<Vec<f32>> {
        let _guard = Tensor::no_grad_guard();
        let (phones, bert, target) = self.sentence_inputs(sentence, language, prompt, params)?;
        // The decoder gets its own generator, seeded before any token is
        // sampled, so streaming and whole-sentence synthesis draw alike.
        let mut decoder_rng = Rng::new(rng.next_seed());
        let codes = self.t2s.generate(
            &phones,
            &bert,
            &prompt.ref_codes,
            &params.sampling(),
            params.max_new_tokens,
            rng,
        )?;
        let mut wav = self.sovits.synthesize(
            &codes,
            &target,
            &prompt.reference,
            &params.decode(),
            &mut decoder_rng,
        )?;
        limit_peak(&mut wav);
        Ok(wav)
    }

    /// Synthesize one sentence, handing audio to `sink` as soon as it is
    /// ready. The v2Pro decoders release audio while the sentence is still
    /// being generated; the flow-matching ones when it is complete.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_sentence(
        &self,
        sentence: &str,
        language: Language,
        prompt: &VoiceClonePrompt,
        params: &GenerationParams,
        stream: StreamConfig,
        rng: &mut Rng,
        sink: &mut dyn FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        let _guard = Tensor::no_grad_guard();
        let (phones, bert, target) = self.sentence_inputs(sentence, language, prompt, params)?;
        let mut tokens = T2SStream::new(
            &self.t2s,
            &phones,
            &bert,
            &prompt.ref_codes,
            &params.sampling(),
            params.max_new_tokens,
        )?;
        let mut decoder_rng = Rng::new(rng.next_seed());
        // The VITS path derives its frame noise from a seed drawn first, as
        // `Sovits::synthesize` does.
        if self.version().is_vits() {
            decoder_rng = Rng::new(decoder_rng.next_seed());
        }
        let mut decoder = StreamDecoder::new(
            &self.sovits,
            &prompt.reference,
            &target,
            params.decode(),
            stream,
            decoder_rng,
        );
        let mut emit = |mut piece: Vec<f32>| -> Result<()> {
            if piece.is_empty() {
                return Ok(());
            }
            piece.iter_mut().for_each(|s| *s = s.clamp(-1.0, 1.0));
            sink(&piece)
        };
        let mut count = 0usize;
        while let Some(token) = tokens.next_token(rng) {
            count += 1;
            if let Some(piece) = decoder.push(token)? {
                emit(piece)?;
            }
        }
        if count == 0 {
            return Err(GptSovitsError::Generation(
                "the model ended before producing any speech token".into(),
            ));
        }
        emit(decoder.finish()?)
    }

    /// Speak `text` in the voice of a prepared prompt.
    pub fn generate_voice_clone_with_prompt(
        &self,
        text: &str,
        language: Language,
        prompt: &VoiceClonePrompt,
        params: Option<GenerationParams>,
    ) -> Result<GenerationOutput> {
        let params = params.unwrap_or_default();
        params.validate()?;
        let sentences = split_sentences(text, language);
        if sentences.is_empty() {
            return Err(GptSovitsError::InvalidInput("no text to speak".into()));
        }
        let rate = self.sample_rate();
        let pause = (rate as f64 * params.fragment_interval) as usize;
        let mut rng = params.rng();
        let mut waveform = Vec::new();
        for sentence in &sentences {
            tracing::debug!(%sentence, "synthesizing");
            waveform.extend(self.generate_sentence(sentence, language, prompt, &params, &mut rng)?);
            waveform.resize(waveform.len() + pause, 0.0);
        }
        Ok(GenerationOutput {
            waveforms: vec![waveform],
            sample_rate: rate,
        })
    }

    /// Speak `text` in the voice of a reference clip.
    pub fn generate_voice_clone(
        &self,
        text: &str,
        language: Language,
        ref_audio: AudioInput,
        ref_text: &str,
        ref_language: Language,
        params: Option<GenerationParams>,
    ) -> Result<GenerationOutput> {
        let prompt = self.create_voice_clone_prompt(ref_audio, ref_text, ref_language)?;
        self.generate_voice_clone_with_prompt(text, language, &prompt, params)
    }

    /// Speak `text` in the voice of a prepared prompt, handing audio to
    /// `sink` piece by piece (mono samples at [`Self::sample_rate`]).
    pub fn stream_voice_clone_with_prompt(
        &self,
        text: &str,
        language: Language,
        prompt: &VoiceClonePrompt,
        params: Option<GenerationParams>,
        stream: StreamConfig,
        sink: &mut dyn FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        let params = params.unwrap_or_default();
        params.validate()?;
        let sentences = split_sentences(text, language);
        if sentences.is_empty() {
            return Err(GptSovitsError::InvalidInput("no text to speak".into()));
        }
        let pause = vec![0f32; (self.sample_rate() as f64 * params.fragment_interval) as usize];
        let mut rng = params.rng();
        for sentence in &sentences {
            self.stream_sentence(sentence, language, prompt, &params, stream, &mut rng, sink)?;
            if !pause.is_empty() {
                sink(&pause)?;
            }
        }
        Ok(())
    }
}

/// Scale a waveform down if it exceeds full scale, as the reference does.
fn limit_peak(wav: &mut [f32]) {
    let peak = wav.iter().fold(0f32, |m, s| m.max(s.abs()));
    if peak > 1.0 {
        wav.iter_mut().for_each(|s| *s /= peak);
    }
}

fn is_split(c: char) -> bool {
    SPLITS.contains(c)
}

fn full_stop(language: Language) -> char {
    if language == Language::English {
        '.'
    } else {
        '。'
    }
}

/// Append a full stop unless the text already ends a clause.
fn end_with_punctuation(text: &str, language: Language) -> String {
    let mut text = text.to_string();
    if !text.chars().last().is_some_and(is_split) {
        text.push(full_stop(language));
    }
    text
}

/// Split text into sentences the way the reference implementation prepares
/// its input: a very short opening clause gets a leading full stop (the
/// text-to-semantic model tends to swallow it otherwise), sentences that are
/// only punctuation are dropped, and each one ends with punctuation.
pub fn split_sentences(text: &str, language: Language) -> Vec<String> {
    let text = text.trim();
    if text.is_empty() {
        return Vec::new();
    }
    let first_clause = text.chars().take_while(|&c| !is_split(c)).count();
    let mut text = text.to_string();
    if !text.chars().next().is_some_and(is_split) && first_clause < 4 {
        text.insert(0, full_stop(language));
    }
    crate::tokenizer::split_text(&text, MAX_SENTENCE_LENGTH)
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| s.chars().any(|c| c.is_alphanumeric()))
        .map(|s| end_with_punctuation(&s, language))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pretrained_layout_names_the_files_of_each_version() {
        let pro = ModelFiles::pretrained("m", ModelVersion::V2Pro);
        assert_eq!(pro.sovits, Path::new("m/v2Pro/s2Gv2Pro.pth"));
        assert_eq!(pro.t2s, Path::new("m/s1v3.ckpt"));
        assert!(pro.vocoder.is_none());
        assert!(pro.speaker.is_some());
        let turbo = ModelFiles::pretrained("m", ModelVersion::V5Turbo);
        assert_eq!(
            turbo.sovits,
            Path::new("m/gsv-v5-pretrained/s2Gv5turbo.pth")
        );
        assert_eq!(
            turbo.vocoder.unwrap(),
            Path::new("m/gsv-v5-pretrained/vocoder.pth")
        );
        assert!(turbo.speaker.is_none());
        let tuned = ModelFiles::pretrained("m", ModelVersion::V2Pro).with_sovits("x/voice.pth");
        assert_eq!(tuned.sovits, Path::new("x/voice.pth"));
        assert_eq!(tuned.hubert, pro.hubert);
    }

    #[test]
    fn parameters_are_validated_before_any_work() {
        assert!(GenerationParams::new().validate().is_ok());
        assert!(GenerationParams::new().speed(0.1).validate().is_err());
        assert!(GenerationParams::new().speed(f64::NAN).validate().is_err());
        assert!(GenerationParams::new().temperature(0.0).validate().is_err());
        assert!(GenerationParams::new().top_p(0.0).validate().is_err());
        assert!(GenerationParams::new().top_p(1.5).validate().is_err());
        assert!(GenerationParams::new().sample_steps(0).validate().is_err());
        let p = GenerationParams::new().top_k(5).seed(7).cfg_rate(2.0);
        assert_eq!((p.top_k, p.seed, p.cfg_rate), (5, Some(7), Some(2.0)));
        assert!(p.validate().is_ok());
    }

    #[test]
    fn punctuation_is_added_only_where_missing() {
        assert_eq!(end_with_punctuation("你好", Language::Chinese), "你好。");
        assert_eq!(end_with_punctuation("你好！", Language::Chinese), "你好！");
        assert_eq!(end_with_punctuation("Hello", Language::English), "Hello.");
        assert_eq!(end_with_punctuation("Hello?", Language::Auto), "Hello?");
    }

    #[test]
    fn peak_limiting_leaves_in_range_audio_alone() {
        let mut quiet = vec![0.5, -0.25];
        limit_peak(&mut quiet);
        assert_eq!(quiet, [0.5, -0.25]);
        let mut loud = vec![2.0, -1.0];
        limit_peak(&mut loud);
        assert_eq!(loud, [1.0, -0.5]);
    }
}
