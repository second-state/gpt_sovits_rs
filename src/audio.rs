// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! Audio loading, resampling and writing.
//!
//! Reference audio arrives as a WAV file, WAV bytes, base64 or raw samples.
//! Everything is mixed down to mono `f32` in `[-1, 1]` and resampled on the
//! host, so both compute backends see identical input.
//!
//! The spectral features the models consume live in [`features`].

use crate::error::{GptSovitsError, Result};
use base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine};
use hound::{WavReader, WavSpec, WavWriter};
use std::io::{BufWriter, Cursor, Read, Seek, Write};
use url::Url;

pub mod features;

/// Supported audio input types.
#[derive(Debug, Clone)]
pub enum AudioInput {
    /// Path to a WAV file
    FilePath(String),
    /// Base64-encoded WAV data, optionally as a `data:audio/...;base64,` URL
    Base64(String),
    /// URL to fetch audio from
    Url(String),
    /// Raw mono waveform samples with sample rate
    Waveform {
        /// Audio sample values in `[-1, 1]`
        samples: Vec<f32>,
        /// Sample rate in Hz
        sample_rate: u32,
    },
}

impl AudioInput {
    /// Create from a string, automatically detecting the type.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        if is_url(s) {
            AudioInput::Url(s.to_string())
        } else if is_probably_base64(s) {
            AudioInput::Base64(s.to_string())
        } else {
            AudioInput::FilePath(s.to_string())
        }
    }

    /// Create from raw waveform samples.
    pub fn from_waveform(samples: Vec<f32>, sample_rate: u32) -> Self {
        AudioInput::Waveform {
            samples,
            sample_rate,
        }
    }
}

impl From<&str> for AudioInput {
    fn from(s: &str) -> Self {
        AudioInput::from_str(s)
    }
}

impl From<String> for AudioInput {
    fn from(s: String) -> Self {
        AudioInput::from_str(&s)
    }
}

impl From<(Vec<f32>, u32)> for AudioInput {
    fn from((samples, sample_rate): (Vec<f32>, u32)) -> Self {
        AudioInput::Waveform {
            samples,
            sample_rate,
        }
    }
}

/// Check if a string looks like a URL.
fn is_url(s: &str) -> bool {
    if let Ok(url) = Url::parse(s) {
        matches!(url.scheme(), "http" | "https") && url.host().is_some()
    } else {
        false
    }
}

/// Check if a string is probably base64-encoded audio.
fn is_probably_base64(s: &str) -> bool {
    // Data URL format
    if s.starts_with("data:audio") {
        return true;
    }
    // Heuristic: no path separators and long enough to be audio data
    !s.contains('/') && !s.contains('\\') && s.len() > 256
}

/// Decode base64 audio data to raw bytes.
fn decode_base64_to_bytes(b64: &str) -> Result<Vec<u8>> {
    let trimmed = b64.trim();
    let data = if trimmed.starts_with("data:") {
        // Extract base64 portion after the comma
        trimmed.split_once(',').map_or(trimmed, |(_, data)| data)
    } else {
        trimmed
    };
    BASE64_STANDARD.decode(data).map_err(GptSovitsError::Base64)
}

/// Decode every sample of a WAV stream and mix the channels down to mono.
fn read_wav<R: Read>(reader: WavReader<R>) -> Result<(Vec<f32>, u32)> {
    let spec = reader.spec();
    let channels = spec.channels as usize;
    if channels == 0 || spec.sample_rate == 0 {
        return Err(GptSovitsError::Audio(format!(
            "WAV header declares {channels} channels at {} Hz",
            spec.sample_rate
        )));
    }
    let bad = |e: hound::Error| GptSovitsError::Audio(format!("Failed to decode WAV samples: {e}"));
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .into_samples::<f32>()
            .collect::<std::result::Result<_, _>>()
            .map_err(bad)?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .into_samples::<i32>()
                .map(|s| s.map(|v| v as f32 * scale))
                .collect::<std::result::Result<_, _>>()
                .map_err(bad)?
        }
    };
    let samples = if channels == 1 {
        interleaved
    } else {
        interleaved
            .chunks_exact(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect()
    };
    Ok((samples, spec.sample_rate))
}

/// Load audio from a WAV file path as mono samples and their sample rate.
pub fn load_wav_file(path: &str) -> Result<(Vec<f32>, u32)> {
    let reader = WavReader::open(path)
        .map_err(|e| GptSovitsError::Audio(format!("Failed to open WAV file '{path}': {e}")))?;
    read_wav(reader)
}

/// Load audio from WAV bytes as mono samples and their sample rate.
pub fn load_wav_bytes(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    let reader = WavReader::new(Cursor::new(bytes))
        .map_err(|e| GptSovitsError::Audio(format!("Failed to parse WAV data: {e}")))?;
    read_wav(reader)
}

/// Fetch audio from a URL.
///
/// Currently returns an error as URL fetching is not yet implemented.
pub fn fetch_audio_from_url(_url: &str) -> Result<Vec<u8>> {
    Err(GptSovitsError::Unsupported(
        "URL fetching is not yet implemented".to_string(),
    ))
}

/// Load an [`AudioInput`] as mono samples at its native sample rate.
pub fn load_audio_native(input: AudioInput) -> Result<(Vec<f32>, u32)> {
    match input {
        AudioInput::FilePath(path) => load_wav_file(&path),
        AudioInput::Base64(b64) => load_wav_bytes(&decode_base64_to_bytes(&b64)?),
        AudioInput::Url(url) => load_wav_bytes(&fetch_audio_from_url(&url)?),
        AudioInput::Waveform {
            samples,
            sample_rate,
        } => Ok((samples, sample_rate)),
    }
}

/// Load audio from an AudioInput, resampling to the target sample rate.
pub fn load_audio(input: AudioInput, target_sr: u32) -> Result<Vec<f32>> {
    let (samples, source_sr) = load_audio_native(input)?;
    resample(&samples, source_sr, target_sr)
}

/// Load multiple audio inputs.
pub fn load_audio_batch<I>(inputs: I, target_sr: u32) -> Result<Vec<Vec<f32>>>
where
    I: IntoIterator<Item = AudioInput>,
{
    inputs
        .into_iter()
        .map(|input| load_audio(input, target_sr))
        .collect()
}

/// The low-pass filter a resampler interpolates with.
///
/// Both are windowed-sinc filters evaluated exactly at every output phase
/// (the scheme `torchaudio.functional.resample` uses), so the output has no
/// delay and exactly `ceil(n * target / source)` samples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ResampleFilter {
    /// Kaiser window over 64 zero crossings with the `kaiser_best`
    /// parameters. More than 100 dB of stop-band rejection. The default.
    KaiserBest,
    /// Hann window over 6 zero crossings, rolloff 0.99: the default of
    /// `torchaudio.transforms.Resample`, which the reference implementation
    /// applies before the spectrogram and the speaker embedding. Reproduces
    /// its output to float rounding; lets a little aliasing through.
    TorchaudioHann,
}

impl ResampleFilter {
    /// `(zero crossings, rolloff, kaiser beta)`.
    fn parameters(self) -> (f64, f64, Option<f64>) {
        match self {
            // torchaudio stores beta in single precision.
            ResampleFilter::KaiserBest => (
                64.0,
                0.947_593_716_739_959_6,
                Some(14.769_656_459_379_492_f64 as f32 as f64),
            ),
            ResampleFilter::TorchaudioHann => (6.0, 0.99, None),
        }
    }
}

/// Modified Bessel function of the first kind, order zero.
fn bessel_i0(x: f64) -> f64 {
    let quarter = x * x / 4.0;
    let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
    while term > sum * 1e-17 {
        term *= quarter / (k * k);
        sum += term;
        k += 1.0;
    }
    sum
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// Filter taps of one output phase of a rational resampler.
struct SincKernel {
    /// Input samples consumed per period (source rate over the gcd).
    orig: usize,
    /// Output samples produced per period (target rate over the gcd).
    new: usize,
    /// Zeros assumed before the first input sample.
    width: usize,
    base_freq: f64,
    zeros: f64,
    beta: Option<f64>,
}

impl SincKernel {
    fn new(source_sr: u32, target_sr: u32, filter: ResampleFilter) -> Self {
        let divisor = gcd(source_sr, target_sr);
        let orig = (source_sr / divisor) as usize;
        let new = (target_sr / divisor) as usize;
        let (zeros, rolloff, beta) = filter.parameters();
        let base_freq = orig.min(new) as f64 * rolloff;
        Self {
            orig,
            new,
            width: (zeros * orig as f64 / base_freq).ceil() as usize,
            base_freq,
            zeros,
            beta,
        }
    }

    fn taps(&self) -> usize {
        2 * self.width + self.orig
    }

    /// How far output phase `phase` (`0..new`) sits past its input frame,
    /// as a negative fraction of the period.
    fn shift(&self, phase: usize) -> f64 {
        // torchaudio divides the phase in single precision.
        (-(phase as f32) / self.new as f32) as f64
    }

    /// Tap `j` of the phase with this `shift`.
    fn tap(&self, shift: f64, j: usize, i0_beta: Option<f64>) -> f32 {
        let position = (j as f64 - self.width as f64) / self.orig as f64;
        let t = ((shift + position) * self.base_freq).clamp(-self.zeros, self.zeros);
        let window = match (self.beta, i0_beta) {
            (Some(beta), Some(norm)) => {
                bessel_i0(beta * (1.0 - (t / self.zeros).powi(2)).max(0.0).sqrt()) / norm
            }
            _ => (t * std::f64::consts::PI / self.zeros / 2.0).cos().powi(2),
        };
        let x = t * std::f64::consts::PI;
        let sinc = if x == 0.0 { 1.0 } else { x.sin() / x };
        (sinc * window * self.base_freq / self.orig as f64) as f32
    }

    /// The taps of `phase`, written to `row`.
    fn fill(&self, phase: usize, row: &mut [f32]) {
        let shift = self.shift(phase);
        let i0_beta = self.beta.map(bessel_i0);
        for (j, tap) in row.iter_mut().enumerate() {
            *tap = self.tap(shift, j, i0_beta);
        }
    }

    /// The range of taps of this phase that lie inside the window. The rest
    /// are zero.
    fn support(&self, shift: f64) -> (usize, usize) {
        let center = self.width as f64 - shift * self.orig as f64;
        let half = self.zeros / self.base_freq * self.orig as f64;
        let lo = (center - half).floor().max(0.0) as usize;
        let hi = ((center + half).ceil() as usize + 1).min(self.taps());
        (lo.min(hi), hi)
    }
}

/// Resample audio from one sample rate to another with the
/// [`ResampleFilter::KaiserBest`] filter.
pub fn resample(samples: &[f32], source_sr: u32, target_sr: u32) -> Result<Vec<f32>> {
    resample_with(samples, source_sr, target_sr, ResampleFilter::KaiserBest)
}

/// Resample audio from one sample rate to another with a chosen filter.
///
/// The output has `ceil(samples.len() * target_sr / source_sr)` samples and
/// is aligned with the input (sample 0 stays at time 0).
pub fn resample_with(
    samples: &[f32],
    source_sr: u32,
    target_sr: u32,
    filter: ResampleFilter,
) -> Result<Vec<f32>> {
    if source_sr == 0 || target_sr == 0 {
        return Err(GptSovitsError::Audio(format!(
            "cannot resample from {source_sr} Hz to {target_sr} Hz"
        )));
    }
    if source_sr == target_sr || samples.is_empty() {
        return Ok(samples.to_vec());
    }
    let kernel = SincKernel::new(source_sr, target_sr, filter);
    let (orig, new, width, taps) = (kernel.orig, kernel.new, kernel.width, kernel.taps());
    let target_len = (samples.len() * new).div_ceil(orig);

    // Tap j of an output reads input sample frame * orig + j - width;
    // samples outside the signal are zero.
    let valid = |frame: usize, lo: usize, hi: usize| -> (isize, usize, usize) {
        let start = (frame * orig) as isize - width as isize;
        let first = lo.max((-start).max(0) as usize);
        let last = hi.min((samples.len() as isize - start).max(0) as usize);
        (start, first, last)
    };
    let mut out = Vec::with_capacity(target_len);

    // One row of taps per output phase. Rates with a tiny common divisor
    // would need a huge table; those evaluate the taps inside the window
    // for every output instead.
    const MAX_TABLE: usize = 1 << 24;
    if new * taps <= MAX_TABLE {
        let mut table = vec![0f32; new * taps];
        for (phase, row) in table.chunks_exact_mut(taps).enumerate() {
            kernel.fill(phase, row);
        }
        for n in 0..target_len {
            let row = &table[(n % new) * taps..(n % new + 1) * taps];
            let (start, first, last) = valid(n / new, 0, taps);
            let mut acc = 0f64;
            if first < last {
                let input =
                    &samples[(start + first as isize) as usize..(start + last as isize) as usize];
                for (&k, &x) in row[first..last].iter().zip(input) {
                    acc += (k * x) as f64;
                }
            }
            out.push(acc as f32);
        }
    } else {
        let i0_beta = kernel.beta.map(bessel_i0);
        for n in 0..target_len {
            let shift = kernel.shift(n % new);
            let (lo, hi) = kernel.support(shift);
            let (start, first, last) = valid(n / new, lo, hi);
            let mut acc = 0f64;
            for j in first..last {
                let x = samples[(start + j as isize) as usize];
                acc += (kernel.tap(shift, j, i0_beta) * x) as f64;
            }
            out.push(acc as f32);
        }
    }
    Ok(out)
}

/// Normalize audio to [-1, 1] range.
pub fn normalize_audio(samples: &mut [f32]) {
    let max_val = samples.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
    if max_val > 0.0 && max_val != 1.0 {
        for sample in samples.iter_mut() {
            *sample /= max_val;
        }
    }
}

/// Write audio to a WAV file.
pub fn write_wav_file(path: &str, samples: &[f32], sample_rate: u32) -> Result<()> {
    let file = std::fs::File::create(path)
        .map_err(|e| GptSovitsError::Audio(format!("Failed to create WAV file '{path}': {e}")))?;
    write_wav(BufWriter::new(file), samples, sample_rate)
}

/// Write mono PCM16 to an empty, seekable destination.
pub fn write_wav(output: impl Write + Seek, samples: &[f32], sample_rate: u32) -> Result<()> {
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = WavWriter::new(output, spec)
        .map_err(|e| GptSovitsError::Audio(format!("Failed to create WAV writer: {e}")))?;
    for &sample in samples {
        // Clamp to [-1, 1] and scale to i16 range
        let scaled = (sample.clamp(-1.0, 1.0) * 32767.0) as i16;
        writer
            .write_sample(scaled)
            .map_err(|e| GptSovitsError::Audio(format!("Failed to write sample: {e}")))?;
    }
    writer
        .finalize()
        .map_err(|e| GptSovitsError::Audio(format!("Failed to finalize WAV: {e}")))
}

/// Write audio to WAV bytes (16-bit signed integer, matching `write_wav_file`).
pub fn write_wav_bytes(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    let mut buffer = Cursor::new(Vec::new());
    write_wav(&mut buffer, samples, sample_rate)?;
    Ok(buffer.into_inner())
}

/// Encode audio to base64 WAV format.
pub fn encode_audio_base64(samples: &[f32], sample_rate: u32) -> Result<String> {
    let bytes = write_wav_bytes(samples, sample_rate)?;
    Ok(BASE64_STANDARD.encode(&bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(freq: f64, sample_rate: u32, len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| {
                (2.0 * std::f64::consts::PI * freq * i as f64 / sample_rate as f64).sin() as f32
            })
            .collect()
    }

    #[test]
    fn input_strings_are_classified_by_shape() {
        assert!(matches!(
            AudioInput::from_str("https://example.com/audio.wav"),
            AudioInput::Url(_)
        ));
        assert!(matches!(
            AudioInput::from_str("/path/to/file.wav"),
            AudioInput::FilePath(_)
        ));
        assert!(matches!(
            AudioInput::from_str("data:audio/wav;base64,AAAA"),
            AudioInput::Base64(_)
        ));
        assert!(matches!(
            AudioInput::from_str(&"A".repeat(300)),
            AudioInput::Base64(_)
        ));
        // ftp is not fetched, so it is treated as a path.
        assert!(matches!(
            AudioInput::from_str("ftp://example.com/a.wav"),
            AudioInput::FilePath(_)
        ));
    }

    #[test]
    fn wav_bytes_round_trip_within_one_pcm16_step() {
        let samples = vec![0.0f32, 0.5, -0.5, 1.0, -1.0, 0.25];
        let bytes = write_wav_bytes(&samples, 32000).unwrap();
        let (loaded, sample_rate) = load_wav_bytes(&bytes).unwrap();
        assert_eq!(sample_rate, 32000);
        assert_eq!(loaded.len(), samples.len());
        for (a, b) in loaded.iter().zip(&samples) {
            assert!((a - b).abs() <= 1.0 / 32767.0 + 1e-6, "{a} vs {b}");
        }
        // The same bytes through base64 and a data URL.
        let b64 = encode_audio_base64(&samples, 32000).unwrap();
        let via_url = load_audio(
            AudioInput::Base64(format!("data:audio/wav;base64,{b64}")),
            32000,
        )
        .unwrap();
        assert_eq!(via_url, loaded);
    }

    #[test]
    fn stereo_and_wider_files_are_averaged_to_mono() {
        for channels in [2u16, 3] {
            let spec = WavSpec {
                channels,
                sample_rate: 16000,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let mut cursor = Cursor::new(Vec::new());
            let mut writer = WavWriter::new(&mut cursor, spec).unwrap();
            // Two frames: every channel c of frame f holds 1000 * (f + 1) * (c + 1).
            for frame in 0..2i32 {
                for c in 0..channels as i32 {
                    writer
                        .write_sample((1000 * (frame + 1) * (c + 1)) as i16)
                        .unwrap();
                }
            }
            writer.finalize().unwrap();
            let (mono, _) = load_wav_bytes(&cursor.into_inner()).unwrap();
            let mean = (1..=channels as i32).sum::<i32>() as f32 / channels as f32;
            let expected = [1000.0 * mean / 32768.0, 2000.0 * mean / 32768.0];
            assert_eq!(mono.len(), 2);
            for (a, b) in mono.iter().zip(expected) {
                assert!((a - b).abs() < 1e-6, "{channels} channels: {a} vs {b}");
            }
        }
    }

    #[test]
    fn truncated_and_malformed_wav_data_is_an_error() {
        assert!(load_wav_bytes(b"not a wav file").is_err());
        let bytes = write_wav_bytes(&[0.1; 64], 16000).unwrap();
        // Cut inside the sample data: the header promises more than is there.
        assert!(load_wav_bytes(&bytes[..bytes.len() - 31]).is_err());
        assert!(load_wav_file("/nonexistent/file.wav").is_err());
        assert!(load_audio(AudioInput::Base64("@@@".into()), 16000).is_err());
    }

    #[test]
    fn resampling_keeps_alignment_length_and_amplitude() {
        // 440 Hz is far inside the pass band of every conversion here.
        for (source, target) in [
            (24000u32, 16000u32),
            (24000, 32000),
            (44100, 32000),
            (16000, 48000),
        ] {
            let input = sine(440.0, source, source as usize / 2);
            let out = resample(&input, source, target).unwrap();
            let expected_len =
                (input.len() as u64 * target as u64).div_ceil(source as u64) as usize;
            assert_eq!(out.len(), expected_len, "{source}->{target}");
            let ideal = sine(440.0, target, out.len());
            // Away from the edges, where the signal's abrupt start rings.
            let margin = target as usize / 50;
            let worst = out[margin..out.len() - margin]
                .iter()
                .zip(&ideal[margin..])
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(worst < 1e-4, "{source}->{target}: worst error {worst}");
        }
    }

    #[test]
    fn downsampling_removes_what_the_target_rate_cannot_hold() {
        // 10 kHz cannot exist at 16 kHz; a plain decimator would alias it to 6 kHz.
        let input = sine(10000.0, 48000, 48000);
        let out = resample(&input, 48000, 16000).unwrap();
        let rms = (out[1000..15000].iter().map(|x| x * x).sum::<f32>() / 14000.0).sqrt();
        assert!(rms < 1e-4, "aliased energy {rms}");
        // 3 kHz passes untouched.
        let out = resample(&sine(3000.0, 48000, 48000), 48000, 16000).unwrap();
        let rms = (out[1000..15000].iter().map(|x| x * x).sum::<f32>() / 14000.0).sqrt();
        assert!(
            (rms - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-3,
            "pass-band rms {rms}"
        );
    }

    #[test]
    fn rates_without_a_common_divisor_take_the_untabulated_path() {
        // 16001 and 16000 are coprime: 16000 phases of 16015 taps exceed the table limit.
        let kernel = SincKernel::new(16001, 16000, ResampleFilter::TorchaudioHann);
        assert!(kernel.new * kernel.taps() > 1 << 24);
        let input = sine(200.0, 16001, 1600);
        let out = resample_with(&input, 16001, 16000, ResampleFilter::TorchaudioHann).unwrap();
        assert_eq!(out.len(), 1600);
        let ideal = sine(200.0, 16000, 1600);
        let worst = out[200..1400]
            .iter()
            .zip(&ideal[200..1400])
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(worst < 2e-3, "worst error {worst}");
    }

    #[test]
    fn resampling_edge_cases() {
        assert_eq!(
            resample(&[0.5, -0.5], 16000, 16000).unwrap(),
            vec![0.5, -0.5]
        );
        assert!(resample(&[], 24000, 16000).unwrap().is_empty());
        assert!(resample(&[0.0; 8], 0, 16000).is_err());
        // One sample still produces ceil(1 * 2) outputs.
        assert_eq!(resample(&[1.0], 16000, 32000).unwrap().len(), 2);
    }

    #[test]
    fn bessel_i0_matches_known_values() {
        assert_eq!(bessel_i0(0.0), 1.0);
        assert!((bessel_i0(1.0) - 1.266_065_877_752_008_4).abs() < 1e-14);
        assert!((bessel_i0(10.0) - 2_815.716_628_466_254).abs() < 1e-9);
    }

    #[test]
    fn normalization_scales_the_peak_to_one_and_leaves_silence_alone() {
        let mut samples = vec![0.5f32, -0.25, 0.125];
        normalize_audio(&mut samples);
        assert_eq!(samples, vec![1.0, -0.5, 0.25]);
        let mut silence = vec![0.0f32; 4];
        normalize_audio(&mut silence);
        assert_eq!(silence, vec![0.0; 4]);
    }
}
