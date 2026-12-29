// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! Spectral features computed on the host.
//!
//! GPT-SoVITS conditions on three views of the reference audio:
//!
//! * a linear magnitude spectrogram (32 kHz, FFT 2048, hop 640) for the
//!   reference encoder of every SoVITS version,
//! * a log-mel spectrogram (32 kHz, FFT 1280, hop 320, 100 bins) that the
//!   flow-matching decoders of v4 and V5 continue,
//! * Kaldi filterbank features (16 kHz, 80 bins) for the speaker
//!   verification network of v2Pro.
//!
//! They are small, run once per reference, and are computed here with
//! `rustfft` so that libtorch and MLX receive bit-identical inputs.

use crate::error::{GptSovitsError, Result};
use crate::tensor::Tensor;
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

/// Lowest log-mel value the flow-matching decoders were trained on.
pub const MEL_MIN: f32 = -12.0;
/// Highest log-mel value the flow-matching decoders were trained on.
pub const MEL_MAX: f32 = 2.0;

/// A time-frequency matrix stored row by row: `data[bin * frames + frame]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Spectrogram {
    /// Values, `bins` rows of `frames` entries.
    pub data: Vec<f32>,
    /// Frequency bins (rows).
    pub bins: usize,
    /// Time frames (columns).
    pub frames: usize,
}

impl Spectrogram {
    /// The value of `bin` at `frame`.
    pub fn get(&self, bin: usize, frame: usize) -> f32 {
        self.data[bin * self.frames + frame]
    }

    /// The matrix as a `[1, bins, frames]` float tensor on the host.
    pub fn to_tensor(&self) -> Tensor {
        Tensor::from_f32(&self.data, &[1, self.bins as i64, self.frames as i64])
    }
}

/// Filterbank features stored frame by frame: `data[frame * bins + bin]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Fbank {
    /// Values, `frames` rows of `bins` entries.
    pub data: Vec<f32>,
    /// Time frames (rows).
    pub frames: usize,
    /// Mel bins (columns).
    pub bins: usize,
}

impl Fbank {
    /// The matrix as a `[frames, bins]` float tensor on the host.
    pub fn to_tensor(&self) -> Tensor {
        Tensor::from_f32(&self.data, &[self.frames as i64, self.bins as i64])
    }
}

/// A forward FFT of real frames with reusable buffers.
struct FrameFft {
    fft: Arc<dyn Fft<f32>>,
    buffer: Vec<Complex<f32>>,
    scratch: Vec<Complex<f32>>,
}

impl FrameFft {
    fn new(size: usize) -> Self {
        let fft = FftPlanner::<f32>::new().plan_fft_forward(size);
        let scratch = vec![Complex::default(); fft.get_inplace_scratch_len()];
        Self {
            fft,
            buffer: vec![Complex::default(); size],
            scratch,
        }
    }

    /// Transform `frame * window`, zero-padded to the FFT size, and return
    /// the squared magnitude of the non-negative frequencies.
    fn power(&mut self, frame: impl Iterator<Item = f32>) -> impl Iterator<Item = f32> + '_ {
        let mut filled = 0;
        for (slot, value) in self.buffer.iter_mut().zip(frame) {
            *slot = Complex::new(value, 0.0);
            filled += 1;
        }
        self.buffer[filled..].fill(Complex::default());
        self.fft
            .process_with_scratch(&mut self.buffer, &mut self.scratch);
        self.buffer[..self.buffer.len() / 2 + 1]
            .iter()
            .map(|c| c.re * c.re + c.im * c.im)
    }
}

/// A periodic Hann window of `win` samples centered in `n_fft` samples.
fn hann_window(win: usize, n_fft: usize) -> Vec<f32> {
    let mut window = vec![0f32; n_fft];
    let left = (n_fft - win) / 2;
    for (i, slot) in window[left..left + win].iter_mut().enumerate() {
        let phase = 2.0 * std::f64::consts::PI * i as f64 / win as f64;
        *slot = (0.5 - 0.5 * phase.cos()) as f32;
    }
    window
}

/// Linear magnitude spectrogram as the reference `spectrogram_torch`
/// computes it with `center=False`.
///
/// The signal is extended by reflection with `(n_fft - hop) / 2` samples on
/// each side, so a signal of `n` samples gives `n / hop` frames when `hop`
/// divides `n`. Each value is `sqrt(re² + im² + 1e-8)`.
pub fn spectrogram(wav: &[f32], n_fft: usize, hop: usize, win: usize) -> Result<Spectrogram> {
    if hop == 0 || win == 0 || win > n_fft || hop > n_fft {
        return Err(GptSovitsError::Audio(format!(
            "invalid spectrogram parameters: n_fft {n_fft}, hop {hop}, win {win}"
        )));
    }
    let pad = (n_fft - hop) / 2;
    if wav.len() <= pad {
        return Err(GptSovitsError::Audio(format!(
            "audio of {} samples is too short for a spectrogram (needs more than {pad})",
            wav.len()
        )));
    }
    let n = wav.len();
    // Reflection without repeating the edge sample: [2, 1 | 0, 1, 2 ...].
    let sample = |i: usize| -> f32 {
        if i < pad {
            wav[pad - i]
        } else if i < pad + n {
            wav[i - pad]
        } else {
            wav[2 * n + pad - 2 - i]
        }
    };
    let padded = n + 2 * pad;
    if padded < n_fft {
        return Err(GptSovitsError::Audio(format!(
            "audio of {n} samples is shorter than one frame of {n_fft}"
        )));
    }
    let frames = 1 + (padded - n_fft) / hop;
    let bins = n_fft / 2 + 1;
    let window = hann_window(win, n_fft);
    let mut fft = FrameFft::new(n_fft);
    let mut data = vec![0f32; bins * frames];
    for frame in 0..frames {
        let start = frame * hop;
        let windowed = window
            .iter()
            .enumerate()
            .map(|(i, w)| sample(start + i) * w);
        for (bin, power) in fft.power(windowed).enumerate() {
            data[bin * frames + frame] = (power + 1e-8).sqrt();
        }
    }
    Ok(Spectrogram { data, bins, frames })
}

/// Parameters of a log-mel spectrogram.
#[derive(Debug, Clone, PartialEq)]
pub struct MelConfig {
    /// Sample rate of the audio.
    pub sample_rate: u32,
    /// FFT size.
    pub n_fft: usize,
    /// Samples between frames.
    pub hop: usize,
    /// Window length.
    pub win: usize,
    /// Number of mel bins.
    pub n_mels: usize,
    /// Lowest filter edge in Hz.
    pub fmin: f64,
    /// Highest filter edge in Hz. `None` is half the sample rate.
    pub fmax: Option<f64>,
}

impl MelConfig {
    /// The mel the v4 and V5 decoders use: 32 kHz, FFT 1280, hop 320, 100 bins.
    pub fn v4() -> Self {
        Self {
            sample_rate: 32000,
            n_fft: 1280,
            hop: 320,
            win: 1280,
            n_mels: 100,
            fmin: 0.0,
            fmax: None,
        }
    }
}

/// Hz to mel on the Slaney scale: linear up to 1 kHz, logarithmic above.
fn hz_to_mel(hz: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    if hz >= MIN_LOG_HZ {
        MIN_LOG_HZ / F_SP + (hz / MIN_LOG_HZ).ln() / (6.4f64.ln() / 27.0)
    } else {
        hz / F_SP
    }
}

/// Mel to Hz on the Slaney scale.
fn mel_to_hz(mel: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    let min_log_mel = MIN_LOG_HZ / F_SP;
    if mel >= min_log_mel {
        MIN_LOG_HZ * ((6.4f64.ln() / 27.0) * (mel - min_log_mel)).exp()
    } else {
        mel * F_SP
    }
}

/// Triangular mel filters, `n_mels` rows of `n_fft / 2 + 1` weights, as
/// `librosa.filters.mel` builds them (Slaney scale, area-normalized).
pub fn mel_filterbank(
    sample_rate: u32,
    n_fft: usize,
    n_mels: usize,
    fmin: f64,
    fmax: Option<f64>,
) -> Vec<f32> {
    let bins = n_fft / 2 + 1;
    let fmax = fmax.unwrap_or(sample_rate as f64 / 2.0);
    let (mel_min, mel_max) = (hz_to_mel(fmin), hz_to_mel(fmax));
    // n_mels + 2 band edges, evenly spaced in mel.
    let edges: Vec<f64> = (0..n_mels + 2)
        .map(|i| mel_to_hz(mel_min + (mel_max - mel_min) * i as f64 / (n_mels + 1) as f64))
        .collect();
    let mut weights = vec![0f32; n_mels * bins];
    for m in 0..n_mels {
        let (left, center, right) = (edges[m], edges[m + 1], edges[m + 2]);
        let norm = 2.0 / (right - left);
        for bin in 0..bins {
            let freq = bin as f64 * sample_rate as f64 / n_fft as f64;
            let rising = (freq - left) / (center - left);
            let falling = (right - freq) / (right - center);
            weights[m * bins + bin] = (rising.min(falling).max(0.0) * norm) as f32;
        }
    }
    weights
}

/// Log-mel spectrogram as the reference `mel_spectrogram_torch` computes it:
/// the magnitude [`spectrogram`] through [`mel_filterbank`], then
/// `ln(max(x, 1e-5))`. Not normalized; see [`norm_mel`].
pub fn mel_spectrogram(wav: &[f32], config: &MelConfig) -> Result<Spectrogram> {
    let linear = spectrogram(wav, config.n_fft, config.hop, config.win)?;
    let filters = mel_filterbank(
        config.sample_rate,
        config.n_fft,
        config.n_mels,
        config.fmin,
        config.fmax,
    );
    let (bins, frames) = (linear.bins, linear.frames);
    let mut data = vec![0f32; config.n_mels * frames];
    for (m, row) in data.chunks_exact_mut(frames).enumerate() {
        let weights = &filters[m * bins..(m + 1) * bins];
        for (bin, &weight) in weights.iter().enumerate() {
            if weight != 0.0 {
                let source = &linear.data[bin * frames..(bin + 1) * frames];
                for (acc, &value) in row.iter_mut().zip(source) {
                    *acc += weight * value;
                }
            }
        }
        for value in row.iter_mut() {
            *value = value.max(1e-5).ln();
        }
    }
    Ok(Spectrogram {
        data,
        bins: config.n_mels,
        frames,
    })
}

/// Map log-mel values from `[MEL_MIN, MEL_MAX]` to `[-1, 1]`, the range the
/// flow-matching decoders work in.
pub fn norm_mel(values: &mut [f32]) {
    for value in values {
        *value = (*value - MEL_MIN) / (MEL_MAX - MEL_MIN) * 2.0 - 1.0;
    }
}

/// Inverse of [`norm_mel`]: back to log-mel values for the vocoder.
pub fn denorm_mel(values: &mut [f32]) {
    for value in values {
        *value = (*value + 1.0) / 2.0 * (MEL_MAX - MEL_MIN) + MEL_MIN;
    }
}

/// Sample rate [`kaldi_fbank`] expects.
pub const FBANK_SAMPLE_RATE: u32 = 16000;
/// Mel bins [`kaldi_fbank`] produces.
pub const FBANK_BINS: usize = 80;
const FBANK_WINDOW: usize = 400; // 25 ms
const FBANK_SHIFT: usize = 160; // 10 ms
const FBANK_FFT: usize = 512;
const FBANK_LOW_HZ: f64 = 20.0;
const FBANK_PREEMPHASIS: f32 = 0.97;

/// Kaldi's mel scale.
fn kaldi_mel(hz: f64) -> f64 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

/// Kaldi's triangular filters: `FBANK_BINS` rows over the first
/// `FBANK_FFT / 2` FFT bins (the Nyquist bin gets no weight).
fn kaldi_mel_banks() -> Vec<f32> {
    let fft_bins = FBANK_FFT / 2;
    let bin_width = FBANK_SAMPLE_RATE as f64 / FBANK_FFT as f64;
    let mel_low = kaldi_mel(FBANK_LOW_HZ);
    let mel_high = kaldi_mel(FBANK_SAMPLE_RATE as f64 / 2.0);
    let delta = (mel_high - mel_low) / (FBANK_BINS + 1) as f64;
    let mut banks = vec![0f32; FBANK_BINS * fft_bins];
    for m in 0..FBANK_BINS {
        let left = mel_low + m as f64 * delta;
        let center = left + delta;
        let right = center + delta;
        for bin in 0..fft_bins {
            let mel = kaldi_mel(bin_width * bin as f64);
            let rising = (mel - left) / (center - left);
            let falling = (right - mel) / (right - center);
            banks[m * fft_bins + bin] = rising.min(falling).max(0.0) as f32;
        }
    }
    banks
}

/// Kaldi-compatible log mel filterbank features for the speaker
/// verification network: `fbank(num_mel_bins=80, sample_frequency=16000,
/// dither=0)` with Kaldi's other defaults.
///
/// Frames are 25 ms every 10 ms without padding at the edges. Each frame has
/// its mean removed, is pre-emphasized (0.97), shaped by a Povey window and
/// zero-padded to 512 samples; the power spectrum goes through 80 triangular
/// filters from 20 Hz to 8 kHz and the natural log is taken.
///
/// `wav16k` is mono audio at 16 kHz in `[-1, 1]`, the scale the reference
/// implementation feeds (not Kaldi's 16-bit integer scale).
pub fn kaldi_fbank(wav16k: &[f32]) -> Result<Fbank> {
    if wav16k.len() < FBANK_WINDOW {
        return Err(GptSovitsError::Audio(format!(
            "audio of {} samples at 16 kHz is shorter than one 25 ms frame",
            wav16k.len()
        )));
    }
    let frames = 1 + (wav16k.len() - FBANK_WINDOW) / FBANK_SHIFT;
    let fft_bins = FBANK_FFT / 2;
    let banks = kaldi_mel_banks();
    // Povey window: a symmetric Hann window raised to 0.85.
    let window: Vec<f32> = (0..FBANK_WINDOW)
        .map(|i| {
            let phase = 2.0 * std::f64::consts::PI * i as f64 / (FBANK_WINDOW - 1) as f64;
            (0.5 - 0.5 * phase.cos()).powf(0.85) as f32
        })
        .collect();
    let mut fft = FrameFft::new(FBANK_FFT);
    let mut frame = vec![0f32; FBANK_WINDOW];
    let mut power = vec![0f32; fft_bins];
    let mut data = vec![0f32; frames * FBANK_BINS];
    for index in 0..frames {
        let row = &mut data[index * FBANK_BINS..(index + 1) * FBANK_BINS];
        let source = &wav16k[index * FBANK_SHIFT..index * FBANK_SHIFT + FBANK_WINDOW];
        let mean = source.iter().sum::<f32>() / FBANK_WINDOW as f32;
        // Pre-emphasis uses the previous sample of the frame; the first
        // sample is its own predecessor.
        let mut previous = source[0] - mean;
        for (slot, (&x, &w)) in frame.iter_mut().zip(source.iter().zip(&window)) {
            let centered = x - mean;
            *slot = (centered - FBANK_PREEMPHASIS * previous) * w;
            previous = centered;
        }
        for (slot, value) in power.iter_mut().zip(fft.power(frame.iter().copied())) {
            *slot = value;
        }
        for (m, out) in row.iter_mut().enumerate() {
            let weights = &banks[m * fft_bins..(m + 1) * fft_bins];
            let energy: f32 = weights.iter().zip(&power).map(|(w, p)| w * p).sum();
            *out = energy.max(f32::EPSILON).ln();
        }
    }
    Ok(Fbank {
        data,
        frames,
        bins: FBANK_BINS,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(freq: f64, sample_rate: u32, len: usize, amplitude: f64) -> Vec<f32> {
        (0..len)
            .map(|i| {
                (amplitude
                    * (2.0 * std::f64::consts::PI * freq * i as f64 / sample_rate as f64).sin())
                    as f32
            })
            .collect()
    }

    #[test]
    fn spectrogram_of_a_sine_peaks_at_its_bin_with_the_window_gain() {
        // Bin 8 of a 64-point FFT at 6400 Hz is 800 Hz.
        let wav = sine(800.0, 6400, 640, 0.5);
        let spec = spectrogram(&wav, 64, 16, 64).unwrap();
        assert_eq!((spec.bins, spec.frames), (33, 640 / 16));
        // A Hann window sums to n / 2, and a real sine puts half its
        // amplitude in the positive frequency: 0.5 / 2 * 32 = 8.
        for frame in 2..spec.frames - 2 {
            let column: Vec<f32> = (0..spec.bins).map(|b| spec.get(b, frame)).collect();
            let peak = (0..spec.bins)
                .max_by(|&a, &b| column[a].total_cmp(&column[b]))
                .unwrap();
            assert_eq!(peak, 8);
            assert!((column[8] - 8.0).abs() < 1e-3, "{}", column[8]);
            // Hann leaks into the two neighbours at half the peak, and nowhere else.
            assert!((column[7] - 4.0).abs() < 1e-3 && (column[9] - 4.0).abs() < 1e-3);
            assert!(column[20] < 1e-3);
        }
    }

    #[test]
    fn spectrogram_of_silence_is_the_floor_and_frames_follow_the_hop() {
        let spec = spectrogram(&vec![0.0; 6400], 2048, 640, 2048).unwrap();
        assert_eq!((spec.bins, spec.frames), (1025, 10));
        assert!(spec.data.iter().all(|&v| (v - 1e-4).abs() < 1e-9));
        // One sample short of a multiple of the hop loses the last frame.
        assert_eq!(
            spectrogram(&vec![0.0; 6399], 2048, 640, 2048)
                .unwrap()
                .frames,
            9
        );
        crate::tensor::Device::select("cpu").unwrap();
        let tensor = spec.to_tensor();
        assert_eq!(tensor.size(), vec![1, 1025, 10]);
        assert_eq!(tensor.to_vec_f32(), spec.data);
    }

    #[test]
    fn spectrogram_reflects_the_edges_without_repeating_them() {
        // n_fft 8, hop 2 pads 3 samples per side: [3,2,1 | 0..=9 | 8,7,6].
        // A rectangular view is not available, so check through the DC bin
        // of a window-weighted sum computed by hand.
        let wav: Vec<f32> = (0..10).map(|i| i as f32).collect();
        let spec = spectrogram(&wav, 8, 2, 8).unwrap();
        assert_eq!(spec.frames, 1 + (16 - 8) / 2);
        let window = hann_window(8, 8);
        let padded = [
            3.0, 2.0, 1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 8.0, 7.0, 6.0,
        ];
        for frame in 0..spec.frames {
            let dc: f32 = (0..8).map(|i| padded[frame * 2 + i] * window[i]).sum();
            assert!(
                (spec.get(0, frame) - dc.abs()).abs() < 1e-4,
                "frame {frame}"
            );
        }
    }

    #[test]
    fn a_short_window_is_centered_in_the_fft_frame() {
        let window = hann_window(4, 8);
        assert_eq!(&window[..2], &[0.0, 0.0]);
        assert_eq!(&window[6..], &[0.0, 0.0]);
        // Periodic Hann of length 4: 0, 0.5, 1, 0.5.
        for (got, want) in window[2..6].iter().zip([0.0, 0.5, 1.0, 0.5]) {
            assert!((got - want).abs() < 1e-7);
        }
    }

    #[test]
    fn spectrogram_rejects_parameters_and_lengths_it_cannot_handle() {
        assert!(spectrogram(&[0.0; 100], 2048, 640, 2048).is_err()); // shorter than the padding
        assert!(spectrogram(&[0.0; 4000], 1024, 0, 1024).is_err());
        assert!(spectrogram(&[0.0; 4000], 1024, 256, 2048).is_err());
        assert!(kaldi_fbank(&[0.0; 399]).is_err());
    }

    #[test]
    fn slaney_scale_is_linear_then_logarithmic_and_round_trips() {
        assert!((hz_to_mel(1000.0) - 15.0).abs() < 1e-12);
        assert!((hz_to_mel(500.0) - 7.5).abs() < 1e-12);
        // 6.4 kHz is 27 log steps above 1 kHz.
        assert!((hz_to_mel(6400.0) - 42.0).abs() < 1e-9);
        for hz in [0.0, 123.0, 999.0, 1000.0, 4321.0, 16000.0] {
            assert!((mel_to_hz(hz_to_mel(hz)) - hz).abs() < 1e-6 * hz.max(1.0));
        }
    }

    #[test]
    fn mel_filters_are_triangles_of_unit_area() {
        // A long FFT samples every triangle finely enough to measure it.
        let (sample_rate, n_fft, n_mels) = (32000, 16384, 100);
        let bins = n_fft / 2 + 1;
        let filters = mel_filterbank(sample_rate, n_fft, n_mels, 0.0, None);
        assert_eq!(filters.len(), n_mels * bins);
        let hz_per_bin = sample_rate as f64 / n_fft as f64;
        for m in 0..n_mels {
            let row = &filters[m * bins..(m + 1) * bins];
            assert!(row.iter().all(|&w| w >= 0.0));
            // Slaney normalization: each filter integrates to 1 over Hz.
            let area: f64 = row.iter().map(|&w| w as f64 * hz_per_bin).sum();
            assert!((area - 1.0).abs() < 0.01, "filter {m}: area {area}");
            // One contiguous bump.
            let support: Vec<usize> = (0..bins).filter(|&b| row[b] > 0.0).collect();
            assert_eq!(support.len(), support[support.len() - 1] - support[0] + 1);
        }
        // The first filter starts at DC, the last ends at Nyquist.
        assert_eq!(filters[0], 0.0);
        assert_eq!(filters[99 * bins + bins - 1], 0.0);
        // The peak of a filter is 2 / (its width in Hz): band 0 spans two
        // steps of the linear part of the scale.
        let step = hz_to_mel(16000.0) / 101.0 * (200.0 / 3.0);
        let peak = filters[..bins].iter().cloned().fold(0f32, f32::max) as f64;
        assert!(
            (peak - 1.0 / step).abs() < 0.02 / step,
            "{peak} vs {}",
            1.0 / step
        );
    }

    #[test]
    fn mel_of_silence_is_the_log_floor_and_normalization_inverts() {
        let mel = mel_spectrogram(&vec![0.0; 3200], &MelConfig::v4()).unwrap();
        assert_eq!((mel.bins, mel.frames), (100, 10));
        assert!(mel.data.iter().all(|&v| (v - 1e-5f32.ln()).abs() < 1e-6));

        let mut values = vec![MEL_MIN, -5.0, MEL_MAX];
        norm_mel(&mut values);
        assert!(
            (values[0] + 1.0).abs() < 1e-6
                && (values[1] - 0.0).abs() < 1e-6
                && (values[2] - 1.0).abs() < 1e-6
        );
        denorm_mel(&mut values);
        for (got, want) in values.iter().zip([MEL_MIN, -5.0, MEL_MAX]) {
            assert!((got - want).abs() < 1e-5);
        }
    }

    #[test]
    fn a_tone_lands_in_the_mel_bin_that_covers_it() {
        let config = MelConfig::v4();
        let mel = mel_spectrogram(&sine(2000.0, 32000, 32000, 0.5), &config).unwrap();
        let frame = mel.frames / 2;
        let peak = (0..mel.bins)
            .max_by(|&a, &b| mel.get(a, frame).total_cmp(&mel.get(b, frame)))
            .unwrap();
        // Band centers are evenly spaced in mel between 0 and Nyquist.
        let center = |m: usize| mel_to_hz(hz_to_mel(16000.0) * (m + 1) as f64 / 101.0);
        assert!(
            center(peak - 1) < 2000.0 && 2000.0 < center(peak + 1),
            "peak bin {peak}"
        );
    }

    #[test]
    fn kaldi_banks_span_20_hz_to_nyquist_with_unit_peaks() {
        let banks = kaldi_mel_banks();
        let fft_bins = FBANK_FFT / 2;
        // Below 20 Hz nothing: bin 0 (0 Hz) has no weight anywhere.
        assert!((0..FBANK_BINS).all(|m| banks[m * fft_bins] == 0.0));
        for m in [0, 40, 79] {
            let row = &banks[m * fft_bins..(m + 1) * fft_bins];
            let peak = row.iter().cloned().fold(0f32, f32::max);
            assert!(peak <= 1.0 && row.iter().all(|&w| w >= 0.0));
        }
        // High filters are wide enough to nearly reach their unit peak.
        let top = &banks[79 * fft_bins..];
        assert!(top.iter().cloned().fold(0f32, f32::max) > 0.9);
    }

    #[test]
    fn fbank_frame_count_floor_and_dc_removal() {
        // 400 samples give one frame; every further 160 another.
        assert_eq!(kaldi_fbank(&[0.0; 400]).unwrap().frames, 1);
        assert_eq!(kaldi_fbank(&[0.0; 559]).unwrap().frames, 1);
        assert_eq!(kaldi_fbank(&[0.0; 560]).unwrap().frames, 2);
        // Silence and a constant offset both come out at the log floor.
        for level in [0.0f32, 0.3] {
            let fbank = kaldi_fbank(&vec![level; 1600]).unwrap();
            assert_eq!(fbank.bins, 80);
            assert!(
                fbank
                    .data
                    .iter()
                    .all(|&v| (v - f32::EPSILON.ln()).abs() < 1e-4),
                "level {level}"
            );
        }
        crate::tensor::Device::select("cpu").unwrap();
        assert_eq!(
            kaldi_fbank(&[0.0; 1600]).unwrap().to_tensor().size(),
            vec![8, 80]
        );
    }

    #[test]
    fn fbank_scales_with_the_square_of_the_amplitude() {
        let quiet = kaldi_fbank(&sine(1000.0, 16000, 1600, 0.1)).unwrap();
        let loud = kaldi_fbank(&sine(1000.0, 16000, 1600, 0.2)).unwrap();
        // Doubling the amplitude adds ln(4) wherever the tone dominates.
        let frame = 4;
        let peak = (0..80)
            .max_by(|&a, &b| quiet.data[frame * 80 + a].total_cmp(&quiet.data[frame * 80 + b]))
            .unwrap();
        let gain = loud.data[frame * 80 + peak] - quiet.data[frame * 80 + peak];
        assert!((gain - 4f32.ln()).abs() < 1e-3, "{gain}");
        // 1 kHz is mel 1000; the filter centered nearest to it wins.
        let delta = (kaldi_mel(8000.0) - kaldi_mel(20.0)) / 81.0;
        let expected = ((kaldi_mel(1000.0) - kaldi_mel(20.0)) / delta).round() as usize - 1;
        assert_eq!(peak, expected);
    }
}
