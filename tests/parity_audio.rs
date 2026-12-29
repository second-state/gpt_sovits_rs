// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! Audio features, the HuBERT encoder and the speaker network against the
//! original PyTorch implementation.
//!
//! See `tests/common/mod.rs` for what these tests need and how they skip.
//! The resampler checks additionally need `audio_resample.safetensors` from
//! `scripts/make_golden_audio.py`.

mod common;

use common::*;
use gpt_sovits_rs::audio::features::{kaldi_fbank, mel_spectrogram, spectrogram, MelConfig};
use gpt_sovits_rs::audio::{load_wav_file, resample, resample_with, ResampleFilter};
use gpt_sovits_rs::audio_encoder::CnHubert;
use gpt_sovits_rs::speaker_encoder::SpeakerEncoder;
use gpt_sovits_rs::tensor::Tensor;

/// Signal-to-noise ratio of `got` against `want` in dB.
fn snr_db(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len(), "lengths differ");
    let signal: f64 = want.iter().map(|&x| (x as f64).powi(2)).sum();
    let noise: f64 = got
        .iter()
        .zip(want)
        .map(|(&a, &b)| ((a - b) as f64).powi(2))
        .sum();
    10.0 * (signal / noise.max(1e-300)).log10()
}

/// Require host values to match a reference within `tolerance` relative to
/// the reference's largest magnitude.
fn assert_values(what: &str, got: &[f32], want: &[f32], tolerance: f32) {
    let (diff, scale) = max_diff(got, want);
    eprintln!("{what}: max diff {diff:.3e} (reference magnitude {scale:.3e})");
    assert!(
        diff <= tolerance * scale,
        "{what}: max diff {diff:.3e} exceeds {tolerance:.1e} of {scale:.3e}"
    );
}

fn reference_clip() -> String {
    format!(
        "{}/reference_audio/vivian_zh.wav",
        env!("CARGO_MANIFEST_DIR")
    )
}

#[test]
fn linear_spectrogram_matches_the_reference() {
    let Some((_, golden)) = dirs() else { return };
    let g = Golden::load(&golden, "common");
    let _ = device();
    let spec = spectrogram(&g.f32("wav32k"), 2048, 640, 2048).unwrap();
    assert_eq!((spec.bins, spec.frames), (1025, 423));
    assert_close("spectrogram", &spec.to_tensor(), &g, "spec", 2e-5);
}

#[test]
fn log_mel_matches_the_reference() {
    let Some((_, golden)) = dirs() else { return };
    let g = Golden::load(&golden, "common");
    let _ = device();
    let mel = mel_spectrogram(&g.f32("wav32k"), &MelConfig::v4()).unwrap();
    assert_eq!((mel.bins, mel.frames), (100, 847));
    // Log values: the difference is absolute, against a range of about 14.
    assert_close("log-mel", &mel.to_tensor(), &g, "mel_v4", 2e-4);
}

#[test]
fn kaldi_fbank_matches_the_reference() {
    let Some((_, golden)) = dirs() else { return };
    let g = Golden::load(&golden, "common");
    let _ = device();
    let fbank = kaldi_fbank(&g.f32("sv_wav16k")).unwrap();
    assert_eq!((fbank.frames, fbank.bins), (846, 80));
    assert_close("fbank", &fbank.to_tensor(), &g, "sv_fbank", 2e-4);
}

#[test]
fn resampler_reproduces_torchaudio_with_both_filters() {
    let Some((_, golden)) = dirs() else { return };
    if !golden.join("audio_resample.safetensors").exists() {
        eprintln!("skipped: needs audio_resample.safetensors (see scripts/make_golden_audio.py)");
        return;
    }
    let g = Golden::load(&golden, "audio_resample");
    let raw = g.f32("raw");
    let rate = g.i64("sample_rate")[0] as u32;

    let (file, file_rate) = load_wav_file(&reference_clip()).unwrap();
    assert_eq!(file_rate, rate);
    assert_values("wav decoding", &file, &raw, 1e-7);

    let hann = ResampleFilter::TorchaudioHann;
    let kaiser = ResampleFilter::KaiserBest;
    let cases = [
        ("hann 24k->16k", &raw, rate, 16000, hann, "hann_16k"),
        ("hann 24k->32k", &raw, rate, 32000, hann, "hann_32k"),
        ("hann 24k->44.1k", &raw, rate, 44100, hann, "hann_44k"),
        ("kaiser 24k->16k", &raw, rate, 16000, kaiser, "kaiser_16k"),
        ("kaiser 24k->32k", &raw, rate, 32000, kaiser, "kaiser_32k"),
    ];
    for (what, input, from, to, filter, name) in cases {
        let got = resample_with(input, from, to, filter).unwrap();
        let want = g.f32(name);
        eprintln!("{what}: SNR {:.1} dB", snr_db(&got, &want));
        assert_values(what, &got, &want, 2e-6);
    }
    let at_44k = g.f32("hann_44k");
    for (what, filter, name) in [
        ("hann 44.1k->32k", hann, "hann_44k_to_32k"),
        ("kaiser 44.1k->32k", kaiser, "kaiser_44k_to_32k"),
    ] {
        let got = resample_with(&at_44k, 44100, 32000, filter).unwrap();
        assert_values(what, &got, &g.f32(name), 2e-6);
    }
}

#[test]
fn reference_audio_pipeline_from_the_file_matches_upstream() {
    let Some((_, golden)) = dirs() else { return };
    let g = Golden::load(&golden, "common");
    let _ = device();
    let (raw, rate) = load_wav_file(&reference_clip()).unwrap();

    // Upstream resamples with torchaudio's default filter for the
    // spectrogram and the speaker embedding; that filter reproduces it.
    let wav32k = resample_with(&raw, rate, 32000, ResampleFilter::TorchaudioHann).unwrap();
    assert_values(
        "file -> 32 kHz (torchaudio filter)",
        &wav32k,
        &g.f32("wav32k"),
        2e-6,
    );
    let sv16k = resample_with(&wav32k, 32000, 16000, ResampleFilter::TorchaudioHann).unwrap();
    assert_values(
        "32 kHz -> 16 kHz (torchaudio filter)",
        &sv16k,
        &g.f32("sv_wav16k"),
        2e-6,
    );
    let spec = spectrogram(&wav32k, 2048, 640, 2048).unwrap();
    assert_close("file -> spectrogram", &spec.to_tensor(), &g, "spec", 5e-5);

    // The default filter is a different (sharper) low-pass, so it can only
    // be close: to torchaudio's Hann output at 32 kHz and to librosa's
    // soxr output at 16 kHz.
    let best32k = resample(&raw, rate, 32000).unwrap();
    let snr32 = snr_db(&best32k, &g.f32("wav32k"));
    let best16k = resample(&raw, rate, 16000).unwrap();
    let snr16 = snr_db(&best16k, &g.f32("wav16k"));
    eprintln!("default resampler vs torchaudio at 32 kHz: SNR {snr32:.1} dB");
    eprintln!("default resampler vs librosa (soxr_hq) at 16 kHz: SNR {snr16:.1} dB");
    assert!(snr32 > 30.0 && snr16 > 30.0, "{snr32} {snr16}");
}

#[test]
fn hubert_matches_the_reference_at_every_stage() {
    let Some((models, golden)) = dirs() else {
        return;
    };
    let g = Golden::load(&golden, "common");
    let (mut w, _) = weights(&models, "chinese-hubert-base/pytorch_model.bin");
    let model = CnHubert::load(&mut w).unwrap();
    w.finish().unwrap();

    let wav = g.f32("ssl_input");
    assert_eq!(model.frames(wav.len()), 453);
    assert_eq!(model.frames(399), 0);
    assert_eq!(model.frames(400), 1);
    let wav = Tensor::from_f32(&wav, &[1, wav.len() as i64]).to_device(device());

    let features = model.extract_features(&wav);
    assert_close("hubert conv features", &features, &g, "ssl_conv", 1e-4);
    let projected = model.project(&features);
    assert_close("hubert projection", &projected, &g, "ssl_proj_in", 1e-4);
    let hidden = model.forward(&wav);
    assert_close("hubert hidden states", &hidden, &g, "ssl", 2e-3);

    // The stages compose: the transformer on the reference's own projection.
    let from_reference = model
        .encode(&g.tensor("ssl_proj_in", device()))
        .transpose(1, 2);
    assert_close("hubert transformer alone", &from_reference, &g, "ssl", 2e-3);
}

#[test]
fn speaker_embedding_matches_the_reference() {
    let Some((models, golden)) = dirs() else {
        return;
    };
    let g = Golden::load(&golden, "common");
    let (mut w, _) = weights(&models, "sv/pretrained_eres2netv2w24s4ep4.ckpt");
    let model = SpeakerEncoder::load(&mut w).unwrap();
    w.finish().unwrap();

    let embedding = model.forward(&g.tensor("sv_fbank", device()));
    assert_close(
        "speaker embedding (reference fbank)",
        &embedding,
        &g,
        "sv_emb",
        1e-3,
    );
    let embedding = model.embed(&g.f32("sv_wav16k")).unwrap();
    assert_close(
        "speaker embedding (from audio)",
        &embedding,
        &g,
        "sv_emb",
        1e-3,
    );

    // Too little audio is an error, not a crash in the network.
    assert!(model.embed(&[0.0; 1000]).is_err());
}
