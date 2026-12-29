// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! Each ported module against the original PyTorch implementation.
//!
//! See `tests/common/mod.rs` for what these tests need and how they skip.

mod common;

use common::*;
use gpt_sovits_rs::config::T2SConfig;
use gpt_sovits_rs::inference::T2SModel;

#[test]
fn t2s_logits_follow_the_reference_at_every_step() {
    let Some((models, golden)) = dirs() else {
        return;
    };
    let g = Golden::load(&golden, "t2s");
    let (mut w, config) = weights(&models, "s1v3.ckpt");
    let config = T2SConfig::from_checkpoint(&config).unwrap();
    assert_eq!(config, T2SConfig::default());
    let model = T2SModel::load(&mut w, config).unwrap();
    w.finish().unwrap();

    let phones = g.i64("phones");
    let prompt = g.i64("prompt");
    let generated = g.i64("generated");
    let logits = g.f32("logits");
    let vocab = 1025;
    assert_eq!(logits.len(), (generated.len() + 1) * vocab);

    // Teacher forcing: feed the reference's tokens, compare the logits.
    let (mut state, mut got) = model
        .start(&phones, &g.tensor("bert", device()), &prompt)
        .unwrap();
    let mut worst = 0f32;
    for step in 0..=generated.len() {
        let want = &logits[step * vocab..(step + 1) * vocab];
        let (diff, scale) = max_diff(&got, want);
        worst = worst.max(diff / scale);
        assert!(
            diff <= 2e-3 * scale,
            "step {step}: diff {diff:.3e} of {scale:.3e}"
        );
        if step < generated.len() {
            got = state.step(generated[step]);
        }
    }
    eprintln!(
        "t2s: worst relative logit difference {worst:.3e} over {} steps",
        generated.len() + 1
    );
    assert_eq!(state.generated(), generated.len());
}

mod sovits {
    use super::*;
    use gpt_sovits_rs::config::{ModelVersion, SovitsConfig};
    use gpt_sovits_rs::tensor::DType;
    use gpt_sovits_rs::vocoder::Sovits;
    use gpt_sovits_rs::weights::Weights;

    pub fn file(version: ModelVersion) -> &'static str {
        match version {
            ModelVersion::V2Pro => "v2Pro/s2Gv2Pro.pth",
            ModelVersion::V2ProPlus => "v2Pro/s2Gv2ProPlus.pth",
            ModelVersion::V4 => "gsv-v4-pretrained/s2Gv4.pth",
            ModelVersion::V5Dev => "gsv-v5-pretrained/s2Gv5dev.pth",
            ModelVersion::V5Turbo => "gsv-v5-pretrained/s2Gv5turbo.pth",
        }
    }

    /// Load a model and require every tensor of its checkpoints to be used.
    pub fn load(models: &std::path::Path, version: ModelVersion) -> Sovits {
        let c = checkpoint(models, file(version));
        assert_eq!(ModelVersion::detect(&c, file(version)).unwrap(), version);
        let config = SovitsConfig::from_checkpoint(&c.config, version).unwrap();
        let mut w = Weights::new(c.tensors, device(), DType::Float32, file(version)).keep_half();
        let model = if version.is_vits() {
            Sovits::load(&mut w, config, None).unwrap()
        } else {
            let dir = if version.is_v5() {
                "gsv-v5-pretrained"
            } else {
                "gsv-v4-pretrained"
            };
            let (mut v, _) = weights(models, &format!("{dir}/vocoder.pth"));
            let model = Sovits::load(&mut w, config, Some(&mut v)).unwrap();
            v.finish().unwrap();
            model
        };
        w.finish().unwrap();
        model
    }

    fn vits(version: ModelVersion) {
        let Some((models, golden)) = dirs() else {
            return;
        };
        let common = Golden::load(&golden, "common");
        let g = Golden::load(&golden, version.as_str());
        let model = load(&models, version);
        let dev = device();
        let name = version.as_str();

        // Reference audio -> tokens. Codes are discrete, so they must be equal.
        let prompt = model.extract_latent(&common.tensor("ssl", dev));
        assert_eq!(prompt, g.i64("prompt"), "{name}: prompt tokens");

        let style = model
            .style(
                &common.tensor("spec", dev),
                Some(&common.tensor("sv_emb", dev)),
            )
            .unwrap();
        assert_close(&format!("{name} style"), &style, &g, "ge", 1e-4);

        let codes = g.i64("semantic");
        let phones = common.i64("tgt_phones");
        for (speed, noise, wav) in [(1.0, "noise", "wav"), (1.25, "noise_speed", "wav_speed")] {
            let eps = g.f32(noise);
            let got = model
                .decode_vits(&codes, &phones, &style, speed, 0.5, &mut |n| {
                    assert_eq!(n, eps.len());
                    eps.clone()
                })
                .unwrap()
                .reshape(&[-1]);
            assert_close(
                &format!("{name} waveform at speed {speed}"),
                &got,
                &g,
                wav,
                2e-3,
            );
        }
    }

    #[test]
    fn v2pro_waveform_matches_the_reference() {
        vits(ModelVersion::V2Pro);
    }

    #[test]
    fn v2proplus_waveform_matches_the_reference() {
        vits(ModelVersion::V2ProPlus);
    }
}

/// The reference clip processed from the WAV file on, as `model.rs` does it.
mod reference_clip {
    use super::*;
    use gpt_sovits_rs::audio::features::spectrogram;
    use gpt_sovits_rs::audio::{load_wav_file, resample, resample_with, ResampleFilter};
    use gpt_sovits_rs::audio_encoder::CnHubert;
    use gpt_sovits_rs::config::ModelVersion;
    use gpt_sovits_rs::speaker_encoder::SpeakerEncoder;
    use gpt_sovits_rs::tensor::Tensor;

    #[test]
    fn tokens_and_style_from_the_wav_file_agree_with_the_reference() {
        let Some((models, golden)) = dirs() else {
            return;
        };
        let g = Golden::load(&golden, "v2Pro");
        let dev = device();
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/reference_audio/vivian_zh.wav");
        let (samples, rate) = load_wav_file(path).unwrap();

        let (mut w, _) = weights(&models, "chinese-hubert-base/pytorch_model.bin");
        let hubert = CnHubert::load(&mut w).unwrap();
        w.finish().unwrap();
        let sovits = sovits::load(&models, ModelVersion::V2Pro);

        // The reference resamples this path with a different filter, so a few
        // tokens at phone boundaries may differ; most must agree.
        let mut wav16k = resample(&samples, rate, 16000).unwrap();
        wav16k.resize(wav16k.len() + 9600, 0.0);
        let input = Tensor::from_f32(&wav16k, &[1, wav16k.len() as i64]).to_device(dev);
        let codes = sovits.extract_latent(&hubert.forward(&input));
        let want = g.i64("prompt");
        assert_eq!(codes.len(), want.len());
        let same = codes.iter().zip(&want).filter(|(a, b)| a == b).count();
        eprintln!("prompt tokens from the file: {same}/{} equal", want.len());
        assert!(
            same * 100 >= want.len() * 90,
            "only {same}/{} tokens agree",
            want.len()
        );

        // This path uses the same filter as the reference and must match closely.
        let hann = ResampleFilter::TorchaudioHann;
        let wav32k = resample_with(&samples, rate, 32000, hann).unwrap();
        let spec = spectrogram(&wav32k, 2048, 640, 2048).unwrap().to_tensor();
        let (mut w, _) = weights(&models, "sv/pretrained_eres2netv2w24s4ep4.ckpt");
        let speaker = SpeakerEncoder::load(&mut w).unwrap();
        w.finish().unwrap();
        let wav16k = resample_with(&wav32k, 32000, 16000, hann).unwrap();
        let embedding = speaker.embed(&wav16k).unwrap();
        let style = sovits.style(&spec, Some(&embedding)).unwrap();
        assert_close("style vector from the file", &style, &g, "ge", 1e-3);
    }
}

/// The flow-matching versions end to end, from tokens to waveform.
mod flow {
    use super::*;
    use gpt_sovits_rs::config::ModelVersion;
    use gpt_sovits_rs::inference::Rng;
    use gpt_sovits_rs::vocoder::DecodeOptions;

    fn check(version: ModelVersion) {
        let Some((models, golden)) = dirs() else {
            return;
        };
        let common = Golden::load(&golden, "common");
        let g = Golden::load(&golden, version.as_str());
        let model = sovits::load(&models, version);
        let dev = device();
        let name = version.as_str();

        assert_eq!(
            model.extract_latent(&common.tensor("ssl", dev)),
            g.i64("prompt"),
            "{name}: prompt tokens"
        );
        let reference = model
            .reference(
                &common.tensor("spec", dev),
                None,
                Some((
                    &g.i64("prompt"),
                    &common.i64("ref_phones"),
                    &g.tensor("mel_ref_norm", dev),
                )),
            )
            .unwrap();
        assert_close(&format!("{name} style"), &reference.style, &g, "ge", 1e-4);
        let prompt = reference.prompt.as_ref().unwrap();
        assert_close(
            &format!("{name} reference features"),
            &prompt.features,
            &g,
            "fea_ref",
            1e-3,
        );

        let codes = g.i64("semantic");
        let phones = common.i64("tgt_phones");
        let features = model
            .features(&codes, &phones, &reference.style, 1.0)
            .unwrap();
        assert_close(
            &format!("{name} target features"),
            &features,
            &g,
            "fea_todo",
            1e-3,
        );

        // The vocoder alone, on the reference's mel.
        let wav = model.vocode(&g.tensor("mel", dev)).unwrap().reshape(&[-1]);
        assert_close(&format!("{name} vocoder"), &wav, &g, "wav", 2e-3);

        // A different speed changes the length as documented, and the whole
        // path runs with the crate's own noise.
        let slow = model
            .features(&codes, &phones, &reference.style, 0.8)
            .unwrap();
        assert_eq!(
            slow.size()[2],
            ((codes.len() * 2) as f64 / 0.8) as i64 * 2 + 2
        );
        let options = DecodeOptions {
            steps: Some(2),
            ..Default::default()
        };
        let audio = model
            .synthesize(
                &codes[..25],
                &phones,
                &reference,
                &options,
                &mut Rng::new(1),
            )
            .unwrap();
        assert_eq!(audio.len(), 25 * version.samples_per_token());
        assert!(audio.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
    }

    #[test]
    fn v4_features_and_vocoder_match_the_reference() {
        check(ModelVersion::V4);
    }

    #[test]
    fn v5dev_features_and_vocoder_match_the_reference() {
        check(ModelVersion::V5Dev);
    }

    #[test]
    fn v5turbo_features_and_vocoder_match_the_reference() {
        check(ModelVersion::V5Turbo);
    }
}
