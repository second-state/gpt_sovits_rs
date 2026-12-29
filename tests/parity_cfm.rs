// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! The flow-matching mel decoder against the original PyTorch implementation.
//!
//! See `tests/common/mod.rs` for what these tests need and how they skip.

mod common;

use common::*;
use gpt_sovits_rs::config::ModelVersion;
use gpt_sovits_rs::vocoder::cfm::Cfm;
use std::time::Instant;

fn checkpoint_file(version: ModelVersion) -> &'static str {
    match version {
        ModelVersion::V4 => "gsv-v4-pretrained/s2Gv4.pth",
        ModelVersion::V5Dev => "gsv-v5-pretrained/s2Gv5dev.pth",
        ModelVersion::V5Turbo => "gsv-v5-pretrained/s2Gv5turbo.pth",
        other => panic!("{other} has no flow-matching decoder"),
    }
}

/// One estimator call, the unconditional pass, a whole utterance, and
/// utterances long enough to be cut into several runs, all with the
/// reference's noise.
fn check(version: ModelVersion) {
    let Some((models, golden)) = dirs() else {
        return;
    };
    let g = Golden::load(&golden, version.as_str());
    let (mut w, _) = weights(&models, checkpoint_file(version));
    let before = w.names().filter(|n| n.starts_with("cfm.")).count();
    let cfm = Cfm::load(&mut w, version).unwrap();
    assert!(before > 300, "{before} cfm tensors in the checkpoint");
    assert_eq!(w.names().filter(|n| n.starts_with("cfm.")).count(), 0);
    assert_eq!(
        (cfm.depth(), cfm.mel_channels(), cfm.feature_channels()),
        (22, 100, 512)
    );

    let dev = device();
    let v = version.as_str();
    let (x, cond, mu) = (
        g.tensor("dit_x", dev),
        g.tensor("dit_cond", dev),
        g.tensor("dit_mu", dev),
    );
    // The reference call used t = 0.25 and, for v4, a step of 1/8.
    let step = (version == ModelVersion::V4).then_some(0.125);
    let (velocity, text_embed) = cfm
        .estimate(&x, &cond, &mu, 0.25, step, false, false)
        .unwrap();
    assert_close(
        &format!("{v} text embedding"),
        &text_embed,
        &g,
        "dit_text_emb",
        1e-5,
    );
    assert_close(&format!("{v} velocity"), &velocity, &g, "dit_v", 1e-4);
    // v4 drops the text in the unconditional pass, V5 keeps it.
    let drop_text = version == ModelVersion::V4;
    let (negative, _) = cfm
        .estimate(&x, &cond, &mu, 0.25, step, true, drop_text)
        .unwrap();
    assert_close(
        &format!("{v} unconditional velocity"),
        &negative,
        &g,
        "dit_v_neg",
        1e-4,
    );

    let noise = g.f32("noise0");
    let mut runs = 0;
    let started = Instant::now();
    let mel = cfm
        .synthesize_with(
            &g.tensor("fea_ref", dev),
            &g.tensor("fea_todo", dev),
            &g.tensor("mel_ref_norm", dev),
            None,
            None,
            &mut |frames| {
                runs += 1;
                assert_eq!(frames * 100, noise.len(), "frames of the sampling run");
                noise.clone()
            },
        )
        .unwrap();
    let mel_host = mel.to_vec_f32();
    let seconds = started.elapsed().as_secs_f64();
    assert_eq!(runs, 1);
    eprintln!(
        "{v} synthesis: {} frames ({:.2} s of audio) in {seconds:.2} s on {dev:?}",
        mel.size()[2],
        mel.size()[2] as f64 / 100.0
    );
    assert!(mel_host.iter().all(|m| m.is_finite()));
    assert_close(&format!("{v} mel"), &mel, &g, "mel", 1e-3);

    // Utterances that need several sampling runs, written by
    // scripts/make_golden_cfm.py with few steps: this part is about how the
    // runs are cut and how each continues from the one before.
    if !golden.join(format!("cfm_chunks_{v}.safetensors")).exists() {
        eprintln!("{v} chunking skipped: needs scripts/make_golden_cfm.py");
        return;
    }
    let c = Golden::load(&golden, &format!("cfm_chunks_{v}"));
    let steps = c.i64("steps")[0] as usize;
    for case in ["long", "short"] {
        let expected_runs = c.i64(&format!("{case}_runs"))[0] as usize;
        let mut run = 0;
        let mel = cfm
            .synthesize_with(
                &c.tensor(&format!("{case}_fea_ref"), dev),
                &c.tensor("fea_todo", dev),
                &c.tensor(&format!("{case}_mel_ref"), dev),
                Some(steps),
                None,
                &mut |frames| {
                    let noise = c.f32(&format!("{case}_noise{run}"));
                    assert_eq!(frames * 100, noise.len(), "{case}: frames of run {run}");
                    run += 1;
                    noise
                },
            )
            .unwrap();
        assert_eq!(run, expected_runs, "{case}: sampling runs");
        let what = format!("{v} {case} reference, {run} runs, mel");
        assert_close(&what, &mel, &c, &format!("{case}_mel"), 1e-3);
    }
}

#[test]
fn v5turbo_matches_the_reference() {
    check(ModelVersion::V5Turbo);
}

#[test]
fn v5dev_matches_the_reference() {
    check(ModelVersion::V5Dev);
}

#[test]
fn v4_matches_the_reference() {
    check(ModelVersion::V4);
}
