// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! Shared helpers for the parity tests.
//!
//! The tests compare each module with tensors written by
//! `scripts/make_golden.py` from the original PyTorch code. They need the
//! model files in `models/GPT-SoVITS` and the reference tensors in
//! `models/golden` (or the directories named by `GPT_SOVITS_MODELS` and
//! `GPT_SOVITS_GOLDEN`), and are skipped with a note when those are absent.
#![allow(dead_code)]

use gpt_sovits_rs::tensor::{DType, Device, Tensor};
use gpt_sovits_rs::weights::{load_checkpoint, Checkpoint, HostTensor, Weights};
use std::collections::HashMap;
use std::path::PathBuf;

fn dir(var: &str, default: &str) -> Option<PathBuf> {
    let path = std::env::var_os(var)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(default));
    path.is_dir().then_some(path)
}

/// The device the tests run on: `GPT_SOVITS_DEVICE`, else the CPU.
pub fn device() -> Device {
    let name = std::env::var("GPT_SOVITS_DEVICE").unwrap_or_else(|_| "cpu".into());
    Device::select(&name).expect("device")
}

/// The model directory and the golden directory, or `None` (with a note on
/// stderr) when either is missing.
pub fn dirs() -> Option<(PathBuf, PathBuf)> {
    let found = dir("GPT_SOVITS_MODELS", "models/GPT-SoVITS")
        .zip(dir("GPT_SOVITS_GOLDEN", "models/golden"));
    if found.is_none() {
        eprintln!(
            "skipped: needs models/GPT-SoVITS and models/golden (see scripts/make_golden.py)"
        );
    }
    found
}

/// One file of reference tensors.
pub struct Golden(HashMap<String, HostTensor>);

impl Golden {
    pub fn load(dir: &std::path::Path, name: &str) -> Self {
        let path = dir.join(format!("{name}.safetensors"));
        Self(
            load_checkpoint(&path)
                .unwrap_or_else(|e| panic!("{e}"))
                .tensors,
        )
    }

    pub fn host(&self, name: &str) -> &HostTensor {
        self.0
            .get(name)
            .unwrap_or_else(|| panic!("no golden tensor '{name}'"))
    }

    pub fn f32(&self, name: &str) -> Vec<f32> {
        self.host(name).f32().into_owned()
    }

    pub fn i64(&self, name: &str) -> Vec<i64> {
        self.host(name).i64().into_owned()
    }

    pub fn tensor(&self, name: &str, device: Device) -> Tensor {
        self.host(name).to_tensor(device, DType::Float32)
    }
}

/// Read a checkpoint from the model directory.
pub fn checkpoint(models: &std::path::Path, file: &str) -> Checkpoint {
    load_checkpoint(&models.join(file)).unwrap_or_else(|e| panic!("{e}"))
}

/// Read a checkpoint and hand out its tensors for an fp32 model on the test
/// device, stored the way `GptSovitsModel::from_files` stores them.
pub fn weights(models: &std::path::Path, file: &str) -> (Weights, serde_json::Value) {
    let c = checkpoint(models, file);
    (
        Weights::new(c.tensors, device(), DType::Float32, file).keep_half(),
        c.config,
    )
}

/// Largest absolute difference and the largest absolute reference value.
pub fn max_diff(got: &[f32], want: &[f32]) -> (f32, f32) {
    assert_eq!(got.len(), want.len(), "element counts differ");
    let mut diff = 0f32;
    let mut scale = 0f32;
    for (g, w) in got.iter().zip(want) {
        assert!(g.is_finite(), "non-finite output");
        diff = diff.max((g - w).abs());
        scale = scale.max(w.abs());
    }
    (diff, scale)
}

/// Require `got` to match the reference within `tolerance` relative to the
/// reference's largest magnitude.
pub fn assert_close(what: &str, got: &Tensor, golden: &Golden, name: &str, tolerance: f32) {
    let want = golden.host(name);
    assert_eq!(got.size(), want.shape, "{what}: shape");
    let (diff, scale) = max_diff(&got.to_vec_f32(), &want.f32());
    eprintln!("{what}: max diff {diff:.3e} (reference magnitude {scale:.3e})");
    assert!(
        diff <= tolerance * scale.max(1e-6),
        "{what}: max diff {diff:.3e} exceeds {tolerance:.1e} of {scale:.3e}"
    );
}

// ===== helpers added for text =====

impl Golden {
    /// Whether the file has a tensor of this name.
    pub fn has(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }
}

/// The golden file `name`, or `None` (with a note on stderr) when it has not
/// been generated.
pub fn optional_golden(dir: &std::path::Path, name: &str, script: &str) -> Option<Golden> {
    if !dir.join(format!("{name}.safetensors")).is_file() {
        eprintln!("skipped: needs models/golden/{name}.safetensors (see {script})");
        return None;
    }
    Some(Golden::load(dir, name))
}

/// A model file under the model directory, or `None` (with a note on stderr)
/// when it has not been downloaded.
pub fn model_file(models: &std::path::Path, relative: &str) -> Option<PathBuf> {
    let path = models.join(relative);
    if !path.is_file() {
        eprintln!("skipped: needs {}", path.display());
        return None;
    }
    Some(path)
}

// ===== end of helpers added for text =====
