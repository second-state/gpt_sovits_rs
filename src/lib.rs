// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! # GPT-SoVITS - Rust Port
//!
//! A pure Rust implementation of [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)
//! few-shot voice cloning. Given a 3 to 10 second reference clip and its
//! transcript, it speaks any text in that voice.
//!
//! Every network runs on a unified [`tensor::Tensor`] and reads the original
//! upstream checkpoints directly: no TorchScript, ONNX or Python conversion.
//!
//! Supported SoVITS versions: `v2Pro`, `v2ProPlus` (32 kHz), `v4`, `v5dev`
//! and `v5turbo` (48 kHz).
//!
//! ## Quick Start
//!
//! ```ignore
//! use gpt_sovits_rs::{AudioInput, GptSovitsModel, Language, ModelVersion};
//!
//! // A directory in the layout of the lj1995/GPT-SoVITS repository
//! let model = GptSovitsModel::from_pretrained("models/GPT-SoVITS", ModelVersion::V2ProPlus)?;
//!
//! // Clone the voice of a reference clip (the transcript is required)
//! let output = model.generate_voice_clone(
//!     "This is synthesized in the cloned voice.",
//!     Language::English,
//!     AudioInput::from("reference.wav"),
//!     "This is the reference transcript.",
//!     Language::English,
//!     None,
//! )?;
//!
//! gpt_sovits_rs::audio::write_wav_file("output.wav", &output.waveforms[0], output.sample_rate)?;
//! ```
//!
//! ## Reusing a voice
//!
//! Preparing the reference is the expensive part of a short request. Do it
//! once and reuse the prompt:
//!
//! ```ignore
//! use gpt_sovits_rs::{AudioInput, GenerationParams, GptSovitsModel, Language, ModelVersion};
//!
//! let model = GptSovitsModel::from_pretrained("models/GPT-SoVITS", ModelVersion::V5Turbo)?;
//! let voice = model.create_voice_clone_prompt(
//!     AudioInput::from("reference.wav"),
//!     "参考音频的文本。",
//!     Language::Chinese,
//! )?;
//! for text in ["第一句话。", "The second one is in English."] {
//!     let params = GenerationParams::new().seed(42);
//!     let output = model.generate_voice_clone_with_prompt(text, Language::Auto, &voice, Some(params))?;
//! }
//! ```
//!
//! ## Streaming
//!
//! ```ignore
//! model.stream_voice_clone_with_prompt(text, Language::Auto, &voice, None, Default::default(),
//!     &mut |samples| { play(samples); Ok(()) })?;
//! ```
//!
//! ## Features
//!
//! Exactly one backend must be enabled:
//!
//! - `tch-backend` (default): libtorch through `tch`, on Linux and macOS.
//! - `mlx`: Apple MLX with Metal, on Apple Silicon macOS only. Build with
//!   `--no-default-features --features mlx`.
//!
//! `enable_jp` adds Japanese text support through `jpreprocess`.

#![warn(missing_docs)]

// Ensure exactly one backend is selected
#[cfg(all(feature = "tch-backend", feature = "mlx"))]
compile_error!("Features 'tch-backend' and 'mlx' are mutually exclusive");

#[cfg(not(any(feature = "tch-backend", feature = "mlx")))]
compile_error!("Either 'tch-backend' or 'mlx' feature must be enabled");

#[cfg(feature = "mlx")]
pub mod backend;
pub mod tensor;

pub mod api;
pub mod audio;
pub mod audio_encoder;
pub mod config;
pub mod error;
pub mod inference;
pub mod layers;
pub mod model;
pub mod speaker_encoder;
// The text front end predates the documentation lint.
#[allow(missing_docs)]
pub mod symbols;
#[allow(missing_docs)]
pub mod text;
pub mod tokenizer;
pub mod types;
pub mod vocoder;
pub mod weights;

// Re-export main types at crate root for convenience
pub use audio::AudioInput;
pub use config::{ModelVersion, SovitsConfig, T2SConfig};
pub use error::{GptSovitsError, Result};
pub use model::{GenerationParams, GptSovitsModel, ModelFiles};
pub use tokenizer::{Language, Readings, TextFrontend};
pub use types::{GenerationOutput, VoiceClonePrompt};

/// Crate version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Send the library's diagnostics to stderr for a command-line tool.
///
/// The library reports through `tracing` and prints nothing itself. Warnings
/// show by default. Set `RUST_LOG=debug` to see loading and per-step detail.
/// Does nothing if a subscriber is already installed.
pub fn init_cli_logging() {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .try_init();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_version() {
        assert!(!VERSION.is_empty());
    }

    #[test]
    fn test_language_conversion() {
        assert_eq!(Language::parse("english").unwrap(), Language::English);
        assert_eq!(Language::parse("ZH").unwrap(), Language::Chinese);
        assert_eq!(Language::parse("Auto").unwrap(), Language::Auto);
        assert_eq!(Language::default().as_str(), "auto");
    }

    #[test]
    fn test_audio_input_from_string() {
        let input = AudioInput::from("test.wav");
        match input {
            AudioInput::FilePath(path) => assert_eq!(path, "test.wav"),
            _ => panic!("Expected FilePath"),
        }
    }
}
