// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! Clone a voice from reference audio and generate speech.
//!
//! Usage:
//!   voice_clone <model_path> <ref_audio> [text] [language] [ref_text]
//!
//! The reference must be a WAV of 3 to 10 seconds. Its transcript is given
//! as `ref_text` or read from a `.txt` file next to the audio:
//!   voice_clone models/GPT-SoVITS reference_audio/vivian_zh.wav \
//!     "今天天气真不错，我们一起去公园散步吧。" zh
//!
//! With an explicit transcript and the latest model:
//!   voice_clone --version v5turbo models/GPT-SoVITS ref.wav \
//!     "Hello world, this is a voice cloning test." en \
//!     "This is the transcript of the reference audio."

use clap::Parser;
use gpt_sovits_rs::audio::{write_wav_file, AudioInput};
use gpt_sovits_rs::model::{GenerationParams, GptSovitsModel, ModelFiles};
use gpt_sovits_rs::tensor::{Device, Precision};
use gpt_sovits_rs::types::{Language, ModelVersion, Readings};
use std::path::Path;

/// Clone a voice from a short reference clip and its transcript.
#[derive(Parser)]
struct Args {
    /// Compute device (auto, cpu, cuda, cuda:N or metal, depending on backend).
    #[arg(long, default_value = "auto")]
    device: String,
    /// Model precision. `auto` is FP32, which every component is validated at.
    #[arg(long, value_enum, default_value_t)]
    precision: Precision,
    /// SoVITS version: v2Pro, v2ProPlus, v4, v5dev or v5turbo.
    #[arg(long, default_value = "v5turbo")]
    version: String,
    /// Fine-tuned text-to-semantic checkpoint (.ckpt) to use instead of s1v3.ckpt.
    #[arg(long)]
    t2s_weights: Option<String>,
    /// Fine-tuned SoVITS checkpoint (.pth) of the selected version.
    #[arg(long)]
    sovits_weights: Option<String>,
    /// Language of the reference transcript (default: the text's language).
    #[arg(long)]
    ref_language: Option<String>,
    /// Speaking rate.
    #[arg(long, default_value_t = 1.0)]
    speed: f64,
    /// Seed for reproducible output.
    #[arg(long)]
    seed: Option<u64>,
    /// Flow-matching steps (v4, v5dev, v5turbo).
    #[arg(long)]
    sample_steps: Option<usize>,
    /// Output WAV file.
    #[arg(long, short, default_value = "output_voice_clone.wav")]
    output: String,
    /// Directory with the pretrained models (the lj1995/GPT-SoVITS layout).
    model_path: String,
    /// Reference audio (WAV, 3 to 10 seconds).
    ref_audio: String,
    #[arg(
        allow_hyphen_values = true,
        default_value = "Hello! This is a test of voice cloning with GPT-SoVITS."
    )]
    text: String,
    /// Language of the text: auto, zh, en or ja.
    #[arg(default_value = "auto")]
    language: String,
    /// Transcript of the reference audio.
    #[arg(allow_hyphen_values = true)]
    ref_text: Option<String>,
}

fn main() -> anyhow::Result<()> {
    gpt_sovits_rs::init_cli_logging();
    let args = Args::parse();

    println!("=== GPT-SoVITS Voice Clone ===");
    println!();
    let version = ModelVersion::parse(&args.version)?;
    let language = Language::parse(&args.language)?;
    let ref_language = match &args.ref_language {
        Some(name) => Language::parse(name)?,
        None => language,
    };
    // `zh-TW` reads Chinese words the Taiwanese way. The reference's tag
    // wins for its transcript; the text follows the reference unless its
    // own tag names a region.
    let ref_readings = [args.ref_language.as_deref(), Some(args.language.as_str())]
        .into_iter()
        .flatten()
        .find_map(Readings::of_tag)
        .unwrap_or_default();
    let ref_text = match &args.ref_text {
        Some(text) => text.clone(),
        None => {
            let sidecar = Path::new(&args.ref_audio).with_extension("txt");
            std::fs::read_to_string(&sidecar).map_err(|_| {
                anyhow::anyhow!(
                    "no reference transcript: pass ref_text or provide {}",
                    sidecar.display()
                )
            })?
        }
    };

    let device = Device::select(&args.device)?;
    println!(
        "Device: {device}, precision: {}, model: {version}",
        args.precision.resolve(device)
    );

    println!("Loading models from: {}", args.model_path);
    let mut files = ModelFiles::pretrained(&args.model_path, version);
    if let Some(path) = &args.t2s_weights {
        files = files.with_t2s(path);
    }
    if let Some(path) = &args.sovits_weights {
        files = files.with_sovits(path);
    }
    let started = std::time::Instant::now();
    let model = GptSovitsModel::from_files(&files, device, args.precision)?;
    println!("  Loaded in {:.2}s", started.elapsed().as_secs_f64());

    println!();
    println!("Preparing reference voice: {}", args.ref_audio);
    println!("  Reference text: \"{}\"", ref_text.trim());
    let prompt = model.create_voice_clone_prompt_as(
        AudioInput::FilePath(args.ref_audio.clone()),
        &ref_text,
        ref_language,
        ref_readings,
    )?;
    println!(
        "  {} semantic tokens, {} phonemes",
        prompt.ref_codes.len(),
        prompt.ref_phones.len()
    );

    println!();
    println!("Generating speech...");
    println!("  Text: \"{}\"", args.text);
    println!(
        "  Language: {language} (Chinese readings: {})",
        Readings::of_tag(&args.language)
            .unwrap_or(prompt.readings)
            .as_str()
    );
    let mut params = GenerationParams::new().speed(args.speed);
    if let Some(seed) = args.seed {
        params = params.seed(seed);
    }
    if let Some(steps) = args.sample_steps {
        params = params.sample_steps(steps);
    }
    if let Some(readings) = Readings::of_tag(&args.language) {
        params = params.readings(readings);
    }
    let started = std::time::Instant::now();
    let output =
        model.generate_voice_clone_with_prompt(&args.text, language, &prompt, Some(params))?;
    let elapsed = started.elapsed().as_secs_f64();
    let waveform = output.waveform().unwrap_or_default();

    println!();
    println!("Writing output to: {}", args.output);
    write_wav_file(&args.output, waveform, output.sample_rate)?;
    let duration = output.duration_seconds();
    println!(
        "Done! Generated {} samples at {} Hz",
        waveform.len(),
        output.sample_rate
    );
    println!(
        "Duration: {duration:.2} seconds, generated in {elapsed:.2} seconds (RTF {:.2})",
        elapsed / duration.max(1e-9)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positional_arguments_follow_the_documented_order() {
        let args = Args::parse_from([
            "voice_clone",
            "--device",
            "cpu",
            "--version",
            "v2ProPlus",
            "models",
            "ref.wav",
            "你好",
            "zh",
            "参考文本",
        ]);
        assert_eq!(args.model_path, "models");
        assert_eq!(args.ref_audio, "ref.wav");
        assert_eq!((args.text.as_str(), args.language.as_str()), ("你好", "zh"));
        assert_eq!(args.ref_text.as_deref(), Some("参考文本"));
        assert_eq!(args.version, "v2ProPlus");
        let args = Args::parse_from(["voice_clone", "models", "ref.wav"]);
        assert_eq!(args.language, "auto");
        assert_eq!(args.version, "v5turbo");
        assert!(args.ref_text.is_none());
    }
}
