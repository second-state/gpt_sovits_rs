// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! Generate speech from text with one of the voices in a voice directory.
//!
//! Usage:
//!   tts <model_path> [text] [voice] [language]
//!
//! A voice is a `<name>.wav` clip (3 to 10 seconds) with its transcript in
//! `<name>.txt`. The repository ships six in `voices/`: claire, emma, ethan
//! and james (English), yating and chiahao (Taiwanese Mandarin):
//!   tts models/GPT-SoVITS "Hello from GPT-SoVITS." ethan
//!   tts models/GPT-SoVITS "今天天氣真不錯，我們一起去公園散步吧。" yating
//!
//! `--stream` writes audio to the file as it is generated and reports the
//! time to the first audio.

use clap::Parser;
use gpt_sovits_rs::audio::{write_wav_file, AudioInput};
use gpt_sovits_rs::model::{GenerationParams, GptSovitsModel, ModelFiles};
use gpt_sovits_rs::tensor::{Device, Precision};
use gpt_sovits_rs::types::{Language, ModelVersion, Readings};
use gpt_sovits_rs::vocoder::stream::StreamConfig;
use std::path::{Path, PathBuf};

/// Generate speech with a GPT-SoVITS model and a named reference voice.
#[derive(Parser, Debug)]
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
    t2s_weights: Option<PathBuf>,
    /// Fine-tuned SoVITS checkpoint (.pth) of the selected version.
    #[arg(long)]
    sovits_weights: Option<PathBuf>,
    /// Directory with `<voice>.wav` and `<voice>.txt` pairs.
    #[arg(long, default_value = "voices")]
    voices: PathBuf,
    /// Language of the voice's transcript, and with `zh-TW` how the voice
    /// reads Chinese (default: the voice's `.lang` file, else detected).
    #[arg(long)]
    voice_language: Option<String>,
    /// Speaking rate.
    #[arg(long, default_value_t = 1.0)]
    speed: f64,
    /// Seed for reproducible output.
    #[arg(long)]
    seed: Option<u64>,
    /// Flow-matching steps (v4, v5dev, v5turbo).
    #[arg(long)]
    sample_steps: Option<usize>,
    /// Generate incrementally and report the time to the first audio.
    #[arg(long)]
    stream: bool,
    /// Destination WAV.
    #[arg(long, short, default_value = "output.wav")]
    output: PathBuf,
    /// Directory with the pretrained models (the lj1995/GPT-SoVITS layout).
    model_path: PathBuf,
    #[arg(
        allow_hyphen_values = true,
        default_value = "Hello! This is a test of the GPT-SoVITS text to speech system."
    )]
    text: String,
    /// Name of a voice in the voice directory.
    #[arg(default_value = "claire")]
    voice: String,
    /// Language of the text: auto, zh, en or ja.
    #[arg(default_value = "auto")]
    language: String,
}

/// The clip and transcript of a voice, or an error that lists the voices
/// that do exist.
fn find_voice(dir: &Path, name: &str) -> anyhow::Result<(PathBuf, String)> {
    let wav = dir.join(format!("{name}.wav"));
    let txt = dir.join(format!("{name}.txt"));
    if wav.is_file() && txt.is_file() {
        return Ok((wav, std::fs::read_to_string(txt)?));
    }
    let mut known: Vec<String> = std::fs::read_dir(dir)
        .map_err(|e| anyhow::anyhow!("voice directory {}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "wav") && p.with_extension("txt").is_file())
        .filter_map(|p| p.file_stem().and_then(|s| s.to_str()).map(String::from))
        .collect();
    known.sort();
    anyhow::bail!(
        "no voice '{name}' in {} (needs {name}.wav and {name}.txt). Available: {}",
        dir.display(),
        if known.is_empty() {
            "none".to_string()
        } else {
            known.join(", ")
        }
    )
}

fn main() -> anyhow::Result<()> {
    gpt_sovits_rs::init_cli_logging();
    let args = Args::parse();
    let version = ModelVersion::parse(&args.version)?;
    let language = Language::parse(&args.language)?;
    let (ref_audio, ref_text) = find_voice(&args.voices, &args.voice)?;
    // The voice's own tag sits beside its clip, as for the API server.
    let voice_tag = match &args.voice_language {
        Some(tag) => tag.clone(),
        None => std::fs::read_to_string(ref_audio.with_extension("lang")).unwrap_or_default(),
    };
    let voice_language = Language::parse(&voice_tag)?;
    let voice_readings = Readings::of_tag(&voice_tag).unwrap_or_default();

    let device = Device::select(&args.device)?;
    println!(
        "Device: {device}, precision: {}, model: {version}",
        args.precision.resolve(device)
    );
    println!("Loading models from: {}", args.model_path.display());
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

    println!("Voice: {} ({})", args.voice, ref_audio.display());
    let prompt = model.create_voice_clone_prompt_as(
        AudioInput::FilePath(ref_audio.display().to_string()),
        &ref_text,
        voice_language,
        voice_readings,
    )?;

    println!("Text: \"{}\"", args.text);
    let readings = Readings::of_tag(&args.language).unwrap_or(prompt.readings);
    println!(
        "Language: {language} (Chinese readings: {})",
        readings.as_str()
    );
    let mut params = GenerationParams::new().speed(args.speed);
    if let Some(seed) = args.seed {
        params = params.seed(seed);
    }
    if let Some(steps) = args.sample_steps {
        params = params.sample_steps(steps);
    }
    // `zh-TW` reads words the Taiwanese way, `zh-CN` the Mainland way;
    // without a region the voice decides.
    if let Some(readings) = Readings::of_tag(&args.language) {
        params = params.readings(readings);
    }

    let started = std::time::Instant::now();
    let sample_rate = model.sample_rate();
    let waveform = if args.stream {
        let mut audio = Vec::new();
        let mut first = None;
        model.stream_voice_clone_with_prompt(
            &args.text,
            language,
            &prompt,
            Some(params),
            StreamConfig::default(),
            &mut |piece| {
                first.get_or_insert_with(|| started.elapsed().as_secs_f64());
                audio.extend_from_slice(piece);
                Ok(())
            },
        )?;
        if let Some(first) = first {
            println!("First audio after {first:.2}s");
        }
        audio
    } else {
        let output =
            model.generate_voice_clone_with_prompt(&args.text, language, &prompt, Some(params))?;
        output.waveforms.into_iter().next().unwrap_or_default()
    };
    let elapsed = started.elapsed().as_secs_f64();

    write_wav_file(&args.output.display().to_string(), &waveform, sample_rate)?;
    let duration = waveform.len() as f64 / sample_rate as f64;
    println!(
        "Wrote {} ({duration:.2}s at {sample_rate} Hz), generated in {elapsed:.2}s (RTF {:.2})",
        args.output.display(),
        elapsed / duration.max(1e-9)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positional_arguments_follow_the_documented_order() {
        let args = Args::parse_from(["tts", "--device", "cpu", "models", "你好。", "yating", "zh"]);
        assert_eq!(args.model_path, Path::new("models"));
        assert_eq!(
            (
                args.text.as_str(),
                args.voice.as_str(),
                args.language.as_str()
            ),
            ("你好。", "yating", "zh")
        );
        let args = Args::parse_from(["tts", "models"]);
        assert_eq!(
            (args.voice.as_str(), args.language.as_str()),
            ("claire", "auto")
        );
        assert_eq!(args.output, Path::new("output.wav"));
        assert!(!args.stream);
    }

    #[test]
    fn a_missing_voice_lists_the_ones_that_exist() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["b.wav", "b.txt", "a.wav", "a.txt", "no_transcript.wav"] {
            std::fs::write(dir.path().join(name), "x").unwrap();
        }
        let (wav, text) = find_voice(dir.path(), "a").unwrap();
        assert_eq!((wav, text.as_str()), (dir.path().join("a.wav"), "x"));
        let err = find_voice(dir.path(), "c").unwrap_err().to_string();
        assert!(err.contains("Available: a, b"), "{err}");
        assert!(find_voice(&dir.path().join("missing"), "a").is_err());
    }
}
