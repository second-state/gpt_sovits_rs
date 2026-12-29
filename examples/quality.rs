// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! Synthesize a list of zero-shot test cases for scoring with external tools.
//!
//! Usage:
//!   quality <model_path> --manifest meta.lst --output-dir out [--version v5turbo]
//!
//! The manifest uses the seed-tts-eval layout, one case per line:
//!   `<id>|<prompt transcript>|<prompt wav, relative to the manifest>|<text to speak>`
//!
//! Each case is written to `<output-dir>/<id>.wav`, and `results.tsv` records
//! the audio length and synthesis time of every case. Prompts outside the
//! 3 to 10 seconds the models accept are skipped and listed as such. The
//! same `--seed` gives every model version the same semantic tokens, so
//! versions can be compared on the decoder alone.

use anyhow::Context;
use clap::Parser;
use gpt_sovits_rs::audio::{write_wav_file, AudioInput};
use gpt_sovits_rs::model::{GenerationParams, GptSovitsModel, ModelFiles};
use gpt_sovits_rs::tensor::{Device, Precision};
use gpt_sovits_rs::types::{Language, ModelVersion, Readings};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    /// Compute device (auto, cpu, cuda, cuda:N or metal, depending on backend).
    #[arg(long, default_value = "auto")]
    device: String,
    /// Model precision. `auto` is FP32.
    #[arg(long, value_enum, default_value_t)]
    precision: Precision,
    /// SoVITS version: v2Pro, v2ProPlus, v4, v5dev or v5turbo.
    #[arg(long, default_value = "v5turbo")]
    version: String,
    /// Test cases in the seed-tts-eval `meta.lst` layout.
    #[arg(long)]
    manifest: PathBuf,
    /// Directory for the synthesized WAV files and `results.tsv`.
    #[arg(long)]
    output_dir: PathBuf,
    /// Language of the prompts and texts: auto, zh, en or ja.
    #[arg(long, default_value = "auto")]
    language: String,
    /// Seed of every case.
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Flow-matching steps (v4, v5dev, v5turbo).
    #[arg(long)]
    sample_steps: Option<usize>,
    /// Stop after this many synthesized cases.
    #[arg(long)]
    limit: Option<usize>,
    /// Directory with the pretrained models (the lj1995/GPT-SoVITS layout).
    model_path: PathBuf,
}

fn main() -> anyhow::Result<()> {
    gpt_sovits_rs::init_cli_logging();
    let args = Args::parse();
    let version = ModelVersion::parse(&args.version)?;
    let language = Language::parse(&args.language)?;
    let device = Device::select(&args.device)?;
    let manifest = std::fs::read_to_string(&args.manifest)
        .with_context(|| format!("manifest {}", args.manifest.display()))?;
    let base = args.manifest.parent().unwrap_or(std::path::Path::new("."));
    std::fs::create_dir_all(&args.output_dir)?;

    let files = ModelFiles::pretrained(&args.model_path, version);
    let model = GptSovitsModel::from_files(&files, device, args.precision)?;
    println!("Device: {device}, model: {version}");

    let mut results = std::fs::File::create(args.output_dir.join("results.tsv"))?;
    writeln!(results, "id\tstatus\taudio_seconds\tsynthesis_seconds")?;
    let (mut done, mut skipped, mut failed) = (0usize, 0usize, 0usize);
    let (mut audio_total, mut time_total) = (0f64, 0f64);
    for line in manifest.lines().filter(|l| !l.trim().is_empty()) {
        if args.limit.is_some_and(|limit| done >= limit) {
            break;
        }
        let fields: Vec<&str> = line.split('|').collect();
        anyhow::ensure!(fields.len() >= 4, "manifest line needs 4 fields: {line}");
        let (id, prompt_text, prompt_wav, text) = (fields[0], fields[1], fields[2], fields[3]);

        let started = Instant::now();
        // The region of `--language` (zh-TW) chooses the readings of both
        // the prompt transcript and the text.
        let readings = Readings::of_tag(&args.language);
        let outcome = model
            .create_voice_clone_prompt_as(
                AudioInput::FilePath(base.join(prompt_wav).display().to_string()),
                prompt_text,
                language,
                readings.unwrap_or_default(),
            )
            .and_then(|prompt| {
                let mut params = GenerationParams::new().seed(args.seed);
                params.readings = readings;
                if let Some(steps) = args.sample_steps {
                    params = params.sample_steps(steps);
                }
                model.generate_voice_clone_with_prompt(text, language, &prompt, Some(params))
            });
        let seconds = started.elapsed().as_secs_f64();
        match outcome {
            Ok(output) => {
                let path = args.output_dir.join(format!("{id}.wav"));
                write_wav_file(
                    &path.display().to_string(),
                    &output.waveforms[0],
                    output.sample_rate,
                )?;
                let audio = output.duration_seconds();
                writeln!(results, "{id}\tok\t{audio:.3}\t{seconds:.3}")?;
                done += 1;
                audio_total += audio;
                time_total += seconds;
            }
            Err(gpt_sovits_rs::GptSovitsError::InvalidInput(reason)) => {
                writeln!(results, "{id}\tskipped: {reason}\t0\t0")?;
                skipped += 1;
            }
            Err(error) => {
                writeln!(results, "{id}\tfailed: {error}\t0\t0")?;
                failed += 1;
            }
        }
    }
    println!(
        "{done} synthesized, {skipped} skipped, {failed} failed; {audio_total:.1}s of audio in {time_total:.1}s (RTF {:.3}, voice preparation included)",
        time_total / audio_total.max(1e-9)
    );
    Ok(())
}
