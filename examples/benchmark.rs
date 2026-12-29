// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! Measure synthesis separately from model loading, stage by stage.
//!
//! Usage:
//!   benchmark <model_path> [--version v5turbo] [--runs 3] [--text "..."] [--memory]
//!
//! Each run synthesizes the same sentence with the same seed. The first run
//! includes warm-up (kernel compilation on Metal, thread pools on the CPU),
//! so the summary reports the best run.

use anyhow::Context;
use clap::Parser;
use gpt_sovits_rs::audio::{write_wav_file, AudioInput};
use gpt_sovits_rs::inference::{Rng, SamplingParams};
use gpt_sovits_rs::model::{GptSovitsModel, ModelFiles};
use gpt_sovits_rs::tensor::{Device, Precision, Tensor};
use gpt_sovits_rs::types::{Language, ModelVersion};
use gpt_sovits_rs::vocoder::DecodeOptions;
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
    /// Reference clip. Its transcript is read from the `.txt` next to it.
    #[arg(long, default_value = "reference_audio/vivian_zh.wav")]
    reference: PathBuf,
    /// Number of runs with the same model, voice and seed.
    #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u32).range(1..))]
    runs: u32,
    /// Flow-matching steps (v4, v5dev, v5turbo).
    #[arg(long)]
    sample_steps: Option<usize>,
    /// Sentence to synthesize.
    #[arg(
        long,
        default_value = "人工智能正在改变世界，我们要学会和它一起工作，而不是害怕它。"
    )]
    text: String,
    /// Language of the sentence: auto, zh, en or ja.
    #[arg(long, default_value = "auto")]
    language: String,
    /// Seed of every run.
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Print memory use after loading, after the voice prompt and at the end.
    #[arg(long)]
    memory: bool,
    /// Save the last waveform.
    #[arg(long)]
    output: Option<String>,
    /// Directory with the pretrained models (the lj1995/GPT-SoVITS layout).
    model_path: PathBuf,
}

/// Seconds spent in each stage of one run.
#[derive(Clone, Copy, Default)]
struct Timing {
    text: f64,
    tokens: f64,
    decode: f64,
    token_count: usize,
    audio_seconds: f64,
}

impl Timing {
    fn total(&self) -> f64 {
        self.text + self.tokens + self.decode
    }
}

/// The process's physical memory footprint in bytes (what Activity Monitor
/// shows as "Memory") and the highest it has been, or `None` where the
/// system does not report them.
fn footprint() -> Option<(u64, u64)> {
    #[cfg(target_os = "macos")]
    {
        // `rusage_info_v4` of <sys/resource.h>: a 16-byte UUID, then 35
        // 64-bit counters, of which `ri_phys_footprint` is the eighth and
        // `ri_lifetime_max_phys_footprint` the twenty-ninth.
        #[repr(C)]
        struct RusageInfo {
            uuid: [u8; 16],
            counters: [u64; 35],
        }
        extern "C" {
            fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut RusageInfo) -> i32;
        }
        let mut info = RusageInfo {
            uuid: [0; 16],
            counters: [0; 35],
        };
        // SAFETY: flavor 4 writes exactly one `rusage_info_v4`.
        let status = unsafe { proc_pid_rusage(std::process::id() as i32, 4, &mut info) };
        (status == 0).then_some((info.counters[7], info.counters[28]))
    }
    #[cfg(not(target_os = "macos"))]
    None
}

/// Print the memory in use after `stage`.
fn report_memory(stage: &str) {
    let mb = |bytes: u64| bytes as f64 / (1 << 20) as f64;
    let mut line = format!("Memory after {stage}:");
    if let Some((now, peak)) = footprint() {
        line += &format!(" footprint {:.0} MB, peak {:.0} MB", mb(now), mb(peak));
    }
    #[cfg(feature = "mlx")]
    {
        let m = gpt_sovits_rs::backend::mlx::stream::memory_use();
        line += &format!(
            " (MLX: {:.0} MB in arrays, {:.0} MB cached, peak {:.0} MB)",
            mb(m.active as u64),
            mb(m.cache as u64),
            mb(m.peak as u64)
        );
    }
    println!("{line}");
}

fn main() -> anyhow::Result<()> {
    gpt_sovits_rs::init_cli_logging();
    let args = Args::parse();
    let version = ModelVersion::parse(&args.version)?;
    let language = Language::parse(&args.language)?;
    let device = Device::select(&args.device)?;
    println!(
        "Device: {device}, precision: {}, model: {version}",
        args.precision.resolve(device)
    );

    let started = Instant::now();
    let files = ModelFiles::pretrained(&args.model_path, version);
    let model = GptSovitsModel::from_files(&files, device, args.precision)?;
    println!("Load:            {:7.2}s", started.elapsed().as_secs_f64());
    if args.memory {
        report_memory("load");
    }

    let transcript = std::fs::read_to_string(args.reference.with_extension("txt"))
        .with_context(|| format!("transcript of {}", args.reference.display()))?;
    let started = Instant::now();
    let prompt = model.create_voice_clone_prompt(
        AudioInput::FilePath(args.reference.display().to_string()),
        &transcript,
        Language::Auto,
    )?;
    println!("Voice prompt:    {:7.2}s", started.elapsed().as_secs_f64());
    if args.memory {
        report_memory("voice prompt");
    }

    let options = DecodeOptions {
        steps: args.sample_steps,
        ..Default::default()
    };
    let _guard = Tensor::no_grad_guard();
    let mut best: Option<Timing> = None;
    let mut wav = Vec::new();
    println!("\n run   text  tokens  decode   total   audio    RTF  tokens/s");
    for run in 1..=args.runs {
        let mut timing = Timing::default();
        let mut rng = Rng::new(args.seed);
        let mut decoder_rng = Rng::new(rng.next_seed());

        let started = Instant::now();
        let text = model.frontend().encode(&args.text, language)?;
        let mut phones = prompt.ref_phones.clone();
        phones.extend_from_slice(&text.phones);
        let bert = Tensor::cat(&[prompt.ref_bert.shallow_clone(), text.bert], 1);
        // MLX computes lazily: read the features back so the text stage is
        // charged for them.
        let _ = bert.to_vec_f32();
        timing.text = started.elapsed().as_secs_f64();

        let started = Instant::now();
        let codes = model.t2s().generate(
            &phones,
            &bert,
            &prompt.ref_codes,
            &SamplingParams::default(),
            gpt_sovits_rs::inference::MAX_TOKENS,
            &mut rng,
        )?;
        timing.tokens = started.elapsed().as_secs_f64();
        timing.token_count = codes.len();

        let started = Instant::now();
        wav = model.sovits().synthesize(
            &codes,
            &text.phones,
            &prompt.reference,
            &options,
            &mut decoder_rng,
        )?;
        timing.decode = started.elapsed().as_secs_f64();
        timing.audio_seconds = wav.len() as f64 / model.sample_rate() as f64;

        println!(
            "{run:4} {:6.2} {:7.2} {:7.2} {:7.2} {:6.2}s {:6.2} {:9.1}",
            timing.text,
            timing.tokens,
            timing.decode,
            timing.total(),
            timing.audio_seconds,
            timing.total() / timing.audio_seconds,
            timing.token_count as f64 / timing.tokens,
        );
        if best.is_none_or(|b| timing.total() < b.total()) {
            best = Some(timing);
        }
    }

    let best = best.expect("at least one run");
    if args.memory {
        report_memory(&format!("{} runs", args.runs));
    }
    println!(
        "\nBest of {}: {:.2}s for {:.2}s of audio (RTF {:.2}), {} tokens at {:.1} tokens/s",
        args.runs,
        best.total(),
        best.audio_seconds,
        best.total() / best.audio_seconds,
        best.token_count,
        best.token_count as f64 / best.tokens,
    );
    if let Some(path) = &args.output {
        write_wav_file(path, &wav, model.sample_rate())?;
        println!("Wrote {path}");
    }
    Ok(())
}
