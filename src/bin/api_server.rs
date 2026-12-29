// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! OpenAI-compatible TTS API server for GPT-SoVITS.
//!
//! Usage:
//!   api_server <model_path> [--host 127.0.0.1] [--port 8080] [--voices voices]
//!
//! Example:
//!   api_server ./models/GPT-SoVITS --version v5turbo --port 8080
//!
//! Every `<name>.wav` + `<name>.txt` pair in the voice directory becomes a
//! voice that requests select with `"voice": "<name>"`. Requests can also
//! clone a voice on the fly with `audio_sample` and `audio_sample_text`.

use clap::Parser;
use gpt_sovits_rs::api::routes::{self, AppState, Models};
use gpt_sovits_rs::model::{GptSovitsModel, ModelFiles};
use gpt_sovits_rs::tensor::{Device, Precision};
use gpt_sovits_rs::types::{Language, ModelVersion, Readings};

use axum::routing::{get, post};
use axum::Router;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tower_http::trace::TraceLayer;

#[derive(Parser, Debug)]
#[command(name = "api_server", about = "OpenAI-compatible TTS API server")]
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
    /// Directory with `<voice>.wav` and `<voice>.txt` pairs to register.
    #[arg(long, default_value = "voices")]
    voices: PathBuf,
    /// Voice used for OpenAI voice names (default: the one named in the
    /// voice directory's `default` file, else the first registered one).
    #[arg(long)]
    default_voice: Option<String>,
    /// Path to the model directory
    model_path: PathBuf,
    /// Host address to bind to
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// Port to listen on
    #[arg(long, default_value_t = 8080)]
    port: u16,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Initialize logging
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();
    let version = ModelVersion::parse(&args.version)?;
    let device = Device::select(&args.device)?;
    tracing::info!(
        "Device: {device}, precision: {}, model: {version}",
        args.precision.resolve(device)
    );

    tracing::info!("Loading models from: {}", args.model_path.display());
    let mut files = ModelFiles::pretrained(&args.model_path, version);
    if let Some(path) = &args.t2s_weights {
        files = files.with_t2s(path);
    }
    if let Some(path) = &args.sovits_weights {
        files = files.with_sovits(path);
    }
    let model = GptSovitsModel::from_files(&files, device, args.precision)?;

    let voices = if args.voices.is_dir() {
        model.load_voices(&args.voices, Language::Auto)?
    } else {
        tracing::warn!(
            "Voice directory {} not found; requests must send audio_sample",
            args.voices.display()
        );
        Default::default()
    };
    // The folder may name its own default voice in a file called `default`.
    let folder_default = std::fs::read_to_string(args.voices.join("default"))
        .ok()
        .and_then(|s| s.lines().next().map(|l| l.trim().to_string()))
        .filter(|name| !name.is_empty());
    let default_voice = match args.default_voice.or(folder_default) {
        Some(name) => match routes::find_voice(&voices, &name) {
            Some(found) => Some(found.to_string()),
            None => anyhow::bail!("default voice '{name}' is not in {}", args.voices.display()),
        },
        None => voices.keys().next().cloned(),
    };
    // A voice with Taiwan readings (a `.lang` file saying zh-TW) is marked.
    let listed: Vec<String> = voices
        .iter()
        .map(|(name, prompt)| match prompt.readings {
            Readings::Mainland => name.clone(),
            readings => format!("{name} [{}]", readings.as_str()),
        })
        .collect();
    tracing::info!(
        "Voices: {} (default: {})",
        listed.join(", "),
        default_voice.as_deref().unwrap_or("none")
    );

    // Build shared state
    let state: AppState = Arc::new(Mutex::new(Models {
        model,
        voices,
        default_voice,
    }));

    // Build router
    let app = Router::new()
        .route("/health", get(routes::health))
        .route("/v1/models", get(routes::list_models))
        .route("/v1/voices", get(routes::list_voices))
        .route("/v1/audio/speech", post(routes::speech))
        .layer(TraceLayer::new_for_http())
        .with_state(state);

    let bind_addr = format!("{}:{}", args.host, args.port);
    tracing::info!("Starting API server on {}", bind_addr);
    let listener = tokio::net::TcpListener::bind(&bind_addr).await?;
    axum::serve(listener, app).await?;

    Ok(())
}
