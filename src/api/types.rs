// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! Request/response types for the OpenAI-compatible TTS API.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};

/// Maximum input text length in characters.
pub const MAX_INPUT_LENGTH: usize = 4096;

/// OpenAI-compatible speech synthesis request.
#[derive(Debug, Deserialize)]
pub struct SpeechRequest {
    /// Text to synthesize (max 4096 characters).
    pub input: String,

    /// Name of a voice registered with the server. OpenAI voice names
    /// (alloy, echo, fable, onyx, nova, shimmer) that are not registered
    /// select the server's default voice.
    #[serde(default = "default_voice")]
    pub voice: String,

    /// Model name (accepted for compatibility, ignored).
    #[serde(default)]
    pub model: Option<String>,

    /// Output audio format: "wav" (default), "pcm", "mp3", "flac", "ogg" or "opus".
    #[serde(default = "default_response_format")]
    pub response_format: String,

    /// Speed multiplier (0.25 to 4.0, default 1.0).
    #[serde(default = "default_speed")]
    pub speed: f32,

    /// Enable SSE streaming (default false). Requires response_format "pcm".
    #[serde(default)]
    pub stream: bool,

    /// Emit PCM every N frames of 80 ms (1 to 64) while a sentence is still
    /// being generated. Requires `stream` and a v2Pro or v2ProPlus model.
    #[serde(default)]
    pub stream_frames: Option<usize>,

    /// Language of the text: "auto" (default), "zh", "en" or "ja".
    #[serde(default)]
    pub language: Option<String>,

    /// Style direction. GPT-SoVITS has no style prompt: a request that sets
    /// it is rejected.
    #[serde(default)]
    pub instructions: Option<String>,

    /// `expressive` (rejected) and `max_pause_ms` (supported).
    #[serde(flatten)]
    pub prosody: super::prosody::Prosody,

    /// `emotions`, `emphasis` and `pace`. Rejected, like `instructions`.
    #[serde(flatten)]
    pub narration: super::narration::Narration,

    /// Base64 WAV to guide pitch variation and pauses. Rejected, like
    /// `instructions`: the reference voice already does this.
    #[serde(default)]
    pub prosody_reference: Option<String>,

    /// Base64-encoded reference audio (WAV, 3 to 10 seconds) for cloning a
    /// voice in this request. Must come with `audio_sample_text`.
    #[serde(default)]
    pub audio_sample: Option<String>,

    /// Transcript of the reference audio.
    #[serde(default)]
    pub audio_sample_text: Option<String>,

    /// Language of the transcript (default: the request's `language`).
    #[serde(default)]
    pub audio_sample_language: Option<String>,

    /// Sample among this many most likely semantic tokens (default 15).
    #[serde(default)]
    pub top_k: Option<usize>,

    /// Nucleus sampling threshold (default 1.0).
    #[serde(default)]
    pub top_p: Option<f32>,

    /// Sampling temperature (default 1.0).
    #[serde(default)]
    pub temperature: Option<f32>,

    /// Penalty on repeated semantic tokens (default 1.35).
    #[serde(default)]
    pub repetition_penalty: Option<f32>,

    /// Flow-matching steps for v4/V5 models (default: 32, or 4 for v5turbo).
    #[serde(default)]
    pub sample_steps: Option<usize>,

    /// Seed for reproducible output.
    #[serde(default)]
    pub seed: Option<u64>,
}

impl SpeechRequest {
    /// The style controls of the qwen3_tts_rs API that this request uses.
    /// None of them can be honored by GPT-SoVITS.
    pub fn style_controls(&self) -> Vec<&'static str> {
        let mut used = Vec::new();
        if self
            .instructions
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
        {
            used.push("instructions");
        }
        if self.prosody.expressive {
            used.push("expressive");
        }
        used.extend(self.narration.directions());
        if self.prosody_reference.is_some() {
            used.push("prosody_reference");
        }
        used
    }
}

fn default_voice() -> String {
    "alloy".to_string()
}

fn default_response_format() -> String {
    "wav".to_string()
}

fn default_speed() -> f32 {
    1.0
}

/// Whether `voice` is one of OpenAI's voice names.
pub fn is_openai_voice(voice: &str) -> bool {
    matches!(
        voice.to_lowercase().as_str(),
        "alloy"
            | "ash"
            | "ballad"
            | "coral"
            | "echo"
            | "fable"
            | "onyx"
            | "nova"
            | "sage"
            | "shimmer"
            | "verse"
    )
}

/// SSE event for streaming audio.
#[derive(Debug, Serialize)]
pub struct SseAudioDelta {
    /// Event type: "speech.audio.delta"
    #[serde(rename = "type")]
    pub event_type: &'static str,
    /// Base64-encoded PCM audio data.
    pub delta: String,
}

/// SSE event signaling end of audio stream.
#[derive(Debug, Serialize)]
pub struct SseAudioDone {
    /// Event type: "speech.audio.done"
    #[serde(rename = "type")]
    pub event_type: &'static str,
}

/// SSE error event.
#[derive(Debug, Serialize)]
pub struct SseError {
    /// Event type: "error"
    #[serde(rename = "type")]
    pub event_type: &'static str,
    /// Error message.
    pub error: String,
}

/// Health check response.
#[derive(Serialize)]
pub struct HealthResponse {
    /// Status string.
    pub status: &'static str,
}

/// Model info for the /v1/models endpoint.
#[derive(Serialize)]
pub struct ModelInfo {
    /// Model identifier.
    pub id: &'static str,
    /// Object type.
    pub object: &'static str,
    /// Model owner.
    pub owned_by: &'static str,
}

/// Models list response.
#[derive(Serialize)]
pub struct ModelsResponse {
    /// Object type.
    pub object: &'static str,
    /// List of models.
    pub data: Vec<ModelInfo>,
}

/// API error type with OpenAI-compatible error response format.
pub struct ApiError {
    /// HTTP status code.
    pub status: StatusCode,
    /// Error message.
    pub message: String,
}

impl ApiError {
    /// Create a 400 Bad Request error.
    pub fn bad_request(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: msg.into(),
        }
    }

    /// Create a 500 Internal Server Error.
    pub fn internal(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: msg.into(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = serde_json::json!({
            "error": {
                "message": self.message,
                "type": "invalid_request_error",
                "code": null
            }
        });
        (self.status, axum::Json(body)).into_response()
    }
}

impl From<crate::error::GptSovitsError> for ApiError {
    fn from(e: crate::error::GptSovitsError) -> Self {
        // A rejected request value is the caller's to correct.
        match e {
            crate::error::GptSovitsError::InvalidInput(_)
            | crate::error::GptSovitsError::Unsupported(_) => ApiError::bad_request(e.to_string()),
            _ => ApiError::internal(e.to_string()),
        }
    }
}
