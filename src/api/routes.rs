// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! Route handlers for the OpenAI-compatible TTS API.

use crate::api::encode::encode_audio;
use crate::api::types::*;
use crate::audio::AudioInput;
use crate::error::GptSovitsError;
use crate::model::{GenerationParams, GptSovitsModel};
use crate::tokenizer::Readings;
use crate::types::{Language, VoiceClonePrompt};
use crate::vocoder::stream::StreamConfig;

use axum::extract::State;
use axum::http::header;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine};
use std::collections::BTreeMap;
use std::convert::Infallible;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Shared application state containing loaded models.
pub struct Models {
    /// The loaded GPT-SoVITS models.
    pub model: GptSovitsModel,
    /// Voices prepared at startup, by lower-case name.
    pub voices: BTreeMap<String, VoiceClonePrompt>,
    /// The voice used when a request names none that is registered.
    pub default_voice: Option<String>,
}

// SAFETY: the models are only ever used by one thread at a time, behind the
// mutex of `AppState`. The tensors they hold are not tied to the thread that
// created them on either backend.
unsafe impl Send for Models {}

/// Thread-safe shared state type.
pub type AppState = Arc<Mutex<Models>>;

/// Lock the models, also after an earlier request panicked while holding the
/// lock. Generation only reads the models and keeps its state per call, so a
/// poisoned lock still guards valid state. Refusing it would fail every later
/// request until the server restarts.
fn lock_models<T>(state: &Mutex<T>) -> MutexGuard<'_, T> {
    state.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Report a failed blocking task as HTTP 500. A backend failure, such as an
/// out-of-memory error inside the tensor library, surfaces as a panic of the
/// task and must not take the server down.
fn task_error(e: tokio::task::JoinError) -> ApiError {
    ApiError::internal(format!("Generation task failed: {e}"))
}

/// GET /health
pub async fn health() -> Json<HealthResponse> {
    Json(HealthResponse { status: "ok" })
}

/// GET /v1/models
pub async fn list_models() -> Json<ModelsResponse> {
    Json(ModelsResponse {
        object: "list",
        data: vec![ModelInfo {
            id: "gpt-sovits",
            object: "model",
            owned_by: "gpt-sovits",
        }],
    })
}

/// GET /v1/voices: the names of the registered voices.
pub async fn list_voices(State(state): State<AppState>) -> Json<serde_json::Value> {
    let models = lock_models(&state);
    Json(serde_json::json!({
        "object": "list",
        "data": models.voices.keys().collect::<Vec<_>>(),
        "default": models.default_voice,
    }))
}

const FORMATS: [&str; 6] = ["wav", "pcm", "mp3", "flac", "ogg", "opus"];

/// Check everything that can be checked without the models.
fn validate(
    req: &SpeechRequest,
) -> Result<(String, Language, Language, GenerationParams), ApiError> {
    if req.input.trim().is_empty() {
        return Err(ApiError::bad_request("Input text is empty"));
    }
    if req.input.chars().count() > MAX_INPUT_LENGTH {
        return Err(ApiError::bad_request(format!(
            "Input text exceeds maximum length of {MAX_INPUT_LENGTH} characters"
        )));
    }
    if !(0.25..=4.0).contains(&req.speed) {
        return Err(ApiError::bad_request("Speed must be between 0.25 and 4.0"));
    }
    let format = req.response_format.to_lowercase();
    if !FORMATS.contains(&format.as_str()) {
        return Err(ApiError::bad_request(format!(
            "Unsupported response_format '{format}'. Supported: wav, pcm, mp3, flac, ogg, opus"
        )));
    }
    if req.stream && format != "pcm" {
        return Err(ApiError::bad_request(
            "Streaming requires response_format \"pcm\"",
        ));
    }
    let style = req.style_controls();
    if !style.is_empty() {
        return Err(ApiError::bad_request(format!(
            "GPT-SoVITS takes its delivery from the reference voice and has no style prompt, so {} cannot be used. `speed` and `max_pause_ms` are supported.",
            style.join(", ")
        )));
    }
    if let Some(frames) = req.stream_frames {
        if !req.stream || !(1..=64).contains(&frames) {
            return Err(ApiError::bad_request(
                "stream_frames requires stream=true and a batch size of 1 to 64",
            ));
        }
        if req.prosody.pause_limit_ms() != 0 {
            return Err(ApiError::bad_request(
                "Set max_pause_ms=0 when using stream_frames",
            ));
        }
    }
    if req.audio_sample.is_some() != req.audio_sample_text.is_some() {
        return Err(ApiError::bad_request(
            "audio_sample and audio_sample_text must be given together",
        ));
    }
    let language = Language::parse(req.language.as_deref().unwrap_or("auto"))?;
    let sample_language = match req.audio_sample_language.as_deref() {
        Some(name) => Language::parse(name)?,
        None => language,
    };
    let mut params = GenerationParams::new().speed(req.speed as f64);
    if let Some(top_k) = req.top_k {
        params = params.top_k(top_k);
    }
    if let Some(top_p) = req.top_p {
        params = params.top_p(top_p);
    }
    if let Some(temperature) = req.temperature {
        params = params.temperature(temperature);
    }
    if let Some(penalty) = req.repetition_penalty {
        params = params.repetition_penalty(penalty);
    }
    if let Some(steps) = req.sample_steps {
        if steps > 128 {
            return Err(ApiError::bad_request("sample_steps must be at most 128"));
        }
        params = params.sample_steps(steps);
    }
    if let Some(seed) = req.seed {
        params = params.seed(seed);
    }
    // `zh-TW` or `zh-CN` decides the word readings; without a region the
    // voice's own apply.
    if let Some(readings) = req.language.as_deref().and_then(Readings::of_tag) {
        params = params.readings(readings);
    }
    Ok((format, language, sample_language, params))
}

/// The voice a request asks for: its own sample, a registered voice, or the
/// default voice for OpenAI's voice names.
enum Voice {
    Cloned(Box<VoiceClonePrompt>),
    Registered(String),
}

fn resolve_voice(
    models: &Models,
    req: &SpeechRequest,
    sample_language: Language,
) -> Result<Voice, ApiError> {
    if let (Some(sample), Some(text)) = (&req.audio_sample, &req.audio_sample_text) {
        let prompt = models
            .model
            .create_voice_clone_prompt_as(
                AudioInput::Base64(sample.clone()),
                text,
                sample_language,
                sample_readings(req),
            )
            .map_err(|e| match e {
                // A sample that cannot be decoded is the caller's to correct.
                GptSovitsError::Audio(_) | GptSovitsError::Base64(_) => {
                    ApiError::bad_request(e.to_string())
                }
                other => other.into(),
            })?;
        return Ok(Voice::Cloned(Box::new(prompt)));
    }
    if let Some(name) = find_voice(&models.voices, &req.voice) {
        return Ok(Voice::Registered(name.to_string()));
    }
    match &models.default_voice {
        Some(default) if is_openai_voice(&req.voice) => Ok(Voice::Registered(default.clone())),
        _ => Err(ApiError::bad_request(format!(
            "Unknown voice '{}'. Registered voices: {}. Or send audio_sample with audio_sample_text.",
            req.voice,
            if models.voices.is_empty() {
                "none".to_string()
            } else {
                models.voices.keys().cloned().collect::<Vec<_>>().join(", ")
            }
        ))),
    }
}

/// How the speaker of a request's `audio_sample` reads Chinese: by the
/// region of `audio_sample_language`, else of `language`.
fn sample_readings(req: &SpeechRequest) -> Readings {
    [&req.audio_sample_language, &req.language]
        .into_iter()
        .find_map(|tag| tag.as_deref().and_then(Readings::of_tag))
        .unwrap_or_default()
}

/// The registered voice a request names: the exact name, or else the one
/// that differs only in case.
pub fn find_voice<'a>(
    voices: &'a BTreeMap<String, VoiceClonePrompt>,
    name: &str,
) -> Option<&'a str> {
    let name = name.trim();
    voices
        .get_key_value(name)
        .map(|(key, _)| key.as_str())
        .or_else(|| {
            voices
                .keys()
                .find(|key| key.eq_ignore_ascii_case(name))
                .map(String::as_str)
        })
}

/// Semantic tokens per `stream_frames` unit. A unit is 80 ms, the codec
/// frame of the qwen3_tts_rs API; GPT-SoVITS generates a token per 40 ms.
const TOKENS_PER_STREAM_FRAME: usize = 2;

/// What a request needs from the models before any audio is generated.
/// Preparing it first lets a bad voice, sample or option fail with HTTP 400
/// instead of an error event inside a stream that already started.
struct Prepared {
    voice: Voice,
    stream: StreamConfig,
}

// SAFETY: as for `Models`. A cloned voice holds tensors, which are only used
// while the models' mutex is held.
unsafe impl Send for Prepared {}

fn prepare(
    models: &Models,
    req: &SpeechRequest,
    sample_language: Language,
) -> Result<Prepared, ApiError> {
    let stream = match req.stream_frames {
        Some(frames) => {
            let version = models.model.version();
            if !version.is_vits() {
                return Err(ApiError::bad_request(format!(
                    "stream_frames needs a v2Pro or v2ProPlus model. This server runs {version}, which streams sentence by sentence"
                )));
            }
            let tokens = frames * TOKENS_PER_STREAM_FRAME;
            StreamConfig {
                first_chunk_tokens: tokens,
                chunk_tokens: tokens,
                ..StreamConfig::default()
            }
        }
        None => StreamConfig::default(),
    };
    Ok(Prepared {
        voice: resolve_voice(models, req, sample_language)?,
        stream,
    })
}

impl Prepared {
    fn prompt<'a>(&'a self, models: &'a Models) -> Result<&'a VoiceClonePrompt, ApiError> {
        match &self.voice {
            Voice::Cloned(prompt) => Ok(prompt.as_ref()),
            // The voices are fixed at startup, so the name is still there.
            Voice::Registered(name) => models
                .voices
                .get(name)
                .ok_or_else(|| ApiError::internal(format!("voice '{name}' is gone"))),
        }
    }
}

fn pcm_bytes(samples: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        bytes.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    bytes
}

/// POST /v1/audio/speech
pub async fn speech(
    State(state): State<AppState>,
    Json(req): Json<SpeechRequest>,
) -> Result<Response, ApiError> {
    let (format, language, sample_language, params) = validate(&req)?;
    tracing::info!(
        chars = req.input.chars().count(),
        voice = %req.voice,
        format = %format,
        stream = req.stream,
        clone = req.audio_sample.is_some(),
        "Speech request"
    );
    let (prepared, req) = {
        let state = state.clone();
        tokio::task::spawn_blocking(move || {
            let models = lock_models(&state);
            prepare(&models, &req, sample_language).map(|prepared| (prepared, req))
        })
        .await
        .map_err(task_error)??
    };
    if req.stream {
        return Ok(speech_stream(state, req, prepared, language, params));
    }
    let started = std::time::Instant::now();
    let prosody = req.prosody;
    let (mut waveform, sample_rate) = tokio::task::spawn_blocking(move || {
        let models = lock_models(&state);
        let output = models.model.generate_voice_clone_with_prompt(
            &req.input,
            language,
            prepared.prompt(&models)?,
            Some(params),
        )?;
        let rate = output.sample_rate;
        Ok::<_, ApiError>((
            output.waveforms.into_iter().next().unwrap_or_default(),
            rate,
        ))
    })
    .await
    .map_err(task_error)??;
    prosody.limit_pauses(&mut waveform, sample_rate);
    tracing::info!(
        "Generated {:.2}s of audio in {:.2}s",
        waveform.len() as f64 / sample_rate as f64,
        started.elapsed().as_secs_f64()
    );
    let (encoded, content_type) = encode_audio(&waveform, sample_rate, &format)
        .map_err(|e| ApiError::internal(format!("Audio encoding error: {e}")))?;
    Ok(([(header::CONTENT_TYPE, content_type)], encoded).into_response())
}

/// Stream 16-bit PCM at the model's sample rate as server-sent events.
fn speech_stream(
    state: AppState,
    req: SpeechRequest,
    prepared: Prepared,
    language: Language,
    params: GenerationParams,
) -> Response {
    let (tx, mut rx) = tokio::sync::mpsc::channel::<Vec<u8>>(8);
    let worker = tokio::task::spawn_blocking(move || {
        let models = lock_models(&state);
        let rate = models.model.sample_rate();
        models.model.stream_voice_clone_with_prompt(
            &req.input,
            language,
            prepared.prompt(&models)?,
            Some(params),
            prepared.stream,
            &mut |samples| {
                let mut piece = samples.to_vec();
                req.prosody.limit_pauses(&mut piece, rate);
                if piece.is_empty() {
                    return Ok(());
                }
                // The client went away: stop generating.
                tx.blocking_send(pcm_bytes(&piece))
                    .map_err(|_| GptSovitsError::Generation("the client closed the stream".into()))
            },
        )?;
        Ok::<_, ApiError>(())
    });
    let started = std::time::Instant::now();
    let stream = async_stream::stream! {
        while let Some(bytes) = rx.recv().await {
            let delta = SseAudioDelta {
                event_type: "speech.audio.delta",
                delta: BASE64_STANDARD.encode(bytes),
            };
            let data = serde_json::to_string(&delta).unwrap_or_default();
            yield Ok::<_, Infallible>(Event::default().data(data));
        }
        let result = worker.await.map_err(task_error).and_then(|r| r);
        if let Err(e) = result {
            let event = SseError { event_type: "error", error: e.message };
            yield Ok(Event::default().data(serde_json::to_string(&event).unwrap_or_default()));
        }
        tracing::info!("Finished stream in {:.2}s", started.elapsed().as_secs_f64());
        let done = SseAudioDone { event_type: "speech.audio.done" };
        yield Ok(Event::default().data(serde_json::to_string(&done).unwrap_or_default()));
    };
    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn request(value: serde_json::Value) -> SpeechRequest {
        serde_json::from_value(value).unwrap()
    }

    fn status(value: serde_json::Value) -> Option<u16> {
        validate(&request(value)).err().map(|e| e.status.as_u16())
    }

    #[test]
    fn defaults_follow_the_openai_api() {
        let req = request(json!({"input": "Hello"}));
        assert_eq!(
            (req.voice.as_str(), req.response_format.as_str(), req.speed),
            ("alloy", "wav", 1.0)
        );
        let (format, language, sample_language, params) = validate(&req).ok().unwrap();
        assert_eq!(format, "wav");
        assert_eq!(
            (language, sample_language),
            (Language::Auto, Language::Auto)
        );
        assert_eq!(params, GenerationParams::new());
    }

    #[test]
    fn invalid_requests_are_rejected_as_bad_requests() {
        for bad in [
            json!({"input": "  "}),
            json!({"input": "a".repeat(MAX_INPUT_LENGTH + 1)}),
            json!({"input": "Hi", "speed": 0.1}),
            json!({"input": "Hi", "response_format": "aac"}),
            json!({"input": "Hi", "stream": true}),
            json!({"input": "Hi", "language": "klingon"}),
            json!({"input": "Hi", "audio_sample": "AAAA"}),
            json!({"input": "Hi", "audio_sample_text": "text"}),
            json!({"input": "Hi", "sample_steps": 1000}),
        ] {
            assert_eq!(status(bad.clone()), Some(400), "{bad}");
        }
        assert_eq!(
            status(json!({"input": "Hi", "stream": true, "response_format": "pcm"})),
            None
        );
        // The limit counts characters, not bytes.
        assert_eq!(
            status(json!({"input": "語".repeat(MAX_INPUT_LENGTH)})),
            None
        );
    }

    #[test]
    fn request_options_reach_the_generation_parameters() {
        let req = request(json!({
            "input": "Hi", "speed": 1.5, "top_k": 5, "top_p": 0.9, "temperature": 0.8,
            "repetition_penalty": 1.2, "sample_steps": 8, "seed": 42,
            "language": "en", "audio_sample": "AAAA", "audio_sample_text": "你好", "audio_sample_language": "zh"
        }));
        let (_, language, sample_language, params) = validate(&req).ok().unwrap();
        assert_eq!(
            (language, sample_language),
            (Language::English, Language::Chinese)
        );
        let want = GenerationParams::new()
            .speed(1.5)
            .top_k(5)
            .top_p(0.9)
            .temperature(0.8)
            .repetition_penalty(1.2)
            .sample_steps(8)
            .seed(42);
        assert_eq!(params, want);
    }

    #[test]
    fn the_request_takes_the_fields_of_the_qwen3_api() {
        // Every field of the qwen3_tts_rs request parses.
        let req = request(json!({
            "input": "你好", "voice": "vivian", "model": "qwen3-tts", "response_format": "pcm",
            "speed": 1.0, "stream": true, "stream_frames": 4, "language": "zh-TW",
            "instructions": "", "expressive": false, "max_pause_ms": 0,
            "emotions": [], "emphasis": [],
            "audio_sample": "AAAA", "audio_sample_text": "參考文字"
        }));
        assert_eq!(req.stream_frames, Some(4));
        let (_, language, _, _) = validate(&req).ok().unwrap();
        assert_eq!(language, Language::Chinese);
        // Names, codes and regions, as in the qwen3_tts_rs API.
        for language in [
            "chinese", "Chinese", "zh", "zh_CN", "english", "en-US", "auto",
        ] {
            assert_eq!(
                status(json!({"input": "Hi", "language": language})),
                None,
                "{language}"
            );
        }
        // The pause limit is supported on its own.
        assert_eq!(status(json!({"input": "Hi", "max_pause_ms": 350})), None);
    }

    #[test]
    fn the_region_of_the_language_selects_the_readings() {
        let readings = |body: serde_json::Value| validate(&request(body)).ok().unwrap().3.readings;
        assert_eq!(readings(json!({"input": "你好"})), None);
        assert_eq!(readings(json!({"input": "你好", "language": "zh"})), None);
        assert_eq!(
            readings(json!({"input": "你好", "language": "zh-TW"})),
            Some(Readings::Taiwan)
        );
        assert_eq!(
            readings(json!({"input": "你好", "language": "zh_CN"})),
            Some(Readings::Mainland)
        );
        // A cloned voice reads its transcript by its own tag, else the request's.
        let sample = |body: serde_json::Value| sample_readings(&request(body));
        assert_eq!(sample(json!({"input": "你好"})), Readings::Mainland);
        assert_eq!(
            sample(json!({"input": "你好", "language": "zh-TW"})),
            Readings::Taiwan
        );
        assert_eq!(
            sample(json!({"input": "你好", "language": "zh-TW", "audio_sample_language": "zh-CN"})),
            Readings::Mainland
        );
    }

    #[test]
    fn style_controls_are_rejected_by_name() {
        for (key, value) in [
            ("instructions", json!("Speak in an urgent voice")),
            ("expressive", json!(true)),
            ("emotions", json!(["好奇"])),
            ("emphasis", json!(["三分鐘"])),
            ("pace", json!("brisk")),
            ("prosody_reference", json!("AAAA")),
        ] {
            let mut body = json!({"input": "Hi"});
            body[key] = value;
            let error = validate(&request(body)).err().unwrap();
            assert_eq!(error.status.as_u16(), 400, "{key}");
            assert!(error.message.contains(key), "{}", error.message);
        }
    }

    #[test]
    fn frame_streaming_rejects_incompatible_options() {
        let valid =
            json!({"input": "Hello", "stream": true, "response_format": "pcm", "stream_frames": 4});
        assert_eq!(status(valid.clone()), None);
        for (key, value) in [
            ("stream", json!(false)),
            ("stream_frames", json!(0)),
            ("stream_frames", json!(65)),
            ("max_pause_ms", json!(25)),
        ] {
            let mut body = valid.clone();
            body[key] = value;
            if key == "stream" {
                body["response_format"] = json!("wav");
            }
            assert_eq!(status(body), Some(400), "{key}");
        }
    }

    #[test]
    fn pcm_is_little_endian_16_bit_and_clipped() {
        assert_eq!(pcm_bytes(&[0.0, 1.0, -2.0]), [0, 0, 0xff, 0x7f, 0x01, 0x80]);
    }
}
