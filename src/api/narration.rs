// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! Narration directions of the qwen3_tts_rs API.
//!
//! They steer a model through a style prompt, which GPT-SoVITS does not have.
//! The fields are part of the request so that the same client code works
//! against both servers; a request that uses one is rejected by name instead
//! of being spoken without the direction.

/// Optional narration directions, flattened into the JSON request.
#[derive(Debug, Default, serde::Deserialize)]
pub struct Narration {
    /// One emotion for all paragraphs or one per non-empty line.
    #[serde(default)]
    pub emotions: Vec<String>,
    /// Phrases to stress.
    #[serde(default)]
    pub emphasis: Vec<String>,
    /// Speaking pace as a style (`slow`, `natural`, `brisk`).
    pub pace: Option<String>,
}

impl Narration {
    /// The names of the directions this request gives.
    pub fn directions(&self) -> Vec<&'static str> {
        let mut used = Vec::new();
        if !self.emotions.is_empty() {
            used.push("emotions");
        }
        if !self.emphasis.is_empty() {
            used.push("emphasis");
        }
        if self.pace.is_some() {
            used.push("pace");
        }
        used
    }
}
