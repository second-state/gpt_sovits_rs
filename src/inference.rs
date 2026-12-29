// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! The autoregressive text-to-semantic model ("GPT" in GPT-SoVITS).
//!
//! A 24-layer decoder-only transformer reads the phonemes of the reference
//! transcript and of the text to speak, each summed with a projected BERT
//! feature, followed by the semantic tokens of the reference audio. It then
//! continues the token sequence at 25 tokens per second of speech until it
//! emits the end token.
//!
//! [`T2SModel::start`] runs the prompt and returns a [`T2SState`] holding the
//! key/value cache; [`T2SState::step`] feeds one token and returns the logits
//! for the next. [`T2SModel::generate`] wraps both with sampling.

pub mod sampling;
pub mod stream;

use crate::config::T2SConfig;
use crate::error::{GptSovitsError, Result};
use crate::layers::{Embedding, LayerNorm, Linear};
use crate::tensor::{DType, Device, Tensor};
use crate::weights::Weights;
pub use sampling::{Rng, SamplingParams};
pub use stream::T2SStream;

/// The end token may not be sampled during the first steps (0.4 s of speech).
pub(crate) const MIN_TOKENS: usize = 11;
/// Hard limit on generated tokens: 60 s of speech.
pub const MAX_TOKENS: usize = 1500;

/// Rows `start..start + len` of the sinusoidal position table, `[len, dim]`.
fn sine_positions(start: usize, len: usize, dim: usize) -> Vec<f32> {
    let mut out = vec![0f32; len * dim];
    let scale = -(10000f64.ln()) / dim as f64;
    for row in 0..len {
        let position = (start + row) as f32;
        for pair in 0..dim / 2 {
            // Computed in f32, as the reference table is.
            let rate = ((2 * pair) as f64 * scale).exp() as f32;
            out[row * dim + 2 * pair] = (position * rate).sin();
            out[row * dim + 2 * pair + 1] = (position * rate).cos();
        }
    }
    out
}

/// One post-norm transformer block with packed query/key/value projection.
struct Block {
    qkv: Linear,
    out: Linear,
    linear1: Linear,
    linear2: Linear,
    norm1: LayerNorm,
    norm2: LayerNorm,
    heads: i64,
}

/// Keys and values of one block.
enum LayerCache {
    /// `[1, heads, T, head_dim]` each, extended by concatenation.
    Split { k: Tensor, v: Tensor },
    /// One row per position, its key then its value, in a table
    /// `[capacity, 2 * dim]` of which `len` rows are in use. Extending it
    /// writes one row, where concatenation copies them all.
    #[cfg(feature = "mlx")]
    Rows { rows: Tensor, len: i64 },
}

/// Rows a [`LayerCache::Rows`] table grows by when it is full.
#[cfg(feature = "mlx")]
const CACHE_ROWS: i64 = 256;

impl Block {
    fn load(w: &mut Weights, prefix: &str, heads: i64) -> Result<Self> {
        Ok(Self {
            qkv: Linear::from_tensors(
                w.tensor(&format!("{prefix}.self_attn.in_proj_weight"))?,
                Some(w.tensor(&format!("{prefix}.self_attn.in_proj_bias"))?),
            ),
            out: Linear::load(w, &format!("{prefix}.self_attn.out_proj"))?,
            linear1: Linear::load(w, &format!("{prefix}.linear1"))?,
            linear2: Linear::load(w, &format!("{prefix}.linear2"))?,
            norm1: LayerNorm::load(w, &format!("{prefix}.norm1"), 1e-5)?,
            norm2: LayerNorm::load(w, &format!("{prefix}.norm2"), 1e-5)?,
            heads,
        })
    }

    /// Split `[1, L, 3 * dim]` into head-separated query, key and value.
    fn project(&self, x: &Tensor) -> [Tensor; 3] {
        let qkv = self.qkv.forward(x);
        let size = qkv.size();
        let (len, dim) = (size[1], size[2] / 3);
        [0, 1, 2].map(|i| {
            qkv.narrow(2, i * dim, dim)
                .view(&[1, len, self.heads, dim / self.heads])
                .transpose(1, 2)
        })
    }

    /// Head-separated `[1, heads, L, head_dim]` back to `[1, L, dim]`.
    fn join(x: &Tensor) -> Tensor {
        let size = x.size();
        x.transpose(1, 2).reshape(&[1, size[2], size[1] * size[3]])
    }

    /// The rest of the block after attention, `[1, L, dim]`.
    fn finish(&self, x: &Tensor, attention: &Tensor) -> Tensor {
        let x = self.norm1.forward(&(x + self.out.forward(attention)));
        let mlp = self.linear2.forward(&self.linear1.forward(&x).relu());
        self.norm2.forward(&(&x + mlp))
    }

    /// Run the whole prompt under `mask` and start this block's cache.
    fn prompt(&self, x: &Tensor, mask: &Tensor) -> (Tensor, LayerCache) {
        let [q, k, v] = self.project(x);
        let attention = Self::join(&Tensor::attention(&q, &k, &v, Some(mask)));
        let out = self.finish(x, &attention);
        #[cfg(feature = "mlx")]
        if Tensor::attends_rows(x.kind(), q.size()[3]) {
            let rows = Tensor::cat(&[Self::join(&k), Self::join(&v)], 2).squeeze_dim(0);
            let len = rows.size()[0];
            return (out, LayerCache::Rows { rows, len });
        }
        (out, LayerCache::Split { k, v })
    }

    /// Run one new position against the cache.
    fn step(&self, x: &Tensor, cache: &mut LayerCache) -> Tensor {
        match cache {
            LayerCache::Split { k, v } => {
                let [q, new_k, new_v] = self.project(x);
                *k = Tensor::cat(&[k.shallow_clone(), new_k], 2);
                *v = Tensor::cat(&[v.shallow_clone(), new_v], 2);
                let attention = Self::join(&Tensor::attention(&q, k, v, None));
                self.finish(x, &attention)
            }
            #[cfg(feature = "mlx")]
            LayerCache::Rows { rows, len } => {
                let qkv = self.qkv.forward(x);
                let dim = x.numel();
                if *len == rows.size()[0] {
                    let more = Tensor::zeros(&[CACHE_ROWS, 2 * dim], x.kind(), x.device());
                    *rows = Tensor::cat(&[rows.shallow_clone(), more], 0);
                }
                let row = qkv.narrow(2, dim, 2 * dim).view(&[1, 2 * dim]);
                *rows = rows.set_rows(*len, &row);
                *len += 1;
                let attention = Tensor::attend_rows(&qkv, rows, *len).view(&x.size());
                self.finish(x, &attention)
            }
        }
    }
}

/// The text-to-semantic transformer.
pub struct T2SModel {
    config: T2SConfig,
    bert_proj: Linear,
    text_embedding: Embedding,
    audio_embedding: Embedding,
    text_alpha: f64,
    audio_alpha: f64,
    blocks: Vec<Block>,
    predict: Linear,
    device: Device,
    dtype: DType,
}

/// A decoding run in progress: the cache and the position of the next token.
pub struct T2SState<'m> {
    model: &'m T2SModel,
    caches: Vec<LayerCache>,
    /// Semantic tokens of the reference audio.
    prompt_len: usize,
    /// Tokens fed through [`T2SState::step`] so far.
    generated: usize,
}

impl T2SModel {
    /// Build the model from a checkpoint's tensors (names start with `model.`).
    pub fn load(w: &mut Weights, config: T2SConfig) -> Result<Self> {
        let heads = config.head;
        let scalar =
            |w: &mut Weights, name: &str| -> Result<f64> { Ok(w.host(name)?.f32()[0] as f64) };
        let model = Self {
            bert_proj: Linear::load(w, "model.bert_proj")?,
            text_embedding: Embedding::load(w, "model.ar_text_embedding.word_embeddings")?,
            audio_embedding: Embedding::load(w, "model.ar_audio_embedding.word_embeddings")?,
            text_alpha: scalar(w, "model.ar_text_position.alpha")?,
            audio_alpha: scalar(w, "model.ar_audio_position.alpha")?,
            blocks: (0..config.n_layer)
                .map(|i| Block::load(w, &format!("model.h.layers.{i}"), heads))
                .collect::<Result<_>>()?,
            predict: Linear::load(w, "model.ar_predict_layer")?,
            device: w.device,
            dtype: w.dtype,
            config,
        };
        let phonemes = model.text_embedding.weight().size()[0];
        if phonemes != model.config.phoneme_vocab_size {
            return Err(GptSovitsError::ModelLoad(format!(
                "text embedding has {phonemes} phonemes, config says {}",
                model.config.phoneme_vocab_size
            )));
        }
        Ok(model)
    }

    /// The model's configuration.
    pub fn config(&self) -> &T2SConfig {
        &self.config
    }

    /// The end-of-speech token.
    pub fn eos(&self) -> i64 {
        self.config.eos
    }

    fn positions(&self, start: usize, len: usize, alpha: f64) -> Tensor {
        let dim = self.config.hidden_dim as usize;
        let table = Tensor::from_f32(
            &sine_positions(start, len, dim),
            &[1, len as i64, dim as i64],
        );
        (table.to_device(self.device) * alpha).to_dtype(self.dtype)
    }

    fn logits(&self, x: &Tensor) -> Vec<f32> {
        let last = x.narrow(1, x.size()[1] - 1, 1);
        self.predict.forward(&last).to_vec_f32()
    }

    /// Run the prompt: `phones` are the phoneme ids of the reference
    /// transcript followed by the text to speak, `bert` their `[1024, n]`
    /// BERT features (zeros where a language has none), and `prompt` the
    /// semantic tokens of the reference audio.
    ///
    /// Returns the state and the logits for the first new token.
    pub fn start(
        &self,
        phones: &[i64],
        bert: &Tensor,
        prompt: &[i64],
    ) -> Result<(T2SState<'_>, Vec<f32>)> {
        let n = phones.len();
        if n == 0 {
            return Err(GptSovitsError::InvalidInput("no phonemes to speak".into()));
        }
        if bert.size() != [1024, n as i64] {
            return Err(GptSovitsError::InvalidInput(format!(
                "BERT features are {:?}, expected [1024, {n}]",
                bert.size()
            )));
        }
        let limit = self.config.phoneme_vocab_size;
        if let Some(bad) = phones.iter().find(|&&p| p < 0 || p >= limit) {
            return Err(GptSovitsError::InvalidInput(format!(
                "phoneme id {bad} outside the model's {limit} phonemes"
            )));
        }
        if let Some(bad) = prompt.iter().find(|&&t| t < 0 || t >= self.config.eos) {
            return Err(GptSovitsError::InvalidInput(format!(
                "reference token {bad} outside the codebook"
            )));
        }
        let ids = |values: &[i64]| {
            Tensor::from_i64(values, &[1, values.len() as i64]).to_device(self.device)
        };

        let bert = bert
            .to_device(self.device)
            .to_dtype(self.dtype)
            .transpose(0, 1)
            .unsqueeze(0);
        let x = self.text_embedding.forward(&ids(phones)) + self.bert_proj.forward(&bert);
        let x = x + self.positions(0, n, self.text_alpha);
        let m = prompt.len();
        let xy = if m > 0 {
            let y =
                self.audio_embedding.forward(&ids(prompt)) + self.positions(0, m, self.audio_alpha);
            Tensor::cat(&[x, y], 1)
        } else {
            x
        };

        // Text positions see the text only. Audio positions see all text and
        // the audio up to themselves.
        let len = n + m;
        let mut mask = vec![0f32; len * len];
        for row in 0..len {
            for col in n.max(row + 1)..len {
                mask[row * len + col] = f32::NEG_INFINITY;
            }
        }
        let mask = Tensor::from_f32(&mask, &[len as i64, len as i64])
            .to_device(self.device)
            .to_dtype(self.dtype);

        let mut caches = Vec::with_capacity(self.blocks.len());
        let mut hidden = xy;
        for block in &self.blocks {
            let (next, cache) = block.prompt(&hidden, &mask);
            hidden = next;
            caches.push(cache);
        }
        let logits = self.logits(&hidden);
        Ok((
            T2SState {
                model: self,
                caches,
                prompt_len: m,
                generated: 0,
            },
            logits,
        ))
    }

    /// Generate semantic tokens for the text after the reference transcript.
    ///
    /// Stops at the end token, at `max_tokens`, or at [`MAX_TOKENS`].
    pub fn generate(
        &self,
        phones: &[i64],
        bert: &Tensor,
        prompt: &[i64],
        params: &SamplingParams,
        max_tokens: usize,
        rng: &mut Rng,
    ) -> Result<Vec<i64>> {
        let mut stream = T2SStream::new(self, phones, bert, prompt, params, max_tokens)?;
        while stream.next_token(rng).is_some() {}
        let generated = stream.tokens().to_vec();
        if generated.is_empty() {
            return Err(GptSovitsError::Generation(
                "the model ended before producing any speech token".into(),
            ));
        }
        tracing::debug!(tokens = generated.len(), "text-to-semantic decoding done");
        Ok(generated)
    }
}

impl T2SState<'_> {
    /// Feed one semantic token and return the logits for the next.
    pub fn step(&mut self, token: i64) -> Vec<f32> {
        let model = self.model;
        let id = Tensor::from_i64(&[token], &[1, 1]).to_device(model.device);
        let position = self.prompt_len + self.generated;
        let mut hidden =
            model.audio_embedding.forward(&id) + model.positions(position, 1, model.audio_alpha);
        for (block, cache) in model.blocks.iter().zip(&mut self.caches) {
            hidden = block.step(&hidden, cache);
        }
        self.generated += 1;
        model.logits(&hidden)
    }

    /// Tokens fed so far.
    pub fn generated(&self) -> usize {
        self.generated
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_table_matches_the_closed_form() {
        let table = sine_positions(3, 2, 8);
        assert_eq!(table.len(), 16);
        // Row 0 is position 3: sin(3), cos(3), sin(3 / 10), cos(3 / 10), ...
        let expected = [3f32.sin(), 3f32.cos(), 0.3f32.sin(), 0.3f32.cos()];
        for (a, b) in table.iter().zip(expected) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
        // Row 1 is position 4.
        assert!((table[8] - 4f32.sin()).abs() < 1e-6);
        // A table read in two parts equals one read whole.
        let whole = sine_positions(0, 5, 8);
        assert_eq!(&whole[24..40], &table[..]);
    }
}
