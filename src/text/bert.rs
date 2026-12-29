// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! BERT encoders for the text front end.
//!
//! Two models share the encoder defined here: `chinese-roberta-wwm-ext-large`,
//! whose third-to-last hidden state conditions the text-to-semantic model on
//! Chinese text, and the BERT-base inside the g2pW polyphone model.
//!
//! Inputs are one unpadded sentence at a time, so there is no attention mask,
//! and the token type is always 0.

use crate::error::{GptSovitsError, Result};
use crate::layers::{Embedding, LayerNorm, Linear};
use crate::tensor::{DType, Device, Tensor};
use crate::weights::{load_checkpoint, Weights};
use std::path::Path;
use std::sync::Arc;
use tokenizers::Tokenizer;

/// BERT's layer normalization epsilon.
const LAYER_NORM_EPS: f64 = 1e-12;
/// Longest input the position table covers, special tokens included.
const MAX_POSITIONS: usize = 512;
/// `[CLS]` and `[SEP]` in the Chinese BERT vocabulary.
const CLS: i64 = 101;
const SEP: i64 = 102;

/// One post-norm transformer layer.
struct BertLayer {
    query: Linear,
    key: Linear,
    value: Linear,
    attention_out: Linear,
    attention_norm: LayerNorm,
    intermediate: Linear,
    output: Linear,
    output_norm: LayerNorm,
}

impl BertLayer {
    fn load(w: &mut Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            query: Linear::load(w, &format!("{prefix}.attention.self.query"))?,
            key: Linear::load(w, &format!("{prefix}.attention.self.key"))?,
            value: Linear::load(w, &format!("{prefix}.attention.self.value"))?,
            attention_out: Linear::load(w, &format!("{prefix}.attention.output.dense"))?,
            attention_norm: LayerNorm::load(
                w,
                &format!("{prefix}.attention.output.LayerNorm"),
                LAYER_NORM_EPS,
            )?,
            intermediate: Linear::load(w, &format!("{prefix}.intermediate.dense"))?,
            output: Linear::load(w, &format!("{prefix}.output.dense"))?,
            output_norm: LayerNorm::load(w, &format!("{prefix}.output.LayerNorm"), LAYER_NORM_EPS)?,
        })
    }

    fn forward(&self, x: &Tensor, heads: i64) -> Tensor {
        let size = x.size();
        let (len, dim) = (size[1], size[2]);
        let split = |y: Tensor| y.view(&[1, len, heads, dim / heads]).transpose(1, 2);
        let attention = Tensor::attention(
            &split(self.query.forward(x)),
            &split(self.key.forward(x)),
            &split(self.value.forward(x)),
            None,
        )
        .transpose(1, 2)
        .reshape(&[1, len, dim]);
        let x = self
            .attention_norm
            .forward(&(x + self.attention_out.forward(&attention)));
        let mlp = self
            .output
            .forward(&self.intermediate.forward(&x).gelu_erf());
        self.output_norm.forward(&(&x + mlp))
    }
}

/// Embeddings plus the first layers of a BERT encoder.
pub struct BertEncoder {
    word: Embedding,
    /// `[MAX_POSITIONS, dim]`
    position: Tensor,
    /// Row 0 of the token type table, `[dim]`.
    token_type: Tensor,
    embedding_norm: LayerNorm,
    layers: Vec<BertLayer>,
    heads: i64,
    device: Device,
}

impl BertEncoder {
    /// Load the encoder stored under `{prefix}embeddings` / `{prefix}encoder`
    /// (Hugging Face names), leaving out the last `skip_last` layers.
    ///
    /// The tensors of skipped layers are discarded, so a later
    /// [`Weights::finish`] does not report them.
    pub fn load(w: &mut Weights, prefix: &str, heads: i64, skip_last: usize) -> Result<Self> {
        let layer_prefix = format!("{prefix}encoder.layer.");
        let total = w
            .names()
            .filter_map(|name| name.strip_prefix(layer_prefix.as_str()))
            .filter_map(|rest| rest.split('.').next()?.parse::<usize>().ok())
            .max()
            .map(|last| last + 1)
            .ok_or_else(|| {
                GptSovitsError::ModelLoad(format!(
                    "no tensors named {layer_prefix}N.* in the checkpoint"
                ))
            })?;
        if skip_last >= total {
            return Err(GptSovitsError::ModelLoad(format!(
                "cannot skip {skip_last} of {total} encoder layers"
            )));
        }
        let keep = total - skip_last;
        let layers = (0..keep)
            .map(|i| BertLayer::load(w, &format!("{layer_prefix}{i}")))
            .collect::<Result<Vec<_>>>()?;
        for i in keep..total {
            w.discard(&format!("{layer_prefix}{i}."));
        }

        let word = Embedding::load(w, &format!("{prefix}embeddings.word_embeddings"))?;
        let dim = word.weight().size()[1];
        if dim % heads != 0 {
            return Err(GptSovitsError::ModelLoad(format!(
                "encoder width {dim} is not divisible by {heads} heads"
            )));
        }
        let position = w.tensor(&format!("{prefix}embeddings.position_embeddings.weight"))?;
        let token_type = w
            .tensor(&format!("{prefix}embeddings.token_type_embeddings.weight"))?
            .select(0, 0);
        let embedding_norm =
            LayerNorm::load(w, &format!("{prefix}embeddings.LayerNorm"), LAYER_NORM_EPS)?;
        // A buffer some checkpoints carry; positions are simply 0..len here.
        w.discard(&format!("{prefix}embeddings.position_ids"));
        Ok(Self {
            word,
            position,
            token_type,
            embedding_norm,
            layers,
            heads,
            device: w.device,
        })
    }

    /// Number of layers that run.
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Width of the hidden states.
    pub fn hidden_size(&self) -> i64 {
        self.word.weight().size()[1]
    }

    /// Longest sequence [`BertEncoder::forward`] accepts.
    pub fn max_len(&self) -> usize {
        (self.position.size()[0] as usize).min(MAX_POSITIONS)
    }

    /// The output of the last loaded layer for one sequence of token ids,
    /// special tokens included: `[1, len, dim]`.
    pub fn forward(&self, ids: &[i64]) -> Result<Tensor> {
        let len = ids.len();
        if len == 0 || len > self.max_len() {
            return Err(GptSovitsError::InvalidInput(format!(
                "BERT input of {len} tokens (accepted: 1 to {})",
                self.max_len()
            )));
        }
        let vocab = self.word.weight().size()[0];
        if let Some(bad) = ids.iter().find(|&&id| id < 0 || id >= vocab) {
            return Err(GptSovitsError::InvalidInput(format!(
                "token id {bad} outside the {vocab}-entry vocabulary"
            )));
        }
        let ids = Tensor::from_i64(ids, &[1, len as i64]).to_device(self.device);
        let x = self.word.forward(&ids) + self.position.narrow(0, 0, len as i64) + &self.token_type;
        let mut x = self.embedding_norm.forward(&x);
        for (i, layer) in self.layers.iter().enumerate() {
            x = layer.forward(&x, self.heads);
            // The weights are widened as they are used (`Weights::keep_half`).
            // Computing every few layers lets go of the widened copies
            // before the next ones are made.
            if i % 4 == 3 {
                x.eval();
            }
        }
        Ok(x)
    }
}

/// Attention heads recorded in the `config.json` next to a checkpoint, or the
/// BERT convention of 64 dimensions per head when there is no such file.
pub(crate) fn heads_from_config(checkpoint: &Path, key: &str, width: i64) -> i64 {
    let from_file = || -> Option<i64> {
        let text = std::fs::read_to_string(checkpoint.with_file_name("config.json")).ok()?;
        let json: serde_json::Value = serde_json::from_str(&text).ok()?;
        json[key].as_i64().filter(|&h| h > 0 && width % h == 0)
    };
    from_file().unwrap_or((width / 64).max(1))
}

/// `chinese-roberta-wwm-ext-large` as a per-phoneme feature extractor.
///
/// GPT-SoVITS conditions on `hidden_states[-3]`: the output of the
/// third-to-last layer, so the last two layers never run and are not loaded.
pub struct BertFeatures {
    encoder: BertEncoder,
    tokenizer: Arc<Tokenizer>,
    dtype: DType,
}

impl BertFeatures {
    /// Layers after the one whose output is used.
    const SKIPPED_LAYERS: usize = 2;

    /// Load `pytorch_model.bin` (or a safetensors file with the same names).
    ///
    /// `tokenizer` must be the Chinese BERT WordPiece tokenizer; it splits
    /// Chinese text into one token per character.
    pub fn load(
        path: &Path,
        tokenizer: Arc<Tokenizer>,
        device: Device,
        dtype: DType,
    ) -> Result<Self> {
        let checkpoint = load_checkpoint(path)?;
        let width = checkpoint
            .tensors
            .get("bert.embeddings.word_embeddings.weight")
            .map(|t| t.shape[1])
            .ok_or_else(|| {
                GptSovitsError::ModelLoad(format!(
                    "{}: not a BERT checkpoint (no bert.embeddings.word_embeddings.weight)",
                    path.display()
                ))
            })?;
        let heads = heads_from_config(path, "num_attention_heads", width);
        let mut w = Weights::new(
            checkpoint.tensors,
            device,
            dtype,
            path.display().to_string(),
        )
        .keep_half();
        let encoder = BertEncoder::load(&mut w, "bert.", heads, Self::SKIPPED_LAYERS)?;
        // The pooler and the masked-language-model head are not used.
        w.discard("bert.pooler.");
        w.discard("cls.");
        w.finish()?;
        Ok(Self {
            encoder,
            tokenizer,
            dtype,
        })
    }

    /// Width of one feature vector (1024).
    pub fn dim(&self) -> i64 {
        self.encoder.hidden_size()
    }

    /// The hidden state GPT-SoVITS uses for token ids that already include
    /// `[CLS]` and `[SEP]`: `[len, dim]`, special tokens still in place.
    pub fn hidden(&self, ids: &[i64]) -> Result<Tensor> {
        Ok(self.encoder.forward(ids)?.squeeze_dim(0))
    }

    /// Features for token ids without special tokens, one row per token:
    /// `[len, dim]`. Inputs longer than the model's window are encoded in
    /// consecutive windows.
    pub fn token_features(&self, ids: &[i64]) -> Result<Tensor> {
        let window = self.encoder.max_len() - 2;
        let mut parts = Vec::new();
        for chunk in ids.chunks(window) {
            let mut input = Vec::with_capacity(chunk.len() + 2);
            input.push(CLS);
            input.extend_from_slice(chunk);
            input.push(SEP);
            parts.push(self.hidden(&input)?.narrow(0, 1, chunk.len() as i64));
        }
        match parts.len() {
            0 => Err(GptSovitsError::InvalidInput("no tokens to encode".into())),
            1 => Ok(parts.remove(0)),
            _ => Ok(Tensor::cat(&parts, 0)),
        }
    }

    /// Features for `text`, each character's vector repeated once per
    /// phoneme as `word2ph` says: `[sum(word2ph), dim]`.
    pub fn features(&self, text: &str, word2ph: &[i32]) -> Result<Tensor> {
        let encoding = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| GptSovitsError::Tokenization(format!("BERT tokenizer: {e}")))?;
        let ids: Vec<i64> = encoding.get_ids().iter().map(|&id| id as i64).collect();
        if ids.len() != word2ph.len() {
            return Err(GptSovitsError::Tokenization(format!(
                "{:?} has {} BERT tokens for {} characters",
                text,
                ids.len(),
                word2ph.len()
            )));
        }
        let features = self.token_features(&ids)?;
        Ok(repeat_rows(&features, word2ph))
    }

    /// Floating point type of the features.
    pub fn dtype(&self) -> DType {
        self.dtype
    }
}

/// Repeat row `i` of `[rows, dim]` `counts[i]` times.
pub(crate) fn repeat_rows(rows: &Tensor, counts: &[i32]) -> Tensor {
    let index: Vec<i64> = counts
        .iter()
        .enumerate()
        .flat_map(|(row, &n)| std::iter::repeat_n(row as i64, n.max(0) as usize))
        .collect();
    let index = Tensor::from_i64(&index, &[index.len() as i64]).to_device(rows.device());
    rows.index_select(0, &index)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_repeat_by_their_counts_in_order() {
        let device = Device::select("cpu").unwrap();
        let rows = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]).to_device(device);
        let out = repeat_rows(&rows, &[2, 0, 1]);
        assert_eq!(out.size(), [3, 2]);
        assert_eq!(out.to_vec_f32(), [1.0, 2.0, 1.0, 2.0, 5.0, 6.0]);
    }

    #[test]
    fn exact_gelu_matches_the_closed_form() {
        let device = Device::select("cpu").unwrap();
        let x = Tensor::from_f32(&[-3.0, -1.0, 0.0, 0.5, 2.0], &[5]).to_device(device);
        // x * Phi(x), values from the definition.
        let want = [-0.004_049_69, -0.158_655_25, 0.0, 0.345_731_23, 1.954_499_7];
        for (got, want) in x.gelu_erf().to_vec_f32().iter().zip(want) {
            assert!((got - want).abs() < 1e-6, "{got} vs {want}");
        }
    }
}
