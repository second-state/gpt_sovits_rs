// model from cisco-ai/mini-bart-g2p

//! English grapheme-to-phoneme conversion with `cisco-ai/mini-bart-g2p`, a
//! three-layer BART that spells a word out as ARPAbet phonemes.

use std::{path::Path, str::FromStr, sync::Arc};

use crate::error::{GptSovitsError, Result};
use crate::layers::{Embedding, LayerNorm, Linear};
use crate::tensor::{DType, Device, Tensor};
use crate::weights::{load_checkpoint, Weights};

static MINI_BART_G2P_TOKENIZER: &str = include_str!("../../resource/tokenizer.mini-bart-g2p.json");

static DECODER_START_TOKEN_ID: u32 = 2;

#[allow(unused)]
static BOS_TOKEN: &str = "<s>";
#[allow(unused)]
static EOS_TOKEN: &str = "</s>";

#[allow(unused)]
static BOS_TOKEN_ID: u32 = 0;
static EOS_TOKEN_ID: u32 = 2;

/// Longest phoneme sequence generated for one word.
const MAX_NEW_TOKENS: usize = 50;
/// BART's learned position table starts two rows in.
const POSITION_OFFSET: i64 = 2;
const LAYER_NORM_EPS: f64 = 1e-5;

/// Query/key/value/output projections of one attention block.
struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
}

impl Attention {
    fn load(w: &mut Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            q: Linear::load(w, &format!("{prefix}.q_proj"))?,
            k: Linear::load(w, &format!("{prefix}.k_proj"))?,
            v: Linear::load(w, &format!("{prefix}.v_proj"))?,
            out: Linear::load(w, &format!("{prefix}.out_proj"))?,
        })
    }

    /// `[1, len, dim]` to `[1, heads, len, dim / heads]`.
    fn split(x: Tensor, heads: i64) -> Tensor {
        let size = x.size();
        x.view(&[1, size[1], heads, size[2] / heads])
            .transpose(1, 2)
    }

    /// Attend from `x` to keys and values that are already split into heads.
    fn attend(&self, x: &Tensor, k: &Tensor, v: &Tensor, heads: i64) -> Tensor {
        let size = x.size();
        let q = Self::split(self.q.forward(x), heads);
        let out = Tensor::attention(&q, k, v, None)
            .transpose(1, 2)
            .reshape(&[1, size[1], size[2]]);
        self.out.forward(&out)
    }

    fn keys_values(&self, source: &Tensor, heads: i64) -> (Tensor, Tensor) {
        (
            Self::split(self.k.forward(source), heads),
            Self::split(self.v.forward(source), heads),
        )
    }
}

struct EncoderLayer {
    self_attn: Attention,
    self_attn_norm: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    final_norm: LayerNorm,
}

struct DecoderLayer {
    self_attn: Attention,
    self_attn_norm: LayerNorm,
    cross_attn: Attention,
    cross_attn_norm: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    final_norm: LayerNorm,
}

/// Keys and values one decoder layer attends to.
struct DecoderCache {
    /// Self-attention over the tokens decoded so far; grows by one per step.
    self_kv: Option<(Tensor, Tensor)>,
    /// Cross-attention over the encoder output; fixed for the whole word.
    cross_kv: (Tensor, Tensor),
}

/// Decoding state for one word.
pub struct G2pEnState {
    caches: Vec<DecoderCache>,
    position: usize,
}

/// The mini-BART encoder-decoder.
pub struct BartG2p {
    /// Token embedding shared by the encoder, the decoder and the output layer.
    shared: Embedding,
    encoder_positions: Tensor,
    decoder_positions: Tensor,
    encoder_embedding_norm: LayerNorm,
    decoder_embedding_norm: LayerNorm,
    encoder_layers: Vec<EncoderLayer>,
    decoder_layers: Vec<DecoderLayer>,
    /// `sqrt(d_model)`: the model was trained with scaled embeddings.
    embed_scale: f64,
    encoder_heads: i64,
    decoder_heads: i64,
    device: Device,
}

fn count_layers(w: &Weights, prefix: &str) -> usize {
    w.names()
        .filter_map(|name| name.strip_prefix(prefix))
        .filter_map(|rest| rest.split('.').next()?.parse::<usize>().ok())
        .max()
        .map_or(0, |last| last + 1)
}

impl BartG2p {
    /// Load `model.safetensors` of `cisco-ai/mini-bart-g2p`. The head counts
    /// come from the `config.json` beside it (4 when it is absent).
    pub fn load(path: &Path, device: Device, dtype: DType) -> Result<Self> {
        let checkpoint = load_checkpoint(path)?;
        let config: serde_json::Value = std::fs::read_to_string(path.with_file_name("config.json"))
            .ok()
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or_default();
        let mut w = Weights::new(
            checkpoint.tensors,
            device,
            dtype,
            path.display().to_string(),
        );
        let shared = Embedding::load(&mut w, "model.shared").map_err(|_| {
            GptSovitsError::ModelLoad(format!(
                "{}: not a BART checkpoint (no model.shared.weight)",
                path.display()
            ))
        })?;
        let dim = shared.weight().size()[1];
        let heads = |key: &str| -> Result<i64> {
            let heads = config[key].as_i64().unwrap_or(4);
            if heads <= 0 || dim % heads != 0 {
                return Err(GptSovitsError::ModelLoad(format!(
                    "{}: {key} = {heads} does not divide the model width {dim}",
                    path.display()
                )));
            }
            Ok(heads)
        };
        let (encoder_heads, decoder_heads) = (
            heads("encoder_attention_heads")?,
            heads("decoder_attention_heads")?,
        );
        let norm = |w: &mut Weights, prefix: &str| LayerNorm::load(w, prefix, LAYER_NORM_EPS);

        let encoder_layers = (0..count_layers(&w, "model.encoder.layers."))
            .map(|i| {
                let p = format!("model.encoder.layers.{i}");
                Ok(EncoderLayer {
                    self_attn: Attention::load(&mut w, &format!("{p}.self_attn"))?,
                    self_attn_norm: norm(&mut w, &format!("{p}.self_attn_layer_norm"))?,
                    fc1: Linear::load(&mut w, &format!("{p}.fc1"))?,
                    fc2: Linear::load(&mut w, &format!("{p}.fc2"))?,
                    final_norm: norm(&mut w, &format!("{p}.final_layer_norm"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let decoder_layers = (0..count_layers(&w, "model.decoder.layers."))
            .map(|i| {
                let p = format!("model.decoder.layers.{i}");
                Ok(DecoderLayer {
                    self_attn: Attention::load(&mut w, &format!("{p}.self_attn"))?,
                    self_attn_norm: norm(&mut w, &format!("{p}.self_attn_layer_norm"))?,
                    cross_attn: Attention::load(&mut w, &format!("{p}.encoder_attn"))?,
                    cross_attn_norm: norm(&mut w, &format!("{p}.encoder_attn_layer_norm"))?,
                    fc1: Linear::load(&mut w, &format!("{p}.fc1"))?,
                    fc2: Linear::load(&mut w, &format!("{p}.fc2"))?,
                    final_norm: norm(&mut w, &format!("{p}.final_layer_norm"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if encoder_layers.is_empty() || decoder_layers.is_empty() {
            return Err(GptSovitsError::ModelLoad(format!(
                "{}: no encoder or decoder layers found",
                path.display()
            )));
        }
        let model = Self {
            encoder_positions: w.tensor("model.encoder.embed_positions.weight")?,
            decoder_positions: w.tensor("model.decoder.embed_positions.weight")?,
            encoder_embedding_norm: norm(&mut w, "model.encoder.layernorm_embedding")?,
            decoder_embedding_norm: norm(&mut w, "model.decoder.layernorm_embedding")?,
            encoder_layers,
            decoder_layers,
            embed_scale: if config["scale_embedding"].as_bool().unwrap_or(true) {
                (dim as f64).sqrt()
            } else {
                1.0
            },
            encoder_heads,
            decoder_heads,
            shared,
            device,
        };
        // Copies of the shared embedding and an all-zero bias, when present.
        for tied in [
            "model.encoder.embed_tokens.",
            "model.decoder.embed_tokens.",
            "lm_head.",
            "final_logits_bias",
        ] {
            w.discard(tied);
        }
        w.finish()?;
        Ok(model)
    }

    /// Longest input, in tokens.
    pub fn max_input_len(&self) -> usize {
        (self.encoder_positions.size()[0] - POSITION_OFFSET) as usize
    }

    fn embed(&self, ids: &[i64], start: usize, positions: &Tensor, norm: &LayerNorm) -> Tensor {
        let len = ids.len() as i64;
        let ids = Tensor::from_i64(ids, &[1, len]).to_device(self.device);
        let tokens = self.shared.forward(&ids) * self.embed_scale;
        let kind = positions.kind();
        norm.forward(
            &(tokens.to_dtype(kind) + positions.narrow(0, start as i64 + POSITION_OFFSET, len)),
        )
    }

    fn mlp(fc1: &Linear, fc2: &Linear, x: &Tensor) -> Tensor {
        fc2.forward(&fc1.forward(x).gelu_erf())
    }

    /// Encode the letters of a word and set up decoding.
    pub fn start(&self, input_ids: &[i64]) -> Result<G2pEnState> {
        let vocab = self.shared.weight().size()[0];
        if input_ids.is_empty() || input_ids.len() > self.max_input_len() {
            return Err(GptSovitsError::InvalidInput(format!(
                "English g2p input of {} tokens (accepted: 1 to {})",
                input_ids.len(),
                self.max_input_len()
            )));
        }
        if let Some(bad) = input_ids.iter().find(|&&id| id < 0 || id >= vocab) {
            return Err(GptSovitsError::InvalidInput(format!(
                "token id {bad} outside the {vocab}-entry vocabulary"
            )));
        }
        let heads = self.encoder_heads;
        let mut x = self.embed(
            input_ids,
            0,
            &self.encoder_positions,
            &self.encoder_embedding_norm,
        );
        for layer in &self.encoder_layers {
            let (k, v) = layer.self_attn.keys_values(&x, heads);
            x = layer
                .self_attn_norm
                .forward(&(&x + layer.self_attn.attend(&x, &k, &v, heads)));
            x = layer
                .final_norm
                .forward(&(&x + Self::mlp(&layer.fc1, &layer.fc2, &x)));
        }
        let caches = self
            .decoder_layers
            .iter()
            .map(|layer| DecoderCache {
                self_kv: None,
                cross_kv: layer.cross_attn.keys_values(&x, self.decoder_heads),
            })
            .collect();
        Ok(G2pEnState {
            caches,
            position: 0,
        })
    }

    /// Feed one decoder token and return the logits for the next.
    pub fn step(&self, state: &mut G2pEnState, token: i64) -> Result<Vec<f32>> {
        if state.position as i64 + POSITION_OFFSET >= self.decoder_positions.size()[0] {
            return Err(GptSovitsError::Generation(
                "English g2p output exceeds the model's positions".into(),
            ));
        }
        let heads = self.decoder_heads;
        let mut x = self.embed(
            &[token],
            state.position,
            &self.decoder_positions,
            &self.decoder_embedding_norm,
        );
        for (layer, cache) in self.decoder_layers.iter().zip(&mut state.caches) {
            let (k, v) = layer.self_attn.keys_values(&x, heads);
            let (k, v) = match cache.self_kv.take() {
                Some((past_k, past_v)) => {
                    (Tensor::cat(&[past_k, k], 2), Tensor::cat(&[past_v, v], 2))
                }
                None => (k, v),
            };
            x = layer
                .self_attn_norm
                .forward(&(&x + layer.self_attn.attend(&x, &k, &v, heads)));
            cache.self_kv = Some((k, v));
            let (k, v) = &cache.cross_kv;
            x = layer
                .cross_attn_norm
                .forward(&(&x + layer.cross_attn.attend(&x, k, v, heads)));
            x = layer
                .final_norm
                .forward(&(&x + Self::mlp(&layer.fc1, &layer.fc2, &x)));
        }
        state.position += 1;
        // The output layer is tied to the shared embedding and has no bias.
        Ok(x.linear(self.shared.weight(), None).to_vec_f32())
    }

    /// Greedy decoding: the token ids including the start token, ending at
    /// the end token or after `max_new_tokens`.
    pub fn greedy(&self, input_ids: &[i64], max_new_tokens: usize) -> Result<Vec<i64>> {
        let mut state = self.start(input_ids)?;
        let mut output = vec![DECODER_START_TOKEN_ID as i64];
        for _ in 0..max_new_tokens {
            let logits = self.step(&mut state, *output.last().expect("starts non-empty"))?;
            let mut next = 0;
            for (i, &v) in logits.iter().enumerate() {
                if v > logits[next] {
                    next = i;
                }
            }
            output.push(next as i64);
            if next as u32 == EOS_TOKEN_ID {
                break;
            }
        }
        Ok(output)
    }
}

pub struct G2PEnConverter {
    model: BartG2p,
    tokenizer: Arc<tokenizers::Tokenizer>,
}

impl G2PEnConverter {
    /// Load the model weights at `model_path` onto the CPU in fp32.
    pub fn new(model_path: &str) -> Result<Self> {
        let device = Device::select("cpu").map_err(|e| GptSovitsError::Config(e.to_string()))?;
        Self::new_with_device(model_path, device, DType::Float32)
    }

    /// Load the model weights at `model_path`.
    pub fn new_with_device(model_path: &str, device: Device, dtype: DType) -> Result<Self> {
        let tokenizer = tokenizers::Tokenizer::from_str(MINI_BART_G2P_TOKENIZER)
            .map_err(|e| GptSovitsError::ModelLoad(format!("load g2p_en tokenizer error: {e}")))?;
        let model = BartG2p::load(Path::new(model_path), device, dtype)?;
        Ok(Self {
            model,
            tokenizer: Arc::new(tokenizer),
        })
    }

    /// The network, for tests that compare it with the reference.
    pub fn model(&self) -> &BartG2p {
        &self.model
    }

    /// Token ids of `text` as the encoder takes them.
    pub fn encode(&self, text: &str) -> Result<Vec<i64>> {
        let c = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| GptSovitsError::Tokenization(format!("g2p_en encode error: {e}")))?;
        Ok(c.get_ids().iter().map(|x| *x as i64).collect())
    }

    /// Space-separated ARPAbet phonemes for a word.
    pub fn get_phoneme(&self, text: &str) -> Result<String> {
        let input_ids = self.encode(text)?;
        let decoder_input_ids = self.model.greedy(&input_ids, MAX_NEW_TOKENS)?;
        let decoder_input_ids = decoder_input_ids
            .iter()
            .map(|x| *x as u32)
            .collect::<Vec<u32>>();
        self.tokenizer
            .decode(&decoder_input_ids, true)
            .map_err(|e| GptSovitsError::Tokenization(format!("g2p_en decode error: {e}")))
    }
}
