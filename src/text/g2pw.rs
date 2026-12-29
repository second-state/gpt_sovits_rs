use std::{collections::HashMap, fmt::Debug, path::Path, sync::Arc};

use super::bert::{heads_from_config, BertEncoder};
use crate::error::{GptSovitsError, Result};
use crate::layers::{Embedding, Linear};
use crate::tensor::{DType, Device, Tensor};
use crate::weights::{load_checkpoint, Weights};

static MONO_CHARS_DIST_STR: &str = include_str!("../../resource/g2pw/dict_mono_chars.json");
static POLY_CHARS_DIST_STR: &str = include_str!("../../resource/g2pw/dict_poly_chars.json");
static LABELS: &str = include_str!("../../resource/g2pw/dict_poly_index_list.json");
pub(crate) static G2PW_TOKENIZER: &str = include_str!("../../resource/g2pw_tokenizer.json");

fn load_mono_chars() -> HashMap<char, MonoChar> {
    if let Ok(dir) = std::env::var("G2PW_DIST_DIR") {
        let s = std::fs::read_to_string(format!("{}/dict_mono_chars.json", dir))
            .expect("dict_mono_chars.json not found");
        serde_json::from_str(&s).expect("dict_mono_chars.json parse error")
    } else {
        serde_json::from_str(MONO_CHARS_DIST_STR).unwrap()
    }
}

fn load_poly_chars() -> HashMap<char, PolyChar> {
    if let Ok(dir) = std::env::var("G2PW_DIST_DIR") {
        let s = std::fs::read_to_string(format!("{}/dict_poly_chars.json", dir))
            .expect("dict_poly_chars.json not found");
        serde_json::from_str(&s).expect("dict_poly_chars.json parse error")
    } else {
        serde_json::from_str(POLY_CHARS_DIST_STR).unwrap()
    }
}

lazy_static::lazy_static! {
    pub(crate) static ref DICT_MONO_CHARS: HashMap<char, MonoChar> = load_mono_chars();
    pub(crate) static ref DICT_POLY_CHARS: HashMap<char, PolyChar> = load_poly_chars();
    static ref POLY_LABLES: Vec<String> = serde_json::from_str(LABELS).unwrap();
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PolyChar {
    index: usize,
    pub(crate) phones: Vec<(String, usize)>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MonoChar {
    pub(crate) phone: String,
}

// cargo test --package gpt_sovits_rs --lib -- text::g2pw::build_static_resource --exact --show-output --ignored
#[test]
#[ignore = "generator: rewrites resource/g2pw/dict_*.json from the upstream tables"]
fn build_static_resource() {
    use std::collections::{BTreeMap, HashMap};
    let bopomofo_to_pinyin_dict =
        std::fs::read_to_string("resource/g2pw/bopomofo_to_pinyin_wo_tune_dict.json").unwrap();

    let dict_ = serde_json::from_str::<HashMap<String, String>>(&bopomofo_to_pinyin_dict).unwrap();
    let mut dict = HashMap::with_capacity(dict_.len() * 5);
    for (k, v) in dict_ {
        for i in 1..=5 {
            dict.insert(format!("{}{}", k, i), format!("{}{}", v, i));
        }
    }

    let labels = std::fs::read_to_string("resource/g2pw/LABELS.txt").unwrap();

    let mut labels_index_map = BTreeMap::new();
    let mut lables_list = vec![];

    let mut mono_btree = BTreeMap::new();
    let mut poly_btree = BTreeMap::new();

    for (i, ph) in labels.lines().enumerate() {
        let x = if let Some(ph_with_tone) = dict.get(ph) {
            lables_list.push(ph_with_tone.clone());
            labels_index_map.insert(ph_with_tone.clone(), i)
        } else {
            println!("{} py not found", ph);
            lables_list.push(ph.to_string());
            labels_index_map.insert(ph.to_string(), i)
        };
        if x.is_some() {
            panic!("{} repeat {:?}", ph, x);
        }
    }
    let s = serde_json::to_string_pretty(&labels_index_map).unwrap();
    std::fs::write("resource/g2pw/dict_poly_index_map.json", s).unwrap();
    let s = serde_json::to_string_pretty(&lables_list).unwrap();
    std::fs::write("resource/g2pw/dict_poly_index_list.json", s).unwrap();
    println!("#### build lables_list done ####");

    let char_pinyin = std::fs::read_to_string("resource/g2pw/char_bopomofo_dict.json").unwrap();
    let mut char_pinyin: HashMap<String, Vec<String>> = serde_json::from_str(&char_pinyin).unwrap();

    let s = std::fs::read_to_string("resource/g2pw/bert-base-chinese_s2t_dict.txt").unwrap();
    let mut s2t = HashMap::new();
    let mut t2s = HashMap::new();
    for l in s.lines() {
        let (s, t) = l.split_once("\t").unwrap();
        s2t.insert(s.to_string(), t.to_string());
        t2s.insert(t.to_string(), s.to_string());
        assert!(char_pinyin.contains_key(s))
    }

    let chars = std::fs::read_to_string("resource/g2pw/CHARS.txt").unwrap();
    for (i, c) in chars.lines().enumerate() {
        if s2t.contains_key(c) {
            println!("[repeat] skip {}", c);
            continue;
        }
        poly_btree.insert(
            c.to_string(),
            PolyChar {
                index: i,
                phones: vec![],
            },
        );
        if let Some(s) = t2s.get(c) {
            poly_btree.insert(
                s.to_string(),
                PolyChar {
                    index: i,
                    phones: vec![],
                },
            );
        }
    }

    let mono = std::fs::read_to_string("resource/g2pw/MONOPHONIC_CHARS.txt").unwrap();

    for (_, c) in mono.lines().enumerate() {
        let (c, ph) = c.split_once("\t").unwrap();
        if s2t.contains_key(c) {
            println!("[repeat] skip {}", c);
            continue;
        }
        mono_btree.insert(
            c.to_string(),
            MonoChar {
                phone: ph.to_string(),
            },
        );
    }

    let poly = std::fs::read_to_string("resource/g2pw/POLYPHONIC_CHARS.txt").unwrap();

    for c in poly.lines() {
        let (c, ph) = c.split_once("\t").unwrap();
        if !poly_btree.contains_key(c) {
            println!("[skip] {c} not found in poly_btree");
            continue;
        }
        if s2t.contains_key(c) {
            println!("[repeat] skip {c} because in s2t");
            continue;
        }
        let item = poly_btree
            .get_mut(c)
            .expect(&format!("[warn] {c} not found in poly_btree"));
        let v = (ph.to_string(), 0);
        if !item.phones.contains(&v) {
            item.phones.push(v);
        } else {
            println!("[warn] poly_btree {c}:{:?} repeat", v);
        }
        if let Some(s) = t2s.get(c) {
            let item = poly_btree.get_mut(s).unwrap();
            let v = (ph.to_string(), 0);
            if !item.phones.contains(&v) {
                item.phones.push(v);
            } else {
                println!("[warn] poly_btree {c}:{:?} repeat", v);
            }
        }
    }

    println!("#### check char_pinyin ####");

    for (c, _) in mono_btree.iter() {
        if !char_pinyin.contains_key(c) {
            println!("mono {} not found in char_pinyin", c);
        }
    }
    for (c, _) in poly_btree.iter() {
        if !char_pinyin.contains_key(c) {
            println!("poly {} not found in char_pinyin", c);
        }
    }
    println!("#### check char_pinyin done ####");

    println!("#### reverse check char_pinyin ####");
    for (c, phs) in char_pinyin.iter_mut() {
        if phs.len() == 1 {
            mono_btree.insert(
                c.to_string(),
                MonoChar {
                    phone: phs[0].clone(),
                },
            );
            poly_btree.remove(c);
            continue;
        }
        if !mono_btree.contains_key(c) && !poly_btree.contains_key(c) {
            println!("{} {phs:?} not found in any dict", c);

            mono_btree.insert(
                c.to_string(),
                MonoChar {
                    phone: phs[0].clone(),
                },
            );
        }
    }
    println!("#### reverse check char_pinyin done ####");

    println!("#### build dict by char_pinyin ####");

    // let s = serde_json::to_string_pretty(&mono_btree).unwrap();
    // std::fs::write("resource/g2pw/dict_mono_chars.tmp.json", s).unwrap();

    // let s = serde_json::to_string_pretty(&poly_btree).unwrap();
    // std::fs::write("resource/g2pw/dict_poly_chars.tmp.json", s).unwrap();

    println!("#### translate mono_btree and poly_btree ####");
    // 清理多音字
    {
        for (c, mono) in mono_btree.iter_mut() {
            let ph = dict
                .get(&mono.phone)
                .expect(&format!("{c}->{} not found in dict", mono.phone));
            mono.phone = ph.clone();
        }

        let poly_keys = poly_btree
            .keys()
            .map(|x| x.clone())
            .collect::<Vec<String>>();

        for c in poly_keys {
            let poly = poly_btree.get_mut(&c).unwrap();
            let s_pinyin = char_pinyin
                .get(&c)
                .expect(&format!("{c} not found in char_pinyin"))
                .clone();

            // for (p, _) in &mut poly.phones {
            //     if let Some(ph) = dict.get(p) {
            //         *p = ph.clone();
            //     } else {
            //         println!("[skip] {c} -> {} not found in dict", p);
            //     }
            // }

            let mut merge_phones = vec![];
            for (p, _) in &mut poly.phones {
                if let Some(ph) = dict.get(p) {
                    if s_pinyin.contains(p) {
                        if let Some(index) = labels_index_map.get(ph) {
                            merge_phones.push((ph.clone(), *index));
                        } else {
                            println!("[warn] {c} -> {ph:?} not found in labels_index_map");
                        }
                    } else {
                        println!("[warn] {c} -> {p:?} not found in pinyin  {s_pinyin:?}");
                    }
                    *p = ph.clone();
                } else {
                    println!("[warn] {c} -> {p:?} not found in dict");
                }
            }

            if merge_phones.is_empty() {
                println!("[warn] {c} -> {s_pinyin:?} : {:?} is_empty", poly.phones);
            } else {
                poly.phones = merge_phones;
            };

            let phones = &poly.phones;

            if phones.len() == 1 {
                println!("[warn] {c} -> {s_pinyin:?} : {:?}  is mono", poly.phones);
                mono_btree.insert(
                    c.to_string(),
                    MonoChar {
                        phone: poly.phones[0].0.clone(),
                    },
                );
                poly_btree.remove(&c);
            }
        }
    }
    let s = serde_json::to_string_pretty(&mono_btree).unwrap();
    std::fs::write("resource/g2pw/dict_mono_chars.json", s).unwrap();

    let s = serde_json::to_string_pretty(&poly_btree).unwrap();
    std::fs::write("resource/g2pw/dict_poly_chars.json", s).unwrap();
}

#[derive(Clone, Copy)]
pub enum G2PWOut {
    Pinyin(&'static str),
    RawChar(char),
}

impl Debug for G2PWOut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Pinyin(s) => write!(f, "\"{}\"", s),
            Self::RawChar(s) => write!(f, "\"{}\"", s),
        }
    }
}

/// One polyphonic character to resolve.
#[derive(Debug, Clone)]
pub struct G2PWQuery {
    /// Index of the character's token, counting `[CLS]` as 0.
    pub position: usize,
    /// The character's row in the model's character table.
    pub char_id: usize,
    /// Labels this character can take.
    pub candidates: Vec<usize>,
}

/// The g2pW polyphone classifier: a BERT-base encoder whose hidden state at
/// the queried character is classified over all pronunciations, restricted
/// to the character's own candidates and weighted by a learned prior that
/// depends on the character and its predicted part of speech.
pub struct G2PWModel {
    bert: BertEncoder,
    pos_classifier: Linear,
    /// `[labels]`
    descriptor_bias: Tensor,
    char_descriptor: Embedding,
    second_order_descriptor: Embedding,
    classifier: Linear,
    pos_tags: usize,
    device: Device,
}

impl G2PWModel {
    /// Clamp applied to the probabilities, as in the reference model.
    const EPS: f32 = 1e-6;

    /// Load the model from a state dict with Hugging Face BERT names
    /// (`bert.*`) plus the g2pW heads.
    pub fn load(path: &Path, device: Device, dtype: DType) -> Result<Self> {
        let checkpoint = load_checkpoint(path)?;
        let shape = |name: &str| -> Result<Vec<i64>> {
            checkpoint
                .tensors
                .get(name)
                .map(|t| t.shape.clone())
                .ok_or_else(|| {
                    GptSovitsError::ModelLoad(format!(
                        "{}: not a g2pW checkpoint (no {name})",
                        path.display()
                    ))
                })
        };
        let width = shape("bert.embeddings.word_embeddings.weight")?[1];
        let chars = shape("char_descriptor.weight")?[0];
        let labels = shape("classifier.weight")?[0];
        let second = shape("second_order_descriptor.weight")?[0];
        if labels as usize != POLY_LABLES.len() || chars <= 0 || second % chars != 0 {
            return Err(GptSovitsError::ModelLoad(format!(
                "{}: g2pW model has {labels} labels and {chars} characters; the bundled tables have {} labels",
                path.display(),
                POLY_LABLES.len()
            )));
        }
        let heads = heads_from_config(path, "num_attention_heads", width);
        let mut w = Weights::new(
            checkpoint.tensors,
            device,
            dtype,
            path.display().to_string(),
        )
        .keep_half();
        let model = Self {
            bert: BertEncoder::load(&mut w, "bert.", heads, 0)?,
            pos_classifier: Linear::load(&mut w, "pos_classifier")?,
            descriptor_bias: w.tensor("descriptor_bias.weight")?.select(0, 0),
            char_descriptor: Embedding::load(&mut w, "char_descriptor")?,
            second_order_descriptor: Embedding::load(&mut w, "second_order_descriptor")?,
            classifier: Linear::load(&mut w, "classifier")?,
            pos_tags: (second / chars) as usize,
            device,
        };
        w.discard("bert.pooler.");
        w.finish()?;
        Ok(model)
    }

    /// Longest token sequence, special tokens included.
    pub fn max_len(&self) -> usize {
        self.bert.max_len()
    }

    /// Pronunciation probabilities for each query, `[queries][labels]`.
    ///
    /// `ids` is the whole sentence with `[CLS]` and `[SEP]`. The encoder runs
    /// once however many characters are queried.
    pub fn probabilities(&self, ids: &[i64], queries: &[G2PWQuery]) -> Result<Vec<Vec<f32>>> {
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        let labels = POLY_LABLES.len();
        let chars = self.char_descriptor.weight().size()[0] as usize;
        for q in queries {
            if q.position >= ids.len()
                || q.char_id >= chars
                || q.candidates.iter().any(|&c| c >= labels)
            {
                return Err(GptSovitsError::InvalidInput(format!(
                    "g2pW query out of range: {q:?}"
                )));
            }
        }
        let n = queries.len() as i64;
        let index = |values: Vec<i64>| Tensor::from_i64(&values, &[n]).to_device(self.device);

        let hidden = self.bert.forward(ids)?.squeeze_dim(0);
        let selected = hidden.index_select(
            0,
            &index(queries.iter().map(|q| q.position as i64).collect()),
        );
        // The part of speech the model predicts picks the second-order prior.
        let pos_tags = self
            .pos_classifier
            .forward(&selected)
            .argmax(-1, false)
            .to_vec_i64();
        let char_ids = index(queries.iter().map(|q| q.char_id as i64).collect());
        let char_pos_ids = index(
            queries
                .iter()
                .zip(&pos_tags)
                .map(|(q, &pos)| (q.char_id * self.pos_tags) as i64 + pos)
                .collect(),
        );
        let prior = (self.char_descriptor.forward(&char_ids)
            + self.second_order_descriptor.forward(&char_pos_ids)
            + &self.descriptor_bias)
            .sigmoid()
            .to_vec_f32();
        let logits = self.classifier.forward(&selected).to_vec_f32();

        Ok(queries
            .iter()
            .enumerate()
            .map(|(row, q)| {
                let logits = &logits[row * labels..(row + 1) * labels];
                let prior = &prior[row * labels..(row + 1) * labels];
                // Softmax weighted by mask * prior, relative to the largest logit.
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut probs = vec![0f32; labels];
                let mut norm = 0f32;
                for &c in &q.candidates {
                    probs[c] = (logits[c] - max).exp() * prior[c];
                    norm += probs[c];
                }
                for p in &mut probs {
                    *p = (*p / norm).clamp(Self::EPS, 1.0 - Self::EPS);
                }
                probs
            })
            .collect())
    }
}

/// Pinyin for Chinese text: a dictionary for characters with one reading and
/// the g2pW model, when loaded, for the polyphonic ones.
pub struct G2PWConverter {
    model: Option<G2PWModel>,
    tokenizers: Option<Arc<tokenizers::Tokenizer>>,
}

impl Debug for G2PWConverter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("G2PWConverter")
            .field("model", &self.model.is_some())
            .finish()
    }
}

pub fn str_is_chinese(s: &str) -> bool {
    let mut r = true;
    for c in s.chars() {
        if !DICT_MONO_CHARS.contains_key(&c) && !DICT_POLY_CHARS.contains_key(&c) {
            r &= false;
        }
    }
    r
}

/// The label index of the most probable pronunciation.
fn best_label(probs: &[f32]) -> usize {
    let mut best = 0;
    for (i, &p) in probs.iter().enumerate() {
        if p > probs[best] {
            best = i;
        }
    }
    best
}

impl G2PWConverter {
    /// A converter without the model: polyphonic characters take their most
    /// common reading.
    pub fn empty() -> Self {
        Self {
            model: None,
            tokenizers: None,
        }
    }

    /// Load the g2pW weights at `model_path` onto the CPU in fp32.
    pub fn new(model_path: &str, tokenizer: Arc<tokenizers::Tokenizer>) -> Result<Self> {
        let device = Device::select("cpu").map_err(|e| GptSovitsError::Config(e.to_string()))?;
        Self::new_with_device(model_path, tokenizer, device, DType::Float32)
    }

    /// Load the g2pW weights at `model_path`.
    pub fn new_with_device(
        model_path: &str,
        tokenizer: Arc<tokenizers::Tokenizer>,
        device: Device,
        dtype: DType,
    ) -> Result<Self> {
        let model = G2PWModel::load(Path::new(model_path), device, dtype)?;
        Ok(Self {
            model: Some(model),
            tokenizers: Some(tokenizer),
        })
    }

    /// Whether the polyphone model is loaded.
    pub fn has_model(&self) -> bool {
        self.model.is_some()
    }

    /// The loaded model, for tests that compare it with the reference.
    pub fn model(&self) -> Option<&G2PWModel> {
        self.model.as_ref()
    }

    pub fn get_pinyin(&self, text: &str) -> Result<Vec<G2PWOut>> {
        match (&self.model, &self.tokenizers) {
            (Some(model), Some(tokenizer)) => self.ml_get_pinyin(model, tokenizer, text),
            _ => Ok(self.simple_get_pinyin(text)),
        }
    }

    pub fn simple_get_pinyin(&self, text: &str) -> Vec<G2PWOut> {
        let mut pre_data = vec![];
        for c in text.chars() {
            if let Some(mono) = DICT_MONO_CHARS.get(&c) {
                pre_data.push(G2PWOut::Pinyin(&mono.phone));
            } else if let Some(poly) = DICT_POLY_CHARS.get(&c) {
                pre_data.push(G2PWOut::Pinyin(&poly.phones[0].0));
            } else {
                pre_data.push(G2PWOut::RawChar(c));
            }
        }
        pre_data
    }

    /// Token ids of `text` with `[CLS]` and `[SEP]`, and the polyphonic
    /// characters in it as model queries. `None` when the tokenizer does not
    /// give one token per character, which the queries' positions rely on.
    pub fn prepare(
        tokenizer: &tokenizers::Tokenizer,
        text: &str,
    ) -> Result<Option<(Vec<i64>, Vec<G2PWQuery>)>> {
        let encoding = tokenizer
            .encode(text, true)
            .map_err(|e| GptSovitsError::Tokenization(format!("g2pW tokenizer: {e}")))?;
        let ids: Vec<i64> = encoding.get_ids().iter().map(|&x| x as i64).collect();
        if ids.len() != text.chars().count() + 2 {
            return Ok(None);
        }
        let queries = text
            .chars()
            .enumerate()
            .filter(|(_, c)| !DICT_MONO_CHARS.contains_key(c))
            .filter_map(|(i, c)| {
                DICT_POLY_CHARS.get(&c).map(|poly| G2PWQuery {
                    // Tokens are offset by one for '[CLS]'.
                    position: i + 1,
                    char_id: poly.index,
                    candidates: poly.phones.iter().map(|(_, label)| *label).collect(),
                })
            })
            .collect();
        Ok(Some((ids, queries)))
    }

    fn ml_get_pinyin(
        &self,
        model: &G2PWModel,
        tokenizer: &tokenizers::Tokenizer,
        text: &str,
    ) -> Result<Vec<G2PWOut>> {
        let mut pre_data = self.simple_get_pinyin(text);
        let Some((ids, queries)) = Self::prepare(tokenizer, text)? else {
            tracing::warn!("g2pW tokens do not line up with the characters of {text:?}; using dictionary readings");
            return Ok(pre_data);
        };
        if queries.is_empty() {
            return Ok(pre_data);
        }
        if ids.len() > model.max_len() {
            // Split on character boundaries; context across the cut is lost.
            let chars: Vec<char> = text.chars().collect();
            let mut out = Vec::with_capacity(chars.len());
            for chunk in chars.chunks(model.max_len() - 2) {
                let part: String = chunk.iter().collect();
                out.extend(self.ml_get_pinyin(model, tokenizer, &part)?);
            }
            return Ok(out);
        }
        let probs = model.probabilities(&ids, &queries)?;
        for (query, probs) in queries.iter().zip(&probs) {
            pre_data[query.position - 1] = G2PWOut::Pinyin(&POLY_LABLES[best_label(probs)]);
        }
        Ok(pre_data)
    }
}

/// The pinyin label at `index` of the model's output.
pub fn label(index: usize) -> Option<&'static str> {
    POLY_LABLES.get(index).map(|s| s.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dictionary_readings_cover_mono_and_polyphonic_characters() {
        let converter = G2PWConverter::empty();
        assert!(!converter.has_model());
        let out = converter.get_pinyin("我们,x").unwrap();
        assert_eq!(format!("{out:?}"), r#"["wo3", "men5", ",", "x"]"#);
        assert!(str_is_chinese("银行"));
        assert!(!str_is_chinese("bank"));
    }

    #[test]
    fn queries_point_at_polyphonic_characters_after_the_cls_token() {
        let tokenizer: tokenizers::Tokenizer = G2PW_TOKENIZER.parse().unwrap();
        let (ids, queries) = G2PWConverter::prepare(&tokenizer, "银行行长")
            .unwrap()
            .unwrap();
        assert_eq!(ids.len(), 6);
        assert_eq!((ids[0], ids[5]), (101, 102));
        // 行 (twice) and 长 are polyphonic, 银 is not.
        let positions: Vec<usize> = queries.iter().map(|q| q.position).collect();
        assert_eq!(positions, [2, 3, 4]);
        assert_eq!(queries[0].char_id, queries[1].char_id);
        let readings: Vec<&str> = queries[0]
            .candidates
            .iter()
            .map(|&c| label(c).unwrap())
            .collect();
        assert!(
            readings.contains(&"hang2") && readings.contains(&"xing2"),
            "{readings:?}"
        );
    }

    #[test]
    fn best_label_takes_the_first_maximum() {
        assert_eq!(best_label(&[0.1, 0.7, 0.7, 0.2]), 1);
    }
}
