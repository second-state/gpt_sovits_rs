// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! Text to model inputs.
//!
//! GPT-SoVITS does not read sub-word tokens. Its text-to-semantic model takes
//! phoneme ids, each paired with a 1024-dimensional feature from a Chinese
//! BERT (zero for other languages). [`TextFrontend`] produces both from raw
//! text:
//!
//! 1. the text is segmented into words, and each word is Chinese, English, a
//!    number or (with the `enable_jp` feature) Japanese kana;
//! 2. Chinese goes to pinyin through a dictionary and the g2pW model for
//!    characters with several readings, English through a dictionary and the
//!    mini-BART grapheme-to-phoneme model, numbers through a grammar that
//!    reads them out in the surrounding language;
//! 3. Chinese spans get BERT features, repeated once per phoneme.
//!
//! The models are implemented on the crate's [`Tensor`](crate::tensor::Tensor)
//! and run on either backend.

use crate::error::{GptSovitsError, Result};
use crate::tensor::{DType, Device, Tensor};
use crate::text::{self, G2PConfig, G2p};
use std::path::{Path, PathBuf};

pub use crate::text::split_text;

/// Language hint for [`TextFrontend::encode`].
///
/// The front end assigns every word to a language by its script, so mixed
/// text works without a hint. The hint decides what the script cannot:
/// how digits and symbols are read out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Language {
    /// Read numbers in Chinese if the text has any Chinese word, else in English.
    #[default]
    Auto,
    /// Read numbers and symbols in Chinese.
    Chinese,
    /// Read numbers and symbols in English.
    English,
    /// Treat the whole text as Japanese (kanji included). Needs the
    /// `enable_jp` feature.
    Japanese,
}

impl Language {
    /// Parse a language given by name (`chinese`, `english`, `japanese`),
    /// by ISO 639-1 code (`zh`, `en`, `ja`) or as `auto`, ignoring case.
    ///
    /// A region or script after the code does not change the language, so
    /// `zh-TW`, `zh_CN`, `zh-Hant` and `en-GB` are accepted: the models have
    /// one Chinese and one English, and an accent comes from the reference
    /// voice. What the region of a Chinese tag does select is whose word
    /// readings apply: see [`Readings::of_tag`].
    pub fn parse(name: &str) -> Result<Self> {
        let name = name.trim().to_ascii_lowercase();
        match name.as_str() {
            "" | "auto" | "mixed" => return Ok(Language::Auto),
            "chinese" | "mandarin" | "all_zh" => return Ok(Language::Chinese),
            "taiwanese" | "taiwanese mandarin" | "taiwan mandarin" => return Ok(Language::Chinese),
            "english" => return Ok(Language::English),
            "japanese" | "all_ja" => return Ok(Language::Japanese),
            _ => {}
        }
        match name.split(['-', '_']).next().unwrap_or_default() {
            "zh" | "cmn" | "cn" => Ok(Language::Chinese),
            "en" => Ok(Language::English),
            "ja" | "jp" => Ok(Language::Japanese),
            _ => Err(GptSovitsError::InvalidInput(format!(
                "Unknown language '{name}'. Available: auto, chinese (zh), english (en), japanese (ja)"
            ))),
        }
    }

    /// The short code of this language.
    pub fn as_str(self) -> &'static str {
        match self {
            Language::Auto => "auto",
            Language::Chinese => "zh",
            Language::English => "en",
            Language::Japanese => "ja",
        }
    }
}

/// Whose standard readings Chinese words take.
///
/// Taiwan and the Mainland read a few hundred common words differently
/// (垃圾 is lèsè in Taiwan and lājī on the Mainland; 星期 is xīngqí and
/// xīngqī), and Taiwan keeps the full tone of many syllables the Mainland
/// reads in the neutral tone (東西, 先生). The models pronounce what the
/// front end writes, so a Taiwanese voice needs Taiwan readings to sound
/// right: the accent of the reference clip does not change them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Readings {
    /// 普通话, the Mainland standard. What upstream GPT-SoVITS produces.
    #[default]
    Mainland,
    /// 國語, the standard of Taiwan.
    Taiwan,
}

impl Readings {
    /// The readings a language tag asks for: Taiwan for `zh-TW`
    /// (`zh_TW`, `zh-Hant-TW`, `taiwanese mandarin`), the Mainland for
    /// `zh-CN`, and `None` for a tag that names no region (`zh`, `chinese`,
    /// `auto`, `zh-Hant`), which leaves the choice to the voice.
    pub fn of_tag(name: &str) -> Option<Self> {
        let name = name.trim().to_ascii_lowercase();
        if matches!(
            name.as_str(),
            "taiwanese" | "taiwanese mandarin" | "taiwan mandarin"
        ) {
            return Some(Readings::Taiwan);
        }
        let mut parts = name.split(['-', '_']);
        if !matches!(parts.next(), Some("zh" | "cmn")) {
            return None;
        }
        parts.find_map(|part| match part {
            "tw" => Some(Readings::Taiwan),
            "cn" => Some(Readings::Mainland),
            _ => None,
        })
    }

    /// The language tag of these readings.
    pub fn as_str(self) -> &'static str {
        match self {
            Readings::Mainland => "zh-CN",
            Readings::Taiwan => "zh-TW",
        }
    }
}

impl std::fmt::Display for Readings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for Language {
    type Err = GptSovitsError;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

impl std::fmt::Display for Language {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What the text-to-semantic and SoVITS models need to know about a text.
pub struct TextFeatures {
    /// Phoneme ids (the `symbols_v2` table).
    pub phones: Vec<i64>,
    /// BERT features, `[1024, phones.len()]`; zeros for non-Chinese spans.
    pub bert: Tensor,
    /// The text as it was pronounced, after punctuation mapping and with
    /// numbers written out.
    pub norm_text: String,
}

impl TextFeatures {
    /// Number of phonemes.
    pub fn len(&self) -> usize {
        self.phones.len()
    }

    /// Whether there are no phonemes.
    pub fn is_empty(&self) -> bool {
        self.phones.is_empty()
    }
}

/// Files the text front end loads, relative to a GPT-SoVITS model directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextModelPaths {
    /// `chinese-roberta-wwm-ext-large` weights. `None` leaves BERT features at zero.
    pub bert: Option<PathBuf>,
    /// g2pW weights. `None` uses the most common reading of polyphonic characters.
    pub g2pw: Option<PathBuf>,
    /// `cisco-ai/mini-bart-g2p` weights.
    pub g2p_en: PathBuf,
}

impl TextModelPaths {
    /// BERT weights under a model directory.
    pub const BERT: &'static str = "chinese-roberta-wwm-ext-large/pytorch_model.bin";
    /// Where the g2pW weights are looked for, in order.
    pub const G2PW: [&'static str; 2] = [
        "GPT-SoVITS-G2PW/model.safetensors",
        "g2pw/model.safetensors",
    ];
    /// English g2p weights under a model directory.
    pub const G2P_EN: &'static str = "mini-bart-g2p/model.safetensors";

    /// The standard layout under `model_dir`. The BERT and English g2p paths
    /// are returned whether or not the files exist; the g2pW path only if
    /// one of its candidates does.
    pub fn in_dir(model_dir: &Path) -> Self {
        Self {
            bert: Some(model_dir.join(Self::BERT)),
            g2pw: Self::G2PW
                .iter()
                .map(|p| model_dir.join(p))
                .find(|p| p.is_file()),
            g2p_en: model_dir.join(Self::G2P_EN),
        }
    }
}

/// Turns text into phoneme ids and BERT features.
pub struct TextFrontend {
    g2p: G2p,
}

fn require(path: &Path, what: &str) -> Result<String> {
    if !path.is_file() {
        return Err(GptSovitsError::ModelLoad(format!(
            "{what} not found at {}",
            path.display()
        )));
    }
    Ok(path.to_string_lossy().into_owned())
}

impl TextFrontend {
    /// Load the text models from a GPT-SoVITS model directory
    /// (see [`TextModelPaths`] for the files).
    ///
    /// The BERT and the English g2p model are required. Without the g2pW
    /// weights the front end still works, with a warning, and polyphonic
    /// Chinese characters take their most common reading.
    pub fn load(model_dir: &Path, device: Device, dtype: DType) -> Result<Self> {
        let paths = TextModelPaths::in_dir(model_dir);
        if paths.g2pw.is_none() {
            tracing::warn!(
                "g2pW weights not found ({} under {}); polyphonic characters use dictionary readings",
                TextModelPaths::G2PW.join(" or "),
                model_dir.display()
            );
        }
        Self::from_paths(&paths, device, dtype)
    }

    /// Load the text models from explicit files.
    pub fn from_paths(paths: &TextModelPaths, device: Device, dtype: DType) -> Result<Self> {
        let g2p_en = require(
            &paths.g2p_en,
            "English g2p model (cisco-ai/mini-bart-g2p model.safetensors)",
        )?;
        let bert = match &paths.bert {
            Some(path) => require(
                path,
                "Chinese BERT (chinese-roberta-wwm-ext-large pytorch_model.bin)",
            )?,
            None => String::new(),
        };
        let g2pw = match &paths.g2pw {
            Some(path) => require(path, "g2pW model (model.safetensors)")?,
            None => String::new(),
        };
        let mut g2p = G2PConfig::new(g2p_en)
            .with_chinese(g2pw, bert)
            .build(device, dtype)?;
        g2p.set_japanese(true);
        Ok(Self { g2p })
    }

    /// Phoneme ids and BERT features for `text`.
    ///
    /// A final full stop is added when the text does not end a sentence, as
    /// the models were trained on punctuated sentences.
    pub fn encode(&self, text: &str, lang: Language) -> Result<TextFeatures> {
        self.encode_as(text, lang, Readings::default())
    }

    /// As [`Self::encode`], with Chinese words read by the given standard.
    pub fn encode_as(
        &self,
        text: &str,
        lang: Language,
        readings: Readings,
    ) -> Result<TextFeatures> {
        text::get_phone_and_bert_as(&self.g2p, text, lang, readings)
    }

    /// Whether the Chinese BERT is loaded.
    pub fn has_bert(&self) -> bool {
        self.g2p.bert().is_some()
    }

    /// Whether the g2pW polyphone model is loaded.
    pub fn has_g2pw(&self) -> bool {
        self.g2p.g2pw().has_model()
    }

    /// Whether Japanese kana are recognized in mixed text.
    pub fn japanese_enabled(&self) -> bool {
        self.g2p.japanese_enabled()
    }

    /// Turn recognition of Japanese kana in mixed text on or off. It is on
    /// by default when the crate is built with the `enable_jp` feature.
    pub fn set_japanese(&mut self, enable: bool) {
        self.g2p.set_japanese(enable);
    }

    /// The underlying engine, for access to the individual models.
    pub fn g2p(&self) -> &G2p {
        &self.g2p
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_names_parse_and_unknown_ones_are_rejected() {
        assert_eq!(Language::parse("ZH").unwrap(), Language::Chinese);
        assert_eq!(Language::parse(" english ").unwrap(), Language::English);
        assert_eq!(Language::parse("").unwrap(), Language::Auto);
        assert_eq!("ja".parse::<Language>().unwrap(), Language::Japanese);
        assert!(Language::parse("klingon").is_err());
        // Names and codes as the qwen3_tts_rs API takes them; the region is ignored.
        for (given, want) in [
            ("chinese", Language::Chinese),
            ("Chinese", Language::Chinese),
            ("zh-TW", Language::Chinese),
            ("zh_CN", Language::Chinese),
            ("zh-Hant-TW", Language::Chinese),
            ("en-US", Language::English),
            ("en-GB", Language::English),
            ("ja-JP", Language::Japanese),
            ("auto", Language::Auto),
        ] {
            assert_eq!(Language::parse(given).unwrap(), want, "{given}");
        }
        // The region of a Chinese tag selects the readings, not the language.
        for (given, want) in [
            ("zh-TW", Some(Readings::Taiwan)),
            ("zh_tw", Some(Readings::Taiwan)),
            ("zh-Hant-TW", Some(Readings::Taiwan)),
            ("cmn-Hant-TW", Some(Readings::Taiwan)),
            ("Taiwanese Mandarin", Some(Readings::Taiwan)),
            ("zh-CN", Some(Readings::Mainland)),
            ("zh-Hans-CN", Some(Readings::Mainland)),
            ("zh", None),
            ("zh-Hant", None),
            ("chinese", None),
            ("auto", None),
            ("en-TW", None),
        ] {
            assert_eq!(Readings::of_tag(given), want, "{given}");
        }
        assert_eq!(
            Language::parse("Taiwanese Mandarin").unwrap(),
            Language::Chinese
        );
        assert_eq!(
            Readings::of_tag(Readings::Taiwan.as_str()),
            Some(Readings::Taiwan)
        );
        // Languages of other models are named in the error, not guessed.
        for other in ["ko", "korean", "fr", "beijing_dialect", "zhuang"] {
            let error = Language::parse(other).unwrap_err().to_string();
            assert!(error.contains("Available: auto, chinese"), "{error}");
        }
        for lang in [
            Language::Auto,
            Language::Chinese,
            Language::English,
            Language::Japanese,
        ] {
            assert_eq!(Language::parse(lang.as_str()).unwrap(), lang);
        }
    }

    #[test]
    fn missing_model_files_are_named_in_the_error() {
        let dir = tempfile::tempdir().unwrap();
        let paths = TextModelPaths::in_dir(dir.path());
        assert_eq!(paths.g2pw, None);
        let device = Device::select("cpu").unwrap();
        let err = TextFrontend::load(dir.path(), device, DType::Float32)
            .err()
            .expect("an empty directory has no models");
        let message = err.to_string();
        assert!(matches!(err, GptSovitsError::ModelLoad(_)), "{message}");
        assert!(
            message.contains("mini-bart-g2p/model.safetensors"),
            "{message}"
        );
    }
}
