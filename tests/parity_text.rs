// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! The text models against their original implementations.
//!
//! Reference tensors: `scripts/make_golden.py` (BERT features, from
//! transformers) and `scripts/make_golden_text.py` (g2pW from the upstream
//! ONNX model, mini-BART from transformers). See `tests/common/mod.rs` for
//! what these tests need and how they skip.

mod common;

use common::*;
use gpt_sovits_rs::tensor::DType;
use gpt_sovits_rs::text::bert::BertFeatures;
use gpt_sovits_rs::text::g2p_en::G2PEnConverter;
use gpt_sovits_rs::text::g2pw::{self, G2PWConverter, G2PWModel, G2PWQuery};
use gpt_sovits_rs::tokenizer::{Language, TextFrontend, TextModelPaths};
use std::path::Path;
use std::sync::Arc;

const SCRIPT: &str = "scripts/make_golden_text.py";
/// The sentences `scripts/make_golden.py` computed BERT features for.
const REF_TEXT: &str = "清晨的阳光洒满了宁静的山谷，鸟儿在薄雾中歌唱着悠扬的旋律。";
const TGT_TEXT: &str = "今天天气真不错，我们一起去公园散步吧。";

fn bert_tokenizer() -> Arc<tokenizers::Tokenizer> {
    let json = include_str!("../resource/g2pw_tokenizer.json");
    Arc::new(json.parse().expect("bundled BERT tokenizer"))
}

fn cases(golden: &Path) -> Option<serde_json::Value> {
    let text = std::fs::read_to_string(golden.join("text_cases.json")).ok()?;
    serde_json::from_str(&text).ok()
}

#[test]
fn bert_features_match_transformers() {
    let Some((models, golden)) = dirs() else {
        return;
    };
    let Some(path) = model_file(&models, TextModelPaths::BERT) else {
        return;
    };
    let g = Golden::load(&golden, "common");
    let tokenizer = bert_tokenizer();
    let bert = BertFeatures::load(&path, tokenizer.clone(), device(), DType::Float32).unwrap();
    assert_eq!(bert.dim(), 1024);

    for (name, text) in [("ref", REF_TEXT), ("tgt", TGT_TEXT)] {
        let ids = g.i64(&format!("{name}_bert_ids"));
        let word2ph: Vec<i32> = g
            .i64(&format!("{name}_word2ph"))
            .iter()
            .map(|&n| n as i32)
            .collect();

        // The bundled tokenizer gives the ids transformers used.
        let encoding = tokenizer.encode(text, true).unwrap();
        let own: Vec<i64> = encoding.get_ids().iter().map(|&id| id as i64).collect();
        assert_eq!(own, ids, "{name}: token ids");

        // The front end writes ASCII punctuation; the features are compared
        // on the ids the reference used, then on the text path.
        let hidden = bert.hidden(&ids).unwrap();
        assert_eq!(hidden.size(), [ids.len() as i64, 1024]);
        let features = bert.features(text, &word2ph).unwrap();
        assert_close(
            &format!("bert {name}"),
            &features.transpose(0, 1),
            &g,
            &format!("{name}_bert"),
            2e-3,
        );
    }

    // A wrong character count is an error, not misaligned features.
    assert!(bert.features(TGT_TEXT, &[2, 2]).is_err());
}

#[test]
fn bert_windows_cover_inputs_longer_than_the_position_table() {
    let Some((models, _)) = dirs() else { return };
    let Some(path) = model_file(&models, TextModelPaths::BERT) else {
        return;
    };
    let bert = BertFeatures::load(&path, bert_tokenizer(), device(), DType::Float32).unwrap();
    // 600 tokens: two windows of 510 and 90.
    let ids: Vec<i64> = (0..600).map(|i| 2000 + (i % 50)).collect();
    let all = bert.token_features(&ids).unwrap();
    assert_eq!(all.size(), [600, 1024]);
    let tail = bert.token_features(&ids[510..]).unwrap();
    let (diff, scale) = max_diff(&all.narrow(0, 510, 90).to_vec_f32(), &tail.to_vec_f32());
    assert!(
        diff <= 1e-4 * scale,
        "second window differs: {diff:.3e} of {scale:.3e}"
    );
}

#[test]
fn g2pw_probabilities_match_the_onnx_model() {
    let Some((models, golden)) = dirs() else {
        return;
    };
    let Some(g) = optional_golden(&golden, "text_g2pw", SCRIPT) else {
        return;
    };
    let Some(path) = TextModelPaths::in_dir(&models).g2pw else {
        eprintln!("skipped: needs {}", TextModelPaths::G2PW[0]);
        return;
    };
    let model = G2PWModel::load(&path, device(), DType::Float32).unwrap();
    let converter = G2PWConverter::new_with_device(
        path.to_str().unwrap(),
        bert_tokenizer(),
        device(),
        DType::Float32,
    )
    .unwrap();
    let cases = cases(&golden).expect("text_cases.json");
    let sentences = cases["g2pw"].as_array().expect("g2pw cases");

    let mut worst = 0f32;
    let mut queries_total = 0;
    for (k, case) in sentences.iter().enumerate() {
        let text = case["text"].as_str().unwrap();
        let ids = g.i64(&format!("{k}.ids"));
        let positions = g.i64(&format!("{k}.positions"));
        let char_ids = g.i64(&format!("{k}.char_ids"));
        let candidates = g.i64(&format!("{k}.candidates"));
        let width = candidates.len() / positions.len();
        let queries: Vec<G2PWQuery> = (0..positions.len())
            .map(|q| G2PWQuery {
                position: positions[q] as usize,
                char_id: char_ids[q] as usize,
                candidates: candidates[q * width..(q + 1) * width]
                    .iter()
                    .filter(|&&c| c >= 0)
                    .map(|&c| c as usize)
                    .collect(),
            })
            .collect();

        // The Rust front end finds the same queries in the text.
        let (own_ids, own_queries) = G2PWConverter::prepare(&bert_tokenizer(), text)
            .unwrap()
            .unwrap();
        assert_eq!(own_ids, ids, "{text}: token ids");
        assert_eq!(
            own_queries.len(),
            queries.len(),
            "{text}: polyphonic characters"
        );
        for (own, want) in own_queries.iter().zip(&queries) {
            assert_eq!(
                (own.position, own.char_id),
                (want.position, want.char_id),
                "{text}"
            );
            assert_eq!(own.candidates, want.candidates, "{text}");
        }

        let want = g.f32(&format!("{k}.probs"));
        let got = model.probabilities(&ids, &queries).unwrap();
        let labels = want.len() / queries.len();
        let readings = case["readings"].as_array().unwrap();
        for (q, probs) in got.iter().enumerate() {
            let want = &want[q * labels..(q + 1) * labels];
            let (diff, _) = max_diff(probs, want);
            worst = worst.max(diff);
            let best = |p: &[f32]| (0..p.len()).fold(0, |b, i| if p[i] > p[b] { i } else { b });
            assert_eq!(best(probs), best(want), "{text}: query {q}");
            assert_eq!(
                g2pw::label(best(probs)),
                readings[q].as_str(),
                "{text}: query {q}"
            );
        }
        queries_total += queries.len();

        // And the public path gives the same readings in place.
        let pinyin = converter.get_pinyin(text).unwrap();
        assert_eq!(pinyin.len(), text.chars().count());
        for (query, reading) in queries.iter().zip(readings) {
            assert_eq!(
                format!("{:?}", pinyin[query.position - 1]),
                format!("{:?}", reading.as_str().unwrap()),
                "{text}"
            );
        }
    }
    eprintln!(
        "g2pw: max probability difference {worst:.3e} over {queries_total} queries in {} sentences",
        sentences.len()
    );
    // The published safetensors are half precision; the reference is fp32.
    assert!(worst < 2e-2, "probabilities differ by {worst:.3e}");
}

#[test]
fn g2p_en_logits_and_phonemes_match_transformers() {
    let Some((models, golden)) = dirs() else {
        return;
    };
    let Some(g) = optional_golden(&golden, "text_g2p_en", SCRIPT) else {
        return;
    };
    let Some(path) = model_file(&models, TextModelPaths::G2P_EN) else {
        return;
    };
    let converter =
        G2PEnConverter::new_with_device(path.to_str().unwrap(), device(), DType::Float32).unwrap();
    let cases = cases(&golden).expect("text_cases.json");
    let words = cases["g2p_en"].as_array().expect("g2p_en cases");

    let mut worst = 0f32;
    for (k, case) in words.iter().enumerate() {
        let word = case["word"].as_str().unwrap();
        let input_ids = g.i64(&format!("{k}.input_ids"));
        let output_ids = g.i64(&format!("{k}.output_ids"));
        let logits = g.f32(&format!("{k}.logits"));
        assert_eq!(
            converter.encode(word).unwrap(),
            input_ids,
            "{word}: token ids"
        );

        // Teacher forcing through the cached decoder.
        let model = converter.model();
        let mut state = model.start(&input_ids).unwrap();
        let vocab = logits.len() / (output_ids.len() - 1);
        for (step, &token) in output_ids[..output_ids.len() - 1].iter().enumerate() {
            let got = model.step(&mut state, token).unwrap();
            let (diff, scale) = max_diff(&got, &logits[step * vocab..(step + 1) * vocab]);
            worst = worst.max(diff / scale);
            assert!(
                diff <= 1e-3 * scale,
                "{word} step {step}: {diff:.3e} of {scale:.3e}"
            );
        }
        assert_eq!(
            model.greedy(&input_ids, 50).unwrap(),
            output_ids,
            "{word}: greedy output"
        );
        assert_eq!(
            converter.get_phoneme(word).unwrap(),
            case["phonemes"].as_str().unwrap(),
            "{word}"
        );
    }
    eprintln!(
        "g2p_en: worst relative logit difference {worst:.3e} over {} words",
        words.len()
    );

    // Input beyond the position table is refused, not truncated silently.
    let long: Vec<i64> = vec![10; converter.model().max_input_len() + 1];
    assert!(converter.model().start(&long).is_err());
}

#[test]
fn frontend_encodes_chinese_english_and_mixed_text() {
    let Some((models, golden)) = dirs() else {
        return;
    };
    let paths = TextModelPaths::in_dir(&models);
    if !paths.g2p_en.is_file() || !paths.bert.as_ref().is_some_and(|p| p.is_file()) {
        eprintln!("skipped: needs the BERT and mini-bart-g2p weights");
        return;
    }
    let frontend = TextFrontend::load(&models, device(), DType::Float32).unwrap();
    assert!(frontend.has_bert());
    let g = Golden::load(&golden, "common");

    // The golden phonemes were written by hand from pinyin; the sentence has
    // no polyphone the dictionary reading gets wrong, so this holds with or
    // without g2pW.
    let out = frontend.encode(TGT_TEXT, Language::Auto).unwrap();
    assert_eq!(out.phones, g.i64("tgt_phones"));
    assert_eq!(out.bert.size(), [1024, out.phones.len() as i64]);
    assert_eq!(out.norm_text, "今天天气真不错,我们一起去公园散步吧.");
    // The reference features were computed on full-width punctuation, which
    // BERT sees as different tokens, so only the characters before the first
    // comma are context-comparable; they still agree closely in direction.
    let got = out.bert.transpose(0, 1).to_vec_f32();
    let want = g
        .host("tgt_bert")
        .to_tensor(device(), DType::Float32)
        .transpose(0, 1)
        .to_vec_f32();
    let cosine = |a: &[f32], b: &[f32]| {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        dot / (a.iter().map(|x| x * x).sum::<f32>().sqrt()
            * b.iter().map(|x| x * x).sum::<f32>().sqrt())
    };
    for phone in 0..14 {
        let (a, b) = (
            &got[phone * 1024..(phone + 1) * 1024],
            &want[phone * 1024..(phone + 1) * 1024],
        );
        assert!(cosine(a, b) > 0.9, "phone {phone}: cosine {}", cosine(a, b));
    }

    // English has phonemes and all-zero features.
    let en = frontend.encode("Hello world.", Language::Auto).unwrap();
    assert!(!en.is_empty());
    assert_eq!(en.bert.size(), [1024, en.len() as i64]);
    assert!(en.bert.to_vec_f32().iter().all(|&v| v == 0.0));

    // Mixed text: zeros exactly under the English span.
    let mixed = frontend.encode("我喜欢Rust语言。", Language::Auto).unwrap();
    let bert = mixed.bert.transpose(0, 1).to_vec_f32();
    let zero_rows: Vec<bool> = (0..mixed.len())
        .map(|p| bert[p * 1024..(p + 1) * 1024].iter().all(|&v| v == 0.0))
        .collect();
    assert_eq!(&zero_rows[..6], [false; 6], "我喜欢 has features");
    assert!(zero_rows[6], "Rust has none");
    assert!(!zero_rows[mixed.len() - 1], "the Chinese tail has features");

    // The language hint decides how a bare number is read.
    let zh = frontend.encode("2024", Language::Chinese).unwrap();
    let en = frontend.encode("2024", Language::English).unwrap();
    assert_ne!(zh.phones, en.phones);
    assert!(zh.bert.to_vec_f32().iter().any(|&v| v != 0.0));
    assert!(en.bert.to_vec_f32().iter().all(|&v| v == 0.0));

    assert!(frontend.encode("", Language::Auto).is_err());
    #[cfg(not(feature = "enable_jp"))]
    assert!(frontend.encode("こんにちは", Language::Japanese).is_err());
    #[cfg(feature = "enable_jp")]
    {
        assert!(frontend.japanese_enabled());
        let ja = frontend
            .encode("こんにちは、世界。", Language::Japanese)
            .unwrap();
        assert!(ja.len() > 8, "{:?}", ja.phones);
        assert_eq!(ja.bert.size(), [1024, ja.len() as i64]);
        assert!(ja.bert.to_vec_f32().iter().all(|&v| v == 0.0));
        // Kana inside Chinese text is picked up without a hint.
        let mixed = frontend.encode("你喜欢看アニメ吗", Language::Auto).unwrap();
        let plain = frontend.encode("你喜欢看吗", Language::Auto).unwrap();
        assert!(mixed.len() > plain.len());
    }
}

/// Phoneme names for ids, for readable reports.
fn phone_names(ids: &[i64]) -> Vec<String> {
    let symbols = &*gpt_sovits_rs::symbols::SYMBOLS;
    ids.iter()
        .map(|id| {
            symbols
                .iter()
                .filter(|(name, value)| {
                    *value == id && name.as_str() != " " && name.as_str() != "'"
                })
                .map(|(name, _)| name.clone())
                .min()
                .unwrap_or_else(|| format!("#{id}"))
        })
        .collect()
}

/// Drop the tone or stress digit of a phoneme.
fn toneless(phone: &str) -> &str {
    phone.trim_end_matches(|c: char| c.is_ascii_digit())
}

#[test]
fn frontend_agreement_with_upstream() {
    let Some((models, golden)) = dirs() else {
        return;
    };
    let Some(cases) = cases(&golden).filter(|c| c["frontend"].is_array()) else {
        eprintln!("skipped: needs the frontend entry of text_cases.json (see scripts/compare_frontend.py)");
        return;
    };
    let paths = TextModelPaths::in_dir(&models);
    if paths.g2pw.is_none()
        || !paths.g2p_en.is_file()
        || !paths.bert.as_ref().is_some_and(|p| p.is_file())
    {
        eprintln!("skipped: needs the BERT, g2pW and mini-bart-g2p weights");
        return;
    }
    let frontend = TextFrontend::load(&models, device(), DType::Float32).unwrap();
    assert!(frontend.has_g2pw());

    let (mut exact, mut zh_total, mut zh_segmental, mut zh_phones, mut zh_tone_diffs) =
        (0, 0, 0, 0, 0);
    let cases = cases["frontend"].as_array().unwrap();
    for case in cases {
        let (lang, text) = (
            case["lang"].as_str().unwrap(),
            case["text"].as_str().unwrap(),
        );
        let want: Vec<String> = case["phones"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p.as_str().unwrap().to_string())
            .collect();
        let out = frontend
            .encode(text, Language::parse(lang).unwrap())
            .unwrap();
        assert_eq!(out.bert.size(), [1024, out.phones.len() as i64], "{text}");
        let got = phone_names(&out.phones);
        if got == want {
            exact += 1;
            eprintln!("same  [{lang}] {text}");
        } else {
            eprintln!(
                "diff  [{lang}] {text}\n  rust:     {}\n  upstream: {}",
                got.join(" "),
                want.join(" ")
            );
        }
        if lang == "zh" {
            zh_total += 1;
            let same_segments = got.len() == want.len()
                && got
                    .iter()
                    .zip(&want)
                    .all(|(a, b)| toneless(a) == toneless(b));
            if same_segments {
                zh_segmental += 1;
                zh_phones += got.len();
                zh_tone_diffs += got.iter().zip(&want).filter(|(a, b)| a != b).count();
            }
        }
    }
    eprintln!(
        "frontend: {exact} of {} sentences identical to upstream; Chinese: {zh_segmental} of {zh_total} \
         identical apart from tones, {zh_tone_diffs} of {zh_phones} phonemes differ in tone",
        cases.len()
    );
    // Upstream applies tone sandhi after g2pW and reads English with a
    // different model, so tones and out-of-dictionary words may differ. What
    // must agree is which initials and finals plain Chinese text maps to.
    assert!(
        zh_segmental * 10 >= zh_total * 8,
        "{zh_segmental} of {zh_total} Chinese sentences agree"
    );
}
