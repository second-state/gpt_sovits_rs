//! English pronouncing dictionary (CMUdict), consulted before the neural
//! g2p model.
//!
//! The neural model reads one word at a time and gets some of the most
//! common words wrong ("the" comes out without its vowel, "of" as "off").
//! The reference implementation looks words up in CMUdict first and asks
//! its model only for words the dictionary does not have; [`phonemes`]
//! follows the same order (`qryword` in `GPT_SoVITS/text/english.py`).
//!
//! Two parts of the reference are left out. It picks between the two
//! readings of about 370 homographs ("use", "record") with a part-of-speech
//! tagger; here they get one reading, the dictionary's first or, for a few
//! common words where that is the rarer one ("lead", "wind", "live"), the
//! usual one (`USUAL` in `scripts/make_cmudict.py`). And it splits
//! compounds that are not in the dictionary with a word-frequency list;
//! here those go to the neural model, except where a hyphen marks the parts.
//!
//! `resource/cmudict.txt` is written by `scripts/make_cmudict.py`.

use std::collections::HashMap;

use lazy_static::lazy_static;

static CMUDICT: &str = include_str!("../../resource/cmudict.txt");

lazy_static! {
    /// Lowercase word to its phonemes, separated by spaces.
    static ref WORDS: HashMap<&'static str, &'static str> = CMUDICT
        .lines()
        .filter(|line| !line.starts_with(";;;"))
        .filter_map(|line| line.split_once(' '))
        .collect();
}

fn lookup(word: &str) -> Option<Vec<&'static str>> {
    WORDS.get(word).map(|phones| phones.split(' ').collect())
}

/// The names of the letters of `word`. Characters that are not letters are
/// skipped.
fn spell(word: &str) -> Option<Vec<&'static str>> {
    let mut phones = Vec::new();
    for c in word.chars().filter(char::is_ascii_alphabetic) {
        match c {
            // The dictionary has the article for "a".
            'a' => phones.push("EY1"),
            _ => phones.extend(lookup(c.encode_utf8(&mut [0; 4]))?),
        }
    }
    (!phones.is_empty()).then_some(phones)
}

/// The sound of `'s` after a word that ends in `last`.
fn possessive(last: &str) -> &'static [&'static str] {
    match last {
        "P" | "T" | "K" | "F" | "TH" | "HH" => &["S"],
        "S" | "Z" | "SH" | "ZH" | "CH" | "JH" => &["AH0", "Z"],
        _ => &["Z"],
    }
}

/// Phonemes of an English word, or `None` when the neural model should read
/// it. `word` keeps the capitals of the text: they decide whether a word the
/// dictionary does not have is spelled out.
pub fn phonemes(word: &str) -> Option<Vec<&'static str>> {
    let lower = word.to_ascii_lowercase();
    if lower.len() == 1 {
        // A lone capital A is the letter; a lone "a" is the article.
        return if word == "A" {
            Some(vec!["EY1"])
        } else {
            lookup(&lower)
        };
    }
    if let Some(phones) = lookup(&lower) {
        return Some(phones);
    }
    // Short words and acronyms the dictionary does not have are spelled out.
    let acronym = word.chars().all(|c| c.is_ascii_uppercase());
    if lower.len() <= 3 || acronym {
        return spell(&lower);
    }
    if let Some(owner) = word.strip_suffix("'s") {
        if owner.chars().all(|c| c.is_ascii_alphabetic()) {
            let mut phones = phonemes(owner)?;
            phones.extend(possessive(phones.last()?));
            return Some(phones);
        }
    }
    if word.contains('-') {
        let mut phones = Vec::new();
        for part in word.split('-').filter(|part| !part.is_empty()) {
            phones.extend(phonemes(part)?);
        }
        return (!phones.is_empty()).then_some(phones);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symbols::SYMBOLS;

    fn read(word: &str) -> Option<String> {
        phonemes(word).map(|phones| phones.join(" "))
    }

    #[test]
    fn common_words_get_their_dictionary_reading() {
        // The words the neural model gets wrong.
        assert_eq!(read("the").as_deref(), Some("DH AH0"));
        assert_eq!(read("The").as_deref(), Some("DH AH0"));
        assert_eq!(read("THE").as_deref(), Some("DH AH0"));
        assert_eq!(read("of").as_deref(), Some("AH1 V"));
        assert_eq!(read("then").as_deref(), Some("DH EH1 N"));
        assert_eq!(read("it's").as_deref(), Some("IH1 T S"));
        assert_eq!(read("NASA").as_deref(), Some("N AE1 S AH0"));
        // Words that get their usual reading, not the dictionary's first.
        assert_eq!(read("lead").as_deref(), Some("L IY1 D"));
        assert_eq!(read("live").as_deref(), Some("L IH1 V"));
        assert_eq!(read("use").as_deref(), Some("Y UW1 Z"));
    }

    #[test]
    fn single_letters_follow_the_reference() {
        assert_eq!(read("a").as_deref(), Some("AH0"));
        assert_eq!(read("A").as_deref(), Some("EY1"));
        assert_eq!(read("I").as_deref(), Some("AY1"));
        assert_eq!(read("b").as_deref(), Some("B IY1"));
        assert_eq!(read("-"), None);
    }

    #[test]
    fn unknown_short_words_and_acronyms_are_spelled() {
        // "ai" and "os" are removed from the dictionary so that they spell.
        assert_eq!(read("AI").as_deref(), Some("EY1 AY1"));
        assert_eq!(read("os").as_deref(), Some("OW1 EH1 S"));
        assert_eq!(read("xqz").as_deref(), Some("EH1 K S K Y UW1 Z IY1"));
        assert_eq!(read("GPTX").as_deref(), Some("JH IY1 P IY1 T IY1 EH1 K S"));
    }

    #[test]
    fn possessives_and_hyphenated_words_are_built_from_their_parts() {
        assert_eq!(read("zyxwick"), None);
        // After a voiced sound, a hissing sound and a voiceless sound.
        assert_eq!(
            read("chatgpt's").as_deref(),
            Some("CH AE1 T JH IY1 P IY1 T IY1 Z")
        );
        assert_eq!(
            read("json-voice").as_deref(),
            Some("JH EY1 S AH0 N V OY1 S")
        );
        assert_eq!(possessive("SH"), ["AH0", "Z"]);
        assert_eq!(possessive("K"), ["S"]);
        // A part the dictionary cannot settle leaves the word to the model.
        assert_eq!(read("zyxwick-voice"), None);
        assert_eq!(read("zyxwick's"), None);
    }

    #[test]
    fn every_phoneme_is_a_symbol_of_the_model() {
        assert!(WORDS.len() > 120_000);
        for (word, phones) in WORDS.iter() {
            for phone in phones.split(' ') {
                assert!(SYMBOLS.contains_key(phone), "{word}: {phone}");
            }
        }
    }
}
