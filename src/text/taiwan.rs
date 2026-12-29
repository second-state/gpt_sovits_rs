// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! Taiwan readings (國語) for Chinese text.
//!
//! The dictionary and the g2pW model give the Mainland standard (普通话),
//! as upstream GPT-SoVITS does. Taiwan's standard differs in three ways that
//! a listener hears at once, and that no reference voice can supply because
//! the models pronounce the phonemes they are given:
//!
//! 1. **Characters with another reading**: 期 is qí, not qī (星期, 日期,
//!    學期); 微 and 危 are wéi; 質 is zhí; 究 is jiù; 企 is qì.
//! 2. **Words with another reading**: 垃圾 is lèsè, not lājī; 法國 is
//!    Fàguó; 和 between two things is hàn.
//! 3. **Fewer neutral tones**: 東西, 先生, 衣服, 時候 keep the full tone
//!    of their last syllable. Particles (的, 了, 嗎), suffixes (們, 子, 頭)
//!    and doubled syllables (爸爸, 謝謝) stay neutral, as in Taiwan.
//!
//! [`apply`] rewrites the pinyin of one Chinese run accordingly. The first
//! two come from `resource/taiwan_readings.txt`; the third from a rule.
//!
//! The table is short on purpose. It lists readings that the Ministry of
//! Education's standard and everyday Taiwanese speech agree on, and leaves
//! out those where Taiwanese speakers themselves mostly use the Mainland
//! form (包括 as bāokuò rather than the dictionary's bāoguā).

use super::g2pw::{G2PWOut, DICT_MONO_CHARS, DICT_POLY_CHARS};
use std::collections::HashMap;

static TABLE: &str = include_str!("../../resource/taiwan_readings.txt");

/// Characters that are neutral in Taiwan too: particles and suffixes.
const NEUTRAL: &str =
    "的得地了著着嗎吗呢吧啊呀啦喔哦嘛耶欸囉啰唷哩麼么們们子頭头個个嘍喽唄呗哇吶呐咯噢喲哟";

/// A change of one character's reading: `from` (`*` for any) to `to`.
struct Change {
    from: String,
    to: String,
}

/// The readings of a word, `None` where the syllable stays as it is.
struct Word {
    chars: Vec<char>,
    readings: Vec<Option<String>>,
}

#[derive(Default)]
struct Rules {
    /// Applied wherever the character occurs.
    chars: HashMap<char, Vec<Change>>,
    /// Applied only where the character is a word of its own.
    alone: HashMap<char, Vec<Change>>,
    /// By first character, longest word first.
    words: HashMap<char, Vec<Word>>,
}

lazy_static::lazy_static! {
    static ref RULES: Rules = load();
}

/// The built-in table, preceded by `taiwan_readings.txt` from the directory
/// `GPT_SOVITS_DICT_PATH` names, if there is one. Rules are tried in order,
/// so the file's own win.
fn load() -> Rules {
    let built_in = || parse(TABLE).expect("resource/taiwan_readings.txt");
    let Some(dir) = std::env::var_os("GPT_SOVITS_DICT_PATH") else {
        return built_in();
    };
    let path = std::path::Path::new(&dir).join("taiwan_readings.txt");
    let Ok(own) = std::fs::read_to_string(&path) else {
        return built_in();
    };
    match parse(&format!("{own}\n{TABLE}")) {
        Ok(rules) => rules,
        Err(e) => {
            tracing::warn!("{} ignored: {e}", path.display());
            built_in()
        }
    }
}

/// Parse the table. Lines are `<text> <reading>...`, with `#` comments:
///
/// - `期 qi1>qi2`: the character, wherever it reads qi1, reads qi2.
///   `*>` changes any reading.
/// - `=和 he2>han4`: the same, only where the character is a word by itself.
/// - `垃圾 le4 se4`: the word reads so wherever it occurs; `-` keeps a
///   syllable. A word also shields its characters from the character rules.
///
/// `/` separates spellings that share a rule (`質/质`, `企業/企业`).
fn parse(table: &str) -> Result<Rules, String> {
    let mut rules = Rules::default();
    for (number, line) in table.lines().enumerate() {
        let line = line.split('#').next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        let error = |what: &str| format!("line {}: {what}: {line}", number + 1);
        let mut fields = line.split_whitespace();
        let text = fields.next().ok_or_else(|| error("no text"))?;
        let readings: Vec<&str> = fields.collect();
        let (alone, text) = match text.strip_prefix('=') {
            Some(rest) => (true, rest),
            None => (false, text),
        };
        // A line of words alone keeps each of them as it is read.
        let is_reading = |r: &&str| r.is_ascii();
        if !alone && !readings.is_empty() && !readings.iter().any(is_reading) {
            for word in std::iter::once(text).chain(readings.iter().copied()) {
                for spelling in word.split('/') {
                    let chars: Vec<char> = spelling.chars().collect();
                    if chars.len() < 2 {
                        return Err(error("a kept word has two characters or more"));
                    }
                    let readings = vec![None; chars.len()];
                    rules
                        .words
                        .entry(chars[0])
                        .or_default()
                        .push(Word { chars, readings });
                }
            }
            continue;
        }
        for spelling in text.split('/') {
            let chars: Vec<char> = spelling.chars().collect();
            let is_change = readings.len() == 1 && readings[0].contains('>');
            if is_change {
                let [c] = chars[..] else {
                    return Err(error("a change is for one character"));
                };
                let (from, to) = readings[0].split_once('>').expect("checked");
                let change = Change {
                    from: from.to_string(),
                    to: to.to_string(),
                };
                let map = if alone {
                    &mut rules.alone
                } else {
                    &mut rules.chars
                };
                map.entry(c).or_default().push(change);
            } else {
                if alone || chars.len() < 2 || chars.len() != readings.len() {
                    return Err(error("a word needs one reading per character"));
                }
                let readings = readings
                    .iter()
                    .map(|r| (*r != "-").then(|| r.to_string()))
                    .collect();
                rules
                    .words
                    .entry(chars[0])
                    .or_default()
                    .push(Word { chars, readings });
            }
        }
    }
    // Longest first; the sort is stable, so earlier lines win among equals.
    for words in rules.words.values_mut() {
        words.sort_by_key(|w| std::cmp::Reverse(w.chars.len()));
    }
    Ok(rules)
}

/// The full-tone reading of `c` on the syllable of the neutral `reading`
/// (`xi5` gives `xi1` for 西), if the character has one.
fn full_tone(c: char, reading: &str) -> Option<&'static str> {
    let base = reading.strip_suffix('5')?;
    let same_syllable = |p: &str| {
        p.strip_prefix(base)
            .is_some_and(|tone| matches!(tone, "1" | "2" | "3" | "4"))
    };
    if let Some(mono) = DICT_MONO_CHARS.get(&c) {
        if same_syllable(&mono.phone) {
            return Some(mono.phone.as_str());
        }
    }
    DICT_POLY_CHARS
        .get(&c)?
        .phones
        .iter()
        .map(|(p, _)| p.as_str())
        .find(|p| same_syllable(p))
}

/// Rewrite the Mainland pinyin of one Chinese run as Taiwan reads it.
///
/// `chars` are the run's characters, `words` the number of characters of
/// each segmented word, and `phones` one entry per character.
pub fn apply(chars: &[char], words: &[usize], phones: &mut [G2PWOut]) {
    debug_assert_eq!(chars.len(), phones.len());
    let rules: &'static Rules = &RULES;
    let mut fixed = vec![false; chars.len()];

    // Words first, the longest that fits at each place.
    let mut i = 0;
    while i < chars.len() {
        let word = rules
            .words
            .get(&chars[i])
            .and_then(|words| words.iter().find(|w| chars[i..].starts_with(&w.chars)));
        match word {
            Some(word) => {
                for (k, reading) in word.readings.iter().enumerate() {
                    if let (Some(reading), G2PWOut::Pinyin(_)) = (reading, phones[i + k]) {
                        phones[i + k] = G2PWOut::Pinyin(reading.as_str());
                    }
                    fixed[i + k] = true;
                }
                i += word.chars.len();
            }
            None => i += 1,
        }
    }

    // A word of its own that something follows: what the `=` rules are for
    // is a particle between words, and the segmenter also leaves single
    // characters where it does not know a word.
    let mut alone = vec![false; chars.len()];
    let mut start = 0;
    for &len in words {
        let followed = matches!(phones.get(start + 1), Some(G2PWOut::Pinyin(_)));
        if len == 1 && start < alone.len() && followed {
            alone[start] = true;
        }
        start += len;
    }

    for i in 0..chars.len() {
        if fixed[i] {
            continue;
        }
        let G2PWOut::Pinyin(mut reading) = phones[i] else {
            continue;
        };
        // A neutral syllable takes its full tone back, unless Taiwan reads
        // it neutral too.
        let doubled = i > 0 && chars[i - 1] == chars[i];
        if reading.ends_with('5') && !doubled && !NEUTRAL.contains(chars[i]) {
            if let Some(full) = full_tone(chars[i], reading) {
                reading = full;
            }
        }
        let changes = [
            alone[i].then(|| rules.alone.get(&chars[i])).flatten(),
            rules.chars.get(&chars[i]),
        ];
        let change = changes
            .into_iter()
            .flatten()
            .flatten()
            .find(|change| change.from == "*" || change.from == reading);
        if let Some(change) = change {
            reading = change.to.as_str();
        }
        phones[i] = G2PWOut::Pinyin(reading);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symbols::SYMBOLS;

    fn read(text: &str, words: &[usize], mainland: &[&'static str]) -> Vec<&'static str> {
        let chars: Vec<char> = text.chars().collect();
        let mut phones: Vec<G2PWOut> = mainland.iter().map(|p| G2PWOut::Pinyin(p)).collect();
        apply(&chars, words, &mut phones);
        phones
            .iter()
            .map(|p| match p {
                G2PWOut::Pinyin(p) => *p,
                G2PWOut::RawChar(_) => "?",
            })
            .collect()
    }

    #[test]
    fn the_table_parses_and_every_reading_is_a_syllable_the_models_know() {
        let rules = parse(TABLE).unwrap();
        assert!(rules.chars.len() > 50, "{} characters", rules.chars.len());
        assert!(rules.words.values().map(Vec::len).sum::<usize>() > 20);
        let known = |reading: &str| {
            let (initial, rest) = crate::text::split_zh_ph(reading);
            SYMBOLS.contains_key(initial) && SYMBOLS.contains_key(rest)
        };
        for (c, changes) in rules.chars.iter().chain(&rules.alone) {
            for change in changes {
                assert!(known(&change.to), "{c}: {}", change.to);
                assert!(
                    change.from == "*" || known(&change.from),
                    "{c}: {}",
                    change.from
                );
                assert_ne!(change.from, change.to, "{c}");
            }
        }
        for word in rules.words.values().flatten() {
            for reading in word.readings.iter().flatten() {
                assert!(known(reading), "{:?}: {reading}", word.chars);
            }
        }
    }

    #[test]
    fn malformed_tables_are_rejected() {
        for bad in ["期", "垃圾 le4", "星期 qi1>qi2", "=垃圾 le4 se4"] {
            assert!(parse(bad).is_err(), "{bad}");
        }
        assert!(parse("# only a comment\n\n").is_ok());
    }

    #[test]
    fn characters_and_words_take_their_taiwan_readings() {
        // Characters, in either script, wherever they occur.
        assert_eq!(read("星期", &[2], &["xing1", "qi1"]), ["xing1", "qi2"]);
        assert_eq!(read("品質", &[2], &["pin3", "zhi4"]), ["pin3", "zhi2"]);
        assert_eq!(read("品质", &[2], &["pin3", "zhi4"]), ["pin3", "zhi2"]);
        assert_eq!(read("研究", &[2], &["yan2", "jiu1"]), ["yan2", "jiu4"]);
        // A reading the rule does not name is left alone.
        assert_eq!(read("期", &[1], &["ji1"]), ["ji1"]);
        // Words win over characters, and shield their characters.
        assert_eq!(read("垃圾", &[2], &["la1", "ji1"]), ["le4", "se4"]);
        assert_eq!(read("人質", &[2], &["ren2", "zhi4"]), ["ren2", "zhi4"]);
        assert_eq!(read("法國", &[2], &["fa3", "guo2"]), ["fa4", "guo2"]);
        assert_eq!(read("法律", &[2], &["fa3", "lv4"]), ["fa3", "lv4"]);
    }

    #[test]
    fn earlier_lines_win_so_a_table_of_ones_own_can_replace_or_switch_off_a_rule() {
        let rules =
            parse("期 qi1>qi1\n括 kuo4>gua1\n垃圾 la1 ji1\n期 qi1>qi2\n垃圾 le4 se4").unwrap();
        assert_eq!(rules.chars[&'期'][0].to, "qi1");
        assert_eq!(rules.chars[&'括'][0].to, "gua1");
        assert_eq!(rules.words[&'垃'][0].readings[0].as_deref(), Some("la1"));
    }

    #[test]
    fn a_line_of_words_keeps_them() {
        let rules = parse("飽和/饱和 溫和").unwrap();
        assert_eq!(rules.words[&'飽'][0].readings, [None, None]);
        assert_eq!(rules.words[&'饱'].len(), 1);
        assert_eq!(rules.words[&'溫'].len(), 1);
        assert!(parse("飽和 和").is_err());
        // Even when the segmenter splits a word it does not know.
        assert_eq!(read("飽和", &[1, 1], &["bao3", "he2"]), ["bao3", "he2"]);
        assert_eq!(
            read("我和你", &[1, 1, 1], &["wo3", "he2", "ni3"]),
            ["wo3", "han4", "ni3"]
        );
        // Nothing follows: not a particle.
        assert_eq!(read("總和", &[1, 1], &["zong3", "he2"]), ["zong3", "he2"]);
    }

    #[test]
    fn simplified_text_takes_the_same_readings() {
        assert_eq!(read("成绩", &[2], &["cheng2", "ji4"]), ["cheng2", "ji1"]);
        assert_eq!(read("头发", &[2], &["tou2", "fa1"]), ["tou2", "fa3"]);
        assert_eq!(read("发现", &[2], &["fa1", "xian4"]), ["fa1", "xian4"]);
        assert_eq!(read("俄国", &[2], &["e2", "guo2"]), ["e4", "guo2"]);
    }

    #[test]
    fn he_is_han_only_as_a_word_of_its_own() {
        assert_eq!(
            read("我和你", &[1, 1, 1], &["wo3", "he2", "ni3"]),
            ["wo3", "han4", "ni3"]
        );
        assert_eq!(read("和平", &[2], &["he2", "ping2"]), ["he2", "ping2"]);
    }

    #[test]
    fn neutral_tones_are_kept_only_where_taiwan_has_them() {
        assert_eq!(read("東西", &[2], &["dong1", "xi5"]), ["dong1", "xi1"]);
        assert_eq!(
            read("先生", &[2], &["xian1", "sheng5"]),
            ["xian1", "sheng1"]
        );
        assert_eq!(read("衣服", &[2], &["yi1", "fu5"]), ["yi1", "fu2"]);
        // The restored tone then takes its Taiwan reading: 消息 is xiāoxí.
        assert_eq!(read("消息", &[2], &["xiao1", "xi5"]), ["xiao1", "xi2"]);
        // Particles, suffixes and doubled syllables stay neutral.
        assert_eq!(read("我的", &[1, 1], &["wo3", "de5"]), ["wo3", "de5"]);
        assert_eq!(read("他們", &[2], &["ta1", "men5"]), ["ta1", "men5"]);
        assert_eq!(read("桌子", &[2], &["zhuo1", "zi5"]), ["zhuo1", "zi5"]);
        assert_eq!(read("爸爸", &[2], &["ba4", "ba5"]), ["ba4", "ba5"]);
        // No full tone on that syllable: left as it is (鑰匙).
        assert_eq!(read("鑰匙", &[2], &["yao4", "shi5"]), ["yao4", "shi5"]);
    }
}
