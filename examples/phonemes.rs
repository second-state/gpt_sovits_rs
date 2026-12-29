// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! Print the phonemes the text front end gives a text.
//!
//! Usage:
//!   phonemes <model_path> [--language zh-TW] [text ...]
//!
//! Without a text, every line of standard input is read as one. The output
//! is one line per text: the phoneme symbols, with a Chinese syllable
//! written as initial and final joined (`q+i2` is printed `qi2`). Use it to
//! see how a word is read, and how `zh-TW` changes that. Only the text
//! models are loaded.

use clap::Parser;
use gpt_sovits_rs::symbols::SYMBOLS;
use gpt_sovits_rs::tensor::{Device, Precision};
use gpt_sovits_rs::types::{Language, Readings};
use gpt_sovits_rs::TextFrontend;
use std::collections::HashMap;
use std::io::BufRead;
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    /// Compute device (auto, cpu, cuda, cuda:N or metal, depending on backend).
    #[arg(long, default_value = "auto")]
    device: String,
    /// `auto`, `zh`, `en`; `zh-TW` reads Chinese words the Taiwanese way.
    #[arg(long, default_value = "auto")]
    language: String,
    /// Directory with the text models (the model directory).
    model_path: PathBuf,
    /// Texts to read. Standard input, one per line, when none is given.
    text: Vec<String>,
}

/// Initials of Chinese syllables: the symbol after one is its final.
const INITIALS: &[&str] = &[
    "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "zh", "ch", "sh", "r",
    "z", "c", "s", "y", "w", "AA", "EE", "OO",
];

fn main() -> anyhow::Result<()> {
    gpt_sovits_rs::init_cli_logging();
    let args = Args::parse();
    let device = Device::select(&args.device)?;
    let language = Language::parse(&args.language)?;
    let readings = Readings::of_tag(&args.language).unwrap_or_default();
    let dtype = Precision::Auto.resolve(device).dtype();
    let frontend = TextFrontend::load(&args.model_path, device, dtype)?;
    let names: HashMap<i64, &str> = SYMBOLS.iter().map(|(s, id)| (*id, s.as_str())).collect();

    let print = |text: &str| -> anyhow::Result<()> {
        let features = frontend.encode_as(text, language, readings)?;
        let mut line = String::new();
        let mut joined = false;
        for id in &features.phones {
            let symbol = names.get(id).copied().unwrap_or("?");
            let is_final = symbol.ends_with(|c: char| c.is_ascii_digit());
            if !(joined && is_final) && !line.is_empty() {
                line.push(' ');
            }
            // Zero initials are written by their final alone.
            if !matches!(symbol, "AA" | "EE" | "OO") {
                line.push_str(symbol);
            }
            joined = INITIALS.contains(&symbol);
        }
        println!("{line}");
        Ok(())
    };

    if args.text.is_empty() {
        for line in std::io::stdin().lock().lines() {
            let line = line?;
            if !line.trim().is_empty() {
                print(line.trim())?;
            }
        }
    } else {
        for text in &args.text {
            print(text)?;
        }
    }
    Ok(())
}
