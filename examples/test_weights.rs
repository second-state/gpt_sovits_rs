// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! Read GPT-SoVITS checkpoints and summarize what they contain.
//!
//! Usage:
//!   test_weights <checkpoint or model directory>...
//!
//! Examples:
//!   test_weights models/GPT-SoVITS/s1v3.ckpt
//!   test_weights models/GPT-SoVITS
//!
//! Checkpoints are parsed by the crate's own reader. Nothing in the file is
//! executed, so this is safe to run on files from untrusted sources.

use gpt_sovits_rs::config::ModelVersion;
use gpt_sovits_rs::weights::load_checkpoint;
use std::path::{Path, PathBuf};

fn collect(path: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    if path.is_dir() {
        let mut entries: Vec<_> = std::fs::read_dir(path)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .collect();
        entries.sort();
        for entry in entries {
            collect(&entry, out)?;
        }
    } else if matches!(
        path.extension().and_then(|e| e.to_str()),
        Some("ckpt" | "pth" | "bin" | "safetensors")
    ) {
        out.push(path.to_path_buf());
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("Usage: test_weights <checkpoint or model directory>...");
        std::process::exit(1);
    }
    let mut files = Vec::new();
    for arg in &args {
        collect(Path::new(arg), &mut files)?;
    }
    if files.is_empty() {
        anyhow::bail!("no .ckpt, .pth, .bin or .safetensors files found");
    }
    for file in files {
        let checkpoint = load_checkpoint(&file)?;
        let parameters: usize = checkpoint.tensors.values().map(|t| t.numel()).sum();
        println!("{}", file.display());
        println!(
            "  {} tensors, {:.2}M parameters",
            checkpoint.tensors.len(),
            parameters as f64 / 1e6
        );
        if let Some(info) = &checkpoint.info {
            println!("  info: {info}");
        }
        if let Some(head) = checkpoint.head {
            println!("  version tag: {}", String::from_utf8_lossy(&head));
        }
        let name = file.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if checkpoint.tensors.contains_key("ssl_proj.weight") {
            match ModelVersion::detect(&checkpoint, name) {
                Ok(version) => println!("  SoVITS version: {version}"),
                Err(e) => println!("  SoVITS version: undetermined ({e})"),
            }
        }
        let mut names: Vec<_> = checkpoint.tensors.iter().collect();
        names.sort_by(|a, b| a.0.cmp(b.0));
        for (name, tensor) in names.iter().take(5) {
            println!("    {name} {:?}", tensor.shape);
        }
        if names.len() > 5 {
            println!("    ... {} more", names.len() - 5);
        }
    }
    Ok(())
}
