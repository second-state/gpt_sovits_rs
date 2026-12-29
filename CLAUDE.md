# CLAUDE.md — GPT-SoVITS Rust Project Guide

## Project Purpose

`gpt_sovits_rs` is a pure-Rust inference engine for [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) few-shot voice cloning. Given a 3 to 10 second reference clip and its transcript, it speaks any Chinese, English or mixed text (Japanese with the `enable_jp` feature) in that voice.

Every network is implemented in Rust on a unified `Tensor` type and reads the **original upstream checkpoints** (`.ckpt`, `.pth`, `.bin`) directly. There is no TorchScript, no ONNX and no Python conversion step.

The crate supports two computation backends:

- **tch** (default) — PyTorch/libtorch via `tch-rs` bindings. Works on Linux x86_64, Linux ARM64, and macOS.
- **mlx** — Apple MLX via C FFI. macOS Apple Silicon only, uses Metal GPU acceleration.

The project structure deliberately mirrors `../qwen3_tts_rs` file for file. When in doubt about where something goes, look there first.

## Supported Models

| Version | Decoder | Output | Notes |
|---------|---------|--------|-------|
| `v2Pro` | VITS (flow + HiFi-GAN) | 32 kHz | Style vector includes an ERes2NetV2 speaker embedding |
| `v2ProPlus` | VITS, wider generator | 32 kHz | Streams within a sentence |
| `v4` | Flow matching (DiT, 32 steps) + HiFi-GAN vocoder | 48 kHz | Has a step embedding |
| `v5dev` | Flow matching (32 steps, CFG 1.3) + vocoder | 48 kHz | Latest release family |
| `v5turbo` | Flow matching (4 steps, no CFG) + vocoder | 48 kHz | Distilled V5. Default of the CLI tools and of `deploy/` |

All versions share the text-to-semantic model `s1v3.ckpt`, CNHuBERT, the Chinese RoBERTa and the text front end. v1, v2 (without speaker embedding) and v3 (24 kHz BigVGAN) are not supported, and neither are LoRA fine-tunes that have not been merged into their base model.

## Build & Run

```bash
# tch backend (default) — requires libtorch or PyTorch
export LIBTORCH_USE_PYTORCH=1
cargo build --release

# MLX backend — requires git submodule
git submodule update --init --recursive
cargo build --release --no-default-features --features mlx

# Generate speech with a voice from voices/ (claire, emma, ethan, james, yating, chiahao)
cargo run --release --bin tts -- models/GPT-SoVITS "今天天氣真不錯。" yating

# Voice cloning from any clip
cargo run --release --bin voice_clone -- models/GPT-SoVITS reference.wav "Text to say" en "Reference transcript"

# API server (OpenAI-compatible)
cargo run --release --bin api_server -- models/GPT-SoVITS --port 8080
```

All three take `--version {v2Pro,v2ProPlus,v4,v5dev,v5turbo}`, `--device` and `--precision`.

`MLX_C_PREBUILT=<dir>` makes `build.rs` link `<dir>/lib/{libmlxc.a,libmlx.a}` instead of running CMake, which lets several checkouts share one MLX build.

## Architecture

All neural network code operates on the unified `Tensor` type, which dispatches to tch or MLX at compile time via `#[cfg(feature)]` gates. The two features (`tch-backend` and `mlx`) are mutually exclusive.

Three design rules keep the two backends interchangeable:

1. **DSP runs on the host.** STFT, mel, Kaldi fbank and resampling are plain Rust (`rustfft`), so both backends see identical features.
2. **Randomness runs on the host.** Token sampling, the VITS prior noise and the flow-matching noise come from one seeded generator (`inference::Rng`). The same seed gives the same speech on both backends, and no backend random op is used.
3. **One utterance at a time.** Batch size is 1 everywhere, so the padding masks of the reference implementation are all ones and are left out.

### Inference Pipeline

```
Reference clip ──► resample 16 kHz ──► CNHuBERT ──► ssl_proj + codebook ──► prompt semantic tokens
        │
        ├──► resample 32 kHz ──► linear spectrogram ──► style encoder ──┐
        │                         └─► (v2Pro) fbank ─► ERes2NetV2 ──────┴─► style vector
        └──► (v4/V5) mel ──► flow-matching prompt

Text ──► front end (normalize, g2p, g2pW, BERT) ──► phonemes + BERT features
                                │
   prompt phonemes + phonemes ──┴─► T2S transformer (AR, KV cache) ──► semantic tokens
                                                                            │
v2Pro:   tokens + phonemes + style ─► enc_p ─► prior sample ─► flow ─► HiFi-GAN ─► 32 kHz
v4/V5:   tokens + phonemes + style ─► enc_p ─► bridge/WaveNet ─► DiT flow matching ─► vocoder ─► 48 kHz
```

## File Descriptions

### Root

- `Cargo.toml` — features `tch-backend` (default), `mlx`, `enable_jp`.
- `build.rs` — builds the `mlx-c` submodule with CMake for the `mlx` feature (or links `MLX_C_PREBUILT`).
- `.cargo/config.toml` — `RUST_TEST_THREADS=1`; MLX is not thread-safe.
- `resource/` — phoneme table, dictionaries, the pest grammar and tokenizers compiled into the binary.
- `voices/` — the six default voices (`<name>.wav` + `<name>.txt`, `<name>.lang` for the two Taiwanese ones, `default` naming the default voice). `tts`, `api_server` and `deploy/create.sh` use this folder unless told otherwise. The clips come from open corpora (VCTK, CC BY 4.0; Common Voice zh-TW, CC0) and `voices/README.md` carries the attribution: keep it in step with the clips. Do not add clips made with a commercial TTS service; their terms usually forbid it.
- `reference_audio/` — three more clips, for the tests (the golden tensors were made from `vivian_zh.wav`) and the `voice_clone` examples.
- `scripts/make_golden*.py` — write reference tensors from the upstream PyTorch code for the parity tests.
- `scripts/download_models.sh` — fetch the checkpoints of the named versions (`--check` only tests the URLs).
- `scripts/compare_frontend.py` — run upstream's text cleaner on sample sentences, to compare phonemes.
- `scripts/make_voice_clip.py` — cut the silence from recordings of one speaker, join them and set the level: how the clips in `voices/` were made.
- `scripts/make_reference_voices.sh` — record a reference clip per voice of another OpenAI-compatible TTS service (`TTS_ENDPOINT`, `TTS_MODEL`, `TTS_API_KEY`). Only for services whose terms allow it.
- `deploy/` — `create.sh` assembles a self-contained MLX deployment folder (binaries, Metal library, model files of the chosen versions, voices) with `start.sh`, `status.sh`, `stop.sh`, `settings.sh` and a README made from `README.template.md`, as in qwen3_tts_rs. A deployment gets the voices of `voices/` unless `--voices` names another folder.

### `src/lib.rs`

Module list, re-exports, `init_cli_logging`.

### `src/tensor.rs`

The unified `Tensor`, `Device`, `DType`, `Precision`. `Precision::Auto` resolves to FP32 on every device: that is what every component is validated at. FP16 and BF16 can be requested explicitly and are not covered by the parity tests.

### `src/config.rs`

`ModelVersion` (with detection from a checkpoint), `T2SConfig`, `SovitsConfig`, `VocoderConfig`. Configuration is read from the `config` entry the checkpoints carry.

### `src/weights.rs`, `src/weights/pickle.rs`

A safe reader for torch zip checkpoints. `pickle.rs` interprets the pickle stream without executing anything: only `collections.OrderedDict`, tensor storages and `torch._utils._rebuild_tensor_v2` are given meaning, and every other callable becomes an inert value. `weights.rs` reads the storages (FP16 converts to FP32 on the host), handles the version bytes fine-tuned SoVITS files carry in place of the zip signature, reads safetensors too, and hands tensors to layers through `Weights`. `Weights::finish` fails if a tensor was never claimed, which catches mismatches between a checkpoint and the model code. Weight norm is fused on the host at load.

### `src/layers.rs`

`Linear`, `Embedding`, `LayerNorm`, `Conv1d`, `ConvTranspose1d`, `Conv2d`, `BatchNorm` (folded into an affine at load).

### `src/tokenizer.rs`, `src/text/`

The text front end: language segmentation, number reading, g2p (pinyin with g2pW polyphone disambiguation for Chinese, dictionary plus a mini-BART for English, jpreprocess for Japanese), Taiwan readings (`text/taiwan.rs`), and BERT features for Chinese. All three networks are pure Rust.

### `src/audio.rs`, `src/audio/features.rs`

WAV I/O, a polyphase windowed-sinc resampler that reproduces `torchaudio.transforms.Resample`, and the host DSP: linear spectrogram, log-mel, Kaldi fbank.

### `src/audio_encoder.rs`

`CnHubert`: raw 16 kHz waveform to 768-dimensional features at 50 Hz.

### `src/speaker_encoder.rs`

`SpeakerEncoder`: ERes2NetV2 on Kaldi fbank, giving the 20480-dimensional embedding the v2Pro style vector uses.

### `src/inference.rs`, `src/inference/`

`T2SModel`, the autoregressive text-to-semantic transformer with a key/value cache. `sampling.rs` holds the seeded generator and the sampler (repetition penalty, top-p, temperature, top-k, in the reference's order). `stream.rs` yields tokens one at a time.

### `src/vocoder.rs`, `src/vocoder/`

`Sovits`, for all versions. `encoder.rs`: relative-position attention encoders, `enc_p`, the style encoder. `generator.rs`: WaveNet, the coupling flow, HiFi-GAN. `cfm.rs`: the DiT estimator and the flow-matching sampler with each version's chunking. `stream.rs`: incremental decoding for the v2Pro family.

### `src/model.rs`

`GptSovitsModel`: `from_pretrained`, `create_voice_clone_prompt`, `generate_voice_clone`, `generate_voice_clone_with_prompt`, `stream_voice_clone_with_prompt`. `ModelFiles` names the files of each version in the upstream directory layout and accepts fine-tuned replacements.

### `src/types.rs`, `src/error.rs`

`VoiceClonePrompt`, `GenerationOutput`, `Language`; `GptSovitsError`.

### `src/api/` — OpenAI-Compatible REST API

- `types.rs` — `SpeechRequest` and the response types. The request has every field of the qwen3_tts_rs API; `style_controls()` names the ones GPT-SoVITS cannot honor.
- `routes.rs` — `/health`, `/v1/models`, `/v1/voices`, `/v1/audio/speech` (full response or SSE PCM stream). A request is validated and its voice prepared before any audio is generated, so a bad voice fails with 400 even when streaming.
- `prosody.rs` — `max_pause_ms` (shortens long quiet stretches; the DSP of qwen3_tts_rs). `expressive` is parsed and rejected.
- `narration.rs` — `emotions`, `emphasis`, `pace`: parsed and rejected.
- `encode.rs` — WAV, PCM, MP3, FLAC, OGG Opus.
- `chunking.rs` — Unicode-safe text segmentation helpers. The routes split text with `model::split_sentences`.

### `src/bin/` — Binary Targets

`tts`, `voice_clone`, `api_server`.

### `src/backend/` — MLX Backend (only compiled with `--features mlx`)

`array.rs`, `ffi.rs`, `ops.rs`, `signal.rs`, `io.rs`, `stream.rs`, `error.rs`, as in qwen3_tts_rs.

### `examples/`

- `test_weights.rs` — summarizes any checkpoint (safe on untrusted files).
- `benchmark.rs` — load, voice preparation and per-stage synthesis time.
- `quality.rs` — synthesize a manifest of (reference, text) cases in one process, for quality studies.
- `phonemes.rs` — print the phonemes of text (`--language zh-TW` for Taiwan readings). Loads only the text models.

### `tests/` — Parity Tests

`parity*.rs` compare every module with tensors written by the upstream PyTorch code. They need `models/GPT-SoVITS` and `models/golden` and skip with a note when those are absent.

## Parity Testing

This is how correctness is established; keep it working when changing model code.

```bash
# One-time: reference tensors from the upstream implementation
python -m venv .venv && source .venv/bin/activate
pip install torch torchaudio transformers librosa soundfile x_transformers torchmetrics safetensors
git clone https://github.com/RVC-Boss/GPT-SoVITS /tmp/GPT-SoVITS
python scripts/make_golden.py --upstream /tmp/GPT-SoVITS --models models/GPT-SoVITS --out models/golden

# Then, per backend
cargo test --release
cargo test --release --no-default-features --features mlx
GPT_SOVITS_DEVICE=metal cargo test --release --no-default-features --features mlx
```

`GPT_SOVITS_DEVICE` selects the test device (default `cpu`). The golden script loads checkpoints with torch's `weights_only=True`.

When a module diverges, compare stage by stage: the golden files hold intermediate tensors (`ssl_conv`, `ge`, `m_p`, `dit_v`, ...) for that purpose.

## Text front end vs upstream

The networks match upstream; the surrounding rules (`src/text/mod.rs`, kept from the pre-0.8 crate) do not everywhere. Tone sandhi is not applied after g2pW, g2pW runs on whole sentences without upstream's clause splitting and correction dictionary, and English text carries a space symbol between words. `scripts/compare_frontend.py` shows the differences. Changing these changes pronunciation, so treat it as a feature change and compare audio.

## Taiwan readings

`Readings::{Mainland, Taiwan}` (`src/tokenizer.rs`) is separate from `Language`: it only chooses which reading Chinese words get. It comes from the region of a language tag (`Readings::of_tag`), from a voice's `<name>.lang` file (`VoiceClonePrompt::readings`) or from `GenerationParams::readings`; a request's choice wins over the voice's.

`src/text/taiwan.rs` applies `resource/taiwan_readings.txt` to each Chinese run after the dictionary and g2pW have chosen pinyin: word rules first (longest match; they lock their characters), then neutral tones get their full tone back (except the particles in `NEUTRAL` and doubled characters), then character rules. `=字` rules apply only where the character is a word of its own with a character after it. jieba's dictionary is Simplified, so it leaves the characters of Traditional words it does not know standing alone: that is why 和 has a list of kept words. A `taiwan_readings.txt` in `GPT_SOVITS_DICT_PATH` is read before the built-in table.

The table was derived by reading the single-reading headwords of Taiwan's MoE dictionary (《國語辭典簡編本》) with `examples/phonemes` and comparing: Mainland mode differs on 1.95% of syllables, Taiwan mode on 0.80%, and no syllable moves away from the dictionary. Rerun that comparison when changing the table. The table holds readings (facts), not dictionary text.

## Implementation Notes

### Checkpoints

- SoVITS checkpoints store weight norm unfused (`weight_g`/`weight_v`); `Weights::weight` fuses it. The v4/V5 vocoder file has it already removed.
- Published checkpoints are FP16 on disk. They are widened to FP32 at load.
- Fine-tuned SoVITS files replace the leading `PK` with two version bytes (`05` v2Pro, `06` v2ProPlus, `04` v4, `07` v5dev, `08` v5turbo). Pretrained V5 dev and turbo have identical tensor names and are told apart by file name; otherwise pass `--version`.
- `enc_q.*` (posterior encoder) and `linear_mel.*` are training-only and discarded explicitly.

### Model quirks worth knowing

- The T2S model may not stop in its first 11 steps, stops when either the sampled token or the argmax is the end token, and applies the repetition penalty to the logits before top-k.
- The reference clip gets 9600 zero samples appended at 16 kHz before HuBERT.
- The style encoder reads only the lowest 704 spectrogram bins and divides attention scores by `sqrt(model width)`.
- The HiFi-GAN's last leaky ReLU uses slope 0.01, the others 0.1.
- With `speed != 1` the encoder output is linearly resampled to `T / speed + 1` frames; the flow-matching path then masks to a nominal length that can be one frame shorter.
- The DiT applies rotary embeddings before the head split, so only the first 64 dimensions rotate.
- V5 scales the initial noise by 0.875; `v5dev` uses CFG 1.3 whose negative pass drops the audio prompt but keeps the text.

### API compatibility with qwen3_tts_rs

- The request fields are the same. Style controls (`instructions`, `expressive`, `emotions`, `emphasis`, `pace`, `prosody_reference`) return 400 naming the field, because there is no style prompt to carry them.
- `language` takes names or ISO codes, as there. Here it is only a text front end hint and defaults to `auto`; there it is a model input and defaults to `english`. The region does not change the language, but `zh-TW`/`zh-CN` select the `Readings` of Chinese words (qwen3 ignores the region). Without a region the voice's own `Readings` apply (its `.lang` file), because clients such as video-mcp strip the region before they send the code.
- `stream_frames` N maps to 2N semantic tokens (one qwen3 codec frame is 80 ms, one token 40 ms) and needs a VITS version.
- Voice names keep the spelling of their file and are matched ignoring case, so the mixed-case voice ids of other services work as names.

### MLX

- `GptSovitsModel::from_files` limits MLX's buffer cache to 256 MB and clears it after loading. Without the limit the cache grows with every new sentence length: 40 requests reached a 54 GB footprint. Keep it.
- Conv weights are translated inside `Tensor::conv1d`/`conv2d`/`conv_transpose1d`; model code uses PyTorch layouts throughout.
- Every FFI call goes through `check()`.
- Tests must call `Device::select("cpu")` (or use `tests/common::device()`) before creating tensors.
- MLX on the CPU is very slow for the HiFi-GAN convolutions (minutes for a few seconds of audio). It exists for tests; use `metal` for real work.

### Streaming

The SoVITS encoders attend over the whole sentence, so there is no exact incremental decode. `vocoder/stream.rs` re-decodes the tokens received so far, emits only new audio, holds back the newest 8 tokens, keeps each frame's prior noise fixed across decodes (`FrameNoise`, which whole-sentence synthesis uses too, so the last piece equals non-streamed output for the same seed) and crossfades joins. The flow-matching versions are streamed sentence by sentence.
