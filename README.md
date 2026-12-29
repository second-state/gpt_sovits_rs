# GPT-SoVITS - Rust CLI tools

[![Crates.io](https://img.shields.io/crates/v/gpt_sovits_rs.svg)](https://crates.io/crates/gpt_sovits_rs)
[![License](https://img.shields.io/crates/l/gpt_sovits_rs.svg)](https://crates.io/crates/gpt_sovits_rs)

Pure Rust inference for [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) few-shot voice cloning. Give it a 3 to 10 second reference clip and its transcript, and it speaks Chinese, English or mixed text in that voice.

- **No Python, TorchScript or ONNX at run time.** Every network is implemented in Rust and reads the original upstream checkpoints (`.ckpt`, `.pth`, `.bin`) directly.
- **Two backends:** **libtorch** (via the `tch` crate, cross-platform with optional CUDA) and **MLX** (Apple Silicon native via Metal GPU).
- **Five model versions:** `v2Pro`, `v2ProPlus` (32 kHz), `v4`, `v5dev` and `v5turbo` (48 kHz), including the latest V5 release.
- **Three tools:** `tts`, `voice_clone`, and an OpenAI-compatible `api_server` with streaming.
- **Checked against upstream.** Every module is compared with tensors produced by the reference PyTorch code, on both backends.

> Versions before 0.8 of this crate ran TorchScript exports of the models. That API (`GPTSovits`, `GPTSovitsConfig`) is gone: 0.8 loads the upstream checkpoints themselves and needs no export step.

## Quick Start

Build one backend (details in [Build from Source](#build-from-source)):

```bash
# macOS, Apple Silicon (MLX)
git submodule update --init --recursive
cargo build --release --no-default-features --features mlx

# Linux or macOS (libtorch)
export LIBTORCH_USE_PYTORCH=1   # or LIBTORCH=/path/to/libtorch
cargo build --release
```

Download the models (about 1.5 GB for the shared models, plus 0.2 to 0.8 GB per version):

```bash
./scripts/download_models.sh models/GPT-SoVITS v2ProPlus v5turbo
```

### Text-to-Speech

`tts` speaks with a voice from a voice directory. A voice is a `<name>.wav` clip with its transcript in `<name>.txt`. Six ship in [`voices/`](voices/README.md): `claire`, `emma`, `ethan` and `james` (English), `yating` and `chiahao` (Taiwanese Mandarin).

```bash
./target/release/tts models/GPT-SoVITS "The quick brown fox jumps over the lazy dog." ethan
# Output: output.wav (48 kHz, v5turbo)

./target/release/tts models/GPT-SoVITS "今天天氣真不錯，我們一起去公園散步吧。" yating
# Taiwanese Mandarin, with Taiwan's readings

./target/release/tts --version v2ProPlus models/GPT-SoVITS "Hello from GPT-SoVITS." claire en
# Output: output.wav (32 kHz)
```

### Voice Cloning

```bash
./target/release/voice_clone models/GPT-SoVITS reference.wav \
  "Text to say in the cloned voice." en \
  "The exact words spoken in reference.wav."
# Output: output_voice_clone.wav
```

The transcript can also live in `reference.txt` next to the clip.

### API Server

```bash
./target/release/api_server models/GPT-SoVITS --port 8080
# Voices: chiahao [zh-TW], claire, emma, ethan, james, yating [zh-TW] (default: claire)

curl -X POST http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"Hello from GPT-SoVITS.","voice":"ethan","response_format":"mp3"}' \
  -o hello.mp3
```

Run from the repository (or a release archive), the server registers the six voices of `voices/`.

For streaming responses, start the server with `--version v2ProPlus`: it sends audio while a sentence is still being generated. See [Streaming](#streaming).

## Reference

### Models

| Version | Decoder | Output | Notes |
|---------|---------|--------|-------|
| `v2Pro` | VITS (flow + HiFi-GAN) | 32 kHz | Fastest |
| `v2ProPlus` | VITS, wider generator | 32 kHz | Streams within a sentence: the version to run for [streaming](#streaming) |
| `v4` | Flow matching, 32 steps | 48 kHz | |
| `v5dev` | Flow matching, 32 steps with guidance | 48 kHz | Slowest |
| `v5turbo` | Flow matching, 4 steps | 48 kHz | Distilled V5. Default of the tools: closest to the reference voice at 1.8 times the time of `v2ProPlus` |

Select one with `--version`. All of them share the text-to-semantic model (`s1v3.ckpt`), CNHuBERT, the Chinese RoBERTa and the text front end.

The model directory uses the layout of the upstream `pretrained_models` folder and of the [lj1995/GPT-SoVITS](https://huggingface.co/lj1995/GPT-SoVITS) repository:

```
models/GPT-SoVITS/
├── s1v3.ckpt                                   text-to-semantic
├── chinese-hubert-base/pytorch_model.bin       CNHuBERT
├── chinese-roberta-wwm-ext-large/pytorch_model.bin
├── GPT-SoVITS-G2PW/model.safetensors           Chinese polyphones (optional)
├── mini-bart-g2p/model.safetensors             English words outside the built-in dictionary
├── sv/pretrained_eres2netv2w24s4ep4.ckpt       speaker encoder (v2Pro, v2ProPlus)
├── v2Pro/s2Gv2Pro.pth, v2Pro/s2Gv2ProPlus.pth
├── gsv-v4-pretrained/s2Gv4.pth, vocoder.pth
└── gsv-v5-pretrained/s2Gv5dev.pth, s2Gv5turbo.pth, vocoder.pth
```

`scripts/download_models.sh [dir] [version ...]` fetches what the named versions need and skips files that are already there. g2pW comes from [XXXXRT/GPT-SoVITS-G2PW](https://huggingface.co/XXXXRT/GPT-SoVITS-G2PW) and the English model from [cisco-ai/mini-bart-g2p](https://huggingface.co/cisco-ai/mini-bart-g2p). Without g2pW the front end falls back to dictionary readings for polyphonic characters and logs a warning.

**Fine-tuned models.** `--t2s-weights voice.ckpt` and `--sovits-weights voice.pth` replace the pretrained files. The SoVITS version is read from the checkpoint, so `--version` must match it. LoRA fine-tunes (v4/V5 trained with the upstream LoRA option) must be merged into their base model first; unmerged ones are rejected.

**Not supported:** v1, v2 and v3 models, and Korean and Cantonese text.

Checkpoints are parsed by a reader that never executes pickle code, so loading an untrusted file cannot run anything. `cargo run --release --example test_weights -- <file>` prints what a checkpoint holds.

### Compute device

All three tools accept `--device` and report the selected device at startup. The default `auto` uses CUDA with a compatible libtorch build and NVIDIA driver, or Metal with the MLX build, and falls back to the CPU.

| Option | Backend | Device |
|--------|---------|--------|
| `--device cpu` | Both | Force CPU |
| `--device gpu` | Both | Require the first GPU for the current backend |
| `--device cuda` or `--device cuda:0` | libtorch | First visible CUDA device |
| `--device cuda:1` | libtorch | Second visible CUDA device |
| `--device metal` | MLX | Apple GPU |

MLX on the CPU is far slower than real time for the vocoders. It exists for testing; use `metal`.

### Inference precision

`--precision auto` (the default) is FP32 on every device. That is the precision every component is validated at. `fp16` and `bf16` can be requested but are not covered by the parity tests.

### `tts` — Text-to-Speech

```
tts [OPTIONS] <MODEL_PATH> [TEXT] [VOICE] [LANGUAGE]
```

| Option | Default | |
|--------|---------|---|
| `--version` | `v5turbo` | Model version |
| `--voices` | `voices` | Directory with `<voice>.wav` and `<voice>.txt` |
| `--voice-language` | the voice's `.lang` file, else `auto` | Language of the voice's transcript; `zh-TW` also makes the voice read Chinese with Taiwan's readings |
| `--speed` | `1.0` | Speaking rate (0.25 to 4) |
| `--seed` | random | Same seed, same audio, on either backend |
| `--sample-steps` | 32, or 4 for `v5turbo` | Flow-matching steps (v4/V5) |
| `--stream` | off | Write audio as it is generated and report the time to first audio |
| `-o, --output` | `output.wav` | |
| `--t2s-weights`, `--sovits-weights` | | Fine-tuned checkpoints |
| `--device`, `--precision` | `auto` | |

`LANGUAGE` is `auto`, `zh`, `en` or `ja`, or the name (`chinese`, `english`, `japanese`). A region does not change the language (`en-GB` is `en`), but `zh-TW` reads Chinese with [Taiwan's readings](#taiwan-readings-zh-tw) and `zh-CN` with the Mainland's. With `auto` the language is detected word by word, so mixed Chinese and English text works as is; `zh` and `en` only decide how numbers and symbols are read. `ja` needs a build with `--features enable_jp`.

The models have no language or accent input. The accent, like the timbre and the delivery, comes from the voice's reference clip; which reading a word gets (星期 as xīngqī or xīngqí) is decided by the text front end. See [Voices and accents](#voices-and-accents).

Long text is split at sentence ends and synthesized piece by piece.

### `voice_clone` — Voice Cloning

```
voice_clone [OPTIONS] <MODEL_PATH> <REF_AUDIO> [TEXT] [LANGUAGE] [REF_TEXT]
```

The reference must be a WAV of 3 to 10 seconds, as upstream requires, and its transcript must match what is said. Takes the options of `tts` except `--voices`, `--voice-language` and `--stream`, plus `--ref-language`. Output goes to `output_voice_clone.wav`.

### `api_server` — OpenAI-Compatible API

```
api_server [OPTIONS] <MODEL_PATH>
```

| Option | Default | |
|--------|---------|---|
| `--host` | `127.0.0.1` | |
| `--port` | `8080` | |
| `--voices` | `voices` | Voices to register at startup |
| `--default-voice` | the folder's `default` file, else the first voice | Voice used for OpenAI voice names (`alloy`, `nova`, ...) |
| `--version`, `--t2s-weights`, `--sovits-weights`, `--device`, `--precision` | | As for `tts` |

| Endpoint | |
|----------|---|
| `GET /health` | `{"status":"ok"}` |
| `GET /v1/models` | The loaded model |
| `GET /v1/voices` | Registered voices and the default |
| `POST /v1/audio/speech` | Synthesize |

The model stays loaded and requests are served one at a time.

### API Request: `POST /v1/audio/speech`

| Field | Default | |
|-------|---------|---|
| `input` | required | Text, up to 4096 characters |
| `voice` | default voice | A registered voice: the name of its clip, case ignored. Unregistered OpenAI names select the default voice; any other unknown name is an error |
| `response_format` | `wav` | `wav`, `pcm`, `mp3`, `flac`, `ogg` or `opus` |
| `speed` | `1.0` | 0.25 to 4.0 |
| `language` | `auto` | `auto`, `chinese`, `english`, `japanese`, or the code `zh`, `en`, `ja`. `zh-TW` reads Chinese with Taiwan's readings and `zh-CN` with the Mainland's; without a region the voice decides |
| `stream` | `false` | Server-sent events; requires `response_format: "pcm"`. Run the server with `--version v2ProPlus` for it: see [Streaming](#streaming) |
| `stream_frames` | | 1 to 64: with `stream`, send audio every N × 80 ms. `v2Pro` and `v2ProPlus` only |
| `max_pause_ms` | off | Shorten pauses longer than this |
| `audio_sample` | | Base64 WAV (3 to 10 s) to clone for this request |
| `audio_sample_text` | | Its transcript; required with `audio_sample` |
| `audio_sample_language` | `language` | |
| `top_k`, `top_p`, `temperature`, `repetition_penalty` | 15, 1.0, 1.0, 1.35 | Token sampling |
| `sample_steps` | per version | Flow-matching steps (v4/V5) |
| `seed` | random | |
| `model` | | Accepted and ignored |
| `instructions`, `expressive`, `emotions`, `emphasis`, `pace`, `prosody_reference` | | Rejected with status 400: GPT-SoVITS has no style prompt |

The request takes the fields of the [qwen3_tts_rs](https://github.com/second-state/qwen3_tts_rs) server, so one client can use both. Three things differ:

- **`language` is a hint to the text reader, not an input of the model.** It decides how digits and symbols are read (`2026` as 二零二六 or twenty twenty-six); Chinese and English words are recognized in any text. qwen3_tts_rs passes the language to its model and defaults to `english`; here the default is `auto`. qwen3_tts_rs ignores the region; here `zh-TW` and `zh-CN` choose the readings of Chinese words, and without a region the voice's own setting applies.
- **Voices are reference clips**, not speakers built into the model. `GET /v1/voices` lists them.
- **Style controls are rejected**, as qwen3_tts_rs rejects them for a cloned voice. The delivery comes from the reference clip. `max_pause_ms` and `speed` work.

`pcm` is 16-bit little-endian mono at the model's rate (32 or 48 kHz). MP3 is resampled to 44.1 kHz and Opus to 48 kHz.

Cloning a voice in one request:

```bash
# Encode reference audio as base64
python3 -c "
import base64, json
json.dump({
  'input': '这是通过接口进行的声音克隆测试。',
  'audio_sample': base64.b64encode(open('reference.wav','rb').read()).decode(),
  'audio_sample_text': 'reference.wav 里说的话。',
}, open('request.json','w'))"
curl -X POST http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" -d @request.json -o cloned.wav
```

Errors come back in OpenAI's error format with status 400 for bad requests.

### Streaming

**For streaming responses, run the server with `--version v2ProPlus`.** That version sends audio while a sentence is still being generated, so the first audio arrives in under a second. The default, `v5turbo`, sends nothing until a whole piece of text is finished.

```bash
./scripts/download_models.sh models/GPT-SoVITS v2ProPlus
./target/release/api_server models/GPT-SoVITS --version v2ProPlus --port 8080

curl -N -X POST http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"Hello, this is a streaming test. The first audio should arrive quickly.","voice":"claire","response_format":"pcm","stream":true}'
```

A request with `"stream": true` and `"response_format": "pcm"` gets a `text/event-stream` response, in the format the [qwen3_tts_rs](https://github.com/second-state/qwen3_tts_rs) and [kitten_tts_rs](https://github.com/second-state/kitten_tts_rs) servers use:

```
data: {"type":"speech.audio.delta","delta":"<base64 PCM>"}
data: {"type":"speech.audio.delta","delta":"<base64 PCM>"}
data: {"type":"speech.audio.done"}
```

- **Audio format:** each `delta` is 16-bit little-endian mono PCM, base64-encoded. The rate is the model's: **32 kHz for `v2Pro` and `v2ProPlus`**, 48 kHz for `v4`, `v5dev` and `v5turbo`. The stream does not state the rate, so set it in the client.
- **Piece size:** `v2ProPlus` sends 0.8 s of audio first and then 1.6 s at a time. `stream_frames` N changes that to N × 80 ms.
- **Errors:** a bad request (unknown voice, a format other than `pcm`) is refused with status 400 before the stream starts. If synthesis fails later, an event `{"type":"error","error":"<message>"}` comes before `speech.audio.done`.

How the versions differ, for the same four short sentences (28 words, 11.5 s of audio) with libtorch on the CPU of an Apple M4 Pro:

| Version | First audio after | Events |
|---------|-------------------|--------|
| `v2ProPlus` | 0.8 s | 8 pieces, about one per second |
| `v5turbo` | 7.2 s | 1 piece of 11.2 s |

With MLX on the same machine's GPU, `v2ProPlus` sends the first audio 0.3 to 0.4 s after the request, for each of the six default voices.

- **`v2Pro`, `v2ProPlus`:** audio starts after the first 20 semantic tokens (0.8 s of speech) and continues in pieces. The SoVITS encoders attend over the whole sentence, so the pieces are decoded from the tokens received so far and joined with a short crossfade. The last piece is identical to non-streamed output for the same seed; earlier ones differ slightly from it.
- **`v4`, `v5dev`, `v5turbo`:** the text is grouped into pieces of up to 50 words (50 characters for Chinese), and each piece is sent when it is finished. Streaming still works, but it only helps on long texts.

A deployment runs `v2ProPlus` when it is created with `deploy/create.sh <folder> models/GPT-SoVITS --version v2ProPlus`. With `--version v2ProPlus,v5turbo` it holds both, and `VERSION` in its `server.env` switches between them.

### Voices and accents

A voice is a clip of 3 to 10 seconds with its transcript: `<name>.wav` and `<name>.txt` in the `--voices` directory. There are no built-in speakers and no voice ids of the model's own. An optional `<name>.lang` holds the voice's language tag, and a file called `default` names the voice that answers to OpenAI's voice names.

The repository's `voices/` folder holds six default voices, four English ones made from an open corpus (VCTK, CC BY 4.0) and two Taiwanese Mandarin ones recorded from ElevenLabs voices; [`voices/README.md`](voices/README.md) names the recordings and the terms they come under:

| Voice | | |
|-------|---|---|
| `claire` (default), `emma` | female | English |
| `ethan`, `james` | male | English |
| `yating` | female | Mandarin with a Taiwanese accent, tagged `zh-TW` |
| `chiahao` | male | Mandarin with a Taiwanese accent, tagged `zh-TW` |

To add a voice, put its clip and transcript in the folder and restart the server. `scripts/make_voice_clip.py` cuts the silence from a recording and sets its level. `reference_audio/` holds three more clips, which the tests and the `voice_clone` examples use.

Taiwanese Mandarin has two parts, and they are set in two places:

- **The accent** (how the sounds are made, the rhythm, the melody) comes from the reference clip. Use a clip of a Taiwanese speaker. How far the accent carries over depends on the clip, so try several and compare.
- **The readings** (which syllable and tone a word gets) come from the text front end. Put `zh-TW` in the voice's `.lang` file and every request with that voice uses Taiwan's readings, whatever language code the client sends. Or send `"language": "zh-TW"` with a request.

Traditional and Simplified text are both read. Taiwanese Hokkien (台語) is not supported by these models.

#### Taiwan readings (`zh-TW`)

| | Mainland (`zh`, `zh-CN`) | Taiwan (`zh-TW`) |
|---|---|---|
| 星期, 危機, 研究, 企業 | xīngqī, wēijī, yánjiū, qǐyè | xīngqí, wéijī, yánjiù, qìyè |
| 垃圾, 法國, 頭髮, 攜帶 | lājī, Fǎguó, tóufa, xiédài | lèsè, Fàguó, tóufǎ, xīdài |
| 我和你 | wǒ hé nǐ | wǒ hàn nǐ |

The rules are in `resource/taiwan_readings.txt`, a text table of about 100 characters and 130 words compiled into the binary: characters whose reading differs (期, 質, 識, 髮, 擊, 微, 息 and so on), words with a reading of their own, and 和 as "and". They apply after the dictionary and g2pW have chosen a reading, to Chinese text only. Syllables the Mainland standard reads in the neutral tone get their full tone back, except particles and suffixes (的, 了, 們, 子).

How the table was made: the front end read the 37,821 words of Taiwan's Ministry of Education dictionary (《國語辭典簡編本》) that have a single reading, and its output was compared with the dictionary's. With Mainland readings 1.95% of syllables differ from the dictionary; with `zh-TW` 0.80% do, and no syllable moves away from it. The table holds the differences that are regular and that Taiwanese speakers use in everyday speech. It leaves out readings the dictionary gives but most speakers do not use (包括 as bāoguā), and lists a few that are common in speech but not the dictionary's (亞 as yǎ) commented out. What remains of the 0.80% is mostly polyphones g2pW gets wrong in either mode and neutral tones.

What it does to the speech, measured on 8 sentences full of such words in 23 Taiwanese voices (v5turbo, same seed): Whisper still writes the right words (character error rate 1.7% with Mainland readings, 2.3% with Taiwan's, the new errors being homophones of the Taiwan reading such as 圍棋 for 為期), and an accent classifier scores both the same (P(Taiwan) 0.46). So the mode changes which reading is spoken; how Taiwanese the voice sounds still comes from the reference clip.

To change a reading without rebuilding, put your own `taiwan_readings.txt` in the directory `GPT_SOVITS_DICT_PATH` names. Its lines are read before the built-in ones and win over them. To see what a text becomes:

```bash
cargo run --release --example phonemes -- models/GPT-SoVITS --language zh-TW "星期天我和朋友去買東西。"
# xing1 qi2 tian1 wo3 han4 peng2 you3 qv4 mai3 dong1 xi1 .
```

The CLI tools take the same tags: `tts ... <voice> zh-TW`, `voice_clone ... zh-TW`. From Rust, `GenerationParams::default().readings(Readings::Taiwan)`.

`scripts/make_reference_voices.sh` records a reference clip for each voice of another OpenAI-compatible TTS service, under that service's voice names. Use it only with a service whose terms allow its output to be used this way, such as a server of your own.

## Deployment (macOS, Apple Silicon)

`deploy/create.sh` builds the MLX backend and assembles a folder that holds everything the server needs: the binaries, the Metal library, the model files of the chosen versions, the voices, and `start.sh`, `status.sh` and `stop.sh`.

```bash
deploy/create.sh ~/gpt-sovits-server models/GPT-SoVITS --port 8003
~/gpt-sovits-server/start.sh     # background; returns when the API answers
~/gpt-sovits-server/status.sh    # running? healthy? memory?
~/gpt-sovits-server/stop.sh
```

| Option | Default | |
|--------|---------|---|
| `--port` | `8080` | |
| `--version V[,V...]` | `v5turbo` | Versions whose files to copy; the server runs the first |
| `--precision` | `auto` | |
| `--voices DIR` | `voices` | `<voice>.wav` and `<voice>.txt` pairs to install, with their `.lang` files |
| `--default-voice` | `voices/default` (`claire`) | The voice for OpenAI voice names |
| `--link-model` | | Symlink the model directory instead of copying |
| `--no-build` | | Use the binaries in `target/release` |

The folder's `server.env` holds `HOST`, `PORT`, `VERSION`, `PRECISION`, `MODEL`, `VOICES` and `DEFAULT_VOICE`; a value in the environment wins for one start (`PORT=9000 ./start.sh`). Running `create.sh` again on the same folder updates the binaries and scripts and keeps the settings, logs and voices. The folder's own `README.md` describes it in full.

## Build from Source

### macOS (MLX backend)

Requires an Apple Silicon Mac, Xcode, and CMake.

```bash
brew install cmake
git clone https://github.com/second-state/gpt_sovits_rs.git
cd gpt_sovits_rs
git submodule update --init --recursive
cargo build --release --no-default-features --features mlx
```

The binaries load `mlx.metallib` from their own directory; the build puts it next to them. Set `MLX_C_PREBUILT=<dir>` to link an existing MLX build (`<dir>/lib/libmlxc.a`, `libmlx.a`) instead of compiling it.

### Linux (libtorch backend)

**1. Download libtorch** from [libtorch-releases](https://github.com/second-state/libtorch-releases/releases/tag/v2.7.1):

```bash
# Linux x86_64 (CPU)
curl -LO https://github.com/second-state/libtorch-releases/releases/download/v2.7.1/libtorch-cxx11-abi-x86_64-2.7.1.tar.gz
tar xzf libtorch-cxx11-abi-x86_64-2.7.1.tar.gz

# Linux x86_64 (CUDA 12.6)
curl -LO https://github.com/second-state/libtorch-releases/releases/download/v2.7.1/libtorch-cxx11-abi-x86_64-cuda12.6-2.7.1.tar.gz
tar xzf libtorch-cxx11-abi-x86_64-cuda12.6-2.7.1.tar.gz

# Linux ARM64 (CPU)
curl -LO https://github.com/second-state/libtorch-releases/releases/download/v2.7.1/libtorch-cxx11-abi-aarch64-2.7.1.tar.gz
tar xzf libtorch-cxx11-abi-aarch64-2.7.1.tar.gz
```

**2. Set environment and build:**

```bash
export LIBTORCH=$(pwd)/libtorch
export LIBTORCH_BYPASS_VERSION_CHECK=1
export LD_LIBRARY_PATH="$LIBTORCH/lib:${LD_LIBRARY_PATH:-}"

git clone https://github.com/second-state/gpt_sovits_rs.git
cd gpt_sovits_rs
cargo build --release
```

Alternatively, use a pip-installed PyTorch instead of downloading libtorch:

```bash
pip install torch
export LIBTORCH_USE_PYTORCH=1
export LIBTORCH_BYPASS_VERSION_CHECK=1
export LD_LIBRARY_PATH=$(python3 -c "import torch; print(torch.__path__[0])")/lib:$LD_LIBRARY_PATH
```

(On macOS the variable is `DYLD_LIBRARY_PATH`.)

### Japanese

```bash
cargo build --release --features enable_jp
```

adds Japanese text support through `jpreprocess` and its bundled dictionary.

### Rust library usage

```toml
[dependencies]
gpt_sovits_rs = "0.8"
# Or for the MLX backend:
# gpt_sovits_rs = { version = "0.8", default-features = false, features = ["mlx"] }
```

```rust
use gpt_sovits_rs::{AudioInput, GenerationParams, GptSovitsModel, Language, ModelVersion};

fn main() -> gpt_sovits_rs::Result<()> {
    let model = GptSovitsModel::from_pretrained("models/GPT-SoVITS", ModelVersion::V5Turbo)?;

    // Prepare the voice once, reuse it for any number of sentences.
    let voice = model.create_voice_clone_prompt(
        AudioInput::from("reference.wav"),
        "The exact words spoken in the reference clip.",
        Language::English,
    )?;

    let output = model.generate_voice_clone_with_prompt(
        "Any text, 中文也可以。",
        Language::Auto,
        &voice,
        Some(GenerationParams::new().seed(42)),
    )?;
    gpt_sovits_rs::audio::write_wav_file("output.wav", &output.waveforms[0], output.sample_rate)?;
    Ok(())
}
```

`stream_voice_clone_with_prompt` delivers audio to a callback as it is generated. `ModelFiles` selects fine-tuned checkpoints, and `from_pretrained_with_device` the device and precision.

## Correctness

Each module is compared with the upstream PyTorch implementation on the same inputs. `scripts/make_golden*.py` run the reference code and store its tensors; the `tests/parity*.rs` suites load them. Largest absolute differences at FP32 (reference magnitude in the last column):

| Module | libtorch CPU | MLX CPU | MLX Metal | Magnitude |
|--------|-------------|---------|-----------|-----------|
| Text-to-semantic logits (relative, 95 steps) | 7.7e-7 | 8.6e-7 | 1.0e-6 | |
| CNHuBERT features | 4.3e-5 | 1.1e-4 | 3.0e-5 | 4.75 |
| Speaker embedding (ERes2NetV2) | ~8e-6 | ~8e-6 | ~8e-6 | 10.8 |
| Chinese BERT features | 9.5e-6 | 1.5e-5 | 3.6e-5 | 23.5 |
| g2pW probabilities (vs upstream ONNX) | 3.7e-4 | 3.7e-4 | 3.7e-4 | 1 |
| v2Pro / v2ProPlus waveform | ~2.7e-5 | ~2.7e-5 | ~2.7e-5 | 0.37 |
| v4 / V5 DiT velocity | 1.8e-5 | 1.6e-5 | 3.0e-5 | 3 to 5 |
| v4 / V5 mel, full sampling | 3.4e-6 | 5.7e-6 | 3.7e-6 | ~1 |

Semantic tokens extracted from a reference clip, g2pW's chosen readings (81 polyphones) and the English model's phonemes (22 words) are identical to upstream's. Host-side DSP (resampling, spectrogram, mel, Kaldi fbank) is checked against torchaudio and librosa.

Because noise and sampling are generated on the host from one seeded generator, the same seed gives the same speech on both backends: for the same sentence and seed, libtorch and MLX output differed by at most 3 steps of 16-bit PCM in the measured cases.

```bash
python scripts/make_golden.py --upstream /path/to/GPT-SoVITS --models models/GPT-SoVITS --out models/golden
cargo test --release                                             # libtorch
GPT_SOVITS_DEVICE=metal cargo test --release --no-default-features --features mlx
```

The parity tests skip with a note when `models/GPT-SoVITS` or `models/golden` is missing. See `CLAUDE.md` for the full procedure.

### Known differences from upstream

These are in the text front end, which predates this rewrite and was kept:

- Mandarin tone sandhi is not applied after g2pW (不, 一, third-tone pairs, neutral tones). In a 10-sentence comparison, 12 of 274 phonemes differed from upstream in tone.
- g2pW sees the whole sentence where upstream splits into clauses and applies a correction dictionary; a few polyphones (会 in 一会儿, 和) can come out differently.
- English text carries a space symbol between words and maps `?` to `.`, which upstream does not.
- English words are looked up in CMUdict before the neural model reads them, as upstream does. Upstream also chooses between the two readings of about 370 words such as "use" and "record" from their part of speech, and reads capitalized words from a dictionary of names; here such a word always gets one reading (the dictionary's first, or the usual one for a few common words such as "lead", "live" and "read"), and names outside CMUdict go to the neural model.

The neural networks themselves match upstream to the precision in the table.

## Benchmark inference

```bash
cargo run --release --example benchmark -- models/GPT-SoVITS --version v5turbo --runs 3
```

reports load time, voice preparation, and per-stage time (text front end, token generation, decoding). With `--memory` it also prints the memory the process holds after each stage and the highest it has been.

Apple M4 Pro, FP32, one 6.8 s Chinese sentence (170 semantic tokens), best of 3 runs. RTF is synthesis time over audio duration; lower is faster.

| Version | libtorch CPU | MLX Metal |
|---------|--------------|-----------|
| `v2Pro` | RTF 0.22 | RTF 0.08 |
| `v2ProPlus` | RTF 0.24 | RTF 0.10 |
| `v5turbo` | RTF 0.52 | RTF 0.21 |
| `v4` | RTF 2.35 | RTF 1.00 |
| `v5dev` | RTF 4.06 | RTF 1.86 |

Token generation runs at about 160 tokens/s on the libtorch CPU and 455 tokens/s on Metal (25 tokens are one second of speech). Loading takes about 1 second on Metal and 1.5 on the libtorch CPU, and preparing a voice 0.1 to 0.4 seconds. On Metal the process holds 1.8 GB (`v2ProPlus`) to 2.3 GB (`v5turbo`) once loaded and at most 2.5 to 2.9 GB while it works. With `--stream`, `v2ProPlus` produced its first audio after 0.3 to 0.5 seconds.

## Architecture

```
Reference clip ─► CNHuBERT ─► quantizer ─► prompt tokens
              └─► spectrogram ─► style encoder (+ speaker embedding for v2Pro) ─► style vector

Text ─► front end (g2p, g2pW, BERT) ─► phonemes + BERT features
     ─► text-to-semantic transformer (autoregressive, KV cache) ─► semantic tokens

v2Pro:  tokens + phonemes + style ─► text encoder ─► flow ─► HiFi-GAN ─► 32 kHz
v4/V5:  tokens + phonemes + style ─► text encoder ─► DiT flow matching ─► vocoder ─► 48 kHz
```

All model code is written once against a unified `Tensor` type (`src/tensor.rs`) that dispatches to libtorch or MLX at compile time. Signal processing and random numbers run on the host so both backends see the same inputs. `CLAUDE.md` describes every source file.

## License

MIT. The GPT-SoVITS models are released under the MIT license by their authors; g2pW and mini-bart-g2p carry their own licenses (see their repositories).

The English pronouncing dictionary compiled into the binaries (`resource/cmudict.txt`) is derived from [CMUdict](http://www.speech.cs.cmu.edu/cgi-bin/cmudict), which has its own license:

```
Copyright (C) 1993-2015 Carnegie Mellon University. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.
   The contents of this file are deemed to be source code.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in
   the documentation and/or other materials provided with the
   distribution.

This work was supported in part by funding from the Defense Advanced
Research Projects Agency, the Office of Naval Research and the National
Science Foundation of the United States of America, and by member
companies of the Carnegie Mellon Sphinx Speech Consortium. We acknowledge
the contributions of many volunteers to the expansion and improvement of
this dictionary.

THIS SOFTWARE IS PROVIDED BY CARNEGIE MELLON UNIVERSITY ``AS IS'' AND
ANY EXPRESSED OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL CARNEGIE MELLON UNIVERSITY
NOR ITS EMPLOYEES BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Credits

- [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) by RVC-Boss and contributors
- [MLX](https://github.com/ml-explore/mlx) and [mlx-c](https://github.com/ml-explore/mlx-c) by Apple
- [tch-rs](https://github.com/LaurentMazare/tch-rs)
- [qwen3_tts_rs](https://github.com/second-state/qwen3_tts_rs), whose structure this crate follows
