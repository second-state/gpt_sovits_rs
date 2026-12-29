# GPT-SoVITS server: self-contained MLX deployment

OpenAI-compatible text-to-speech server for GPT-SoVITS `@VERSION@`, running on
Apple Silicon (Metal GPU via MLX). Everything it needs is in this folder.

Made by `deploy/create.sh` of [gpt_sovits_rs](https://github.com/second-state/gpt_sovits_rs)
at commit `@COMMIT@`.

## Contents

| Path | What it is |
|------|------------|
| `bin/api_server` | The API server (MLX build) |
| `bin/tts` | Command-line speech generator |
| `bin/voice_clone` | Command-line voice cloning tool |
| `bin/mlx.metallib` | MLX Metal shader library. Must stay in the same folder as the binaries |
| `models/@MODEL@/` | The checkpoints of: @VERSIONS@, with the text models they share |
| `voices/` | The voices: `<voice>.wav` (a 3 to 10 second clip) and `<voice>.txt` (what it says) |
| `start.sh`, `stop.sh`, `status.sh` | Run the server in the background |
| `settings.sh` | Read by the scripts; not run directly |
| `server.env` | Port, version, precision, model and voices the scripts use |
| `logs/api_server.log` | Server output (appended on each start) |
| `run/api_server.pid` | Process id of the running server |

The binaries link only against macOS system frameworks. The folder can be
moved or copied to another Apple Silicon Mac as a whole.

## Start, stop, check

```bash
./start.sh     # starts in the background, waits until the API answers
./status.sh    # is it running and healthy, and how much memory does it hold?
./stop.sh      # stop it
```

`start.sh` returns once the server is ready (a few seconds: it loads the
models and prepares every voice) and the server keeps running after you close
the terminal. It does not start again after a reboot; run `./start.sh` again.

- Base URL: `http://localhost:@PORT@/v1`
- API key: none. The server ignores the `Authorization` header, so an empty key works.
- Listens on `127.0.0.1` only. `HOST=0.0.0.0 ./start.sh` exposes it to the network,
  and since there is no authentication anyone who can reach the port can use it.

### Settings

`server.env` holds the defaults:

```
HOST=127.0.0.1
PORT=@PORT@
VERSION=@VERSION@
PRECISION=@PRECISION@
MODEL=models/@MODEL@
VOICES=voices
DEFAULT_VOICE=@VOICE@
```

Edit the file to change them for good, or override one for a single start:

```bash
PORT=9000 ./start.sh
VERSION=v5turbo ./start.sh    # needs that version's files in models/
```

`status.sh` takes the same overrides, so `PORT=9000 ./status.sh` checks a
server started that way.

The equivalent manual command, if you prefer not to use the script:

```bash
NO_COLOR=1 nohup ./bin/api_server models/@MODEL@ --host 127.0.0.1 --port @PORT@ \
  --version @VERSION@ --precision @PRECISION@ --voices voices --default-voice @VOICE@ \
  >> logs/api_server.log 2>&1 &
```

## Voices

GPT-SoVITS has no built-in voices. A voice is a short clip of someone speaking
and its transcript; the server speaks any text in that voice, and takes the
accent and the delivery from the clip too. There is no style setting.

For Taiwanese Mandarin, use a clip of a Taiwanese speaker and put `zh-TW` in
`voices/<name>.lang`. The clip gives the accent; the tag makes the server read
Chinese words the Taiwanese way with that voice (星期 as xīngqí, 垃圾 as lèsè,
和 as hàn), whatever language code a request carries. A voice without a
`.lang` file uses the Mainland readings.

This folder's voices: @VOICE_LIST@. If they are the repository's default
voices, `voices/README.md` says which open recordings they were made from and
under which licenses.

- `voice` in a request is the file name without `.wav`. Case does not matter.
- OpenAI's voice names (`alloy`, `echo`, `nova`, ...) get `DEFAULT_VOICE`.
- To add a voice, put `<name>.wav` (3 to 10 seconds, one speaker, no music)
  and `<name>.txt` (exactly what the clip says) in `voices/` and restart.
  `GET /v1/voices` lists what was loaded; a clip that could not be used is
  named in the log.
- A request can also bring its own clip: `audio_sample` (base64 WAV) with
  `audio_sample_text`.

## Versions

| `VERSION` | Output | Notes |
|-----------|--------|-------|
| `v2ProPlus` | 32 kHz | Fastest. Streams audio while a sentence is still being generated |
| `v2Pro` | 32 kHz | A smaller `v2ProPlus` |
| `v5turbo` | 48 kHz | Closer to the reference voice. About twice the compute of `v2ProPlus` |
| `v5dev` | 48 kHz | `v5turbo` before distillation: 32 steps instead of 4, about 8 times slower |
| `v4` | 48 kHz | The previous flow-matching release |

Only the versions listed under Contents are in `models/`. To add one, run
`deploy/create.sh` again with `--version`.

`PRECISION` is `auto` (FP32) unless you have a reason: FP32 is what the
engine is validated at.

Measured on an M4 Pro with the server of this folder, over 192 requests of
Chinese sentences (4 to 8 seconds of speech each). Time is per second of audio
produced. Memory is the whole server process: between requests, and the
highest at any moment including startup.

| `VERSION` | Time per second of audio | Memory at rest | Peak memory |
|-----------|--------------------------|----------------|-------------|
| `v2ProPlus` | 0.10 s | 1.9 GB | 2.6 GB |
| `v5turbo` | 0.21 s | 2.4 to 2.5 GB | 3.1 GB |

Memory stayed level over those requests.

In checks on 160 Chinese and 160 English test cases per version (Seed-TTS
test set, scored by a speaker-verification model and a speech recognizer),
`v5turbo` was closer to the reference voice than `v2ProPlus` (similarity 0.79
against 0.69 in Chinese, 0.67 against 0.46 in English; real recordings of the
same speakers score 0.76 and 0.74) and no less intelligible.

## Using the API

```bash
# List models and voices
curl http://localhost:@PORT@/v1/models
curl http://localhost:@PORT@/v1/voices

# Speech to a WAV file
curl http://localhost:@PORT@/v1/audio/speech \
  -H "Authorization: Bearer " -H "Content-Type: application/json" \
  -d '{"model":"gpt-sovits","input":"Hello from GPT-SoVITS.","voice":"@VOICE@"}' \
  -o hello.wav

# Chinese, as MP3
curl http://localhost:@PORT@/v1/audio/speech \
  -H "Authorization: Bearer " -H "Content-Type: application/json" \
  -d '{"input":"你好，歡迎使用語音合成服務。","voice":"@VOICE@","language":"zh-TW","response_format":"mp3"}' \
  -o nihao.mp3
```

With the OpenAI Python client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:@PORT@/v1", api_key="")
client.audio.speech.create(
    model="gpt-sovits", voice="@VOICE@", input="Hello from GPT-SoVITS."
).write_to_file("hello.wav")
```

### Request fields

The fields are those of the qwen3_tts_rs server, so one client works with both.

| Field | Values |
|-------|--------|
| `input` | Text, up to 4096 characters. Long text is split at sentence boundaries |
| `voice` | A voice of this folder (see Voices), or an OpenAI name for the default voice |
| `language` | `auto` (default), `chinese`, `english`; or the code: `zh`, `en`. It tells the text reader how to read digits and symbols: Chinese and English words are recognized in any text, and the accent comes from the voice. `zh-TW` reads Chinese words with Taiwan's readings and `zh-CN` with the Mainland's; without a region the voice's `.lang` file decides |
| `response_format` | `wav` (default), `mp3`, `flac`, `opus`, `ogg`, `pcm` |
| `speed` | 0.25 to 4.0 (default 1.0) |
| `stream` | `true` for server-sent events; requires `response_format: "pcm"`. Use `VERSION=v2ProPlus` for streaming: it sends the first audio in under a second, while the other versions send whole pieces of up to 50 words |
| `stream_frames` | 1 to 64; with `stream`, sends audio every N × 80 ms. `v2Pro` and `v2ProPlus` only: the other versions stream sentence by sentence |
| `max_pause_ms` | Shortens pauses longer than this |
| `audio_sample`, `audio_sample_text` | Voice cloning: a base64 WAV (3 to 10 seconds) and its transcript (both required) |
| `seed`, `top_k`, `top_p`, `temperature`, `repetition_penalty`, `sample_steps` | Sampling controls. The same `seed` gives the same audio |
| `instructions`, `expressive`, `emotions`, `emphasis`, `pace`, `prosody_reference` | Rejected with HTTP 400: GPT-SoVITS has no style prompt. Choose a reference clip with the delivery you want |

Other endpoints: `GET /health`, `GET /v1/models`, `GET /v1/voices`. The
project README documents every field.

## Errors and logging

- An unknown `voice` or `language` returns HTTP 400, and the message lists the
  valid names. So does a voice cloning request whose `audio_sample` cannot be used.
- A failure inside the model returns HTTP 500 with the reason. The server keeps
  running and answers the next request.
- The same request gives slightly different audio each time, because speech
  tokens are sampled. Send a `seed` to make it repeatable.
- `logs/api_server.log` gets one line when a request arrives and one when it
  completes. `RUST_LOG=debug ./start.sh` adds per-step detail.

## Known limitations

- Requests are handled one at a time. A second request waits for the first.
- Taiwan readings cover about 100 characters and 130 words. A word that is
  still read the Mainland way can be added: put a `taiwan_readings.txt` in a
  folder, name the folder in `GPT_SOVITS_DICT_PATH` before `./start.sh`, and
  see the repository's `resource/taiwan_readings.txt` for the format.
- The accent of a Taiwanese voice carries over in part. It is weaker than the
  reference clip's.
- Chinese, English and mixed text. Other languages are not supported by this
  build, and Taiwanese Hokkien is not supported by these models.
- Keep the whole JSON request under 2 MiB.
- The log file is never rotated. Delete `logs/api_server.log` while the server
  is stopped if it gets large.

## Command-line use

```bash
./bin/tts models/@MODEL@ "你好，世界。" @VOICE@ zh --version @VERSION@ --voices voices --output hello.wav
```

## Licenses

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

## Updating

Run `deploy/create.sh` from the repository again with this folder as the
destination, with the server stopped. It replaces the binaries, scripts and
this file, and keeps `server.env`, the logs, the voices and the model.
