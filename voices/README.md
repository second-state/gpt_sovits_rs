# Default voices

GPT-SoVITS has no built-in speakers: a voice is a short clip of someone speaking, and the model speaks any text in that voice. These six are what `tts`, `api_server` and `deploy/create.sh` use when no other voice folder is named.

| Voice | | Language | Source recording |
|-------|---|----------|------------------|
| `claire` | female | English (American) | VCTK `p300_008_mic1` |
| `emma` | female | English (American) | VCTK `p318_008_mic1` |
| `ethan` | male | English (American) | VCTK `p360_008_mic1` |
| `james` | male | English (American) | VCTK `p345_008_mic1` |
| `yating` | female | Mandarin, Taiwanese accent | Common Voice `common_voice_zh-TW_17446087`, `_17445971` |
| `chiahao` | male | Mandarin, Taiwanese accent | Common Voice `common_voice_zh-TW_17385292`, `_17406634` |

Each voice is three files:

- `<name>.wav`: the clip, 7 to 9 seconds, mono, 48 kHz.
- `<name>.txt`: exactly what the clip says.
- `<name>.lang` (the two Taiwanese voices): `zh-TW`, which makes every request with that voice read Chinese with Taiwan's readings (星期 as xīngqí, 垃圾 as lèsè). See "Voices and accents" in the main README.

`default` names the voice that answers to OpenAI's voice names (`alloy`, `nova`, ...).

All six speak any language the models read. A voice keeps its accent, so `claire` reading Chinese sounds like an American speaking Chinese.

## Where the clips come from

The names are invented. They are not the speakers' names, and the speakers are anonymous in both corpora. Do not try to identify them, and do not use the voices to pass as a real person.

**English: CSTR VCTK Corpus, version 0.92.** Junichi Yamagishi, Christophe Veaux and Kirsten MacDonald, Centre for Speech Technology Research, University of Edinburgh, 2019. <https://doi.org/10.7488/ds/2645>. Licensed under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). Each clip is sentence 008 of one speaker ("These take the shape of a long round arch ..."), from microphone 1.

**Taiwanese Mandarin: Mozilla Common Voice, zh-TW, corpus 25.0.** <https://commonvoice.mozilla.org>. Dedicated to the public domain under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Each clip joins two validated recordings of one speaker.

Changes made to the recordings: the silence at both ends was cut, the two recordings of a Common Voice voice were joined with a 0.3 second pause, the level was raised so the peak is at -1 dBFS, and the Common Voice MP3s were written as WAV. `scripts/make_voice_clip.py` does this.

The clips keep these licenses. The rest of the repository is under its own license.

## How they were chosen

Candidates were limited to adult speakers with clean recordings that carry sound above 8 kHz (the V5 models write 48 kHz audio and copy the bandwidth of the clip). Each candidate spoke the same test sentences with `v5turbo`, and the results were scored by machine: Whisper's error rate against the text, a speaker-similarity model, two quality predictors, and for the Taiwanese voices an accent classifier.

| Voice | Word or character errors | Speaker similarity | P(Taiwan) |
|-------|--------------------------|--------------------|-----------|
| `claire` | 0 of 102 words | 0.77 | |
| `emma` | 2 of 102 | 0.80 | |
| `ethan` | 0 of 102 | 0.79 | |
| `james` | 0 of 102 | 0.78 | |
| `yating` | 2 of 157 characters | 0.72 | 0.71 |
| `chiahao` | 3 of 157 | 0.74 | 0.59 |

P(Taiwan) is the classifier's mean over eight sentences; 23 Taiwanese voices tried earlier averaged 0.46. These are machine scores on a few sentences, so listen before you rely on a voice.

## Adding a voice

Put `<name>.wav` (3 to 10 seconds, one speaker, no music or noise) and `<name>.txt` in this folder or in any folder you pass with `--voices`. Add `<name>.lang` with `zh-TW` for a Taiwanese speaker. Use a recording you have the right to use: your own voice, or one whose license allows it.
