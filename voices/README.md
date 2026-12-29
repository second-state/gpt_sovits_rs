# Default voices

GPT-SoVITS has no built-in speakers: a voice is a short clip of someone speaking, and the model speaks any text in that voice. These six are what `tts`, `api_server` and `deploy/create.sh` use when no other voice folder is named.

| Voice | | Language | Source recording |
|-------|---|----------|------------------|
| `claire` | female | English (American) | VCTK `p300_008_mic1` |
| `emma` | female | English (American) | VCTK `p318_008_mic1` |
| `ethan` | male | English (American) | VCTK `p360_008_mic1` |
| `james` | male | English (American) | VCTK `p345_008_mic1` |
| `yating` | female | Mandarin, Taiwanese accent | ElevenLabs `eleven_v3`, voice `VwnQHodRyUyS7HFKSDK7` |
| `chiahao` | male | Mandarin, Taiwanese accent | ElevenLabs `eleven_v3`, voice `Jbb2XME69aMsPUvhLJX3` |

Each voice is three files:

- `<name>.wav`: the clip, 6 to 9 seconds, mono (48 kHz for the English voices, 44.1 kHz for the Taiwanese ones).
- `<name>.txt`: exactly what the clip says.
- `<name>.lang` (the two Taiwanese voices): `zh-TW`, which makes every request with that voice read Chinese with Taiwan's readings (星期 as xīngqí, 垃圾 as lèsè). See "Voices and accents" in the main README.

`default` names the voice that answers to OpenAI's voice names (`alloy`, `nova`, ...).

All six speak any language the models read. A voice keeps its accent, so `claire` reading Chinese sounds like an American speaking Chinese.

## Where the clips come from

The names are invented. The four English clips are recordings of anonymous speakers, and the names are not theirs: do not try to identify them. The two Taiwanese clips are synthetic speech. Do not use any of the voices to pass as a real person.

**English: CSTR VCTK Corpus, version 0.92.** Junichi Yamagishi, Christophe Veaux and Kirsten MacDonald, Centre for Speech Technology Research, University of Edinburgh, 2019. <https://doi.org/10.7488/ds/2645>. Licensed under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). Each clip is sentence 008 of one speaker ("These take the shape of a long round arch ..."), from microphone 1.

**Taiwanese Mandarin: ElevenLabs.** Each clip is one sentence spoken by the `eleven_v3` model with a Taiwanese Mandarin voice of ElevenLabs' voice library (the voice ids are in the table), saved as it came, without editing. These two clips are not under an open license: ElevenLabs' terms govern what may be done with them, so read those terms before you redistribute the clips or build on them. `scripts/make_reference_voices.sh` records such clips.

Changes made to the VCTK recordings: the silence at both ends was cut and the level was raised so the peak is at -1 dBFS. `scripts/make_voice_clip.py` does this.

The clips keep these terms. The rest of the repository is under its own license.

## How they were chosen

The English candidates were limited to adult speakers with clean recordings that carry sound above 8 kHz (the V5 models write 48 kHz audio and copy the bandwidth of the clip). Each candidate spoke the same test sentences with `v5turbo`, and the results were scored by machine: Whisper's error rate against the text, and a speaker-similarity model.

| Voice | Word errors | Speaker similarity |
|-------|-------------|--------------------|
| `claire` | 0 of 102 words | 0.77 |
| `emma` | 2 of 102 | 0.80 |
| `ethan` | 0 of 102 | 0.79 |
| `james` | 0 of 102 | 0.78 |

For each Taiwanese voice, six sentences were recorded and the one kept is the one whose cloned speech an accent classifier judged most Taiwanese. These are machine scores on a few sentences, so listen before you rely on a voice.

## Adding a voice

Put `<name>.wav` (3 to 10 seconds, one speaker, no music or noise) and `<name>.txt` in this folder or in any folder you pass with `--voices`. Add `<name>.lang` with `zh-TW` for a Taiwanese speaker. Use a recording you have the right to use: your own voice, or one whose license allows it.
