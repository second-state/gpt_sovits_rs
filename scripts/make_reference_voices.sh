#!/usr/bin/env bash
# Record a reference clip for each voice of another TTS service, so that this
# server can speak with those voices under the same names.
#
# The repository's own voices (voices/) were not made this way: they are
# recordings from open corpora. Use this script only with a service whose
# terms allow its output to be used as a cloning reference (your own server,
# for one). Many commercial services forbid it, and forbid publishing the
# clips.
#
# GPT-SoVITS has no built-in voices: a voice is a 3 to 10 second clip and its
# transcript. This script asks an OpenAI-compatible speech endpoint to read one
# sentence with each voice and writes <voice>.wav and <voice>.txt, which is
# what `api_server --voices <dir>` loads.
#
#   TTS_MODEL=... TTS_API_KEY=... scripts/make_reference_voices.sh <output dir> <voices file>
#
#   TTS_ENDPOINT   base URL ending in /v1   (default https://api.openai.com/v1)
#   TTS_MODEL      model name (required)
#   TTS_API_KEY    bearer token (required; never written to disk)
#
# The voices file has one voice a line: `<voice>|<sentence to read>`, or
# `<voice>|<language tag>|<sentence to read>`, with `#` comments. The sentence
# becomes the transcript, so it must be what the clip says: listen to the
# clips, or transcribe them, before relying on them. A language tag is written
# to <voice>.lang: the tag zh-TW makes the server read Chinese the Taiwanese
# way with that voice. Existing clips are kept; delete one to record it again.
# Needs curl and ffmpeg.

set -euo pipefail

cd "$(dirname "$0")/.."
[ $# -eq 2 ] || { echo "Usage: TTS_MODEL=... TTS_API_KEY=... $0 <output dir> <voices file>" >&2; exit 1; }
OUT=$1
LIST=$2
ENDPOINT=${TTS_ENDPOINT:-https://api.openai.com/v1}
MODEL=${TTS_MODEL:?Set TTS_MODEL to the speech model of $ENDPOINT}
: "${TTS_API_KEY:?Set TTS_API_KEY to the key of $ENDPOINT}"

for tool in curl ffmpeg ffprobe; do
    command -v "$tool" >/dev/null || { echo "ERROR: $tool is not installed." >&2; exit 1; }
done
[ -f "$LIST" ] || { echo "ERROR: no voices file at $LIST" >&2; exit 1; }
mkdir -p "$OUT"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

json_string() { # stdin -> a JSON string literal
    python3 -c 'import json,sys; print(json.dumps(sys.stdin.read().strip(), ensure_ascii=False))'
}

failed=0
while IFS='|' read -r voice text rest; do
    voice=${voice//[[:space:]]/}
    case "$voice" in ''|'#'*) continue ;; esac
    if [ -n "$rest" ]; then
        printf '%s\n' "${text//[[:space:]]/}" > "$OUT/$voice.lang"
        text=$rest
    fi
    if [ -f "$OUT/$voice.wav" ] && [ -f "$OUT/$voice.txt" ]; then
        echo "$voice: kept"
        continue
    fi
    seconds=0
    for attempt in 1 2 3; do
        body="{\"model\":$(printf '%s' "$MODEL" | json_string),\"voice\":$(printf '%s' "$voice" | json_string),\"input\":$(printf '%s' "$text" | json_string),\"response_format\":\"mp3\"}"
        status=$(curl -sS -m 180 -o "$TMP/take.mp3" -w '%{http_code}' "$ENDPOINT/audio/speech" \
            -H "Authorization: Bearer $TTS_API_KEY" -H "Content-Type: application/json" -d "$body" || true)
        if [ "$status" != 200 ]; then
            echo "$voice: HTTP $status $(head -c 200 "$TMP/take.mp3" 2>/dev/null)" >&2
            sleep 2
            continue
        fi
        # Mono 16-bit WAV, silence trimmed at both ends, with 0.1 s kept.
        trim='silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.1'
        ffmpeg -v error -y -i "$TMP/take.mp3" -ac 1 -af "$trim,areverse,$trim,areverse" \
            -c:a pcm_s16le "$TMP/take.wav"
        seconds=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$TMP/take.wav")
        # The models take 3 to 10 seconds; stay clear of both ends.
        if awk -v s="$seconds" 'BEGIN { exit !(s >= 4 && s <= 9.5) }'; then
            mv "$TMP/take.wav" "$OUT/$voice.wav"
            printf '%s\n' "$text" > "$OUT/$voice.txt"
            break
        fi
        echo "$voice: take $attempt is $seconds s, outside 4 to 9.5 s" >&2
    done
    if [ -f "$OUT/$voice.wav" ]; then
        echo "$voice: recorded, $seconds s"
    else
        echo "$voice: FAILED" >&2
        failed=1
    fi
done < "$LIST"
exit $failed
