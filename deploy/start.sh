#!/bin/bash
# Start the GPT-SoVITS API server (MLX / Metal) in the background.
#
#   ./start.sh                   # settings from server.env
#   VERSION=v5turbo ./start.sh   # another decoder, if its files are in models/
#   PORT=9000 ./start.sh         # another port
#   HOST=0.0.0.0 ./start.sh      # listen on all interfaces (the API has no auth)
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=settings.sh
. "$DIR/settings.sh"

BIN="$DIR/bin/api_server"
LOG="$DIR/logs/api_server.log"
PIDFILE="$DIR/run/api_server.pid"

if ! version_files "$VERSION" >/dev/null; then
    echo "Unknown VERSION '$VERSION'. Use v2Pro, v2ProPlus, v4, v5dev or v5turbo." >&2
    exit 1
fi
case "$PRECISION" in
    fp32 | fp16 | bf16 | auto) ;;
    *)
        echo "Unknown PRECISION '$PRECISION'. Use auto, fp32, fp16 or bf16." >&2
        exit 1
        ;;
esac

# Without MODEL, use the model in models/ if there is exactly one.
if [ -z "${MODEL:-}" ]; then
    found=()
    for candidate in "$DIR"/models/*/; do
        [ -e "$candidate/s1v3.ckpt" ] && found+=("${candidate%/}")
    done
    if [ "${#found[@]}" -ne 1 ]; then
        echo "Found ${#found[@]} models in $DIR/models. Set MODEL in server.env." >&2
        exit 1
    fi
    MODEL="${found[0]}"
fi
case "$MODEL" in
    /*) ;;
    *) MODEL="$DIR/$MODEL" ;;
esac
case "$VOICES" in
    /*) ;;
    *) VOICES="$DIR/$VOICES" ;;
esac

mkdir -p "$DIR/logs" "$DIR/run"

if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "Already running (pid $(cat "$PIDFILE")). Run ./stop.sh first."
    exit 0
fi

if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Port $PORT is already in use by another process:" >&2
    lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >&2
    exit 1
fi

for f in "$BIN" "$DIR/bin/mlx.metallib"; do
    [ -e "$f" ] || {
        echo "Missing required file: $f" >&2
        exit 1
    }
done
while read -r f; do
    [ -e "$MODEL/$f" ] || {
        echo "Missing model file for $VERSION: $MODEL/$f" >&2
        echo "Add it with deploy/create.sh ... --version $VERSION, or set VERSION in server.env." >&2
        exit 1
    }
done < <(version_files "$VERSION")

# A voice is a reference clip with its transcript. Without one, every request
# has to bring its own audio_sample.
VOICE_COUNT=0
for clip in "$VOICES"/*.wav; do
    [ -e "$clip" ] && [ -e "${clip%.wav}.txt" ] && VOICE_COUNT=$((VOICE_COUNT + 1))
done
if [ "$VOICE_COUNT" -eq 0 ]; then
    echo "No voices in $VOICES (<voice>.wav with <voice>.txt). Add one, or set VOICES in server.env." >&2
    exit 1
fi
ARGS=("$MODEL" --host "$HOST" --port "$PORT" --version "$VERSION" --precision "$PRECISION" --voices "$VOICES")
if [ -n "$DEFAULT_VOICE" ]; then
    [ -e "$VOICES/$DEFAULT_VOICE.wav" ] || {
        echo "DEFAULT_VOICE '$DEFAULT_VOICE' has no clip in $VOICES." >&2
        exit 1
    }
    ARGS+=(--default-voice "$DEFAULT_VOICE")
fi

# mlx.metallib must sit next to the binary; MLX loads it from there.
# NO_COLOR keeps terminal colour codes out of the log file.
NO_COLOR=1 nohup "$BIN" "${ARGS[@]}" >>"$LOG" 2>&1 </dev/null &
PID=$!
echo "$PID" >"$PIDFILE"
disown "$PID" 2>/dev/null || true

# Loading the weights and preparing the voices takes a few seconds; wait for /health.
for _ in $(seq 1 120); do
    if ! kill -0 "$PID" 2>/dev/null; then
        echo "Server exited during startup. Last log lines:" >&2
        tail -n 20 "$LOG" >&2
        rm -f "$PIDFILE"
        exit 1
    fi
    if curl -fsS -o /dev/null "http://$HOST:$PORT/health" 2>/dev/null; then
        echo "GPT-SoVITS API server is up (pid $PID)"
        echo "  Base URL : http://$HOST:$PORT/v1"
        echo "  API key  : none required (send an empty key)"
        echo "  Model    : $(basename "$MODEL") $VERSION"
        echo "  Precision: $PRECISION"
        echo "  Voices   : $VOICE_COUNT in $VOICES${DEFAULT_VOICE:+ (default $DEFAULT_VOICE)}"
        echo "  Log      : $LOG"
        exit 0
    fi
    sleep 1
done

echo "Server (pid $PID) did not answer /health within 120s. See $LOG" >&2
exit 1
