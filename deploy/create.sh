#!/bin/bash
# Build a self-contained folder that runs the GPT-SoVITS API server on an
# Apple Silicon Mac (MLX backend): binaries, the Metal library, the model
# files of one or more versions, the voices, and start/stop/status scripts.
#
#   deploy/create.sh ~/gpt-sovits-server models/GPT-SoVITS --port 8003
#
# Run it again on the same folder to update the binaries and scripts. Model
# files are only copied when they changed, and logs, server.env and the
# folder's voices are kept.
set -euo pipefail

DEFAULT_VERSION=v5turbo

usage() {
    cat <<USAGE
Usage: deploy/create.sh <destination> <model directory> [options]

  --port N            Port for the server (default 8080, or the folder's current setting)
  --version V[,V...]  v2Pro, v2ProPlus, v4, v5dev or v5turbo (default $DEFAULT_VERSION).
                      The files of every version named are copied; the server
                      runs the first. VERSION in server.env switches between them
  --precision P       auto (default, FP32), fp32, fp16 or bf16
  --voices DIR        Folder of <voice>.wav and <voice>.txt pairs to install,
                      each with an optional <voice>.lang
                      (default: the repository's voices/). An existing
                      deployment keeps its voices unless this option is given
  --default-voice V   The voice that answers to OpenAI's voice names
  --link-model        Symlink the model directory instead of copying files (saves
                      disk space; the folder then depends on the original)
  --no-build          Use the binaries already in target/release
USAGE
}

die() {
    echo "Error: $*" >&2
    exit 1
}

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST=""
MODEL_SRC=""
PORT_OPT=""
VERSION_OPT=""
PRECISION_OPT=""
VOICES_OPT=""
DEFAULT_VOICE_OPT=""
BUILD=1
LINK=0

while [ $# -gt 0 ]; do
    case "$1" in
        --port | --version | --precision | --voices | --default-voice)
            [ $# -ge 2 ] || die "$1 needs a value"
            case "$1" in
                --port) PORT_OPT="$2" ;;
                --version) VERSION_OPT="$2" ;;
                --precision) PRECISION_OPT="$2" ;;
                --voices) VOICES_OPT="$2" ;;
                --default-voice) DEFAULT_VOICE_OPT="$2" ;;
            esac
            shift 2
            ;;
        --link-model)
            LINK=1
            shift
            ;;
        --no-build)
            BUILD=0
            shift
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        -*) die "unknown option $1" ;;
        *)
            if [ -z "$DEST" ]; then
                DEST="$1"
            elif [ -z "$MODEL_SRC" ]; then
                MODEL_SRC="$1"
            else
                die "unexpected argument $1"
            fi
            shift
            ;;
    esac
done

if [ -z "$DEST" ] || [ -z "$MODEL_SRC" ]; then
    usage >&2
    exit 1
fi

[ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ] ||
    die "this script builds the MLX backend, which needs an Apple Silicon Mac"

# version_files and g2pw_file, which start.sh uses too.
files_of() { (DIR=/dev/null && . "$REPO/deploy/settings.sh" && version_files "$1"); }
g2pw_of() { (DIR=/dev/null && . "$REPO/deploy/settings.sh" && g2pw_file "$1"); }

case "$PORT_OPT" in
    "" | *[!0-9]*) [ -z "$PORT_OPT" ] || die "--port must be a number" ;;
esac
case "$PRECISION_OPT" in
    "" | auto | fp32 | fp16 | bf16) ;;
    *) die "--precision must be auto, fp32, fp16 or bf16" ;;
esac

mkdir -p "$DEST"
DEST="$(cd "$DEST" && pwd -P)"
if [ -f "$DEST/run/api_server.pid" ] && kill -0 "$(cat "$DEST/run/api_server.pid")" 2>/dev/null; then
    die "the server in $DEST is running. Stop it first: $DEST/stop.sh"
fi

# Keep the folder's current settings unless an option replaces them.
setting() {
    [ -f "$DEST/server.env" ] && sed -n "s/^$1=//p" "$DEST/server.env" | tail -1
    return 0
}

VERSIONS="${VERSION_OPT:-$(setting VERSION)}"
VERSIONS="${VERSIONS:-$DEFAULT_VERSION}"
VERSIONS="${VERSIONS//,/ }"
VERSION="${VERSIONS%% *}"
for v in $VERSIONS; do
    files_of "$v" >/dev/null || die "unknown version '$v'. Use v2Pro, v2ProPlus, v4, v5dev or v5turbo"
done

[ -d "$MODEL_SRC" ] || die "model directory not found: $MODEL_SRC"
MODEL_SRC="$(cd "$MODEL_SRC" && pwd -P)"
FILES="$(for v in $VERSIONS; do files_of "$v"; done | sort -u)"
while read -r f; do
    [ -e "$MODEL_SRC/$f" ] ||
        die "the model directory has no $f. Fetch it: scripts/download_models.sh $MODEL_SRC $VERSIONS"
done <<<"$FILES"
# Without the g2pW weights the server still runs, and reads polyphonic
# Chinese characters by their most common reading.
if G2PW="$(g2pw_of "$MODEL_SRC")"; then
    FILES="$FILES"$'\n'"$G2PW"
else
    echo "Warning: no g2pW weights in the model directory; Chinese polyphones use dictionary readings." >&2
fi

VOICES_SRC="${VOICES_OPT:-}"
if [ -z "$VOICES_SRC" ] && ! ls "$DEST"/voices/*.wav >/dev/null 2>&1; then
    VOICES_SRC="$REPO/voices"
fi
if [ -n "$VOICES_SRC" ]; then
    [ -d "$VOICES_SRC" ] || die "voices folder not found: $VOICES_SRC"
    VOICES_SRC="$(cd "$VOICES_SRC" && pwd -P)"
    PAIRS=0
    for clip in "$VOICES_SRC"/*.wav; do
        [ -e "$clip" ] && [ -e "${clip%.wav}.txt" ] && PAIRS=$((PAIRS + 1))
    done
    [ "$PAIRS" -gt 0 ] ||
        die "no voices in $VOICES_SRC (<voice>.wav with <voice>.txt). The repository's voices/ has six."
fi

# --- Build -----------------------------------------------------------------
if [ "$BUILD" -eq 1 ]; then
    # The Metal compiler ships with Xcode, not with the Command Line Tools.
    if ! xcrun -f metal >/dev/null 2>&1 && [ -d /Applications/Xcode.app/Contents/Developer ]; then
        export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
    fi
    [ -e "$REPO/mlx-c/CMakeLists.txt" ] || git -C "$REPO" submodule update --init --recursive
    (cd "$REPO" && cargo build --release --no-default-features --features mlx --bins)
fi

for b in api_server tts voice_clone; do
    [ -x "$REPO/target/release/$b" ] || die "target/release/$b is missing. Run without --no-build"
done
if otool -L "$REPO/target/release/api_server" | grep -q torch; then
    die "target/release holds a libtorch build. Run without --no-build to build the MLX backend"
fi
# The build writes the Metal library next to mlx-c's output; take the newest.
# Newer Cargo puts build output in build/<package>/<hash>/ instead of
# build/<package>-<hash>/. Look in both.
BUILD_DIR="$REPO/target/release/build"
METALLIB="$(ls -t "$BUILD_DIR"/gpt_sovits_rs-*/out/lib/mlx.metallib \
    "$BUILD_DIR"/gpt_sovits_rs/*/out/lib/mlx.metallib 2>/dev/null | head -1 || true)"
[ -n "$METALLIB" ] || die "mlx.metallib not found under target/release/build. Run without --no-build"

# --- Assemble --------------------------------------------------------------
mkdir -p "$DEST/bin" "$DEST/models" "$DEST/logs" "$DEST/run" "$DEST/voices"
for b in api_server tts voice_clone; do
    cp "$REPO/target/release/$b" "$DEST/bin/$b"
done
cp "$METALLIB" "$DEST/bin/mlx.metallib"

NAME="$(basename "$MODEL_SRC")"
TARGET="$DEST/models/$NAME"
if [ -e "$TARGET" ] && [ "$(cd "$TARGET" && pwd -P)" = "$MODEL_SRC" ]; then
    echo "Model is already in place: $TARGET"
elif [ "$LINK" -eq 1 ]; then
    rm -rf "$TARGET"
    ln -s "$MODEL_SRC" "$TARGET"
else
    [ -L "$TARGET" ] && rm "$TARGET"
    echo "Copying the model files of $VERSIONS ..."
    rsync -a --files-from=<(echo "$FILES") "$MODEL_SRC/" "$TARGET/"
fi

if [ -n "$VOICES_SRC" ] && [ "$VOICES_SRC" != "$DEST/voices" ]; then
    for clip in "$VOICES_SRC"/*.wav; do
        [ -e "${clip%.wav}.txt" ] || continue
        cp "$clip" "${clip%.wav}.txt" "$DEST/voices/"
        # The voice's language tag, if it has one (zh-TW: Taiwan readings).
        rm -f "$DEST/voices/$(basename "${clip%.wav}").lang"
        [ -e "${clip%.wav}.lang" ] && cp "${clip%.wav}.lang" "$DEST/voices/"
    done
    # Where the clips come from and their licenses travel with them.
    [ -e "$VOICES_SRC/README.md" ] && cp "$VOICES_SRC/README.md" "$DEST/voices/README.md"
fi
VOICE_NAMES="$(for clip in "$DEST"/voices/*.wav; do
    [ -e "${clip%.wav}.txt" ] && basename "$clip" .wav
done)"

for s in start.sh stop.sh status.sh settings.sh; do
    cp "$REPO/deploy/$s" "$DEST/$s"
done
chmod +x "$DEST/start.sh" "$DEST/stop.sh" "$DEST/status.sh"

PORT="${PORT_OPT:-$(setting PORT)}"
PORT="${PORT:-8080}"
PRECISION="${PRECISION_OPT:-$(setting PRECISION)}"
PRECISION="${PRECISION:-auto}"
HOST="$(setting HOST)"
HOST="${HOST:-127.0.0.1}"
VOICES_DIR="$(setting VOICES)"
VOICES_DIR="${VOICES_DIR:-voices}"
DEFAULT_VOICE="${DEFAULT_VOICE_OPT:-$(setting DEFAULT_VOICE)}"
if [ -z "$DEFAULT_VOICE" ] && [ -f "$DEST/voices/default" ]; then
    DEFAULT_VOICE="$(head -1 "$DEST/voices/default")"
fi
if [ -z "$DEFAULT_VOICE" ] && [ -n "$VOICES_SRC" ] && [ -f "$VOICES_SRC/default" ]; then
    DEFAULT_VOICE="$(head -1 "$VOICES_SRC/default")"
fi
if [ -n "$DEFAULT_VOICE" ] && [ "$VOICES_DIR" = voices ] && [ ! -e "$DEST/voices/$DEFAULT_VOICE.wav" ]; then
    die "the default voice '$DEFAULT_VOICE' has no clip in $DEST/voices"
fi
cat >"$DEST/server.env" <<ENV
# Settings for start.sh and status.sh. A value given on the command line
# wins: PORT=9000 ./start.sh
HOST=$HOST
PORT=$PORT
VERSION=$VERSION
PRECISION=$PRECISION
MODEL=models/$NAME
VOICES=$VOICES_DIR
DEFAULT_VOICE=$DEFAULT_VOICE
ENV

COMMIT="$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
if [ -n "$(git -C "$REPO" status --porcelain 2>/dev/null)" ]; then
    COMMIT="$COMMIT with uncommitted changes"
fi
EXAMPLE_VOICE="${DEFAULT_VOICE:-$(echo "$VOICE_NAMES" | head -1)}"
VOICE_LIST="$(echo "$VOICE_NAMES" | sed 's/.*/`&`/' | paste -sd, - | sed 's/,/, /g')"
sed -e "s|@PORT@|$PORT|g" -e "s|@MODEL@|$NAME|g" -e "s|@VERSION@|$VERSION|g" \
    -e "s|@VERSIONS@|$VERSIONS|g" -e "s|@PRECISION@|$PRECISION|g" -e "s|@COMMIT@|$COMMIT|g" \
    -e "s|@VOICE@|$EXAMPLE_VOICE|g" -e "s|@VOICE_LIST@|$VOICE_LIST|g" \
    "$REPO/deploy/README.template.md" >"$DEST/README.md"

echo
echo "Deployment ready: $DEST"
echo "  Start : $DEST/start.sh"
echo "  Stop  : $DEST/stop.sh"
echo "  Status: $DEST/status.sh"
echo "  URL   : http://$HOST:$PORT/v1 (no API key)"
echo "  Model : $NAME $VERSION, precision $PRECISION"
echo "  Voices: $(echo "$VOICE_NAMES" | wc -l | tr -d ' ')${DEFAULT_VOICE:+, default $DEFAULT_VOICE}"
