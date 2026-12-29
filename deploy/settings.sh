# Settings shared by start.sh and status.sh. Sourced, not run.
#
# Defaults come from server.env beside the scripts (KEY=value lines).
# A value already set in the environment wins: PORT=9000 ./start.sh

if [ -f "$DIR/server.env" ]; then
    while IFS='=' read -r key value || [ -n "$key" ]; do
        case "$key" in
            HOST | PORT | VERSION | PRECISION | MODEL | VOICES | DEFAULT_VOICE)
                [ -n "${!key:-}" ] || export "$key=$value"
                ;;
        esac
    done <"$DIR/server.env"
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
# The SoVITS decoder: v2Pro, v2ProPlus, v4, v5dev or v5turbo.
VERSION="${VERSION:-v5turbo}"
# auto is FP32, which every part of the engine is validated at.
PRECISION="${PRECISION:-auto}"
# The folder of <voice>.wav and <voice>.txt pairs, and the voice that answers
# to OpenAI's voice names (empty: the first one).
VOICES="${VOICES:-voices}"
DEFAULT_VOICE="${DEFAULT_VOICE:-}"

# The model files a version reads, relative to the model directory.
version_files() {
    cat <<'FILES'
s1v3.ckpt
chinese-hubert-base/pytorch_model.bin
chinese-roberta-wwm-ext-large/pytorch_model.bin
mini-bart-g2p/model.safetensors
FILES
    case "$1" in
        v2Pro) printf '%s\n' v2Pro/s2Gv2Pro.pth sv/pretrained_eres2netv2w24s4ep4.ckpt ;;
        v2ProPlus) printf '%s\n' v2Pro/s2Gv2ProPlus.pth sv/pretrained_eres2netv2w24s4ep4.ckpt ;;
        v4) printf '%s\n' gsv-v4-pretrained/s2Gv4.pth gsv-v4-pretrained/vocoder.pth ;;
        v5dev) printf '%s\n' gsv-v5-pretrained/s2Gv5dev.pth gsv-v5-pretrained/vocoder.pth ;;
        v5turbo) printf '%s\n' gsv-v5-pretrained/s2Gv5turbo.pth gsv-v5-pretrained/vocoder.pth ;;
        *) return 1 ;;
    esac
}

# The g2pW weights (Chinese polyphone disambiguation) are in one of two places.
g2pw_file() {
    for candidate in GPT-SoVITS-G2PW/model.safetensors g2pw/model.safetensors; do
        if [ -e "$1/$candidate" ]; then
            echo "$candidate"
            return 0
        fi
    done
    return 1
}
