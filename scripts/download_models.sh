#!/usr/bin/env bash
# Download the GPT-SoVITS checkpoints this crate reads, into the directory
# layout of the upstream `pretrained_models` folder.
#
#   scripts/download_models.sh [model_dir] [version ...]
#
# model_dir defaults to models/GPT-SoVITS. Versions are any of
# v2Pro, v2ProPlus, v4, v5dev, v5turbo (default: v5turbo v2ProPlus).
# The shared models (text-to-semantic, CNHuBERT, RoBERTa, g2pW, English g2p)
# are always fetched. Existing files are kept. `--check` only tests that every
# URL answers and downloads nothing.
set -euo pipefail

CHECK=0
ARGS=()
for arg in "$@"; do
  case "$arg" in
    --check) CHECK=1 ;;
    -h|--help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) ARGS+=("$arg") ;;
  esac
done

DIR="${ARGS[0]:-models/GPT-SoVITS}"
VERSIONS=("${ARGS[@]:1}")
if [ "${#VERSIONS[@]}" -eq 0 ]; then
  VERSIONS=(v5turbo v2ProPlus)
fi

HF="${HF_ENDPOINT:-https://huggingface.co}"
MAIN="$HF/lj1995/GPT-SoVITS/resolve/main"
G2PW="$HF/XXXXRT/GPT-SoVITS-G2PW/resolve/main"
BART="$HF/cisco-ai/mini-bart-g2p/resolve/main"

# "<url> <path under model_dir>" per line
FILES=(
  "$MAIN/s1v3.ckpt s1v3.ckpt"
  "$MAIN/chinese-hubert-base/pytorch_model.bin chinese-hubert-base/pytorch_model.bin"
  "$MAIN/chinese-roberta-wwm-ext-large/pytorch_model.bin chinese-roberta-wwm-ext-large/pytorch_model.bin"
  "$G2PW/model.safetensors GPT-SoVITS-G2PW/model.safetensors"
  "$BART/model.safetensors mini-bart-g2p/model.safetensors"
)

NEED_SV=0
for version in "${VERSIONS[@]}"; do
  case "$version" in
    v2Pro)     FILES+=("$MAIN/v2Pro/s2Gv2Pro.pth v2Pro/s2Gv2Pro.pth"); NEED_SV=1 ;;
    v2ProPlus) FILES+=("$MAIN/v2Pro/s2Gv2ProPlus.pth v2Pro/s2Gv2ProPlus.pth"); NEED_SV=1 ;;
    v4)        FILES+=("$MAIN/gsv-v4-pretrained/s2Gv4.pth gsv-v4-pretrained/s2Gv4.pth"
                       "$MAIN/gsv-v4-pretrained/vocoder.pth gsv-v4-pretrained/vocoder.pth") ;;
    v5dev)     FILES+=("$MAIN/gsv-v5-pretrained/s2Gv5dev.pth gsv-v5-pretrained/s2Gv5dev.pth"
                       "$MAIN/gsv-v5-pretrained/vocoder.pth gsv-v5-pretrained/vocoder.pth") ;;
    v5turbo)   FILES+=("$MAIN/gsv-v5-pretrained/s2Gv5turbo.pth gsv-v5-pretrained/s2Gv5turbo.pth"
                       "$MAIN/gsv-v5-pretrained/vocoder.pth gsv-v5-pretrained/vocoder.pth") ;;
    *) echo "unknown version '$version' (v2Pro, v2ProPlus, v4, v5dev, v5turbo)" >&2; exit 2 ;;
  esac
done
if [ "$NEED_SV" -eq 1 ]; then
  FILES+=("$MAIN/sv/pretrained_eres2netv2w24s4ep4.ckpt sv/pretrained_eres2netv2w24s4ep4.ckpt")
fi

FAILED=0
SEEN=" "
for entry in "${FILES[@]}"; do
  url="${entry%% *}"
  path="${entry#* }"
  case "$SEEN" in *" $path "*) continue ;; esac
  SEEN="$SEEN$path "
  if [ "$CHECK" -eq 1 ]; then
    code="$(curl -sIL -o /dev/null -w '%{http_code}' "$url" || true)"
    echo "$code $path"
    [ "$code" = "200" ] || FAILED=1
    continue
  fi
  target="$DIR/$path"
  if [ -s "$target" ]; then
    echo "have  $path"
    continue
  fi
  echo "fetch $path"
  mkdir -p "$(dirname "$target")"
  curl -fL --retry 3 --progress-bar -o "$target.part" "$url"
  mv "$target.part" "$target"
done

if [ "$CHECK" -eq 1 ]; then
  exit "$FAILED"
fi
echo "Models are in $DIR"
