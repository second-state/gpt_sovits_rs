#!/usr/bin/env python3
"""Reference tensors for the chunked flow-matching synthesis.

`scripts/make_golden.py` covers one sampling run per version. This script
adds utterances long enough to need several runs, so the Rust port's
chunking (tests/parity_cfm.rs) is checked against the original too:

  long   the full reference (cut to 500 frames) and 1150 target frames
  short  a 180-frame reference, which changes the chunk size, and 1150 frames

Inputs are taken from the files make_golden.py wrote, so run that first.

    python scripts/make_golden_cfm.py --upstream /path/to/GPT-SoVITS \
        --models models/GPT-SoVITS --out models/golden

Writes models/golden/cfm_chunks_{v4,v5dev,v5turbo}.safetensors. Checkpoints
are read with torch's restricted loader (weights_only=True).
"""
import argparse
import io
import os
import sys

import torch
from safetensors.torch import load_file, save_file

p = argparse.ArgumentParser()
p.add_argument("--upstream", required=True, help="checkout of RVC-Boss/GPT-SoVITS")
p.add_argument("--models", default="models/GPT-SoVITS")
p.add_argument("--out", default="models/golden")
p.add_argument("--steps", type=int, default=4, help="sampling steps (kept small: this checks the chunking)")
args = p.parse_args()

up = os.path.abspath(args.upstream)
sys.path[:0] = [up, os.path.join(up, "GPT_SoVITS")]
models = os.path.abspath(args.models)
out = os.path.abspath(args.out)
os.chdir(up)
torch.set_grad_enabled(False)

from module.models import SynthesizerTrnV3
from module.models_v5 import synthesize_v5_mel

SOVITS = {
    "v4": "gsv-v4-pretrained/s2Gv4.pth",
    "v5turbo": "gsv-v5-pretrained/s2Gv5turbo.pth",
    "v5dev": "gsv-v5-pretrained/s2Gv5dev.pth",
}
TARGET_FRAMES = 1150

noise_log = []
_randn = torch.randn


def randn(*a, **k):
    noise_log.append(_randn(*a, **k))
    return noise_log[-1]


torch.randn = randn


def load(path):
    data = open(os.path.join(models, path), "rb").read()
    if data[:2] != b"PK":
        data = b"PK" + data[2:]
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


def synthesize_v4_mel(model, fea_ref, fea_todo, mel2, steps):
    """The loop of TTS.using_vocoder_synthesis with T_ref=500, T_chunk=1000."""
    T_min = min(mel2.shape[2], fea_ref.shape[2])
    mel2, fea_ref = mel2[:, :, :T_min], fea_ref[:, :, :T_min]
    if T_min > 500:
        mel2, fea_ref, T_min = mel2[:, :, -500:], fea_ref[:, :, -500:], 500
    chunk_len, idx, parts = 1000 - T_min, 0, []
    while True:
        chunk = fea_todo[:, :, idx:idx + chunk_len]
        if chunk.shape[-1] == 0:
            break
        idx += chunk_len
        fea = torch.cat([fea_ref, chunk], 2).transpose(2, 1)
        res = model.cfm.inference(fea, torch.LongTensor([fea.size(1)]), mel2, steps, inference_cfg_rate=0)
        res = res[:, :, mel2.shape[2]:]
        mel2, fea_ref = res[:, :, -T_min:], chunk[:, :, -T_min:]
        parts.append(res)
    return torch.cat(parts, 2)


for version, path in SOVITS.items():
    ckpt = load(path)
    hps = ckpt["config"]
    model = SynthesizerTrnV3(
        hps["data"]["filter_length"] // 2 + 1, hps["train"]["segment_size"] // hps["data"]["hop_length"],
        n_speakers=hps["data"]["n_speakers"], **dict(hps["model"], version=version, semantic_frame_rate="25hz"))
    print(version, model.load_state_dict(ckpt["weight"], strict=False))
    model = model.float().eval()

    g = load_file(os.path.join(out, version + ".safetensors"))
    repeats = TARGET_FRAMES // g["fea_todo"].shape[-1] + 1
    fea_todo = g["fea_todo"].repeat(1, 1, repeats)[..., :TARGET_FRAMES].contiguous()
    cases = {
        "long": (g["fea_ref"], g["mel_ref_norm"]),
        "short": (g["fea_ref"][..., :180].contiguous(), g["mel_ref_norm"][..., :180].contiguous()),
    }
    saved = {"steps": torch.tensor([args.steps]), "fea_todo": fea_todo}
    for case, (fea_ref, mel_ref) in cases.items():
        noise_log.clear()
        torch.manual_seed(4321)
        if version == "v4":
            mel = synthesize_v4_mel(model, fea_ref, fea_todo, mel_ref, args.steps)
        else:
            mel = synthesize_v5_mel(model, fea_ref, fea_todo, mel_ref, sample_steps=args.steps)
        assert mel.shape[-1] == TARGET_FRAMES
        saved[f"{case}_fea_ref"], saved[f"{case}_mel_ref"], saved[f"{case}_mel"] = fea_ref, mel_ref, mel
        saved[f"{case}_runs"] = torch.tensor([len(noise_log)])
        for i, n in enumerate(noise_log):
            saved[f"{case}_noise{i}"] = n
        print(f"{version} {case}: runs of", [n.shape[-1] for n in noise_log], "frames")
    saved = {k: (v.float() if v.is_floating_point() else v.long()).contiguous() for k, v in saved.items()}
    save_file(saved, os.path.join(out, f"cfm_chunks_{version}.safetensors"))
    print(f"wrote cfm_chunks_{version}: " + ", ".join(f"{k}{tuple(v.shape)}" for k, v in saved.items()))
    del model
