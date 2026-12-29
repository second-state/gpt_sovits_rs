#!/usr/bin/env python3
"""Write reference tensors for the resampler in src/audio.rs.

    python scripts/make_golden_audio.py --out models/golden

Writes `audio_resample.safetensors`: the reference clip at its native rate
and torchaudio's resampling of it with the two filters the Rust resampler
implements. tests/parity_audio.rs compares against these.

Needs torch, torchaudio, soundfile and safetensors.
"""
import argparse
import os

import soundfile
import torch
import torchaudio.transforms as T
from safetensors.torch import save_file

p = argparse.ArgumentParser()
p.add_argument("--out", default="models/golden")
p.add_argument("--ref", default="reference_audio/vivian_zh.wav")
args = p.parse_args()

data, sr = soundfile.read(args.ref, dtype="float32", always_2d=True)
raw = torch.from_numpy(data.T.copy()).mean(0, keepdim=True)  # [1, samples]
assert sr == 24000, sr

KAISER_BEST = dict(resampling_method="sinc_interp_kaiser", lowpass_filter_width=64,
                   rolloff=0.9475937167399596, beta=14.769656459379492)



def resample(wav, source, target, **options):
    # The transform, as upstream uses it: it builds its filter in double
    # precision. torchaudio.functional.resample builds it in the waveform's
    # precision, which is visibly less exact for ratios such as 80:147.
    return T.Resample(source, target, **options)(wav)


hann_44k = resample(raw, sr, 44100)
tensors = {
    "raw": raw[0],
    "sample_rate": torch.tensor([sr]),
    # torchaudio's default filter, as upstream applies before the spectrogram.
    "hann_16k": resample(raw, sr, 16000)[0],
    "hann_32k": resample(raw, sr, 32000)[0],
    "hann_44k": hann_44k[0],
    "hann_44k_to_32k": resample(hann_44k, 44100, 32000)[0],
    "kaiser_16k": resample(raw, sr, 16000, **KAISER_BEST)[0],
    "kaiser_32k": resample(raw, sr, 32000, **KAISER_BEST)[0],
    "kaiser_44k_to_32k": resample(hann_44k, 44100, 32000, **KAISER_BEST)[0],
}
os.makedirs(args.out, exist_ok=True)
path = os.path.join(args.out, "audio_resample.safetensors")
save_file({k: v.contiguous() for k, v in tensors.items()}, path)
print("wrote", path, {k: tuple(v.shape) for k, v in tensors.items()})
