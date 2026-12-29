#!/usr/bin/env python3
"""Make a reference clip for a voice from one or more recordings of one speaker.

  python scripts/make_voice_clip.py voices/<name>.wav take1.flac [take2.mp3 ...]

The silence at both ends of each recording is cut, several recordings are
joined with a short pause, the peak is brought to -1 dBFS, and the result is
written as mono 16-bit WAV at the recordings' sample rate. This is how the
clips in voices/ were made from their source recordings.

The models take 3 to 10 seconds: the script refuses a result outside that.
Write what the clip says to voices/<name>.txt yourself.

Needs numpy and soundfile (pip install numpy soundfile).
"""
import argparse

import numpy as np
import soundfile as sf


def trim(wave, rate, floor_db, keep):
    """Cut to where there is speech: where the energy of 10 ms frames,
    median-smoothed over 90 ms so that clicks do not count, is within
    `floor_db` of its 95th percentile. `keep` seconds stay at each end."""
    n = int(0.01 * rate)
    frames = wave[: len(wave) // n * n].reshape(-1, n)
    energy = 10 * np.log10((frames**2).mean(1) + 1e-12)
    padded = np.pad(energy, 4, mode="edge")
    smooth = np.array([np.median(padded[i : i + 9]) for i in range(len(energy))])
    speech = np.where(smooth > np.percentile(smooth, 95) + floor_db)[0]
    start = max(0, speech[0] * n - int(keep * rate))
    end = min(len(wave), (speech[-1] + 1) * n + int(keep * rate))
    wave = wave[start:end].copy()
    fade = int(0.03 * rate)
    wave[:fade] *= np.linspace(0, 1, fade)
    wave[-fade:] *= np.linspace(1, 0, fade)
    return wave


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("output", help="the clip to write, <name>.wav")
    p.add_argument("recordings", nargs="+", help="recordings of one speaker, in order")
    p.add_argument("--pause", type=float, default=0.3, help="seconds between recordings")
    p.add_argument("--floor-db", type=float, default=-28.0, help="level below the speech that counts as silence")
    p.add_argument("--keep", type=float, default=0.12, help="seconds of silence kept at each end")
    args = p.parse_args()

    parts, rate = [], None
    for path in args.recordings:
        wave, r = sf.read(path, dtype="float32", always_2d=True)
        if rate not in (None, r):
            raise SystemExit(f"{path}: {r} Hz, but the recordings before it are {rate} Hz")
        rate = r
        wave = trim(wave.mean(1), rate, args.floor_db, args.keep)
        wave = wave / (np.abs(wave).max() + 1e-9)  # every recording at the same level
        if parts:
            parts.append(np.zeros(int(args.pause * rate), np.float32))
        parts.append(wave)
    clip = np.concatenate(parts)
    clip = clip / np.abs(clip).max() * 10 ** (-1 / 20)
    seconds = len(clip) / rate
    if not 3.0 <= seconds <= 10.0:
        raise SystemExit(f"the clip would be {seconds:.1f} s; the models take 3 to 10 s")
    sf.write(args.output, clip, rate, subtype="PCM_16")
    print(f"{args.output}: {seconds:.2f} s, {rate} Hz")


if __name__ == "__main__":
    main()
