#!/usr/bin/env python3
"""Write resource/cmudict.txt from the dictionaries of GPT-SoVITS.

The English front end looks a word up here before it asks the neural g2p
model, as the reference implementation does (GPT_SoVITS/text/english.py).
This script repeats how that code builds its dictionary:

  1. cmudict.rep (CMUdict 0.7b) from line 57 on,
  2. words of cmudict-fast.rep that are not in it yet,
  3. engdict-hot.rep, which overrides both,
  4. without the abbreviations upstream removes (AE, AI, AR, IOS, HUD, OS).

Only the first pronunciation of a word is kept, because that is the one the
reference uses, except for the few words in USUAL. Its dictionary of names (namedict_cache.pickle) is left out:
the neural model reads names the dictionary does not have.

    python scripts/make_cmudict.py --upstream /path/to/GPT-SoVITS
"""
import argparse
import json
import os

p = argparse.ArgumentParser()
p.add_argument("--upstream", required=True, help="checkout of RVC-Boss/GPT-SoVITS")
p.add_argument("--resource", default="resource")
args = p.parse_args()

text_dir = os.path.join(args.upstream, "GPT_SoVITS", "text")
symbols = set(json.load(open(os.path.join(args.resource, "symbols_v2.json"), encoding="utf-8")))

HEADER = """\
;;; English pronouncing dictionary: one word and its ARPAbet phonemes per line.
;;; Written by scripts/make_cmudict.py from the dictionaries of GPT-SoVITS
;;; (cmudict.rep, cmudict-fast.rep, engdict-hot.rep). Do not edit by hand.
;;;
;;; Derived from CMUdict, the Carnegie Mellon Pronouncing Dictionary:
;;;
;;; Copyright (C) 1993-2015 Carnegie Mellon University. All rights reserved.
;;;
;;; Redistribution and use in source and binary forms, with or without
;;; modification, are permitted provided that the following conditions
;;; are met:
;;;
;;; 1. Redistributions of source code must retain the above copyright
;;;    notice, this list of conditions and the following disclaimer.
;;;    The contents of this file are deemed to be source code.
;;;
;;; 2. Redistributions in binary form must reproduce the above copyright
;;;    notice, this list of conditions and the following disclaimer in
;;;    the documentation and/or other materials provided with the
;;;    distribution.
;;;
;;; This work was supported in part by funding from the Defense Advanced
;;; Research Projects Agency, the Office of Naval Research and the National
;;; Science Foundation of the United States of America, and by member
;;; companies of the Carnegie Mellon Sphinx Speech Consortium. We acknowledge
;;; the contributions of many volunteers to the expansion and improvement of
;;; this dictionary.
;;;
;;; THIS SOFTWARE IS PROVIDED BY CARNEGIE MELLON UNIVERSITY ``AS IS'' AND
;;; ANY EXPRESSED OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
;;; THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
;;; PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL CARNEGIE MELLON UNIVERSITY
;;; NOR ITS EMPLOYEES BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
;;; SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
;;; LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
;;; DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
;;; THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
;;; (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
;;; OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""

# Words whose first reading in CMUdict is the rarer one: "lead" the metal,
# "wind" as in winding a clock, "live" as in a live broadcast. The reference
# has the same order. The front end has no part-of-speech tagger, so a word
# always gets one reading; these get the usual one. The number is the index
# of that reading among the word's entries in cmudict.rep.
USUAL = {"live": 1, "lead": 1, "wind": 1, "read": 1, "close": 1, "use": 1, "uses": 2, "tears": 1}


def read_dict_new():
    """As read_dict_new() and hot_reload_hot() of the reference."""
    words = {}
    with open(os.path.join(text_dir, "cmudict.rep"), encoding="utf-8") as f:
        for index, line in enumerate(f, start=1):
            if index >= 57:
                word, phones = line.strip().split("  ")
                words[word.lower()] = phones.split(" ")
    with open(os.path.join(text_dir, "cmudict-fast.rep"), encoding="utf-8") as f:
        for line in f:
            word, *phones = line.strip().split(" ")
            words.setdefault(word.lower(), phones)
    with open(os.path.join(text_dir, "engdict-hot.rep"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                word, *phones = line.strip().split(" ")
                words[word.lower()] = phones
    for word in ["AE", "AI", "AR", "IOS", "HUD", "OS"]:
        del words[word.lower()]
    for word, index in USUAL.items():
        words[word] = words[f"{word}({index})"]
    return words


def usable(word, phones):
    """A word the front end can ask for, with phonemes the model knows."""
    return (
        bool(phones)
        and all(ph in symbols for ph in phones)
        and word[0].isalpha()
        and all(c.isalpha() or c in "'-." for c in word)
    )


def write(name, header, words):
    kept = {w: ph for w, ph in words.items() if usable(w, ph)}
    path = os.path.join(args.resource, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(header)
        for word in sorted(kept):
            f.write(f"{word} {' '.join(kept[word])}\n")
    print(f"{path}: {len(kept)} words ({len(words) - len(kept)} left out), {os.path.getsize(path) / 1e6:.1f} MB")


write("cmudict.txt", HEADER, read_dict_new())
