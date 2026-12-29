#!/usr/bin/env python3
"""Write reference outputs for the text models from their original runtimes.

The Rust tests in tests/parity_text.rs load these files:

    models/golden/text_g2pw.safetensors    g2pW probabilities from the upstream ONNX model
    models/golden/text_g2p_en.safetensors  mini-BART logits and greedy output from transformers
    models/golden/text_cases.json          the sentences and words behind the tensors

    python scripts/make_golden_text.py --g2pw-onnx /path/to/G2PWModel/g2pW.onnx

`--g2pw-onnx` is the model inside upstream's G2PWModel.zip. `--g2pw-torchscript`
and `--g2p-en-torchscript` optionally cross-check the TorchScript exports that
earlier versions of this crate ran. Needs torch, transformers, tokenizers,
onnxruntime, numpy and safetensors.
"""
import argparse
import json
import os

import numpy as np
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

p = argparse.ArgumentParser()
p.add_argument("--models", default="models/GPT-SoVITS")
p.add_argument("--out", default="models/golden")
p.add_argument("--resource", default="resource")
p.add_argument("--g2pw-onnx", default="")
p.add_argument("--g2pw-torchscript", default="")
p.add_argument("--g2p-en-torchscript", default="")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.set_grad_enabled(False)
cases = {}


def save(name, tensors):
    fixed = {}
    for k, v in tensors.items():
        v = torch.as_tensor(v)
        fixed[k] = (v.float() if v.is_floating_point() else v.long()).contiguous()
    save_file(fixed, os.path.join(args.out, name + ".safetensors"))
    print(f"wrote {name}: {len(fixed)} tensors")


# ---------------------------------------------------------------- g2pW
G2PW_SENTENCES = [
    "银行行长在银行里行走。",
    "我们重新开始,重量很重要。",
    "他长大了,头发也长长了。",
    "这个地方的地很平,好的。",
    "音乐让人快乐,乐队在乐山演出。",
    "还有,他还了书,还是没来。",
    "一个人要了一碗面,觉得不行,睡了一觉。",
    "朝阳区的朝阳很美,朝鲜也是。",
    "一个人看了一会儿书,一共花了一百元.",
    "科技不断改变着我们的生活和工作方式.",
    "今天天气真不错,我们一起去公园散步吧.",
    "你好,很高兴认识你,我想买五本书.",
]

if args.g2pw_onnx:
    import onnxruntime

    g2pw_dir = os.path.join(args.resource, "g2pw")
    mono = json.load(open(os.path.join(g2pw_dir, "dict_mono_chars.json"), encoding="utf-8"))
    poly = json.load(open(os.path.join(g2pw_dir, "dict_poly_chars.json"), encoding="utf-8"))
    labels = json.load(open(os.path.join(g2pw_dir, "dict_poly_index_list.json"), encoding="utf-8"))
    tokenizer = Tokenizer.from_file(os.path.join(args.resource, "g2pw_tokenizer.json"))
    session = onnxruntime.InferenceSession(args.g2pw_onnx, providers=["CPUExecutionProvider"])
    script = torch.jit.load(args.g2pw_torchscript, map_location="cpu").eval() if args.g2pw_torchscript else None

    out, readings = {}, []
    for k, text in enumerate(G2PW_SENTENCES):
        ids = tokenizer.encode(text).ids
        assert len(ids) == len(text) + 2, text
        positions, char_ids, masks, candidates = [], [], [], []
        for i, ch in enumerate(text):
            if ch in mono or ch not in poly:
                continue
            positions.append(i + 1)
            char_ids.append(poly[ch]["index"])
            mask = np.zeros(len(labels), dtype=np.float32)
            cand = [index for _, index in poly[ch]["phones"]]
            mask[cand] = 1
            masks.append(mask)
            candidates.append(cand)
        n = len(positions)
        batch = np.tile(np.array(ids, dtype=np.int64), (n, 1))
        probs = session.run([], {
            "input_ids": batch,
            "token_type_ids": np.zeros_like(batch),
            "attention_mask": np.ones_like(batch),
            "phoneme_mask": np.stack(masks),
            "char_ids": np.array(char_ids, dtype=np.int64),
            "position_ids": np.array(positions, dtype=np.int64),
        })[0]
        best = probs.argmax(1)
        readings.append({"text": text, "polyphones": [text[q - 1] for q in positions],
                         "readings": [labels[b] for b in best]})
        width = max(len(c) for c in candidates)
        out[f"{k}.ids"] = torch.tensor(ids)
        out[f"{k}.positions"] = torch.tensor(positions)
        out[f"{k}.char_ids"] = torch.tensor(char_ids)
        out[f"{k}.candidates"] = torch.tensor([c + [-1] * (width - len(c)) for c in candidates])
        out[f"{k}.probs"] = torch.from_numpy(probs)
        if script is not None:
            for row in range(n):
                one = torch.tensor([ids])
                got = script(one, torch.zeros_like(one), torch.ones_like(one),
                             torch.from_numpy(masks[row])[None], torch.tensor([char_ids[row]]),
                             torch.tensor([positions[row]]))
                assert int(got.argmax(-1)) == int(best[row]), (text, row)
                diff = float((got.reshape(-1) - torch.from_numpy(probs[row])).abs().max())
                assert diff < 1e-4, (text, row, diff)
        print(text, " ".join(f"{c}={r}" for c, r in zip(readings[-1]["polyphones"], readings[-1]["readings"])))
    if script is not None:
        print("TorchScript g2pW export agrees with the ONNX model on every query")
    save("text_g2pw", out)
    cases["g2pw"] = readings

# ---------------------------------------------------------------- mini-BART
G2P_EN_WORDS = ["hello", "world", "a", "near-team", "rust", "tokenizer", "synthesizer", "anthropomorphic",
                "sovits", "qwen", "kubernetes", "x", "thompson's", "unraveling", "wasmedge", "llm", "the", "The", "of", "and", "twenty", "isn't"]
from transformers import BartForConditionalGeneration

bart_dir = os.path.join(args.models, "mini-bart-g2p")
bart = BartForConditionalGeneration.from_pretrained(bart_dir).float().eval()
tokenizer = Tokenizer.from_file(os.path.join(args.resource, "tokenizer.mini-bart-g2p.json"))
script = torch.jit.load(args.g2p_en_torchscript, map_location="cpu").eval() if args.g2p_en_torchscript else None

out, words = {}, []
for k, word in enumerate(G2P_EN_WORDS):
    ids = tokenizer.encode(word).ids
    decoder = [2]
    for _ in range(50):
        logits = bart(input_ids=torch.tensor([ids]), decoder_input_ids=torch.tensor([decoder])).logits[0]
        decoder.append(int(logits[-1].argmax()))
        if decoder[-1] == 2:
            break
    # Logits for every decoder position of the final sequence but the last token.
    logits = bart(input_ids=torch.tensor([ids]), decoder_input_ids=torch.tensor([decoder[:-1]])).logits[0]
    phonemes = tokenizer.decode(decoder, skip_special_tokens=True)
    if script is not None:
        again = [2]
        for _ in range(50):
            step = script(torch.tensor([ids]), torch.tensor([again]))[0]
            again.append(int(step[-1].argmax()))
            if again[-1] == 2:
                break
        assert again == decoder, (word, again, decoder)
    out[f"{k}.input_ids"] = torch.tensor(ids)
    out[f"{k}.output_ids"] = torch.tensor(decoder)
    out[f"{k}.logits"] = logits
    words.append({"word": word, "phonemes": phonemes})
    print(f"{word}: {phonemes}")
if script is not None:
    print("TorchScript mini-BART export agrees with transformers on every word")
save("text_g2p_en", out)
cases["g2p_en"] = words

path = os.path.join(args.out, "text_cases.json")
existing = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
existing.update(cases)
json.dump(existing, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("wrote", path)
