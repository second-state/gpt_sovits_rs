#!/usr/bin/env python3
"""Run upstream GPT-SoVITS's text front end on a set of sentences.

Writes the phonemes into the "frontend" entry of models/golden/text_cases.json.
The test `frontend_agreement_with_upstream` in tests/parity_text.rs encodes the
same sentences with the Rust front end and reports where the two differ.

    NLTK_DATA=/path/to/nltk_data python scripts/compare_frontend.py \
        --upstream /path/to/GPT-SoVITS --models models/GPT-SoVITS

The upstream checkout needs its G2PWModel directory in GPT_SoVITS/text/ and
the packages its text modules import (pypinyin, jieba_fast, cn2an, opencc,
onnxruntime, g2p_en, wordsegment, nltk with cmudict and the perceptron tagger).
"""
import argparse
import json
import os
import sys

p = argparse.ArgumentParser()
p.add_argument("--upstream", required=True)
p.add_argument("--models", default="models/GPT-SoVITS")
p.add_argument("--out", default="models/golden")
args = p.parse_args()
out = os.path.abspath(args.out)
os.environ["bert_path"] = os.path.abspath(os.path.join(args.models, "chinese-roberta-wwm-ext-large"))
up = os.path.abspath(args.upstream)
sys.path[:0] = [up, os.path.join(up, "GPT_SoVITS")]
os.chdir(up)

from text import cleaned_text_to_sequence
from text.cleaner import clean_text

CASES = [
    ("zh", "今天天气真不错，我们一起去公园散步吧。"),
    ("zh", "清晨的阳光洒满了宁静的山谷，鸟儿在薄雾中歌唱着悠扬的旋律。"),
    ("zh", "银行行长在银行里行走。"),
    ("zh", "他长大了，头发也长长了。"),
    ("zh", "音乐让人快乐，乐队在乐山演出。"),
    ("zh", "我不知道这件事，也不想去。"),
    ("zh", "一个人看了一会儿书，一共花了一百元。"),
    ("zh", "你好，很高兴认识你，我想买五本书。"),
    ("zh", "科技不断改变着我们的生活和工作方式。"),
    ("zh", "这个产品的价格是3999元，比去年便宜了20%。"),
    ("en", "Hello world."),
    ("en", "The morning sun cast golden light across the quiet valley."),
    ("en", "Technology continues to reshape how we live and work."),
    ("en", "I have 25 apples and 3.5 liters of water."),
    ("en", "Kubernetes and WasmEdge run the Qwen tokenizer."),
    ("en", "She said it's a near-perfect result, isn't it?"),
]

results = []
for lang, text in CASES:
    phones, word2ph, norm_text = clean_text(text, lang, "v2")
    ids = cleaned_text_to_sequence(phones, "v2")
    results.append({"lang": lang, "text": text, "norm_text": norm_text, "phones": phones, "ids": ids})
    print(lang, text, "->", " ".join(phones))

path = os.path.join(out, "text_cases.json")
existing = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
existing["frontend"] = results
json.dump(existing, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("wrote", path)
