#!/usr/bin/env python3
"""Write reference tensors from the original GPT-SoVITS modules.

The Rust parity tests (tests/parity.rs) load these files and require every
ported module to reproduce the PyTorch result on the same inputs.

    python scripts/make_golden.py --upstream /path/to/GPT-SoVITS \
        --models models/GPT-SoVITS --out models/golden

Needs torch, torchaudio, transformers, librosa, soundfile, x_transformers,
torchmetrics and safetensors. Checkpoints are read with torch's restricted loader
(weights_only=True), which cannot run code from the files.
"""
import argparse
import io
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

p = argparse.ArgumentParser()
p.add_argument("--upstream", required=True, help="checkout of RVC-Boss/GPT-SoVITS")
p.add_argument("--models", default="models/GPT-SoVITS")
p.add_argument("--out", default="models/golden")
p.add_argument("--ref", default="reference_audio/vivian_zh.wav")
p.add_argument("--only", default="", help="comma-separated subset: common,t2s,v2Pro,v2ProPlus,v5turbo,v5dev,v4")
args = p.parse_args()
only = set(filter(None, args.only.split(",")))
want = lambda name: not only or name in only

up = os.path.abspath(args.upstream)
sys.path[:0] = [up, os.path.join(up, "GPT_SoVITS"), os.path.join(up, "GPT_SoVITS", "eres2net")]
models = os.path.abspath(args.models)
out = os.path.abspath(args.out)
ref_path = os.path.abspath(args.ref)
os.makedirs(out, exist_ok=True)
os.chdir(up)
torch.set_grad_enabled(False)


def load(path):
    data = open(os.path.join(models, path), "rb").read()
    if data[:2] != b"PK":  # version bytes in place of the zip signature
        data = b"PK" + data[2:]
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


def save(name, tensors):
    fixed = {}
    for k, v in tensors.items():
        v = torch.as_tensor(v).detach().cpu()
        fixed[k] = (v.float() if v.is_floating_point() else v.long()).contiguous()
    save_file(fixed, os.path.join(out, name + ".safetensors"))
    print(f"wrote {name}: " + ", ".join(f"{k}{tuple(v.shape)}" for k, v in fixed.items()))


# ---------------------------------------------------------------- text
from text import symbols2

symbol_to_id = {s: i for i, s in enumerate(symbols2.symbols)}
opencpop = {}
for line in open(os.path.join(up, "GPT_SoVITS", "text", "opencpop-strict.txt"), encoding="utf-8"):
    key, value = line.strip().split("\t")
    opencpop[key] = value.split(" ")


def zh_phones(text, pinyin):
    """Phones for a Chinese sentence from hand-written pinyin (one per hanzi)."""
    phones, word2ph, it = [], [], iter(pinyin.split())
    for ch in text:
        if ch in "，。":
            phones.append({"，": ",", "。": "."}[ch])
            word2ph.append(1)
        else:
            syllable = next(it)
            initial, final = opencpop[syllable[:-1]]
            phones += [initial, final + syllable[-1]]
            word2ph.append(2)
    return [symbol_to_id[s] for s in phones], word2ph


REF_TEXT = "清晨的阳光洒满了宁静的山谷，鸟儿在薄雾中歌唱着悠扬的旋律。"
REF_PINYIN = ("qing1 chen2 de5 yang2 guang1 sa3 man3 le5 ning2 jing4 de5 shan1 gu3 "
              "niao3 er2 zai4 bo2 wu4 zhong1 ge1 chang4 zhe5 you1 yang2 de5 xuan2 lv4")
TGT_TEXT = "今天天气真不错，我们一起去公园散步吧。"
TGT_PINYIN = "jin1 tian1 tian1 qi4 zhen1 bu2 cuo4 wo3 men5 yi4 qi3 qu4 gong1 yuan2 san4 bu4 ba5"
ref_phones, ref_word2ph = zh_phones(REF_TEXT, REF_PINYIN)
tgt_phones, tgt_word2ph = zh_phones(TGT_TEXT, TGT_PINYIN)

# ---------------------------------------------------------------- audio
import librosa
import torchaudio
from module.mel_processing import mel_spectrogram_torch, spectrogram_torch

wav16k = torch.from_numpy(librosa.load(ref_path, sr=16000)[0])
ssl_input = torch.cat([wav16k, torch.zeros(int(32000 * 0.3))])
import soundfile

data, raw_sr = soundfile.read(ref_path, dtype="float32", always_2d=True)
raw = torch.from_numpy(data.T.copy())  # [channels, samples]
wav32k = torchaudio.functional.resample(raw.mean(0, keepdim=True), raw_sr, 32000)
spec = spectrogram_torch(wav32k, 2048, 32000, 640, 2048, center=False)
mel_v4 = mel_spectrogram_torch(wav32k, n_fft=1280, win_size=1280, hop_size=320, num_mels=100,
                               sampling_rate=32000, fmin=0, fmax=None, center=False)
sv_wav16k = torchaudio.functional.resample(wav32k, 32000, 16000)

common = {
    "wav16k": wav16k, "ssl_input": ssl_input, "wav32k": wav32k, "spec": spec, "mel_v4": mel_v4,
    "sv_wav16k": sv_wav16k,
    "ref_phones": torch.tensor(ref_phones), "ref_word2ph": torch.tensor(ref_word2ph),
    "tgt_phones": torch.tensor(tgt_phones), "tgt_word2ph": torch.tensor(tgt_word2ph),
}

# ---------------------------------------------------------------- HuBERT
from transformers import AutoModelForMaskedLM, AutoTokenizer, HubertModel

hubert = HubertModel.from_pretrained(os.path.join(models, "chinese-hubert-base"), local_files_only=True).float().eval()
ssl = hubert(ssl_input[None])["last_hidden_state"].transpose(1, 2)  # [1, 768, T]
common["ssl"] = ssl
# Intermediate stages, to localize a mismatch.
feat = hubert.feature_extractor(ssl_input[None])
common["ssl_conv"] = feat
common["ssl_proj_in"] = hubert.feature_projection(feat.transpose(1, 2))[0] if isinstance(
    hubert.feature_projection(feat.transpose(1, 2)), tuple) else hubert.feature_projection(feat.transpose(1, 2))

# ---------------------------------------------------------------- BERT
bert_dir = os.path.join(models, "chinese-roberta-wwm-ext-large")
tokenizer = AutoTokenizer.from_pretrained(bert_dir)
bert = AutoModelForMaskedLM.from_pretrained(bert_dir).float().eval()


def bert_feature(text, word2ph):
    inputs = tokenizer(text, return_tensors="pt")
    hidden = bert(**inputs, output_hidden_states=True)["hidden_states"]
    res = torch.cat(hidden[-3:-2], -1)[0][1:-1]
    assert len(word2ph) == len(text) == res.shape[0]
    return inputs["input_ids"][0], torch.cat([res[i].repeat(n, 1) for i, n in enumerate(word2ph)], 0).T


common["ref_bert_ids"], common["ref_bert"] = bert_feature(REF_TEXT, ref_word2ph)
common["tgt_bert_ids"], common["tgt_bert"] = bert_feature(TGT_TEXT, tgt_word2ph)

# ---------------------------------------------------------------- speaker verification
import kaldi as Kaldi
from ERes2NetV2 import ERes2NetV2

sv_model = ERes2NetV2(baseWidth=24, scale=4, expansion=4)
sv_model.load_state_dict(load("sv/pretrained_eres2netv2w24s4ep4.ckpt"))
sv_model = sv_model.float().eval()
fbank = Kaldi.fbank(sv_wav16k, num_mel_bins=80, sample_frequency=16000, dither=0)
common["sv_fbank"] = fbank
common["sv_emb"] = sv_model.forward3(fbank[None])
if want("common"):
    save("common", common)

# ---------------------------------------------------------------- SoVITS
from module.models import Generator, SynthesizerTrn, SynthesizerTrnV3

noise_log = []
_randn, _randn_like = torch.randn, torch.randn_like


def randn(*a, **k):
    noise_log.append(_randn(*a, **k))
    return noise_log[-1]


def randn_like(x, **k):
    noise_log.append(_randn_like(x, **k))
    return noise_log[-1]


torch.randn, torch.randn_like = randn, randn_like

SOVITS = {
    "v2Pro": "v2Pro/s2Gv2Pro.pth", "v2ProPlus": "v2Pro/s2Gv2ProPlus.pth",
    "v4": "gsv-v4-pretrained/s2Gv4.pth",
    "v5turbo": "gsv-v5-pretrained/s2Gv5turbo.pth", "v5dev": "gsv-v5-pretrained/s2Gv5dev.pth",
}


def build_sovits(version):
    ckpt = load(SOVITS[version])
    hps = ckpt["config"]
    kwargs = dict(hps["model"], version=version, semantic_frame_rate="25hz")
    cls = SynthesizerTrn if "Pro" in version else SynthesizerTrnV3
    model = cls(hps["data"]["filter_length"] // 2 + 1, hps["train"]["segment_size"] // hps["data"]["hop_length"],
                n_speakers=hps["data"]["n_speakers"], **kwargs)
    print(version, model.load_state_dict(ckpt["weight"], strict=False))
    return model.float().eval()


prompt_cache = {}


def prompt_codes(model):
    return model.extract_latent(ssl)[0, 0]  # [T]


# ---------------------------------------------------------------- T2S
def run_t2s(prompt):
    from AR.models.t2s_model import Text2SemanticDecoder

    ckpt = load("s1v3.ckpt")
    t2s = Text2SemanticDecoder(config=ckpt["config"], top_k=3)
    t2s.load_state_dict({k[len("model."):]: v for k, v in ckpt["weight"].items()})
    t2s = t2s.float().eval()
    logits_log = []
    t2s.ar_predict_layer.register_forward_hook(lambda m, i, o: logits_log.append(o[0].clone()))
    phones = torch.tensor([ref_phones + tgt_phones])
    bert_all = torch.cat([common["ref_bert"], common["tgt_bert"]], 1)[None]
    torch.manual_seed(1234)
    result = list(t2s.infer_panel_naive(
        phones, torch.tensor([phones.shape[1]]), prompt[None], bert_all,
        top_k=15, top_p=1, temperature=1, repetition_penalty=1.35, early_stop_num=50 * 57))
    y, idx = result[-1]
    generated = y[0, -idx:] if idx > 0 else y[0, :0]
    print("t2s generated", idx, "tokens; steps", len(logits_log))
    save("t2s", {
        "phones": phones[0], "bert": bert_all[0], "prompt": prompt,
        "logits": torch.stack(logits_log),  # one row per decoding step, before any filtering
        "generated": generated,
    })
    return generated


for version in ["v2Pro", "v2ProPlus", "v5turbo", "v5dev", "v4"]:
    if not (want(version) or (version == "v2Pro" and want("t2s"))):
        continue
    model = build_sovits(version)
    codes = prompt_codes(model)
    g = {"prompt": codes}
    cached = os.path.join(out, "t2s.safetensors")
    if version == "v2Pro" and (want("t2s") or not os.path.exists(cached)):
        semantic = run_t2s(codes)
    else:
        from safetensors.torch import load_file
        semantic = load_file(cached)["generated"]
    g["semantic"] = semantic
    codes_in = semantic[None, None]
    text = torch.tensor([tgt_phones])
    if not want(version):
        continue

    if "Pro" in version:
        # Stage outputs.
        ge_ref = model.ref_enc(spec[:, :704], torch.ones(1, 1, spec.shape[2]))
        g["ge_ref"] = ge_ref
        ge = model.prelu(ge_ref + model.sv_emb(common["sv_emb"]).unsqueeze(-1))
        g["ge"] = ge
        ge512 = model.ge_to512(ge.transpose(2, 1)).transpose(2, 1)
        g["ge512"] = ge512
        quantized = F.interpolate(model.quantizer.decode(codes_in), scale_factor=2, mode="nearest")
        g["quantized"] = quantized
        x, m_p, logs_p, y_mask, _, _ = model.enc_p(
            quantized, torch.tensor([quantized.shape[2]]), text, torch.tensor([text.shape[1]]), ge512, 1)
        g["m_p"], g["logs_p"] = m_p, logs_p
        noise_log.clear()
        torch.manual_seed(1234)
        wav = model.decode(codes_in, text, spec, sv_emb=common["sv_emb"])
        assert len(noise_log) == 1
        g["noise"] = noise_log[0]
        z_p = m_p + noise_log[0] * torch.exp(logs_p) * 0.5
        g["z"] = model.flow(z_p, y_mask, g=ge, reverse=True)
        g["wav"] = wav[0, 0]
        # A second decode at another speed exercises the length change.
        noise_log.clear()
        g["wav_speed"] = model.decode(codes_in, text, spec, sv_emb=common["sv_emb"], speed=1.25)[0, 0]
        g["noise_speed"] = noise_log[0]
    else:
        prompt_phones = torch.tensor([ref_phones])
        fea_ref, ge = model.decode_encp(codes[None, None], prompt_phones, spec)
        fea_todo, _ = model.decode_encp(codes_in, text, spec, ge, 1)
        g["ge"], g["fea_ref"], g["fea_todo"] = ge, fea_ref, fea_todo
        mel2 = (mel_v4 + 12) / 14 * 2 - 1
        g["mel_ref_norm"] = mel2

        # One estimator call on fixed inputs.
        T = 96
        gen = torch.Generator().manual_seed(7)
        x = _randn(1, 100, T, generator=gen)
        cond = torch.zeros(1, 100, T)
        cond[..., :40] = mel2[..., :40]
        mu = torch.cat([fea_ref[..., :40], fea_todo[..., :56]], -1)
        t = torch.tensor([0.25])
        extra = {}
        if model.cfm.use_step_embedding:
            extra["dt_base_bootstrap"] = torch.tensor([1 / 8])
        v, text_emb, _ = model.cfm.estimator(x, cond, torch.tensor([T]), t, text0=mu, use_grad_ckpt=False,
                                             drop_audio_cond=False, drop_text=False, infer=True, **extra)
        g["dit_x"], g["dit_cond"], g["dit_mu"], g["dit_v"], g["dit_text_emb"] = x, cond, mu, v, text_emb
        neg, _, _ = model.cfm.estimator(x, cond, torch.tensor([T]), t, text0=mu, use_grad_ckpt=False,
                                        drop_audio_cond=True, drop_text=model.cfm.cfg_drop_text, infer=True, **extra)
        g["dit_v_neg"] = neg

        noise_log.clear()
        torch.manual_seed(1234)
        if version.startswith("v5"):
            from module.models_v5 import synthesize_v5_mel

            mel = synthesize_v5_mel(model, fea_ref, fea_todo, mel2)
        else:
            T_min = min(mel2.shape[2], fea_ref.shape[2])
            m2, fr = mel2[:, :, :T_min], fea_ref[:, :, :T_min]
            if T_min > 500:
                m2, fr, T_min = m2[:, :, -500:], fr[:, :, -500:], 500
            chunk_len, idx, parts = 1000 - T_min, 0, []
            while True:
                chunk = fea_todo[:, :, idx:idx + chunk_len]
                if chunk.shape[-1] == 0:
                    break
                idx += chunk_len
                fea = torch.cat([fr, chunk], 2).transpose(2, 1)
                res = model.cfm.inference(fea, torch.LongTensor([fea.size(1)]), m2, 32, inference_cfg_rate=0)
                res = res[:, :, m2.shape[2]:]
                m2, fr = res[:, :, -T_min:], chunk[:, :, -T_min:]
                parts.append(res)
            mel = torch.cat(parts, 2)
        for i, n in enumerate(noise_log):
            g[f"noise{i}"] = n
        g["mel"] = mel

        vocoder = Generator(initial_channel=100, resblock="1", resblock_kernel_sizes=[3, 7, 11],
                            resblock_dilation_sizes=[[1, 3, 5]] * 3, upsample_rates=[10, 6, 2, 2, 2],
                            upsample_initial_channel=512, upsample_kernel_sizes=[20, 12, 4, 4, 4],
                            gin_channels=0, is_bias=True)
        vocoder.remove_weight_norm()
        vdir = "gsv-v5-pretrained" if version.startswith("v5") else "gsv-v4-pretrained"
        print("vocoder", vocoder.load_state_dict(load(f"{vdir}/vocoder.pth")))
        vocoder = vocoder.float().eval()
        g["wav"] = vocoder((mel + 1) / 2 * 14 - 12)[0, 0]
    save(version, g)
    del model
