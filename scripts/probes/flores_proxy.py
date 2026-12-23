#!/usr/bin/env python3
"""The distance proxy of massive_lang_proxy.py on FLORES-200 (NLLB Team, 2022) instead of MASSIVE: a different domain
(Wikimedia articles rather than voice-assistant commands) and professional translation rather than localization.
For the first --n sentences of devtest, which are translations of one another, it reports per language the same
fields as massive_lang_proxy.py (nll_token, nll_char, fertility against the English sentence on the same line), so
that the distance Delta = nll_token * fertility - min over languages is computed identically.

Usage: flores_proxy.py --model <dir> --flores <flores200_dataset dir> --out <dir> [--locales ...] [--n 200]"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from massive_lang_proxy import sequence_nll  # noqa: E402
from dals.centralized import collate  # noqa: E402

CODE = {"zh-CN": "zho_Hans", "en-US": "eng_Latn", "de-DE": "deu_Latn", "th-TH": "tha_Thai", "id-ID": "ind_Latn",
        "sw-KE": "swh_Latn", "am-ET": "amh_Ethi", "cy-GB": "cym_Latn", "ja-JP": "jpn_Jpan", "ru-RU": "rus_Cyrl",
        "fr-FR": "fra_Latn", "hi-IN": "hin_Deva", "fi-FI": "fin_Latn", "ta-IN": "tam_Taml", "mn-MN": "khk_Cyrl",
        "my-MM": "mya_Mymr", "ml-IN": "mal_Mlym", "hy-AM": "hye_Armn", "te-IN": "tel_Telu", "ms-MY": "zsm_Latn",
        "tr-TR": "tur_Latn", "vi-VN": "vie_Latn", "pt-PT": "por_Latn", "es-ES": "spa_Latn"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--flores", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--locales", default=",".join(CODE))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--max-length", type=int, default=256)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=Path(args.model).exists())
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, local_files_only=Path(args.model).exists()).to(device)
    model.eval()

    def lines(locale):
        return (Path(args.flores) / "devtest" / f"{CODE[locale]}.devtest").read_text(encoding="utf-8").splitlines()[: args.n]

    en_tokens = [len(tok(s, add_special_tokens=False).input_ids) for s in lines("en-US")]
    rows = []
    for locale in args.locales.split(","):
        sents = lines(locale)
        seqs, chars, fert = [], [], []
        for s, e in zip(sents, en_tokens):
            t = tok(" " + " ".join(s.split()) + tok.eos_token, add_special_tokens=False).input_ids[: args.max_length]
            seqs.append(([tok.eos_token_id] + t, [-100] + t))
            chars.append(len(" ".join(s.split())))
            fert.append(len(tok(s, add_special_tokens=False).input_ids) / max(1, e))
        total, count = [], []
        for start in range(0, len(seqs), args.batch):
            s_, c_ = sequence_nll(model, collate(seqs[start : start + args.batch], tok.pad_token_id, device))
            total.extend(s_.tolist())
            count.extend(c_.tolist())
        rows.append({"locale": locale, "n": len(sents), "nll_token": float(np.sum(total) / np.sum(count)),
                     "nll_char": float(np.sum(total) / sum(chars)), "fertility": float(np.mean(fert))})
        print(json.dumps(rows[-1]), flush=True)
    (out / "proxies.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    main()
