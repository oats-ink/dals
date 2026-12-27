#!/usr/bin/env python3
"""TyDi QA GoldP (Clark et al., TACL 2020) as a generation task for the federated experiments.  Drop-in replacements
for the MASSIVE helpers used by fed_train.py --task tydiqa:

  Passage: <gold passage, cut to its first --ctx-tokens tokens by scripts/prepare_tydiqa.py>
  Question: <question>
  Answer: <answer span> EOS

Unlike MASSIVE, the task is not parallel: native speakers wrote each language's questions about articles of that
language's Wikipedia.  Partitions come from scripts/prepare_tydiqa.py: training questions whose answer lies inside the
cut passage, a fixed held-out slice of them as dev, and the official validation split as test.  Locales use the
MASSIVE codes so the coverage proxy (results/proxies_1p5b.jsonl) applies unchanged.  Metric: SQuAD v1.1 token F1,
maximized over gold answers (the scorer XTREME uses for TyDi QA GoldP), per locale, stored in ``exact``; ``intent``
holds exact match.
"""

from __future__ import annotations

import json
import re
import string
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

LOCALE2CODE = {"ar-SA": "ar", "bn-BD": "bn", "en-US": "en", "fi-FI": "fi", "id-ID": "id", "ko-KR": "ko",
               "ru-RU": "ru", "sw-KE": "sw", "te-IN": "te"}
_PUNCT = set(string.punctuation)
_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize_answer(s: str) -> str:
    """SQuAD v1.1 normalization: lower-case, drop ASCII punctuation and English articles, collapse whitespace."""
    s = "".join(ch for ch in s.lower() if ch not in _PUNCT)
    return " ".join(_ARTICLES.sub(" ", s).split())


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    same = sum((Counter(p) & Counter(g)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def exact_match(pred: str, gold: str) -> bool:
    return normalize_answer(pred) == normalize_answer(gold)


def load(data_dir: Path, locales: list[str]) -> pd.DataFrame:
    frames = []
    for locale in locales:
        code = LOCALE2CODE[locale]
        for part in ("train", "dev", "test"):
            g = pd.read_parquet(Path(data_dir) / code / f"{part}.parquet")
            frames.append(pd.DataFrame({"id": g["id"].to_numpy(), "locale": locale, "partition": part,
                                        "text": g["context"].to_numpy(), "question": g["question"].to_numpy(),
                                        "target": g["target"].to_numpy(), "answers": g["answers"].to_numpy()}))
    return pd.concat(frames, ignore_index=True)


def prompt(text: str, question: str = "") -> str:
    return f"Passage: {' '.join(text.split())}\nQuestion: {' '.join(question.split())}\nAnswer:"


def encode(tok, row, max_length: int) -> tuple[list[int], list[int]]:
    p = tok(prompt(row.text, row.question), add_special_tokens=False).input_ids
    t = tok(" " + " ".join(row.target.split()) + tok.eos_token, add_special_tokens=False).input_ids
    ids = (p + t)[:max_length]  # prepare_tydiqa.py drops training questions that would be cut here
    labels = ([-100] * len(p) + t)[:max_length]
    return ids, labels


@torch.no_grad()
def evaluate(model, tok, frame: pd.DataFrame, batch_size: int, max_new_tokens: int, keep_records: bool) -> dict:
    model.eval()
    tok.padding_side = "left"
    prompts = [prompt(t, q) for t, q in zip(frame.text, frame.question)]
    golds = [json.loads(a) for a in frame.answers]
    locales = frame.locale.tolist()
    f1, em, preds = np.zeros(len(frame)), np.zeros(len(frame), dtype=bool), [""] * len(frame)
    order = np.argsort([len(p) for p in prompts], kind="stable")[::-1]  # longest first: less padding, early OOM
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id,
                                 eos_token_id=tok.eos_token_id)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, text in zip(idx, texts):
            preds[i] = text.split("\n")[0].strip()
            f1[i] = max(token_f1(preds[i], g) for g in golds[i])
            em[i] = any(exact_match(preds[i], g) for g in golds[i])
    tok.padding_side = "right"
    model.train()
    frame = frame.assign(f1=f1, em=em)
    by_locale = {loc: {"exact": float(g.f1.mean()), "intent": float(g.em.mean()), "n": int(len(g))}
                 for loc, g in frame.groupby("locale")}
    result = {"accuracy": float(np.mean([v["exact"] for v in by_locale.values()])), "intent_accuracy": float(em.mean()),
              "n": len(frame), "by_locale": by_locale}
    if keep_records:
        ids = frame.id.tolist()
        result["records"] = [{"locale": locales[i], "id": int(ids[i]), "exact": bool(em[i]), "f1": float(f1[i]),
                              "text": preds[i][:300]} for i in range(len(frame))]
    return result
