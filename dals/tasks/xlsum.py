#!/usr/bin/env python3
"""XL-Sum (Hasan et al., Findings of ACL 2021) as a second task for the low-resource federated experiments.

Drop-in replacements for the MASSIVE helpers of massive_parse_headroom.py (load, encode, evaluate, prompt), so that
fed_massive_parse.py --task xlsum runs the same federated protocol on one-sentence news summarization:

  Article: <first --article-tokens tokens of the article>
  Summary: <reference summary> EOS

Locales use the MASSIVE codes so that the coverage proxy (parallel-sentence NLL on MASSIVE) applies unchanged; XL-Sum
has no German, so French takes its place.  The metric is sentence-level chrF (character 1-6-grams, beta 2, whitespace
removed; Popovic 2015), which works across scripts; ``exact`` holds chrF / 100 so the federated code's per-locale
bookkeeping is unchanged, and ``intent`` holds character-unigram F1 as a second score.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

LOCALE2LANG = {"en-US": "english", "zh-CN": "chinese_simplified", "fr-FR": "french", "th-TH": "thai",
               "id-ID": "indonesian", "sw-KE": "swahili", "am-ET": "amharic", "cy-GB": "welsh"}
ARTICLE_TOKENS = 320
SUMMARY_TOKENS = 96
_TOK_CACHE: dict = {}


def load(data_dir: Path, locales: list[str]) -> pd.DataFrame:
    frames = []
    for locale in locales:
        lang = LOCALE2LANG[locale]
        for split, part in (("train", "train"), ("val", "dev"), ("test", "test")):
            path = next(Path(data_dir, lang).rglob(f"{lang}_{split}.jsonl"))
            rows = [json.loads(line) for line in open(path)]
            frame = pd.DataFrame({"id": [r["id"] for r in rows], "text": [r["text"] for r in rows],
                                  "summary": [r["summary"] for r in rows]})
            frame["locale"], frame["partition"] = locale, part
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _parts(tok):
    key = id(tok)
    if key not in _TOK_CACHE:
        _TOK_CACHE[key] = (tok("Article: ", add_special_tokens=False).input_ids,
                           tok("\nSummary:", add_special_tokens=False).input_ids)
    return _TOK_CACHE[key]


def prompt_ids(tok, text: str) -> list[int]:
    head, tail = _parts(tok)
    body = tok(" ".join(text.split()), add_special_tokens=False).input_ids[:ARTICLE_TOKENS]
    return head + body + tail


def prompt(text: str) -> str:  # only used by the anchoring code path, which this task does not use
    return f"Article: {' '.join(text.split())}\nSummary:"


def encode(tok, row, max_length: int) -> tuple[list[int], list[int]]:
    p = prompt_ids(tok, row.text)
    t = tok(" " + " ".join(row.summary.split()), add_special_tokens=False).input_ids[:SUMMARY_TOKENS] + [tok.eos_token_id]
    ids = (p + t)[:max_length]
    labels = ([-100] * len(p) + t)[:max_length]
    return ids, labels


def _ngrams(s: str, n: int) -> Counter:
    return Counter(s[i : i + n] for i in range(len(s) - n + 1))


def chrf(hyp: str, ref: str, order: int = 6, beta: float = 2.0) -> float:
    hyp, ref = "".join(hyp.split()), "".join(ref.split())
    precs, recs = [], []
    for n in range(1, order + 1):
        h, r = _ngrams(hyp, n), _ngrams(ref, n)
        if not h or not r:
            continue
        overlap = sum((h & r).values())
        precs.append(overlap / sum(h.values()))
        recs.append(overlap / sum(r.values()))
    if not precs:
        return 0.0
    p, r = float(np.mean(precs)), float(np.mean(recs))
    if p + r == 0:
        return 0.0
    return 100 * (1 + beta ** 2) * p * r / (beta ** 2 * p + r)


def char_f1(hyp: str, ref: str) -> float:
    h, r = Counter("".join(hyp.split())), Counter("".join(ref.split()))
    overlap = sum((h & r).values())
    if not overlap:
        return 0.0
    p, rc = overlap / sum(h.values()), overlap / sum(r.values())
    return 2 * p * rc / (p + rc)


@torch.no_grad()
def evaluate(model, tok, frame: pd.DataFrame, batch_size: int, max_new_tokens: int, keep_records: bool) -> dict:
    model.eval()
    scores, f1s, records = [], [], []
    batch_size = max(1, min(batch_size, 32))
    for start in range(0, len(frame), batch_size):
        chunk = frame.iloc[start : start + batch_size]
        ids = [prompt_ids(tok, t) for t in chunk.text]
        width = max(len(i) for i in ids)
        input_ids = torch.full((len(ids), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(ids), width), dtype=torch.long)
        for row, i in enumerate(ids):  # left padding
            input_ids[row, width - len(i) :] = torch.tensor(i)
            mask[row, width - len(i) :] = 1
        input_ids, mask = input_ids.to(model.device), mask.to(model.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(input_ids=input_ids, attention_mask=mask, max_new_tokens=min(max_new_tokens, SUMMARY_TOKENS),
                                 do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        texts = tok.batch_decode(out[:, width:], skip_special_tokens=True)
        for text, row in zip(texts, chunk.itertuples()):
            hyp = text.split("\n")[0].strip()
            c, f = chrf(hyp, row.summary), char_f1(hyp, row.summary)
            scores.append(c)
            f1s.append(f)
            if keep_records:
                records.append({"locale": row.locale, "id": str(row.id), "chrf": c, "text": hyp[:300]})
    model.train()
    frame = frame.assign(chrf=scores, cf1=f1s)
    by_locale = {loc: {"exact": float(g.chrf.mean()) / 100, "intent": float(g.cf1.mean()), "n": int(len(g))}
                 for loc, g in frame.groupby("locale")}
    result = {"accuracy": float(np.mean(scores)) / 100, "intent_accuracy": float(np.mean(f1s)), "n": len(frame),
              "by_locale": by_locale}
    if keep_records:
        result["records"] = records
    return result
