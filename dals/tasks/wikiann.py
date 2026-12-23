#!/usr/bin/env python3
"""WikiANN named-entity recognition (Pan et al., ACL 2017; Rahimi et al., ACL 2019 splits) as a generation task for the
federated experiments.  Drop-in replacements for the MASSIVE helpers used by fed_massive_parse.py --task wikiann:

  Sentence: <tokens joined by spaces; Chinese characters joined without>
  Entities: [PER : ...] [LOC : ...] ... EOS          (" none" when the sentence has no entity)

Partitions: the official train split (the federated script subsamples it), validation as dev, test as test.  Locales
use the MASSIVE codes so the coverage proxy applies unchanged.  Metric: entity-level micro F1 per locale (type and
span must both match), stored in ``exact``; ``intent`` holds sentence-level exact match of the entity list.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

LOCALE2CODE = {"en-US": "en", "de-DE": "de", "zh-CN": "zh", "id-ID": "id", "cy-GB": "cy", "ta-IN": "ta", "ml-IN": "ml",
               "hy-AM": "hy"}
TAGS = {1: "PER", 2: "PER", 3: "ORG", 4: "ORG", 5: "LOC", 6: "LOC"}
ENTITY = re.compile(r"\[(PER|ORG|LOC)\s*:\s*([^\]]+?)\s*\]")


def _join(tokens, locale: str) -> str:
    return ("" if locale == "zh-CN" else " ").join(tokens)


def _entities(tokens, tags, locale: str) -> list[tuple[str, str]]:
    out, cur, typ = [], [], None
    for tok, tag in zip(tokens, tags):
        if tag in (1, 3, 5) or (tag in (2, 4, 6) and TAGS[tag] != typ):
            if cur:
                out.append((typ, _join(cur, locale)))
            cur, typ = [tok], TAGS[tag]
        elif tag in (2, 4, 6):
            cur.append(tok)
        else:
            if cur:
                out.append((typ, _join(cur, locale)))
            cur, typ = [], None
    if cur:
        out.append((typ, _join(cur, locale)))
    return out


def load(data_dir: Path, locales: list[str]) -> pd.DataFrame:
    frames = []
    for locale in locales:
        code = LOCALE2CODE[locale]
        for split, part in (("train", "train"), ("validation", "dev"), ("test", "test")):
            g = pd.read_parquet(Path(data_dir) / code / f"{split}.parquet")
            ents = [_entities(list(t), list(n), locale) for t, n in zip(g.tokens, g.ner_tags)]
            frames.append(pd.DataFrame({"id": np.arange(len(g)), "locale": locale, "partition": part,
                                        "text": [_join(list(t), locale) for t in g.tokens],
                                        "target": [" ".join(f"[{a} : {b}]" for a, b in e) or "none" for e in ents]}))
    return pd.concat(frames, ignore_index=True)


def prompt(text: str) -> str:
    return f"Sentence: {' '.join(text.split())}\nEntities:"


def encode(tok, row, max_length: int) -> tuple[list[int], list[int]]:
    p = tok(prompt(row.text), add_special_tokens=False).input_ids
    t = tok(" " + row.target + tok.eos_token, add_special_tokens=False).input_ids
    ids = (p + t)[:max_length]
    labels = ([-100] * len(p) + t)[:max_length]
    return ids, labels


def _norm(span: str, locale: str) -> str:
    return "".join(span.split()) if locale == "zh-CN" else " ".join(span.split())


def _set(text: str, locale: str) -> Counter:
    return Counter((t, _norm(s, locale)) for t, s in ENTITY.findall(text))


@torch.no_grad()
def evaluate(model, tok, frame: pd.DataFrame, batch_size: int, max_new_tokens: int, keep_records: bool) -> dict:
    model.eval()
    tok.padding_side = "left"
    tp, fp, fn, exact, records = [], [], [], [], []
    for start in range(0, len(frame), batch_size):
        chunk = frame.iloc[start : start + batch_size]
        enc = tok([prompt(t) for t in chunk.text], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id,
                                 eos_token_id=tok.eos_token_id)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for text, row in zip(texts, chunk.itertuples()):
            line = text.split("\n")[0]
            pred, gold = _set(line, row.locale), _set(row.target, row.locale)
            hit = sum((pred & gold).values())
            tp.append(hit)
            fp.append(sum(pred.values()) - hit)
            fn.append(sum(gold.values()) - hit)
            exact.append(pred == gold)
            if keep_records:
                records.append({"locale": row.locale, "id": int(row.id), "exact": bool(pred == gold), "text": line[:300]})
    tok.padding_side = "right"
    model.train()
    frame = frame.assign(tp=tp, fp=fp, fn=fn, em=exact)

    def f1(g) -> float:
        t, p, n = g.tp.sum(), g.fp.sum(), g.fn.sum()
        return float(2 * t / (2 * t + p + n)) if (2 * t + p + n) else 1.0

    by_locale = {loc: {"exact": f1(g), "intent": float(g.em.mean()), "n": int(len(g))} for loc, g in frame.groupby("locale")}
    result = {"accuracy": float(np.mean([v["exact"] for v in by_locale.values()])), "intent_accuracy": float(np.mean(exact)),
              "n": len(frame), "by_locale": by_locale}
    if keep_records:
        result["records"] = records
    return result
