#!/usr/bin/env python3
"""Aya Dataset (Singh et al., ACL 2024) as a multilingual instruction-tuning task for the federated experiments.

Drop-in replacements for the MASSIVE helpers (load, encode, evaluate, prompt) used by fed_massive_parse.py --task aya:

  Instruction: <prompt, first 128 tokens>
  Response: <human-written response, first 256 tokens> EOS

Locales use the MASSIVE codes so the coverage proxy (parallel-sentence NLL on MASSIVE) applies unchanged.  The Aya test
split covers only seven languages, so every locale's held-out examples come from its train split: a fixed shuffle
(seed 20261029) puts 150 examples in test, 32 in dev and the rest in train.

Metric: bits per character of the reference response under the model (teacher forced; lower is better), so that the
federated bookkeeping, which treats larger as better, stores ``exact`` = -bits per character; on test, ``intent``
holds the chrF of the greedy response against the reference (open-ended responses, a secondary signal).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

LOCALE2LANG = {"en-US": "English", "zh-CN": "Simplified Chinese", "es-ES": "Spanish", "pt-PT": "Portuguese",
               "te-IN": "Telugu", "ta-IN": "Tamil", "am-ET": "Amharic", "ml-IN": "Malayalam", "ja-JP": "Japanese",
               "vi-VN": "Vietnamese", "ms-MY": "Standard Malay", "tr-TR": "Turkish", "ar-SA": "Standard Arabic"}
PROMPT_TOKENS = 128
RESPONSE_TOKENS = 256
TEST_PER_LANG, DEV_PER_LANG = 150, 32
_CACHE: dict = {}


def load(data_dir: Path, locales: list[str]) -> pd.DataFrame:
    path = next(Path(data_dir).rglob("train-00000-of-00001.parquet"))
    full = pd.read_parquet(path)
    frames = []
    for locale in locales:
        g = full[full.language == LOCALE2LANG[locale]].sample(frac=1.0, random_state=20261029).reset_index(drop=True)
        part = np.array(["train"] * len(g), dtype=object)
        part[:TEST_PER_LANG] = "test"
        part[TEST_PER_LANG : TEST_PER_LANG + DEV_PER_LANG] = "dev"
        frames.append(pd.DataFrame({"id": np.arange(len(g)), "locale": locale, "partition": part,
                                    "instruction": g.inputs.values, "response": g.targets.values}))
    return pd.concat(frames, ignore_index=True)


def _parts(tok):
    if id(tok) not in _CACHE:
        _CACHE[id(tok)] = (tok("Instruction: ", add_special_tokens=False).input_ids,
                           tok("\nResponse:", add_special_tokens=False).input_ids)
    return _CACHE[id(tok)]


def prompt_ids(tok, instruction: str) -> list[int]:
    head, tail = _parts(tok)
    return head + tok(instruction.strip(), add_special_tokens=False).input_ids[:PROMPT_TOKENS] + tail


def prompt(instruction: str) -> str:  # only used by the anchoring code path
    return f"Instruction: {instruction.strip()}\nResponse:"


def response_ids(tok, response: str) -> list[int]:
    return tok(" " + response.strip(), add_special_tokens=False).input_ids[:RESPONSE_TOKENS]


def encode(tok, row, max_length: int) -> tuple[list[int], list[int]]:
    p = prompt_ids(tok, row.instruction)
    t = response_ids(tok, row.response) + [tok.eos_token_id]
    ids = (p + t)[:max_length]
    labels = ([-100] * len(p) + t)[:max_length]
    return ids, labels


def _chrf(hyp: str, ref: str) -> float:
    from dals.tasks.xlsum import chrf
    return chrf(hyp, ref)


@torch.no_grad()
def evaluate(model, tok, frame: pd.DataFrame, batch_size: int, max_new_tokens: int, keep_records: bool) -> dict:
    model.eval()
    bpc = []
    for start in range(0, len(frame), 8):
        chunk = frame.iloc[start : start + 8]
        rows, chars = [], []
        for r in chunk.itertuples():
            p, t = prompt_ids(tok, r.instruction), response_ids(tok, r.response)
            rows.append((p + t, [-100] * len(p) + t))
            chars.append(max(1, len(tok.decode(t).strip())))
        width = max(len(i) for i, _ in rows)
        ids = torch.full((len(rows), width), tok.pad_token_id, dtype=torch.long)
        labels = torch.full((len(rows), width), -100, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for k, (i, l) in enumerate(rows):
            ids[k, : len(i)], labels[k, : len(l)], mask[k, : len(i)] = torch.tensor(i), torch.tensor(l), 1
        ids, labels, mask = ids.to(model.device), labels.to(model.device), mask.to(model.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids, attention_mask=mask).logits
        nll = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), labels[:, 1:], ignore_index=-100, reduction="none")
        per_seq = nll.sum(1).tolist()
        bpc.extend(s / c / math.log(2) for s, c in zip(per_seq, chars))
    chrfs, records = [np.nan] * len(frame), []
    if keep_records:  # greedy responses on the test set only (open-ended; a secondary signal)
        chrfs = []
        for start in range(0, len(frame), 32):
            chunk = frame.iloc[start : start + 32]
            ps = [prompt_ids(tok, t) for t in chunk.instruction]
            width = max(len(p) for p in ps)
            ids = torch.full((len(ps), width), tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(ps), width), dtype=torch.long)
            for k, p in enumerate(ps):
                ids[k, width - len(p) :], mask[k, width - len(p) :] = torch.tensor(p), 1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model.generate(input_ids=ids.to(model.device), attention_mask=mask.to(model.device),
                                     max_new_tokens=min(max_new_tokens, RESPONSE_TOKENS), do_sample=False,
                                     pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            texts = tok.batch_decode(out[:, width:], skip_special_tokens=True)
            for text, r in zip(texts, chunk.itertuples()):
                hyp = text.split("\nInstruction:")[0].strip()
                c = _chrf(hyp, r.response)
                chrfs.append(c)
                records.append({"locale": r.locale, "id": int(r.id), "chrf": c, "text": hyp[:300]})
    model.train()
    frame = frame.assign(bpc=bpc, chrf=chrfs)
    by_locale = {loc: {"exact": -float(g.bpc.mean()), "intent": float(np.nanmean(g.chrf)) / 100 if keep_records else None,
                       "bpc": float(g.bpc.mean()), "n": int(len(g))} for loc, g in frame.groupby("locale")}
    result = {"accuracy": -float(np.mean(bpc)), "intent_accuracy": float(np.nanmean(chrfs)) / 100 if keep_records else 0.0,
              "n": len(frame), "by_locale": by_locale}
    if keep_records:
        result["records"] = records
    return result
