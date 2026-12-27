#!/usr/bin/env python3
"""Prepare TyDi QA GoldP (Clark et al., TACL 2020) for fed_train.py --task tydiqa.

Input (--src): either the secondary_task parquet files of the Hugging Face dataset google-research-datasets/tydiqa
(secondary_task/train-*.parquet, secondary_task/validation-*.parquet), or the original SQuAD-format files
tydiqa-goldp-v1.1-train.json and tydiqa-goldp-v1.1-dev/*.json.

Every passage is cut to its first --ctx-tokens tokens of the model's tokenizer, and a question is kept only if one of
its gold answers lies inside the cut passage; training questions whose full sequence (prompt, answer, EOS) would
exceed --max-length are dropped as well, so fed_train.py never truncates a target.  --dev-per-locale kept training
questions per language are held out as dev; the official validation split is the test set.  Writes
<out>/<code>/{train,dev,test}.parquet and <out>/stats.json, and prints per-language length statistics (keep rates
for several context budgets) so the budget can be chosen before any training run.

  PYTHONPATH=. python scripts/prepare_tydiqa.py --src data/tydiqa_raw --model models/Qwen2.5-1.5B --out data/tydiqa
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

LANG2CODE = {"arabic": "ar", "bengali": "bn", "english": "en", "finnish": "fi", "indonesian": "id", "korean": "ko",
             "russian": "ru", "swahili": "sw", "telugu": "te"}
BUDGETS = (256, 320, 384, 448, 512)


def language_of(qid: str) -> str:
    return qid.split("-", 1)[0].lower()


def cut_position(context: str, offsets: list[tuple[int, int]], k: int) -> int:
    """Character position where the first k tokens of the passage end (the whole passage if it is shorter)."""
    return len(context) if len(offsets) <= k else offsets[k - 1][1]


def answer_inside(context: str, texts: list[str], starts: list[int], cut: int) -> list[str]:
    """Gold answers whose span ends inside context[:cut]; a span whose offset does not match the text falls back to
    the first occurrence of the text in the passage."""
    inside = []
    for text, start in zip(texts, starts):
        if not text:
            continue
        if not (0 <= start and context[start : start + len(text)] == text):
            start = context.find(text)
        if 0 <= start and start + len(text) <= cut:
            inside.append(text)
    return inside


def read_split(src: Path, split: str) -> list[dict]:
    files = sorted(src.rglob(f"{split}-*.parquet")) or sorted(src.rglob(f"{split}*.parquet"))
    rows = []
    if files:
        import pandas as pd

        for f in files:
            for r in pd.read_parquet(f).itertuples():
                rows.append({"qid": r.id, "context": r.context, "question": r.question,
                             "texts": [str(t) for t in r.answers["text"]],
                             "starts": [int(s) for s in r.answers["answer_start"]]})
        return rows
    key = "train" if split == "train" else "dev"
    for f in sorted(p for p in src.rglob("*.json") if key in p.name and "goldp" in p.name.lower()):
        for article in json.loads(f.read_text(encoding="utf-8"))["data"]:
            for para in article["paragraphs"]:
                for qa in para["qas"]:
                    rows.append({"qid": qa["id"], "context": para["context"], "question": qa["question"],
                                 "texts": [a["text"] for a in qa["answers"]],
                                 "starts": [int(a["answer_start"]) for a in qa["answers"]]})
    if not rows:
        raise SystemExit(f"no {split} files under {src}: expected secondary_task/{split}-*.parquet or GoldP json")
    return rows


def quantile(xs: list[int], q: float) -> int:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--model", required=True, help="tokenizer that defines the context budget")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx-tokens", type=int, default=384)
    ap.add_argument("--max-length", type=int, default=512, help="fed_train.py --max-length")
    ap.add_argument("--dev-per-locale", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20261228)
    args = ap.parse_args()

    import pandas as pd
    from transformers import AutoTokenizer

    from dals.tasks.tydiqa import prompt

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=Path(args.model).exists())
    out = Path(args.out)
    stats, kept = {}, {}
    for split in ("train", "validation"):
        rows = [r for r in read_split(Path(args.src), split) if language_of(r["qid"]) in LANG2CODE]
        enc = tok([r["context"] for r in rows], add_special_tokens=False, return_offsets_mapping=True)
        q_len = [len(x) for x in tok([r["question"] for r in rows], add_special_tokens=False).input_ids]
        a_len = [len(x) for x in tok([" " + r["texts"][0] for r in rows], add_special_tokens=False).input_ids]
        for r, offs, ql, al in zip(rows, enc["offset_mapping"], q_len, a_len):
            r["ctx_tokens"], r["q_tokens"], r["a_tokens"] = len(offs), ql, al
            r["fits"] = {k: bool(answer_inside(r["context"], r["texts"], r["starts"],
                                               cut_position(r["context"], offs, k))) for k in BUDGETS + (args.ctx_tokens,)}
            cut = cut_position(r["context"], offs, args.ctx_tokens)
            r["cut"], r["inside"] = r["context"][:cut], answer_inside(r["context"], r["texts"], r["starts"], cut)
        by_lang = {}
        for r in rows:
            by_lang.setdefault(language_of(r["qid"]), []).append(r)
        for lang, rs in sorted(by_lang.items()):
            s = stats.setdefault(LANG2CODE[lang], {})
            s[split] = {"n": len(rs), "ctx_p50": quantile([r["ctx_tokens"] for r in rs], 0.5),
                        "ctx_p90": quantile([r["ctx_tokens"] for r in rs], 0.9),
                        "q_p90": quantile([r["q_tokens"] for r in rs], 0.9),
                        "a_p90": quantile([r["a_tokens"] for r in rs], 0.9),
                        "keep": {str(k): round(sum(r["fits"][k] for r in rs) / len(rs), 3) for k in BUDGETS}}
            keep = [r for r in rs if r["inside"]]
            if split == "train":  # a training target is the first gold answer inside the cut passage
                keep = [dict(r, target=r["inside"][0]) for r in keep]
                p_len = [len(x) for x in tok([prompt(r["cut"], r["question"]) for r in keep],
                                             add_special_tokens=False).input_ids]
                t_len = [len(x) for x in tok([" " + " ".join(r["target"].split()) + tok.eos_token for r in keep],
                                             add_special_tokens=False).input_ids]
                too_long = [p + t > args.max_length for p, t in zip(p_len, t_len)]
                s[split]["dropped_max_length"] = int(sum(too_long))
                keep = [r for r, x in zip(keep, too_long) if not x]
            else:
                keep = [dict(r, target=r["inside"][0]) for r in keep]
            s[split]["kept"] = len(keep)
            kept[(LANG2CODE[lang], split)] = keep

    rng = random.Random(args.seed)
    for (code, split), keep in sorted(kept.items()):
        parts = {"test": keep} if split == "validation" else {}
        if split == "train":
            order = list(range(len(keep)))
            rng.shuffle(order)
            dev_ids = set(order[: args.dev_per_locale])
            parts = {"dev": [r for i, r in enumerate(keep) if i in dev_ids],
                     "train": [r for i, r in enumerate(keep) if i not in dev_ids]}
        for part, rs in parts.items():
            (out / code).mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"id": list(range(len(rs))), "qid": [r["qid"] for r in rs], "context": [r["cut"] for r in rs],
                          "question": [r["question"] for r in rs], "target": [r["target"] for r in rs],
                          "answers": [json.dumps(r["inside"] if part != "test" else r["texts"], ensure_ascii=False)
                                      for r in rs]}).to_parquet(out / code / f"{part}.parquet", index=False)
            stats[code][f"written_{part}"] = len(rs)
    (out / "stats.json").write_text(json.dumps({"args": vars(args), "languages": stats}, indent=1))

    head = f"{'lang':<5}{'split':<11}{'n':>6}{'ctx50':>7}{'ctx90':>7}{'q90':>5}{'a90':>5}" + "".join(
        f"{'k' + str(k):>7}" for k in BUDGETS) + f"{'kept':>7}"
    print(head)
    for code, s in sorted(stats.items()):
        for split in ("train", "validation"):
            v = s[split]
            print(f"{code:<5}{split:<11}{v['n']:>6}{v['ctx_p50']:>7}{v['ctx_p90']:>7}{v['q_p90']:>5}{v['a_p90']:>5}"
                  + "".join(f"{v['keep'][str(k)]:>7.2f}" for k in BUDGETS) + f"{v['kept']:>7}")
    print(f"\ncontext budget {args.ctx_tokens} tokens, max length {args.max_length}; written per language "
          "(train / dev / test):")
    print("  " + ", ".join(f"{c} {s.get('written_train', 0)}/{s.get('written_dev', 0)}/{s.get('written_test', 0)}"
                           for c, s in sorted(stats.items())))


if __name__ == "__main__":
    main()
