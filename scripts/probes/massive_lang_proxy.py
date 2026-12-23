#!/usr/bin/env python3
"""Per-locale resource proxies for MASSIVE at the pretrained model (forward passes only; ACL follow-up).

For each locale, on a fixed sample of train utterances (the same source ids in every locale, so the text is
parallel up to localization):

  nll_token  mean per-token negative log-likelihood of the utterance under the base LM (no prompt)
  nll_char   total NLL of the utterance divided by its number of characters (comparable across tokenizers)
  fertility  tokens of the utterance / tokens of the English utterance with the same id
  task_loss  per-token loss of the parse target given the parse prompt (the training loss at step 0)

Used to test whether the cost of freezing A grows with how poorly the base model covers a language.

Usage:
  PYTHONPATH=src python scripts/acl_generation/massive_lang_proxy.py --model <dir> \
      --data-dir data/massive-1.0/data --out runs/massive_lang_proxy_20261028
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dals.centralized import collate, encode, load  # noqa: E402


@torch.no_grad()
def sequence_nll(model, batch) -> tuple[torch.Tensor, torch.Tensor]:
    """Summed NLL and token count of the labelled positions, per sequence."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    shift = logits[:, :-1].float()
    labels = batch["labels"][:, 1:]
    nll = F.cross_entropy(shift.transpose(1, 2), labels, ignore_index=-100, reduction="none")
    mask = labels != -100
    return (nll * mask).sum(1), mask.sum(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-locale", type=int, default=200)
    ap.add_argument("--batch", type=int, default=2, help="small: the FP32 logits of a batch are materialized")
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--locales", default=None, help="comma-separated subset (default: every locale file)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    data_dir = Path(args.data_dir)
    locales = sorted(p.stem for p in data_dir.glob("*.jsonl"))
    if args.locales:
        locales = [l for l in args.locales.split(",") if l in locales]
    try:
        tok = AutoTokenizer.from_pretrained(args.model, local_files_only=Path(args.model).exists())
    except (ValueError, ImportError):  # Mistral v0.3: add_prefix_space forces a rebuild from the SentencePiece model;
        tok = AutoTokenizer.from_pretrained(args.model, local_files_only=Path(args.model).exists(), add_prefix_space=None)  # tokenizer.json has it
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, local_files_only=Path(args.model).exists()).to(device)
    model.eval()
    en = load(data_dir, ["en-US"])
    en = en[en.partition == "train"].set_index("id")
    ids = en.sample(n=args.per_locale, random_state=20261028).index
    en_tokens = {i: len(tok(en.loc[i].utt, add_special_tokens=False).input_ids) for i in ids}
    done_path = out / "proxies.jsonl"
    rows = [json.loads(line) for line in done_path.open()] if done_path.exists() else []
    done = {r["locale"] for r in rows}
    for locale in locales:
        if locale in done:
            continue
        frame = load(data_dir, [locale])
        frame = frame[(frame.partition == "train") & frame.id.isin(ids)].reset_index(drop=True)
        utt_rows, task_rows, chars, fert = [], [], [], []
        for r in frame.itertuples():
            t = tok(" " + " ".join(r.utt.split()) + tok.eos_token, add_special_tokens=False).input_ids[: args.max_length]
            utt_rows.append(([tok.eos_token_id] + t, [-100] + t))
            task_rows.append(encode(tok, r, args.max_length))
            chars.append(len(" ".join(r.utt.split())))
            fert.append(len(tok(r.utt, add_special_tokens=False).input_ids) / max(1, en_tokens[r.id]))
        res = {}
        for key, seqs in (("utt", utt_rows), ("task", task_rows)):
            total, count = [], []
            for start in range(0, len(seqs), args.batch):
                s, c = sequence_nll(model, collate(seqs[start : start + args.batch], tok.pad_token_id, device))
                total.extend(s.tolist())
                count.extend(c.tolist())
            res[key] = (np.array(total), np.array(count))
        rows.append({"locale": locale, "n": len(frame),
                     "nll_token": float(res["utt"][0].sum() / res["utt"][1].sum()),
                     "nll_char": float(res["utt"][0].sum() / sum(chars)),
                     "fertility": float(np.mean(fert)),
                     "task_loss": float(res["task"][0].sum() / res["task"][1].sum())})
        print(json.dumps(rows[-1]), flush=True)
        with done_path.open("a") as h:
            h.write(json.dumps(rows[-1]) + "\n")
        torch.cuda.empty_cache()
    (out / "proxies.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
