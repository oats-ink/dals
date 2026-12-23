#!/usr/bin/env python3
"""Gradient norm G_ell of each language's MASSIVE task loss at the pretrained model w0 (Lemma 1 of the ACL paper).

On the 200 parallel training utterances of the distance probe (the same source ids in every locale, as in
massive_lang_proxy.py), the mean token loss of the target parse is differentiated with respect to the query and value
projections of every layer (the weights LoRA adapts).  Reported per locale: the norm of the full-batch gradient (dense,
and projected on a fixed random rank-8 row-orthonormal A as LoRA's B factor sees it at initialization, where B = 0)
and the mean per-sequence loss at w0.  Usage: grad_norm_probe.py --model <dir> --data-dir <dir> --out <json>"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dals.centralized import collate, encode, load  # noqa: E402

LOCALES = ["zh-CN", "en-US", "id-ID", "th-TH", "de-DE", "sw-KE", "cy-GB", "am-ET"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--rank", type=int, default=8)
    args = ap.parse_args()
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=Path(args.model).exists())
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, local_files_only=Path(args.model).exists()).to(device)
    model.eval()
    targets = [m for n, m in model.named_modules() if n.endswith(("q_proj", "v_proj"))]
    for p in model.parameters():
        p.requires_grad_(False)
    for m in targets:
        m.weight.requires_grad_(True)
    g = torch.Generator().manual_seed(20261121)
    proj = [torch.linalg.qr(torch.randn(m.in_features, args.rank, generator=g))[0].to(device) for m in targets]
    en = load(Path(args.data_dir), ["en-US"])
    en = en[en.partition == "train"].set_index("id")
    ids = set(en.sample(n=args.n, random_state=20261028).index)
    out = {}
    for loc in LOCALES:
        frame = load(Path(args.data_dir), [loc])
        frame = frame[(frame.partition == "train") & frame.id.isin(ids)].reset_index(drop=True)
        rows = [encode(tok, r, 256) for r in frame.itertuples()]
        acc = [torch.zeros_like(m.weight, dtype=torch.float32) for m in targets]
        acc_seq = [torch.zeros_like(m.weight, dtype=torch.float32) for m in targets]
        seq_nll, n_tok = 0.0, 0
        for s in range(0, len(rows), args.micro_batch):
            chunk = rows[s : s + args.micro_batch]
            b = collate(chunk, tok.pad_token_id, device)
            logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
            labels = b["labels"][:, 1:]
            tok_nll = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), labels.reshape(-1),
                                      ignore_index=-100, reduction="none").view(labels.shape)
            per_seq_mean = tok_nll.sum(1) / (labels != -100).sum(1).clamp(min=1)
            loss = per_seq_mean.sum() / len(rows)  # mean over examples of the mean token loss (the training loss)
            model.zero_grad(set_to_none=True)
            loss.backward(retain_graph=True)
            for a, m in zip(acc, targets):
                a.add_(m.weight.grad.float())
            loss_seq = tok_nll.sum() / len(rows)  # mean over examples of the sequence loss (the unit of Delta)
            model.zero_grad(set_to_none=True)
            loss_seq.backward()
            for a, m in zip(acc_seq, targets):
                a.add_(m.weight.grad.float())
            seq_nll += float(tok_nll.detach().sum())
            n_tok += int((labels != -100).sum())
        dense = float(sum(a.pow(2).sum() for a in acc) ** 0.5)
        lora_b = float(sum((a @ q).pow(2).sum() for a, q in zip(acc, proj)) ** 0.5)
        dense_seq = float(sum(a.pow(2).sum() for a in acc_seq) ** 0.5)
        lora_b_seq = float(sum((a @ q).pow(2).sum() for a, q in zip(acc_seq, proj)) ** 0.5)
        out[loc] = {"grad_dense": dense, "grad_lora_b": lora_b, "grad_dense_seq": dense_seq, "grad_lora_b_seq": lora_b_seq, "nll_seq": seq_nll / len(rows),
                    "nll_tok": seq_nll / n_tok, "n": len(rows)}
        print(loc, json.dumps(out[loc]), flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
