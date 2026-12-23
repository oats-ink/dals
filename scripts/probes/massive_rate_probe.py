#!/usr/bin/env python3
"""Per-language convergence curves for the DALS allocation exponent (ACL draft, docs/acl/CALC_DERIVATION.md).

DALS sets local steps by minimizing sum_l E_l(T_l) under a budget on sum_l T_l.  At the optimum the marginal loss
reduction per step, -E_l'(T_l), is the same for every language, so how the optimal T_l scales with the distance
Delta_l (parallel-sentence NLL gap) is a property of the per-language convergence curves alone: exponent 1/2 is the
square-root rule (excess loss quadratic in parameter distance), exponent 1 the linear rule (excess loss linear in
distance).  This script measures those curves without any federated run.

For every locale in turn: a fresh LoRA adapter (rank 8, alpha 16, q_proj and v_proj, A Kaiming uniform, B zero, as
the federated FedIT arm) is trained on that locale's MASSIVE training data only, with the local recipe of a federated
client (AdamW, constant LR, no weight decay, gradient clipping 1.0, batches drawn without replacement, fresh
optimizer state every --reset-every steps).  The LR should be the federated LR times the retention rho of a client
update under averaging (rho ~ 0.18 with 6 clients per round): the global model moves a language by rho times its
clients' local steps, and the client LR itself (3e-3) is unstable when applied continuously to one language.  At each step of
--eval-at it records, on a fixed dev subset of that locale: the teacher-forced NLL of the parse summed over its tokens
(per sequence: mean and median) and per token, and the Frobenius norm of the adapter update sum_k ||scale B_k A_k||^2 (sqrt).

Usage:
  PYTHONPATH=src python scripts/acl_generation/massive_rate_probe.py --model <dir> --data-dir data/massive-1.0/data \
      --out runs/massive_rate_probe_20261031/seed361 --seed 361
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dals.centralized import LoRALinear, collate, encode, load, targets  # noqa: E402

EVAL_AT = "0,10,20,40,60,80,100,140,180,240,300,400,500,600,800,1000,1200"


@torch.no_grad()
def dev_loss(model, encoded: list, pad_id: int, device, batch: int) -> tuple[float, float, float]:
    model.eval()
    seq, tok_sum, n_tok = [], 0.0, 0
    for start in range(0, len(encoded), batch):
        b = collate(encoded[start : start + batch], pad_id, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
        labels = b["labels"][:, 1:]
        nll = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), labels, ignore_index=-100, reduction="none")
        seq.extend(nll.sum(1).tolist())
        tok_sum += float(nll.sum())
        n_tok += int((labels != -100).sum())
    model.train()
    return float(np.mean(seq)), tok_sum / n_tok, float(np.median(seq))


@torch.no_grad()
def update_norm(lora: list) -> float:
    return math.sqrt(sum(float(((m.scale * m.lora_b.float()) @ m.lora_a.float()).pow(2).sum()) for m in lora))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--locales", default="zh-CN,en-US,de-DE,th-TH,id-ID,sw-KE,am-ET,cy-GB")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--seed", type=int, default=361)
    ap.add_argument("--train-per-locale", type=int, default=5757)
    ap.add_argument("--dev-per-locale", type=int, default=256)
    ap.add_argument("--reset-every", type=int, default=20, help="fresh AdamW state every this many steps (0: never)")
    ap.add_argument("--eval-at", default=EVAL_AT)
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--smoke", action="store_true", help="two locales, eval at 0,5,10, 16 dev examples")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "status.json").exists():
        print("already complete", out)
        return
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    started = time.time()
    locales = args.locales.split(",")[:2] if args.smoke else args.locales.split(",")
    eval_at = [0, 5, 10] if args.smoke else [int(x) for x in args.eval_at.split(",")]
    dev_n = 16 if args.smoke else args.dev_per_locale

    data = load(Path(args.data_dir), locales)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=Path(args.model).exists())
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, local_files_only=Path(args.model).exists()).to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    lora = []
    for index, name, module in targets(model):
        m = LoRALinear(module, torch.zeros(args.rank, module.in_features), args.rank, args.alpha, train_a=True)
        setattr(model.model.layers[index].self_attn, name, m)
        lora.append(m)
    params = [p for m in lora for p in (m.lora_a, m.lora_b)]
    model.train()

    log = (out / "curves.jsonl").open("a")
    for locale in locales:
        frame = data[data.locale == locale]
        train = frame[frame.partition == "train"].sample(n=min(args.train_per_locale, int((frame.partition == "train").sum())),
                                                          random_state=20261029)
        dev = frame[frame.partition == "dev"].sample(n=dev_n, random_state=20261028)
        enc_train = [encode(tok, r, args.max_length) for r in train.itertuples()]
        enc_dev = [encode(tok, r, args.max_length) for r in dev.itertuples()]
        # Same initialization for every locale of a seed: only the data differ.
        torch.manual_seed(args.seed)
        with torch.no_grad():
            for m in lora:
                a = torch.empty(args.rank, m.lora_a.shape[1])
                nn.init.kaiming_uniform_(a, a=math.sqrt(5))
                m.lora_a.copy_(a.to(device))
                m.lora_b.zero_()
        rng = np.random.default_rng(args.seed)
        opt, recent = None, []
        for step in range(max(eval_at) + 1):
            if step in eval_at:
                seq, per_tok, med = dev_loss(model, enc_dev, tok.pad_token_id, device, args.eval_batch)
                row = {"locale": locale, "step": step, "dev_nll_seq": seq, "dev_nll_tok": per_tok, "dev_nll_median": med,
                       "update_norm": update_norm(lora), "train_loss": float(np.mean(recent)) if recent else None,
                       "seconds": round(time.time() - started, 1)}
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(json.dumps(row), flush=True)
                recent = []
            if step == max(eval_at):
                break
            if opt is None or (args.reset_every and step % args.reset_every == 0):
                opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
            idx = rng.choice(len(enc_train), size=args.batch_size, replace=False)
            n_tok = sum(sum(1 for t in enc_train[i][1] if t != -100) for i in idx)
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for m0 in range(0, len(idx), args.micro_batch):
                batch = collate([enc_train[i] for i in idx[m0 : m0 + args.micro_batch]], tok.pad_token_id, device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
                shift = logits[:, :-1].float()
                loss = F.cross_entropy(shift.reshape(-1, shift.shape[-1]), batch["labels"][:, 1:].reshape(-1),
                                       ignore_index=-100, reduction="sum") / n_tok
                loss.backward()
                loss_sum += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            recent.append(loss_sum)
    (out / "status.json").write_text(json.dumps({"status": "COMPLETE", "seconds": time.time() - started}))


if __name__ == "__main__":
    main()
