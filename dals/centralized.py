#!/usr/bin/env python3
"""Headroom check for frozen-A LoRA on a task the base model cannot already solve (ACL follow-up, development).

The GSM8K check (gsm8k_headroom.py) is uninformative: Qwen2.5-1.5B starts at 0.45 nats per answer token and every
arm saturates its dev accuracy within the first epoch, so the adapter only learns the output format.  Here the
model must learn a new output language: MASSIVE semantic parsing, generated as text,

  Utterance: wake me up at five am this week
  Parse: alarm_set | wake me up at [time : five am] [date : this week]

over several locales at once (60 intents, 55 slot types, bracket syntax, non-Latin scripts).  Same model, LoRA
placement (every q_proj / v_proj, rank 8, alpha 16), optimizer and arms as the GSM8K check:

  full        A (Kaiming uniform, as in PEFT) and B are trained
  random      A frozen: random row-orthonormal rows (the FFA-LoRA arm of the WWW paper); only B is trained
  focus       A frozen: top-r generalized eigenvectors of (Gbar^T Gbar, Sigma_x + ridge), A Sigma_x A^T = c^2 I
  gradenergy  A frozen: top-r eigenvectors of Gbar^T Gbar (row-orthonormal), the LoRA-GA-style energy basis

Learning rates are selected on the official MASSIVE dev partition (a fixed stratified subset); the test partition
is evaluated once per run.  The loss covers the parse tokens only.  Metric: exact match of intent and bracketed
utterance (the MASSIVE paper's exact-match accuracy), plus intent accuracy, per locale and pooled.

Usage:
  PYTHONPATH=src python scripts/acl_generation/massive_parse_headroom.py --model <dir> \
      --data-dir data/massive-1.0/data --out runs/massive_parse/focus_lr1e-3 --arm focus --lr 1e-3
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from dals.basis import generalized_top_rows, orthonormalize_rows, scale_to_reference, top_eigen_rows


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, a: torch.Tensor, rank: int, alpha: float, train_a: bool):
        super().__init__()
        self.base = base
        self.lora_a = nn.Parameter(a.float().to(base.weight.device), requires_grad=train_a)
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * F.linear(F.linear(x, self.lora_a), self.lora_b)


def targets(model) -> list[tuple[int, str, nn.Linear]]:
    out = []
    for index, layer in enumerate(model.model.layers):
        out.append((index, "q_proj", layer.self_attn.q_proj))
        out.append((index, "v_proj", layer.self_attn.v_proj))
    return out


def norm(text: str) -> str:
    return " ".join(text.split())


def prompt(utt: str) -> str:
    return f"Utterance: {norm(utt)}\nParse:"


def target(intent: str, annot: str) -> str:
    return f" {intent} | {norm(annot)}"


def parse(text: str) -> tuple[str, str]:
    line = text.split("\n")[0]
    intent, _, annot = line.partition("|")
    return norm(intent), norm(annot)


def encode(tok, row, max_length: int) -> tuple[list[int], list[int]]:
    p = tok(prompt(row.utt), add_special_tokens=False).input_ids
    t = tok(target(row.intent, row.annot_utt) + tok.eos_token, add_special_tokens=False).input_ids
    ids = (p + t)[:max_length]
    labels = ([-100] * len(p) + t)[:max_length]
    return ids, labels


def collate(batch, pad_id: int, device) -> dict[str, torch.Tensor]:
    width = max(len(ids) for ids, _ in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for row, (i, l) in enumerate(batch):
        ids[row, : len(i)] = torch.tensor(i)
        labels[row, : len(l)] = torch.tensor(l)
        mask[row, : len(i)] = 1
    return {"input_ids": ids.to(device), "labels": labels.to(device), "attention_mask": mask.to(device)}


def load(data_dir: Path, locales: list[str]) -> pd.DataFrame:
    frames = []
    for locale in locales:
        frame = pd.read_json(data_dir / f"{locale}.jsonl", lines=True)
        frames.append(frame[["id", "locale", "partition", "intent", "utt", "annot_utt"]])
    return pd.concat(frames, ignore_index=True)


@torch.no_grad()
def evaluate(model, tok, frame: pd.DataFrame, batch_size: int, max_new_tokens: int, keep_records: bool) -> dict:
    model.eval()
    tok.padding_side = "left"
    hits, intents, records = [], [], []
    for start in range(0, len(frame), batch_size):
        chunk = frame.iloc[start : start + batch_size]
        enc = tok([prompt(u) for u in chunk.utt], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for text, row in zip(texts, chunk.itertuples()):
            intent, annot = parse(text)
            ok_intent = intent == row.intent
            ok = ok_intent and annot == norm(row.annot_utt)
            hits.append(ok)
            intents.append(ok_intent)
            if keep_records:
                records.append({"locale": row.locale, "id": int(row.id), "exact": bool(ok), "intent": bool(ok_intent),
                                "text": text[:300]})
    tok.padding_side = "right"
    model.train()
    frame = frame.assign(exact=hits, intent_ok=intents)
    by_locale = {loc: {"exact": float(g.exact.mean()), "intent": float(g.intent_ok.mean()), "n": int(len(g))}
                 for loc, g in frame.groupby("locale")}
    result = {"accuracy": float(np.mean(hits)), "intent_accuracy": float(np.mean(intents)), "n": len(frame),
              "by_locale": by_locale}
    if keep_records:
        result["records"] = records
    return result


def statistics_bases(model, tok, rows: list, rank: int, ridge: float, batch_size: int, device, energy: bool):
    """Exact Gbar (mean gradient of the parse loss) and Sigma_x (token second moment of the q/v input)."""
    mods = targets(model)
    layers = sorted({index for index, _, _ in mods})
    seconds = {i: None for i in layers}
    tokens = {i: 0 for i in layers}
    mask_box: dict[str, torch.Tensor] = {}

    def hook(index):
        def fn(_module, inputs):
            x = inputs[0].detach().double()
            m = mask_box["mask"].to(x.dtype).unsqueeze(-1)
            flat = (x * m).reshape(-1, x.shape[-1])
            gram = flat.T @ flat
            seconds[index] = gram if seconds[index] is None else seconds[index] + gram
            tokens[index] += int(mask_box["mask"].sum().item())
        return fn

    handles = [module.register_forward_pre_hook(hook(index)) for index, name, module in mods if name == "q_proj"]
    weights = [module.weight for _, _, module in mods]
    for w in weights:
        w.requires_grad_(True)
    sums = [torch.zeros_like(w, dtype=torch.float64) for w in weights]
    model.eval()
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        batch = collate(chunk, tok.pad_token_id, device)
        mask_box["mask"] = batch["attention_mask"]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**batch).loss
        for total, g in zip(sums, torch.autograd.grad(loss, weights)):
            total += g.double() * len(chunk)
    for h in handles:
        h.remove()
    for w in weights:
        w.requires_grad_(False)
    model.train()
    print(json.dumps({"event": "statistics_done", "examples": len(rows), "time": time.strftime("%H:%M:%S")}), flush=True)
    bases, diag = [], []
    for (index, name, module), total in zip(mods, sums):
        gbar = (total / len(rows)).cpu()
        sigma = (seconds[index] / tokens[index]).cpu()
        if energy:
            r, values = top_eigen_rows(gbar.T @ gbar, rank)
        else:
            r, values = generalized_top_rows(gbar.T @ gbar, sigma, rank, ridge)
            r = scale_to_reference(r, sigma)
        k = r @ sigma @ r.T
        ev = torch.linalg.eigvalsh(0.5 * (k + k.T))
        diag.append({"layer": index, "module": name, "kappa": float(ev[-1] / ev[0]),
                     "energy_ratio": float(torch.trace(k)) / (rank * float(torch.trace(sigma)) / sigma.shape[0]),
                     "top_values": [float(v) for v in values[: 2 * rank]], "gbar_fro2": float((gbar * gbar).sum())})
        bases.append(r.float())
    print(json.dumps({"event": "bases_done", "time": time.strftime("%H:%M:%S")}), flush=True)
    return bases, diag


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", choices=["full", "random", "focus", "gradenergy"], required=True)
    ap.add_argument("--locales", default="en-US,de-DE,sw-KE,th-TH")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--seed", type=int, default=361)
    ap.add_argument("--basis-seed", type=int, default=20260910)
    ap.add_argument("--dev-per-locale", type=int, default=125)
    ap.add_argument("--train-per-locale", type=int, default=None, help="subsample the train partition per locale")
    ap.add_argument("--test-per-locale", type=int, default=None, help="subsample the test partition per locale")
    ap.add_argument("--evals-per-epoch", type=int, default=2)
    ap.add_argument("--calib", type=int, default=512)
    ap.add_argument("--ridge", type=float, default=1e-3)
    ap.add_argument("--eval-batch", type=int, default=128)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--smoke", action="store_true", help="20 updates, 16 dev / test examples per locale")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "status.json").exists() and json.loads((out / "status.json").read_text()).get("status") == "COMPLETE":
        print("already complete", out)
        return
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    started = time.time()

    locales = args.locales.split(",")
    data = load(Path(args.data_dir), locales)
    train = data[data.partition == "train"]
    if args.train_per_locale:
        # Fixed across seeds and arms, like the dev subset.
        train = train.groupby("locale", group_keys=False).apply(
            lambda g: g.sample(n=min(args.train_per_locale, len(g)), random_state=20261029))
    train = train.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    # The dev subset is fixed across seeds and arms so learning-rate selection compares like with like.
    dev = (data[data.partition == "dev"].groupby("locale", group_keys=False)
           .apply(lambda g: g.sample(n=min(args.dev_per_locale, len(g)), random_state=20261028))
           .reset_index(drop=True))
    test = data[data.partition == "test"]
    if args.test_per_locale:
        test = test.groupby("locale", group_keys=False).apply(
            lambda g: g.sample(n=min(args.test_per_locale, len(g)), random_state=20261030))
    test = test.reset_index(drop=True)
    if args.smoke:
        dev = dev.groupby("locale", group_keys=False).head(16).reset_index(drop=True)
        test = test.groupby("locale", group_keys=False).head(16).reset_index(drop=True)

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=Path(args.model).exists())
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, local_files_only=Path(args.model).exists()).to(device)
    for p in model.parameters():
        p.requires_grad_(False)

    log = (out / "log.jsonl").open("a")
    mods = targets(model)
    encoded = [encode(tok, row, args.max_length) for row in train.itertuples()]
    if args.arm in ("focus", "gradenergy"):
        calib = np.random.default_rng(args.seed + 1).choice(len(encoded), size=min(args.calib, len(encoded)), replace=False)
        bases, diag = statistics_bases(model, tok, [encoded[i] for i in calib], args.rank, args.ridge, 8, device,
                                       energy=args.arm == "gradenergy")
        (out / "basis_diagnostics.json").write_text(json.dumps(diag, indent=1))
    for k, (index, name, module) in enumerate(mods):
        if args.arm == "full":
            a = torch.empty(args.rank, module.in_features)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        elif args.arm == "random":
            g = torch.Generator().manual_seed(args.basis_seed + k)
            a = orthonormalize_rows(torch.randn(args.rank, module.in_features, generator=g, dtype=torch.float64)).float()
        else:
            a = bases[k]
        setattr(model.model.layers[index].self_attn, name,
                LoRALinear(module, a, args.rank, args.alpha, train_a=args.arm == "full"))
    params = [p for p in model.parameters() if p.requires_grad]
    print(json.dumps({"event": "training_start", "train": len(encoded), "time": time.strftime("%H:%M:%S")}), flush=True)
    (out / "trainable.json").write_text(json.dumps({"trainable_parameters": sum(p.numel() for p in params)}))
    steps_per_epoch = len(encoded) // args.batch_size
    total = 20 if args.smoke else steps_per_epoch * args.epochs
    eval_every = max(1, steps_per_epoch // args.evals_per_epoch)
    warmup = max(1, int(args.warmup * total))
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup))))
    order_rng = np.random.default_rng(args.seed)
    dev_curve = []
    model.train()
    step = 0
    while step < total:
        order = order_rng.permutation(len(encoded))
        for start in range(0, len(order) - args.batch_size + 1, args.batch_size):
            if step >= total:
                break
            idx = order[start : start + args.batch_size]
            opt.zero_grad(set_to_none=True)
            n_tok = sum(sum(1 for t in encoded[i][1] if t != -100) for i in idx)
            loss_sum = 0.0
            for m0 in range(0, len(idx), args.micro_batch):
                batch = collate([encoded[i] for i in idx[m0 : m0 + args.micro_batch]], tok.pad_token_id, device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
                shift = logits[:, :-1].float()
                labels = batch["labels"][:, 1:]
                loss = F.cross_entropy(shift.reshape(-1, shift.shape[-1]), labels.reshape(-1), ignore_index=-100,
                                       reduction="sum") / n_tok
                loss.backward()
                loss_sum += float(loss)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 25 == 0 or step == total:
                log.write(json.dumps({"step": step, "loss": loss_sum, "lr": sched.get_last_lr()[0]}) + "\n")
                log.flush()
            if (not args.smoke and step % eval_every == 0) or step == total:
                d = last_dev = evaluate(model, tok, dev, args.eval_batch, args.max_new_tokens, keep_records=False)
                dev_curve.append({"step": step, "accuracy": d["accuracy"], "intent_accuracy": d["intent_accuracy"]})
                log.write(json.dumps({"step": step, "dev_accuracy": d["accuracy"], "dev_intent": d["intent_accuracy"]}) + "\n")
                log.flush()
    result = {"arm": args.arm, "lr": args.lr, "steps": total, "dev_curve": dev_curve, "dev": last_dev,
              "test": evaluate(model, tok, test, args.eval_batch, args.max_new_tokens, keep_records=True)}
    # Final adapters (a few MB) for offline analysis: how far a trained A moves, and towards which subspace.
    torch.save({f"{index}.{name}": {"a": getattr(model.model.layers[index].self_attn, name).lora_a.detach().cpu(),
                                    "b": getattr(model.model.layers[index].self_attn, name).lora_b.detach().cpu()}
                for index, name, _ in mods}, out / "adapters.pt")
    result["seconds"] = time.time() - started
    (out / "result.json").write_text(json.dumps(result, indent=1))
    (out / "status.json").write_text(json.dumps({"status": "COMPLETE", "dev": result["dev"]["accuracy"],
                                                 "test": result["test"]["accuracy"], "seconds": result["seconds"]}))
    print(json.dumps({"arm": args.arm, "lr": args.lr, "dev": result["dev"]["accuracy"], "test": result["test"]["accuracy"]}))


if __name__ == "__main__":
    main()
