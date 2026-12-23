#!/usr/bin/env python3
"""Cross-lingual alignment of the task representation before and after federated fine-tuning.

For 300 MASSIVE test utterances that are translations of one another (unseen in training), each language's prompt
"Utterance: u\\nParse:" is encoded and the hidden state at the last prompt token (where the model starts to decode
the intent) is taken at the middle and the final layer.  Per language and model state (the base model, and the base
model with each saved global adapter), it reports
  retrieval  share of sentences whose nearest English sentence (cosine, after removing each language's mean vector)
             is their own translation
  cosine     mean cosine between a sentence and its English translation (same centering)

Usage: massive_alignment.py --model <dir> --data-dir <massive data> --out <csv> --runs <run dir> [...]"""
import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dals.centralized import LoRALinear, load, prompt, targets  # noqa: E402


@torch.no_grad()
def states(model, tok, texts, layers, device, batch=16):
    out = {l: [] for l in layers}
    for i in range(0, len(texts), batch):
        enc = tok([prompt(t) for t in texts[i : i + batch]], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hs = model(**enc, output_hidden_states=True).hidden_states
        for l in layers:
            out[l].append(hs[l][:, -1].float().cpu())  # left padding: the last position is the last prompt token
    return {l: torch.cat(v) for l, v in out.items()}


def align(x: torch.Tensor, en: torch.Tensor):
    x = x - x.mean(0, keepdim=True)
    en = en - en.mean(0, keepdim=True)
    x = torch.nn.functional.normalize(x, dim=1)
    en = torch.nn.functional.normalize(en, dim=1)
    sim = x @ en.T
    return float((sim.argmax(1) == torch.arange(len(x))).float().mean()), float(sim.diag().mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--locales", default="zh-CN,en-US,de-DE,th-TH,id-ID,sw-KE,am-ET,cy-GB")
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()
    locales = args.locales.split(",")
    data = load(Path(args.data_dir), locales)
    test = data[data.partition == "test"]
    ids = test[test.locale == "en-US"].sample(n=args.n, random_state=20261103).id.tolist()
    texts = {l: test[test.locale == l].set_index("id").loc[ids].utt.tolist() for l in locales}
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=Path(args.model).exists())
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, local_files_only=Path(args.model).exists()).to(device)
    model.eval()
    n_layers = model.config.num_hidden_layers
    layers = [n_layers // 2, n_layers]
    mods = {}
    for index, name, module in targets(model):
        m = LoRALinear(module, torch.zeros(8, module.in_features), 8, 16.0, train_a=False)
        setattr(model.model.layers[index].self_attn, name, m)
        mods[f"{index}.{name}"] = m
    def put(path: Path | None) -> None:
        with torch.no_grad():
            if path is None:
                for m in mods.values():
                    m.lora_b.zero_()
                return
            saved = torch.load(path)
            for key, m in mods.items():
                m.lora_a.data = saved[key]["a"].to(device).float()
                m.lora_b.data = saved[key]["b"].to(device).float()
                m.scale = saved[key]["scale"]

    rows = []
    for run in ["base"] + args.runs:
        # A run with language residuals (adapters_shared.pt, adapters_<locale>.pt) is read twice: every language with the
        # shared adapter only, and every language with its own adapter (shared + residual).
        variants = [("", None)] if run == "base" else (
            [("", lambda l, r=run: Path(r) / "adapters.pt")] if (Path(run) / "adapters.pt").exists() else
            [("/shared", lambda l, r=run: Path(r) / "adapters_shared.pt"),
             ("/language", lambda l, r=run: Path(r) / f"adapters_{l}.pt")])
        for suffix, path_of in variants:
            reps = {}
            for l in locales:
                put(None if path_of is None else path_of(l))
                reps[l] = states(model, tok, texts[l], layers, device)
            for layer in layers:
                for l in locales:
                    r, c = align(reps[l][layer], reps["en-US"][layer])
                    rows.append({"run": ("base" if run == "base" else Path(run).name) + suffix, "layer": layer,
                                 "locale": l, "retrieval": r, "cosine": c})
            print(run + suffix, "done", flush=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
