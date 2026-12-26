#!/usr/bin/env python3
"""Bidirectional position-swap blind LLM-as-a-Judge evaluation for Aya / Aya 1k test generations.

Evaluates pairwise response quality (Method 1 vs Method 2) using a local open-weight judge LLM
(e.g., Qwen3-32B or Gemma-3-12B-IT) with strict bidirectional position swapping:
  - Pass 1: Assistant A = Method 1, Assistant B = Method 2
  - Pass 2: Assistant A = Method 2, Assistant B = Method 1
A method wins only when BOTH passes agree consistently (A then B for Method 1; B then A for Method 2);
all ties or order-inconsistent verdicts count as Tie.

Usage:
  python scripts/eval/aya_llm_judge.py \
    --judge ~/models/Qwen3-32B \
    --aya-dir data/aya_dataset/data \
    --run1 aya_saved/runs/fed_aya2_20261030/fedit_poolEBlin175_lr3e-3_seed361/result.json \
    --run2 aya_saved/runs/fed_aya2_20261030/fedit_base_lr3e-3_seed361/result.json \
    --name1 DALS --name2 FedIT \
    --low-locales ms-MY,tr-TR,te-IN,ta-IN \
    --out runs/aya_judge/aya3600_dals_vs_fedit_seed361_qwen32b.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dals.tasks.aya import LOCALE2LANG, load as load_aya  # noqa: E402

SYSTEM_PROMPT = (
    "You are an impartial, expert multilingual evaluator. Compare two candidate responses "
    "(Assistant A and Assistant B) to a user instruction in the target language, using the "
    "human reference response as a quality anchor.\n"
    "Judge based on: (1) factual accuracy and task completion, (2) responding in the correct "
    "target language with natural fluency, and (3) helpfulness and absence of repetition or gibberish.\n"
    "Output ONLY a single verdict line in the exact format:\n"
    "VERDICT: A\n"
    "or\n"
    "VERDICT: B\n"
    "or\n"
    "VERDICT: TIE"
)


def build_user_prompt(lang_name: str, instruction: str, reference: str, resp_a: str, resp_b: str) -> str:
    return (
        f"Target Language: {lang_name}\n\n"
        f"[Instruction]\n{instruction[:600]}\n\n"
        f"[Reference Response]\n{reference[:800]}\n\n"
        f"[Assistant A]\n{resp_a[:800]}\n\n"
        f"[Assistant B]\n{resp_b[:800]}\n\n"
        "Which assistant response is better? Reply with ONLY 'VERDICT: A', 'VERDICT: B', or 'VERDICT: TIE'."
    )


def parse_verdict(text: str) -> tuple[str, bool]:
    # Strip any accidental <think>...</think> blocks
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"VERDICT\s*:\s*(A|B|TIE)\b", clean, flags=re.I)
    if m:
        return m.group(1).upper(), True
    first = clean.splitlines()[0].strip().upper() if clean else ""
    if first in ("A", "B", "TIE"):
        return first, True
    if re.search(r"\bASSISTANT\s+A\b", clean, flags=re.I) and not re.search(r"\bASSISTANT\s+B\b", clean, flags=re.I):
        return "A", True
    if re.search(r"\bASSISTANT\s+B\b", clean, flags=re.I) and not re.search(r"\bASSISTANT\s+A\b", clean, flags=re.I):
        return "B", True
    return "TIE", False


@torch.no_grad()
def run_batched(model, tok, prompts: list[str], batch_size: int, max_new_tokens: int) -> tuple[list[str], int]:
    verdicts = []
    parse_fails = 0
    t0 = time.time()
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=2048)
        enc = {k: v.to(model.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        gen = out[:, enc["input_ids"].shape[1] :]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        for t in texts:
            v, ok = parse_verdict(t)
            verdicts.append(v)
            if not ok:
                parse_fails += 1
        if start == 0:
            print(f"  sample raw outputs: {[t.strip()[:60] for t in texts[:3]]}", flush=True)
        if (start // batch_size) % 10 == 0 or start + batch_size >= len(prompts):
            print(f"  judged {min(start + batch_size, len(prompts))}/{len(prompts)} ({time.time() - t0:.1f}s, parse_fails={parse_fails})", flush=True)
    return verdicts, parse_fails


def summarize(records: list[dict], subset_locales: set[str] | None = None) -> dict:
    sub = [r for r in records if subset_locales is None or r["locale"] in subset_locales]
    c = Counter(r["final"] for r in sub)
    n = len(sub)
    w1, w2, tie = c["WIN1"], c["WIN2"], c["TIE"]
    dec = w1 + w2
    pval = float(binomtest(w1, dec, 0.5, alternative="two-sided").pvalue) if dec > 0 else 1.0
    return {
        "n": n,
        "win1": w1,
        "win2": w2,
        "tie": tie,
        "win1_rate": round(100.0 * w1 / max(n, 1), 2),
        "win2_rate": round(100.0 * w2 / max(n, 1), 2),
        "tie_rate": round(100.0 * tie / max(n, 1), 2),
        "win1_excl_tie": round(100.0 * w1 / max(dec, 1), 2),
        "net_margin_pct": round(100.0 * (w1 - w2) / max(n, 1), 2),
        "p_value": pval,
    }


def eval_pair(model, tok, aya_dir: Path, run1: Path, run2: Path, name1: str, name2: str,
              low_locales: list[str], batch_size: int, max_new_tokens: int, out_path: Path, judge_name: str,
              limit: int = 0) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        print("Already complete:", out_path, flush=True)
        return
    r1 = json.loads(run1.read_text())["test"]["records"]
    r2 = json.loads(run2.read_text())["test"]["records"]
    map1 = {(x["locale"], int(x["id"])): x["text"] for x in r1}
    map2 = {(x["locale"], int(x["id"])): x["text"] for x in r2}
    locales = sorted({x["locale"] for x in r1} & {x["locale"] for x in r2})
    low_set = set(low_locales)
    high_set = set(locales) - low_set

    df = load_aya(aya_dir, locales)
    test_df = df[df.partition == "test"].reset_index(drop=True)
    items = []
    for row in test_df.itertuples():
        key = (row.locale, int(row.id))
        if key in map1 and key in map2:
            items.append((row.locale, int(row.id), str(row.instruction), str(row.response), map1[key], map2[key]))
    if limit > 0:
        items = items[:limit]
    print(f"[{name1} vs {name2}] Loaded {len(items)} matched test pairs across {len(locales)} locales.", flush=True)

    def fmt(user_msg: str) -> str:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except Exception:
            try:
                return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception:
                # Models without system role (e.g., Gemma)
                msgs2 = [{"role": "user", "content": SYSTEM_PROMPT + "\n\n" + user_msg}]
                return tok.apply_chat_template(msgs2, tokenize=False, add_generation_prompt=True)

    prompts_ab, prompts_ba = [], []
    for loc, _id, inst, ref, t1, t2 in items:
        lang_name = LOCALE2LANG.get(loc, loc)
        prompts_ab.append(fmt(build_user_prompt(lang_name, inst, ref, t1, t2)))
        prompts_ba.append(fmt(build_user_prompt(lang_name, inst, ref, t2, t1)))

    t0 = time.time()
    print(f"  Pass 1 ({name1}=A, {name2}=B)...", flush=True)
    v_ab, pf1 = run_batched(model, tok, prompts_ab, batch_size, max_new_tokens)
    print(f"  Pass 2 ({name2}=A, {name1}=B)...", flush=True)
    v_ba, pf2 = run_batched(model, tok, prompts_ba, batch_size, max_new_tokens)

    records = []
    consistent = 0
    for (loc, idx, _, _, _, _), a1, a2 in zip(items, v_ab, v_ba):
        if a1 == "A" and a2 == "B":
            final = "WIN1"
            consistent += 1
        elif a1 == "B" and a2 == "A":
            final = "WIN2"
            consistent += 1
        elif a1 == "TIE" and a2 == "TIE":
            final = "TIE"
            consistent += 1
        else:
            final = "TIE"
        records.append({"locale": loc, "id": idx, "pass_ab": a1, "pass_ba": a2, "final": final})

    summary = {
        "judge": judge_name,
        "name1": name1,
        "name2": name2,
        "n_pairs": len(records),
        "parse_fails": pf1 + pf2,
        "position_consistency_pct": round(100.0 * consistent / max(len(records), 1), 2),
        "all": summarize(records),
        "high": summarize(records, high_set),
        "low": summarize(records, low_set),
        "by_locale": {loc: summarize(records, {loc}) for loc in locales},
        "seconds": round(time.time() - t0, 1),
        "records": records,
    }
    out_path.write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("judge", "name1", "name2", "position_consistency_pct", "all", "high", "low")}, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True, help="Local path or HF ID of judge model")
    ap.add_argument("--aya-dir", required=True)
    ap.add_argument("--jobs-json", default="", help="JSON list of {run1, run2, name1, name2, low_locales, out} to run in one model load")
    ap.add_argument("--run1", default="", help="result.json of Method 1 (e.g. DALS)")
    ap.add_argument("--run2", default="", help="result.json of Method 2 (e.g. FedIT)")
    ap.add_argument("--name1", default="DALS")
    ap.add_argument("--name2", default="FedIT")
    ap.add_argument("--low-locales", default="", help="Comma-separated low-coverage locales")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="Optional max items per pair for quick smoke test")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.jobs_json:
        jobs = json.loads(Path(args.jobs_json).read_text())
    else:
        jobs = [{"run1": args.run1, "run2": args.run2, "name1": args.name1, "name2": args.name2,
                 "low_locales": args.low_locales, "out": args.out}]

    pending = [j for j in jobs if not Path(j["out"]).exists()]
    if not pending:
        print("All jobs already complete!")
        return

    local_only = Path(args.judge).exists()
    tok = AutoTokenizer.from_pretrained(args.judge, local_files_only=local_only)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    cfg = AutoConfig.from_pretrained(args.judge, local_files_only=local_only)
    if getattr(cfg, "model_type", "") == "gemma3" and AutoModelForImageTextToText is not None:
        model = AutoModelForImageTextToText.from_pretrained(
            args.judge,
            dtype=torch.bfloat16,
            device_map="auto",
            local_files_only=local_only,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.judge,
            dtype=torch.bfloat16,
            device_map="auto",
            local_files_only=local_only,
        )
    model.eval()
    judge_name = Path(args.judge).name

    for j in pending:
        eval_pair(
            model, tok, Path(args.aya_dir), Path(j["run1"]), Path(j["run2"]),
            j["name1"], j["name2"], j["low_locales"].split(","),
            args.batch_size, args.max_new_tokens, Path(j["out"]), judge_name,
            limit=args.limit,
        )


if __name__ == "__main__":
    main()
