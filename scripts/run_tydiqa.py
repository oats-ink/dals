#!/usr/bin/env python3
"""TyDi QA GoldP runs: a non-parallel task with poorly covered languages (Qwen2.5-1.5B, 9 languages x 2 clients,
6 clients per round).  Prepare the data first with scripts/prepare_tydiqa.py.

  --stage smoke     one FedIT run with fed_train.py --smoke (2 rounds of 2 steps, 16 dev / test questions per
                    language): checks data loading, memory at --max-length and the metric in a few minutes.
  --stage headroom  FedIT 50 rounds at each of --lrs and FedIT 100 rounds at --r100-lr, seed 361: does longer
                    training still help the poorly covered languages?  Read scripts/summarize_tydiqa.py before
                    starting the next stage.
  --stage dals      only if the headroom clears the bar: FedIT on a second seed, uniform 35 steps, DALS steps only
                    and DALS, seeds 361 and 362, at --lr (the better 50-round learning rate);
                    --with-baselines adds FedAvgM, MuLA-F and MuLA-F + DALS steps (the other rows of Table 2).

  nohup python scripts/run_tydiqa.py --stage headroom > runs/tydiqa_headroom.log 2>&1 &
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
RUNS = ROOT / "runs" / "tydiqa"
LOCALES = "ar-SA,bn-BD,en-US,fi-FI,id-ID,ko-KR,ru-RU,sw-KE,te-IN"
DALS_STEPS = ["--alloc-budget", "1.75", "--alloc-floor", "20", "--alloc-alpha", "1.0"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def base_cmd(args, lr: str, seed: int, rounds: int = 50) -> list[str]:
    return [
        PYTHON, "-m", "dals.fed_train",
        "--model", args.model, "--data-dir", args.data_dir, "--task", "tydiqa",
        "--locales", LOCALES, "--clients-per-locale", "2", "--sample", "6",
        "--rounds", str(rounds), "--local-steps", "20", "--batch-size", "16", "--micro-batch", str(args.micro_batch),
        "--lr", lr, "--max-length", str(args.max_length), "--rank", "8", "--alpha", "16",
        "--dev-per-locale", "64", "--train-per-locale", "5000", "--test-per-locale", "500",
        "--eval-every", "25", "--eval-batch", str(args.eval_batch), "--max-new-tokens", "48",
        "--proxies", "results/proxies_1p5b.jsonl", "--arm", "fedit", "--seed", str(seed),
    ]


def run_job(name: str, cmd: list[str], out_dir: Path) -> None:
    if (out_dir / "result.json").exists():
        log(f"SKIP (complete): {name}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "log.jsonl").unlink(missing_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    t0 = time.time()
    log(f"START: {name}")
    with (out_dir / "run.log").open("w") as lf:
        lf.write("CMD: " + " ".join(cmd) + "\n\n")
        lf.flush()
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
    ok = proc.returncode == 0 and (out_dir / "result.json").exists()
    log(f"DONE [{'OK' if ok else f'FAIL(rc={proc.returncode})'}] ({(time.time() - t0) / 60:.1f}m): {name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["smoke", "headroom", "dals"], required=True)
    ap.add_argument("--model", default="models/Qwen2.5-1.5B")
    ap.add_argument("--data-dir", default="data/tydiqa")
    ap.add_argument("--max-length", type=int, default=512, help="same value as prepare_tydiqa.py --max-length")
    ap.add_argument("--micro-batch", type=int, default=8, help="4 if 8 runs out of memory (same results)")
    ap.add_argument("--eval-batch", type=int, default=64)
    ap.add_argument("--lrs", default="3e-3,1e-3", help="headroom stage: learning rates of the 50-round FedIT runs")
    ap.add_argument("--r100-lr", default="3e-3", help="headroom stage: learning rate of the 100-round FedIT run")
    ap.add_argument("--lr", default="3e-3", help="dals stage: the better 50-round learning rate")
    ap.add_argument("--with-baselines", action="store_true")
    ap.add_argument("--workers", type=int, default=2, help="runs in parallel")
    args = ap.parse_args()

    jobs = []
    if args.stage == "smoke":
        out = RUNS / "smoke"
        shutil.rmtree(out, ignore_errors=True)
        jobs.append(("smoke", base_cmd(args, args.r100_lr, 361) + ["--smoke", "--out", str(out)], out))
    elif args.stage == "headroom":
        for lr in args.lrs.split(","):
            out = RUNS / f"fedit_base_lr{lr}_seed361"
            jobs.append((out.name, base_cmd(args, lr, 361) + ["--out", str(out)], out))
        out = RUNS / f"fedit_r100_lr{args.r100_lr}_seed361"
        jobs.append((out.name, base_cmd(args, args.r100_lr, 361, rounds=100) + ["--out", str(out)], out))
        jobs.sort(key=lambda j: "r100" not in j[0])  # longest run first
    else:
        variants = [("base", []), ("l35all", ["--local-steps", "35"]), ("lin175", DALS_STEPS),
                    ("poolEBlin175", DALS_STEPS + ["--personalize", "pool", "--pool-eb"])]
        if args.with_baselines:
            variants += [("mom03", ["--server-momentum", "0.3"]), ("mulaf", ["--personalize", "mulaf"]),
                         ("mulaflin175", DALS_STEPS + ["--personalize", "mulaf"])]
        for tag, extra in variants:
            for seed in (361, 362):
                out = RUNS / f"fedit_{tag}_lr{args.lr}_seed{seed}"  # seed 361 FedIT is reused from headroom
                # extra flags come after base_cmd's, and argparse keeps the last value (--local-steps 35)
                jobs.append((out.name, base_cmd(args, args.lr, seed) + extra + ["--out", str(out)], out))

    log(f"=== TyDi QA GoldP, stage {args.stage}: {len(jobs)} run(s), {args.workers} in parallel ===")
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for f in as_completed([ex.submit(run_job, n, c, d) for n, c, d in jobs]):
            f.result()
    log(f"=== stage {args.stage} complete; summarize with: python scripts/summarize_tydiqa.py ===")


if __name__ == "__main__":
    main()
