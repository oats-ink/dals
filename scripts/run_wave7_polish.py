#!/usr/bin/env python3
"""Wave 7 targeted Main-conference polish ablations (chained cleanly after Waves 5 & 6):
  7a. MASSIVE-16 Residuals + two-level (54/20) [3 seeds] -> Table 5 Prop. 1 vs two-level with residuals
  7b. WikiANN 1.5B with --pool-auto switch [2 seeds]     -> Table 2 auto-guard coverage (no dashes)
  7c. MASSIVE-small (n=500) FedIT / DALS / Auto-Guard [2 seeds] -> independent-task small-data validation
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
RUNS = ROOT / "runs" / "boost" / "wave7_polish"

M16_LOCALES = "zh-CN,en-US,ja-JP,ru-RU,fr-FR,id-ID,th-TH,de-DE,hi-IN,fi-FI,ta-IN,sw-KE,mn-MN,my-MM,cy-GB,am-ET"
M8_LOCALES = "en-US,de-DE,zh-CN,id-ID,th-TH,sw-KE,cy-GB,am-ET"
WIKI_LOCALES = "en-US,de-DE,zh-CN,id-ID,cy-GB,ta-IN,ml-IN,hy-AM"


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def run_job(name: str, cmd: list[str], out_dir: Path) -> None:
    if (out_dir / "result.json").exists():
        log(f"SKIP (complete): {name}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "log.jsonl").exists():
        (out_dir / "log.jsonl").unlink(missing_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["TF_CPP_MIN_LOG_LEVEL"] = "3"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    t0 = time.time()
    log(f"START: {name}")
    with (out_dir / "run.log").open("w") as lf:
        lf.write("CMD: " + " ".join(cmd) + "\n\n")
        lf.flush()
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    st = "OK" if proc.returncode == 0 and (out_dir / "result.json").exists() else f"FAIL(rc={proc.returncode})"
    log(f"DONE [{st}] ({dt/60:.1f}m): {name}")


def run_parallel(jobs: list[tuple[str, list[str], Path]], max_workers: int = 2) -> None:
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(run_job, n, c, d) for n, c, d in jobs]
        for f in as_completed(futs):
            f.result()


def main() -> None:
    log("=== WAVE 7: Main-Conference Targeted Polish Ablations ===")
    jobs = []
    # 7a: MASSIVE-16 Residuals + two-level (54/20), 3 seeds (exact Table 5 config)
    for s in (361, 362, 363):
        out = RUNS / f"lang16_poolEBl54cov_seed{s}"
        cmd = [
            PYTHON, "-m", "dals.fed_train",
            "--model", "models/Qwen2.5-1.5B", "--data-dir", "data/massive-1.0/data", "--task", "massive",
            "--locales", M16_LOCALES, "--clients-per-locale", "2", "--sample", "12",
            "--rounds", "50", "--local-steps", "20", "--low-coverage-steps", "54",
            "--batch-size", "16", "--micro-batch", "8", "--lr", "3e-3",
            "--max-length", "256", "--rank", "8", "--alpha", "16",
            "--dev-per-locale", "32", "--train-per-locale", "5757", "--test-per-locale", "500",
            "--eval-every", "10", "--eval-batch", "128", "--max-new-tokens", "128",
            "--proxies", "results/proxies_1p5b.jsonl", "--arm", "fedit",
            "--personalize", "pool", "--pool-eb",
            "--seed", str(s), "--out", str(out),
        ]
        jobs.append((f"lang16_poolEBl54cov_s{s}", cmd, out))

    # 7b: WikiANN 1.5B with --pool-auto switch, 2 seeds (exact Table 2 config)
    for s in (361, 362):
        out = RUNS / f"wikiann_auto_switch_lr3e-3_seed{s}"
        cmd = [
            PYTHON, "-m", "dals.fed_train",
            "--model", "models/Qwen2.5-1.5B", "--data-dir", "data/wikiann", "--task", "wikiann",
            "--locales", WIKI_LOCALES, "--clients-per-locale", "2", "--sample", "6",
            "--rounds", "50", "--local-steps", "20", "--batch-size", "16", "--micro-batch", "8",
            "--lr", "3e-3", "--max-length", "256", "--rank", "8", "--alpha", "16",
            "--dev-per-locale", "64", "--train-per-locale", "5000", "--test-per-locale", "1000",
            "--eval-every", "25", "--eval-batch", "128", "--max-new-tokens", "96",
            "--proxies", "results/proxies_1p5b.jsonl", "--arm", "fedit",
            "--alloc-budget", "1.75", "--alloc-floor", "20", "--alloc-alpha", "1.0",
            "--personalize", "pool", "--pool-auto", "switch",
            "--seed", str(s), "--out", str(out),
        ]
        jobs.append((f"wikiann_auto_switch_s{s}", cmd, out))

    # 7c: MASSIVE-small (n=500 per language = 250 per client), 2 seeds: independent second task for auto-guard!
    for s in (361, 362):
        base_args = [
            PYTHON, "-m", "dals.fed_train",
            "--model", "models/Qwen2.5-1.5B", "--data-dir", "data/massive-1.0/data", "--task", "massive",
            "--locales", M8_LOCALES, "--clients-per-locale", "2", "--sample", "6",
            "--rounds", "50", "--local-steps", "20", "--batch-size", "16", "--micro-batch", "8",
            "--lr", "3e-3", "--max-length", "256", "--rank", "8", "--alpha", "16",
            "--dev-per-locale", "64", "--train-per-locale", "500", "--test-per-locale", "1000",
            "--eval-every", "10", "--eval-batch", "128", "--max-new-tokens", "128",
            "--proxies", "results/proxies_1p5b.jsonl", "--arm", "fedit", "--seed", str(s),
        ]
        for tag, extra in [
            ("base", []),
            ("poolEB", ["--alloc-budget", "1.75", "--alloc-floor", "20", "--alloc-alpha", "1.0",
                        "--personalize", "pool", "--pool-eb"]),
            ("auto_switch", ["--alloc-budget", "1.75", "--alloc-floor", "20", "--alloc-alpha", "1.0",
                             "--personalize", "pool", "--pool-auto", "switch"]),
        ]:
            out = RUNS / f"massive500_{tag}_seed{s}"
            jobs.append((f"massive500_{tag}_s{s}", base_args + extra + ["--out", str(out)], out))

    run_parallel(jobs, max_workers=2)
    log("=== WAVE 7 COMPLETE ===")


if __name__ == "__main__":
    main()
