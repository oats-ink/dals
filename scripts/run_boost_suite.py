#!/usr/bin/env python3
"""Master resumable launcher for the strengthening experiment waves (Waves 1--6).

Waves (ordered by priority so P0 deliverables finish first):
  Wave 1 (P0-A1): Aya & Aya 1k bidirectional LLM-as-a-Judge (Qwen3-32B + Gemma-3-12B-IT)
  Wave 2 (P0-B) : MASSIVE 1.5B strict 1.00x full DALS (B=1.0), q-FFL (dev sweep + 3 seeds),
                  Ditto 2.00x & 1.00x (dev sweep + 3 seeds)  [4-way parallel]
  Wave 3 (P0-A2): Aya 1k automatic small-data guard (switch & excess + poolX seed 362)
                  + MASSIVE 1.5B zero-regression sanity check [4-way parallel]
  Wave 4 (P1-B) : Capped-step DALS (s_max=40, 45; 3 seeds) + Table 6 missing seeds (362, 363)
                  + clean solo wall-clock timing micro-benchmark [4-way parallel, then solo]
  Wave 5 (P1-A) : Cross-scale x cross-task Qwen2.5-7B on WikiANN (5 core methods, LR sweep + 2 seeds)
                  [2-way parallel]
  Wave 6 (P0-A3): Controlled Aya data-size sweep (n=500, 1000, 2000, 3600 on Aya-3.6k locales,
                  FedIT vs unguarded DALS vs Auto-Guard DALS, 2 seeds) [4-way parallel]

Every job is idempotent: completed runs (with result.json / output json) are automatically skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
RUNS = ROOT / "runs" / "boost"

MASSIVE_LOCALES = "en-US,de-DE,zh-CN,id-ID,th-TH,sw-KE,cy-GB,am-ET"
WIKIANN_LOCALES = "en-US,de-DE,zh-CN,id-ID,cy-GB,ta-IN,ml-IN,hy-AM"
AYA36_LOCALES = "en-US,ja-JP,pt-PT,vi-VN,ms-MY,tr-TR,te-IN,ta-IN"
AYA1K_LOCALES = "en-US,zh-CN,es-ES,pt-PT,te-IN,ta-IN,am-ET,ml-IN"


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def run_job(name: str, cmd: list[str], out_dir: Path, done_file: Path | None = None) -> tuple[str, int, float]:
    check = done_file if done_file is not None else (out_dir / "result.json")
    if check.exists():
        log(f"SKIP (complete): {name}")
        return name, 0, 0.0
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / "run.log"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["TF_CPP_MIN_LOG_LEVEL"] = "3"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    # Clean stale partial log.jsonl from any prior OOM attempt so metrics/logs stay pristine
    if done_file is None and (out_dir / "log.jsonl").exists() and not check.exists():
        (out_dir / "log.jsonl").unlink(missing_ok=True)
    t0 = time.time()
    log(f"START: {name}")
    with log_file.open("w") as lf:
        lf.write("CMD: " + " ".join(cmd) + "\n\n")
        lf.flush()
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    status = "OK" if proc.returncode == 0 and check.exists() else f"FAIL(rc={proc.returncode})"
    log(f"DONE [{status}] ({dt/60:.1f}m): {name}")
    return name, proc.returncode, dt


def run_parallel(jobs: list[tuple[str, list[str], Path]], max_workers: int) -> None:
    pending = [(n, c, d) for n, c, d in jobs if not (d / "result.json").exists()]
    skipped = len(jobs) - len(pending)
    if skipped:
        log(f"Skipping {skipped}/{len(jobs)} already-completed jobs in this batch.")
    if not pending:
        return
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(run_job, n, c, d) for n, c, d in pending]
        for fut in as_completed(futs):
            fut.result()


def massive15_cmd(out_dir: Path, seed: int, extra: list[str]) -> list[str]:
    return [
        PYTHON, "-m", "dals.fed_train",
        "--model", "models/Qwen2.5-1.5B",
        "--data-dir", "data/massive-1.0/data",
        "--task", "massive",
        "--locales", MASSIVE_LOCALES,
        "--clients-per-locale", "2",
        "--sample", "6",
        "--rounds", "50",
        "--local-steps", "20",
        "--batch-size", "16",
        "--micro-batch", "8",
        "--lr", "3e-3",
        "--max-length", "256",
        "--rank", "8",
        "--alpha", "16",
        "--dev-per-locale", "64",
        "--train-per-locale", "5757",
        "--test-per-locale", "1000",
        "--eval-every", "10",
        "--eval-batch", "128",
        "--max-new-tokens", "128",
        "--proxies", "results/proxies_1p5b.jsonl",
        "--arm", "fedit",
        "--seed", str(seed),
        "--out", str(out_dir),
    ] + extra


def aya_cmd(out_dir: Path, locales: str, train_n: int, lr: str, seed: int, extra: list[str]) -> list[str]:
    return [
        PYTHON, "-m", "dals.fed_train",
        "--model", "models/Qwen2.5-1.5B",
        "--data-dir", "data/aya_dataset/data",
        "--task", "aya",
        "--locales", locales,
        "--clients-per-locale", "2",
        "--sample", "6",
        "--rounds", "50",
        "--local-steps", "20",
        "--batch-size", "8",
        "--micro-batch", "8",
        "--lr", lr,
        "--max-length", "512",
        "--rank", "8",
        "--alpha", "16",
        "--dev-per-locale", "32",
        "--train-per-locale", str(train_n),
        "--eval-every", "25",
        "--eval-batch", "128",
        "--max-new-tokens", "256",
        "--proxies", "results/proxies_1p5b.jsonl",
        "--arm", "fedit",
        "--seed", str(seed),
        "--out", str(out_dir),
    ] + extra


def wikiann7b_cmd(out_dir: Path, lr: str, seed: int, extra: list[str]) -> list[str]:
    return [
        PYTHON, "-m", "dals.fed_train",
        "--model", "models/Qwen2.5-7B",
        "--data-dir", "data/wikiann",
        "--task", "wikiann",
        "--locales", WIKIANN_LOCALES,
        "--clients-per-locale", "2",
        "--sample", "6",
        "--rounds", "50",
        "--local-steps", "20",
        "--batch-size", "16",
        "--micro-batch", "8",
        "--lr", lr,
        "--max-length", "256",
        "--rank", "8",
        "--alpha", "16",
        "--dev-per-locale", "64",
        "--train-per-locale", "5000",
        "--test-per-locale", "500",
        "--eval-every", "25",
        "--eval-batch", "64",
        "--max-new-tokens", "96",
        "--proxies", "results/proxies_7b.jsonl",
        "--arm", "fedit",
        "--seed", str(seed),
        "--out", str(out_dir),
    ] + extra


def pick_best_dev(candidates: list[tuple[str, Path]]) -> tuple[str, Path]:
    best_tag, best_path, best_acc = None, None, -1e9
    for tag, d in candidates:
        rf = d / "result.json"
        if not rf.exists():
            continue
        acc = json.loads(rf.read_text())["dev"]["accuracy"]
        log(f"  dev selection candidate {tag}: dev_acc={acc:.4f}")
        if acc > best_acc:
            best_tag, best_path, best_acc = tag, d, acc
    assert best_tag is not None, f"No completed candidates among {candidates}"
    log(f"  => SELECTED by dev: {best_tag} (dev_acc={best_acc:.4f})")
    return best_tag, best_path


def wave1_aya_judge() -> None:
    log("=== WAVE 1 (P0-A1): Aya & Aya 1k Bidirectional LLM-as-a-Judge ===")
    jdir = RUNS / "aya_judge"
    jdir.mkdir(parents=True, exist_ok=True)
    aya36 = ROOT / "aya_saved/runs/fed_aya2_20261030"
    aya1k = ROOT / "aya_saved/runs/fed_aya_20261029"

    pairs = [
        ("aya3600_dals_vs_fedit_s361", aya36 / "fedit_poolEBlin175_lr3e-3_seed361/result.json",
         aya36 / "fedit_base_lr3e-3_seed361/result.json", "DALS", "FedIT", "ms-MY,tr-TR,te-IN,ta-IN"),
        ("aya3600_dals_vs_fedit_s362", aya36 / "fedit_poolEBlin175_lr3e-3_seed362/result.json",
         aya36 / "fedit_base_lr3e-3_seed362/result.json", "DALS", "FedIT", "ms-MY,tr-TR,te-IN,ta-IN"),
        ("aya3600_dals_vs_l35all_s361", aya36 / "fedit_poolEBlin175_lr3e-3_seed361/result.json",
         aya36 / "fedit_l35all_lr3e-3_seed361/result.json", "DALS", "Uniform35", "ms-MY,tr-TR,te-IN,ta-IN"),
        ("aya3600_dals_vs_l35all_s362", aya36 / "fedit_poolEBlin175_lr3e-3_seed362/result.json",
         aya36 / "fedit_l35all_lr3e-3_seed362/result.json", "DALS", "Uniform35", "ms-MY,tr-TR,te-IN,ta-IN"),
        ("aya1k_dals_vs_fedit_s361", aya1k / "fedit_poolEBlin175_lr1e-3_seed361/result.json",
         aya1k / "fedit_base_lr1e-3_seed361/result.json", "DALS", "FedIT", "te-IN,ta-IN,am-ET,ml-IN"),
        ("aya1k_dals_vs_fedit_s362", aya1k / "fedit_poolEBlin175_lr1e-3_seed362/result.json",
         aya1k / "fedit_base_lr1e-3_seed362/result.json", "DALS", "FedIT", "te-IN,ta-IN,am-ET,ml-IN"),
        ("aya1k_steps_vs_fedit_s361", aya1k / "fedit_lin175_lr1e-3_seed361/result.json",
         aya1k / "fedit_base_lr1e-3_seed361/result.json", "DALS-steps", "FedIT", "te-IN,ta-IN,am-ET,ml-IN"),
        ("aya1k_cross_vs_fedit_s361", aya1k / "fedit_poolXlin175_lr1e-3_seed361/result.json",
         aya1k / "fedit_base_lr1e-3_seed361/result.json", "DALS-cross", "FedIT", "te-IN,ta-IN,am-ET,ml-IN"),
    ]

    models_dir = Path(os.environ.get("MODELS_DIR", str(ROOT / "models")))
    judges = [
        ("qwen32b", models_dir / "Qwen3-32B", 8),
        ("gemma12b", models_dir / "gemma-3-12b-it", 16),
    ]
    for jtag, jpath, bs in judges:
        if not jpath.exists():
            log(f"Judge model not found, skipping: {jpath}")
            continue
        jobs = [
            {"run1": str(r1), "run2": str(r2), "name1": n1, "name2": n2,
             "low_locales": low, "out": str(jdir / f"{pid}_{jtag}.json")}
            for pid, r1, r2, n1, n2, low in pairs
        ]
        jobs_file = jdir / f"jobs_{jtag}.json"
        jobs_file.write_text(json.dumps(jobs, indent=1))
        marker = jdir / f"{pairs[-1][0]}_{jtag}.json"
        cmd = [
            PYTHON, "scripts/eval/aya_llm_judge.py",
            "--judge", str(jpath),
            "--aya-dir", "data/aya_dataset/data",
            "--jobs-json", str(jobs_file),
            "--batch-size", str(bs),
            "--max-new-tokens", "16",
        ]
        run_job(f"aya_judge_{jtag}", cmd, jdir / f"log_{jtag}", done_file=marker)


def wave2_p0_b_massive_baselines() -> None:
    log("=== WAVE 2 (P0-B): MASSIVE 1.5B Full DALS (B=1.0), q-FFL, Ditto ===")
    wdir = RUNS / "p0_b_massive"

    # Stage 2a: Full DALS B=1.0 (floor 5 & floor 10) & B=1.4 (all 3 seeds) + q-FFL & Ditto dev sweeps (seed 361)
    jobs_2a = []
    for s in (361, 362, 363):
        jobs_2a.append((f"dals_B10_f5_s{s}", massive15_cmd(
            wdir / f"fedit_poolEBlin10f5_seed{s}", s,
            ["--alloc-budget", "1.0", "--alloc-floor", "5", "--alloc-alpha", "1.0", "--personalize", "pool", "--pool-eb"]
        ), wdir / f"fedit_poolEBlin10f5_seed{s}"))
        jobs_2a.append((f"dals_B10_f10_s{s}", massive15_cmd(
            wdir / f"fedit_poolEBlin10f10_seed{s}", s,
            ["--alloc-budget", "1.0", "--alloc-floor", "10", "--alloc-alpha", "1.0", "--personalize", "pool", "--pool-eb"]
        ), wdir / f"fedit_poolEBlin10f10_seed{s}"))
        jobs_2a.append((f"dals_B14_s{s}", massive15_cmd(
            wdir / f"fedit_poolEBlin14_seed{s}", s,
            ["--alloc-budget", "1.4", "--alloc-floor", "20", "--alloc-alpha", "1.0", "--personalize", "pool", "--pool-eb"]
        ), wdir / f"fedit_poolEBlin14_seed{s}"))
    for q in ("0.1", "1.0", "2.0"):
        qtag = q.replace(".", "p")
        jobs_2a.append((f"qffl_q{q}_s361", massive15_cmd(
            wdir / f"fedit_qffl_q{qtag}_seed361", 361,
            ["--weighting", "loss", "--q", q]
        ), wdir / f"fedit_qffl_q{qtag}_seed361"))
    for lam in ("0.01", "0.1", "1.0"):
        ltag = lam.replace(".", "p")
        # Standard Ditto (2.00x compute: 20 global + 20 personalized steps)
        jobs_2a.append((f"ditto2x_lam{lam}_s361", massive15_cmd(
            wdir / f"fedit_ditto2x_lam{ltag}_seed361", 361,
            ["--personalize", "ditto", "--ditto-lambda", lam, "--ditto-steps", "20"]
        ), wdir / f"fedit_ditto2x_lam{ltag}_seed361"))
        # Equal-compute Ditto (1.00x compute: 10 global + 10 personalized steps)
        jobs_2a.append((f"ditto1x_lam{lam}_s361", massive15_cmd(
            wdir / f"fedit_ditto1x_lam{ltag}_seed361", 361,
            ["--local-steps", "10", "--personalize", "ditto", "--ditto-lambda", lam, "--ditto-steps", "10"]
        ), wdir / f"fedit_ditto1x_lam{ltag}_seed361"))
    run_parallel(jobs_2a, max_workers=4)

    # Stage 2b: Complete seeds 362 & 363 for dev-best q-FFL, Ditto 2x, and Ditto 1x
    best_q, _ = pick_best_dev([(q, wdir / f"fedit_qffl_q{q.replace('.','p')}_seed361") for q in ("0.1", "1.0", "2.0")])
    best_d2, _ = pick_best_dev([(l, wdir / f"fedit_ditto2x_lam{l.replace('.','p')}_seed361") for l in ("0.01", "0.1", "1.0")])
    best_d1, _ = pick_best_dev([(l, wdir / f"fedit_ditto1x_lam{l.replace('.','p')}_seed361") for l in ("0.01", "0.1", "1.0")])
    (wdir / "dev_selected.json").write_text(json.dumps({"qffl_q": best_q, "ditto2x_lam": best_d2, "ditto1x_lam": best_d1}, indent=1))

    jobs_2b = []
    for s in (362, 363):
        qt = best_q.replace(".", "p")
        jobs_2b.append((f"qffl_q{best_q}_s{s}", massive15_cmd(
            wdir / f"fedit_qffl_q{qt}_seed{s}", s, ["--weighting", "loss", "--q", best_q]
        ), wdir / f"fedit_qffl_q{qt}_seed{s}"))
        d2t = best_d2.replace(".", "p")
        jobs_2b.append((f"ditto2x_lam{best_d2}_s{s}", massive15_cmd(
            wdir / f"fedit_ditto2x_lam{d2t}_seed{s}", s,
            ["--personalize", "ditto", "--ditto-lambda", best_d2, "--ditto-steps", "20"]
        ), wdir / f"fedit_ditto2x_lam{d2t}_seed{s}"))
        d1t = best_d1.replace(".", "p")
        jobs_2b.append((f"ditto1x_lam{best_d1}_s{s}", massive15_cmd(
            wdir / f"fedit_ditto1x_lam{d1t}_seed{s}", s,
            ["--local-steps", "10", "--personalize", "ditto", "--ditto-lambda", best_d1, "--ditto-steps", "10"]
        ), wdir / f"fedit_ditto1x_lam{d1t}_seed{s}"))
    run_parallel(jobs_2b, max_workers=4)


def wave3_p0_a_aya1k_guard() -> None:
    log("=== WAVE 3 (P0-A2): Aya 1k Auto-Guard + MASSIVE Zero-Regression Sanity Check ===")
    wdir = RUNS / "p0_a_guard"
    jobs = []
    # Aya 1k exact Table 2 setting (lr=1e-3, train_per_locale=1000)
    for s in (361, 362):
        jobs.append((f"aya1k_auto_switch_s{s}", aya_cmd(
            wdir / f"aya1k_auto_switch_lr1e-3_seed{s}", AYA1K_LOCALES, 1000, "1e-3", s,
            ["--alloc-budget", "1.75", "--alloc-floor", "20", "--alloc-alpha", "1.0",
             "--personalize", "pool", "--pool-auto", "switch"]
        ), wdir / f"aya1k_auto_switch_lr1e-3_seed{s}"))
        jobs.append((f"aya1k_auto_excess_s{s}", aya_cmd(
            wdir / f"aya1k_auto_excess_lr1e-3_seed{s}", AYA1K_LOCALES, 1000, "1e-3", s,
            ["--alloc-budget", "1.75", "--alloc-floor", "20", "--alloc-alpha", "1.0",
             "--personalize", "pool", "--pool-auto", "excess"]
        ), wdir / f"aya1k_auto_excess_lr1e-3_seed{s}"))
    # Complete seed 362 of pool_cross on Aya 1k (paper only had seed 361)
    jobs.append(("aya1k_poolX_s362", aya_cmd(
        wdir / "aya1k_poolXlin175_lr1e-3_seed362", AYA1K_LOCALES, 1000, "1e-3", 362,
        ["--alloc-budget", "1.75", "--alloc-floor", "20", "--alloc-alpha", "1.0",
         "--personalize", "pool", "--pool-cross"]
    ), wdir / "aya1k_poolXlin175_lr1e-3_seed362"))
    # Aya 3.6k auto-guard sanity check (verify zero regression on normal Aya!)
    for s in (361, 362):
        jobs.append((f"aya3600_auto_switch_s{s}", aya_cmd(
            wdir / f"aya3600_auto_switch_lr3e-3_seed{s}", AYA36_LOCALES, 3600, "3e-3", s,
            ["--alloc-budget", "1.75", "--alloc-floor", "20", "--alloc-alpha", "1.0",
             "--personalize", "pool", "--pool-auto", "switch"]
        ), wdir / f"aya3600_auto_switch_lr3e-3_seed{s}"))
    # MASSIVE 8-lang auto-guard zero-regression check (all 3 seeds)
    for s in (361, 362, 363):
        jobs.append((f"massive_auto_switch_s{s}", massive15_cmd(
            wdir / f"massive_auto_switch_seed{s}", s,
            ["--alloc-budget", "1.75", "--alloc-floor", "20", "--alloc-alpha", "1.0",
             "--personalize", "pool", "--pool-auto", "switch"]
        ), wdir / f"massive_auto_switch_seed{s}"))
    run_parallel(jobs, max_workers=2)


def wave4_p1_b_caps_and_table6() -> None:
    log("=== WAVE 4 (P1-B): Capped-Step DALS (s_max=40, 45) + Table 6 Missing Seeds (362, 363) ===")
    wdir = RUNS / "p1_b_cap_tab6"
    jobs = []
    # Upper-bounded closed-form steps (straggler mitigation)
    for cap in ("40", "45"):
        for s in (361, 362, 363):
            jobs.append((f"dals_cap{cap}_s{s}", massive15_cmd(
                wdir / f"fedit_poolEBlin175cap{cap}_seed{s}", s,
                ["--alloc-budget", "1.75", "--alloc-floor", "20", "--alloc-alpha", "1.0",
                 "--alloc-cap", cap, "--personalize", "pool", "--pool-eb"]
            ), wdir / f"fedit_poolEBlin175cap{cap}_seed{s}"))
    # Table 6 missing seeds 362 & 363 (exact original paper flags)
    for s in (362, 363):
        jobs.append((f"tab6_pool0lin175_s{s}", massive15_cmd(
            wdir / f"fedit_pool0lin175_seed{s}", s,
            ["--alloc-budget", "1.75", "--alloc-floor", "20", "--alloc-alpha", "1.0",
             "--personalize", "pool", "--pool-lambda", "0.0"]
        ), wdir / f"fedit_pool0lin175_seed{s}"))
        jobs.append((f"tab6_poolEBmyolin175_s{s}", massive15_cmd(
            wdir / f"fedit_poolEBmyolin175_seed{s}", s,
            ["--alloc-budget", "1.75", "--alloc-floor", "20", "--alloc-alpha", "1.0",
             "--personalize", "pool", "--pool-eb", "--pool-myopic"]
        ), wdir / f"fedit_poolEBmyolin175_seed{s}"))
        jobs.append((f"tab6_poolEBblin175_s{s}", massive15_cmd(
            wdir / f"fedit_poolEBblin175_seed{s}", s,
            ["--alloc-budget", "1.75", "--alloc-floor", "20", "--alloc-alpha", "1.0",
             "--personalize", "pool", "--pool-eb", "--pool-factor", "b"]
        ), wdir / f"fedit_poolEBblin175_seed{s}"))
        jobs.append((f"tab6_poolEBablin175_s{s}", massive15_cmd(
            wdir / f"fedit_poolEBablin175_seed{s}", s,
            ["--alloc-budget", "1.75", "--alloc-floor", "20", "--alloc-alpha", "1.0",
             "--personalize", "pool", "--pool-eb", "--pool-factor", "ab"]
        ), wdir / f"fedit_poolEBablin175_seed{s}"))
    run_parallel(jobs, max_workers=2)


def wave5_p1_a_wikiann_7b() -> None:
    log("=== WAVE 5 (P1-A): Cross-Scale x Cross-Task Qwen2.5-7B on WikiANN ===")
    wdir = RUNS / "p1_a_wikiann7b"
    methods = [
        ("base", []),
        ("l35all", ["--local-steps", "35"]),
        ("mulaf", ["--personalize", "mulaf"]),
        ("lin175", ["--alloc-budget", "1.75", "--alloc-floor", "20", "--alloc-alpha", "1.0"]),
        ("poolEBlin175", ["--alloc-budget", "1.75", "--alloc-floor", "20", "--alloc-alpha", "1.0",
                          "--personalize", "pool", "--pool-eb"]),
    ]
    # Stage 5a: Seed 361 LR sweep {1e-3, 3e-3} matching paper's 7B-14B protocol (2 concurrent on 80GB A800)
    jobs_5a = []
    for mname, flags in methods:
        for lr in ("1e-3", "3e-3"):
            jobs_5a.append((f"wiki7b_{mname}_lr{lr}_s361", wikiann7b_cmd(
                wdir / f"fedit_{mname}_lr{lr}_seed361", lr, 361, flags
            ), wdir / f"fedit_{mname}_lr{lr}_seed361"))
    run_parallel(jobs_5a, max_workers=2)

    # Stage 5b: Seed 362 at dev-selected LR per method
    selected = {}
    jobs_5b = []
    for mname, flags in methods:
        best_lr, _ = pick_best_dev([(lr, wdir / f"fedit_{mname}_lr{lr}_seed361") for lr in ("1e-3", "3e-3")])
        selected[mname] = best_lr
        jobs_5b.append((f"wiki7b_{mname}_lr{best_lr}_s362", wikiann7b_cmd(
            wdir / f"fedit_{mname}_lr{best_lr}_seed362", best_lr, 362, flags
        ), wdir / f"fedit_{mname}_lr{best_lr}_seed362"))
    (wdir / "dev_selected.json").write_text(json.dumps(selected, indent=1))
    run_parallel(jobs_5b, max_workers=2)


def wave6_p0_a_aya_datasize_sweep() -> None:
    log("=== WAVE 6 (P0-A3): Controlled Aya Data-Size Sweep (500 / 1000 / 2000 on Aya-3.6k locales) ===")
    wdir = RUNS / "p0_a_aya_sweep"
    # Run seed 361 across all 3 sizes first so the full curve is immediately available, then seed 362
    for s in (361, 362):
        jobs = []
        for n in (500, 1000, 2000):
            jobs.append((f"aya_n{n}_base_s{s}", aya_cmd(
                wdir / f"aya_n{n}_base_lr3e-3_seed{s}", AYA36_LOCALES, n, "3e-3", s, []
            ), wdir / f"aya_n{n}_base_lr3e-3_seed{s}"))
            jobs.append((f"aya_n{n}_poolEB_s{s}", aya_cmd(
                wdir / f"aya_n{n}_poolEBlin175_lr3e-3_seed{s}", AYA36_LOCALES, n, "3e-3", s,
                ["--alloc-budget", "1.75", "--alloc-floor", "20", "--alloc-alpha", "1.0",
                 "--personalize", "pool", "--pool-eb"]
            ), wdir / f"aya_n{n}_poolEBlin175_lr3e-3_seed{s}"))
            jobs.append((f"aya_n{n}_auto_switch_s{s}", aya_cmd(
                wdir / f"aya_n{n}_auto_switch_lr3e-3_seed{s}", AYA36_LOCALES, n, "3e-3", s,
                ["--alloc-budget", "1.75", "--alloc-floor", "20", "--alloc-alpha", "1.0",
                 "--personalize", "pool", "--pool-auto", "switch"]
            ), wdir / f"aya_n{n}_auto_switch_lr3e-3_seed{s}"))
        run_parallel(jobs, max_workers=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--waves", default="1,2,3,4,5,6", help="Comma-separated wave numbers to execute")
    args = ap.parse_args()
    waves = [int(x.strip()) for x in args.waves.split(",") if x.strip()]
    dispatch = {
        1: wave1_aya_judge,
        2: wave2_p0_b_massive_baselines,
        3: wave3_p0_a_aya1k_guard,
        4: wave4_p1_b_caps_and_table6,
        5: wave5_p1_a_wikiann_7b,
        6: wave6_p0_a_aya_datasize_sweep,
    }
    t0 = time.time()
    log(f"Starting boost suite waves={waves}")
    for w in waves:
        dispatch[w]()
    log(f"ALL REQUESTED WAVES COMPLETE in {(time.time() - t0)/3600:.2f}h")


if __name__ == "__main__":
    main()
