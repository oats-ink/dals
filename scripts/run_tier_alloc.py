#!/usr/bin/env python3
"""Resource-tier allocation control for MASSIVE with 16 languages (Qwen2.5-1.5B, Table 5 configuration).

DALS chooses local steps with the closed form of Proposition 1, s_l = max(s_min, g * Delta_l), where Delta_l is the
model's sentence-loss gap on parallel probes.  This control keeps everything else (budget B = 1.75, floor 20,
residuals with James-Stein shrinkage, seeds) and replaces Delta_l with a model-independent resource tier: 5 minus
the language's class in Joshi et al. (ACL 2020), so class 5 (en, de, zh, ja, fr) gets distance 0 and class 1 (mn, my,
cy) gets 4.  The tiers go into a proxies file with fertility 1, which only the step allocation reads in this
configuration (--pool-eb without --pool-auto).

  python scripts/run_tier_alloc.py --print-only      # allocation under Delta and under tiers, no training
  nohup python scripts/run_tier_alloc.py > runs/tier16.log 2>&1 &
  python scripts/summarize_tier_alloc.py

Default: tier steps + residuals, seeds 361-363, against DALS in Table 5.  --with-steps-only adds tier steps without
residuals against "DALS, steps only"; --with-reference reruns DALS itself with this trainer (same-seed reruns differ
by about 0.6 Low and up to 2.6 points on one language, so the reference runs in Table 5 are not bit-identical).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]  # dals package and run_tydiqa without an install
from run_tydiqa import log, run_job  # noqa: E402  (same job runner: skip complete runs, one log per run)

RUNS = ROOT / "runs" / "tier16"
PYTHON = sys.executable
M16_LOCALES = "zh-CN,en-US,ja-JP,ru-RU,fr-FR,id-ID,th-TH,de-DE,hi-IN,fi-FI,ta-IN,sw-KE,mn-MN,my-MM,cy-GB,am-ET"
# Joshi et al. (2020), "The State and Fate of Linguistic Diversity and Inclusion in the NLP World", language classes
# from https://microsoft.github.io/linguisticdiversity/assets/lang2tax.txt (Chinese: mandarin).
JOSHI = {"en-US": 5, "de-DE": 5, "zh-CN": 5, "ja-JP": 5, "fr-FR": 5, "ru-RU": 4, "hi-IN": 4, "fi-FI": 4,
         "id-ID": 3, "th-TH": 3, "ta-IN": 3, "sw-KE": 2, "am-ET": 2, "mn-MN": 1, "my-MM": 1, "cy-GB": 1}
DELTA_PROXIES = "results/proxies_1p5b.jsonl"
TIER_PROXIES = "results/proxies_joshi_tiers.jsonl"
STEPS = ["--alloc-budget", "1.75", "--alloc-floor", "20", "--alloc-alpha", "1.0"]
RESIDUALS = ["--personalize", "pool", "--pool-eb"]


def write_tier_proxies() -> None:
    lines = [json.dumps({"locale": l, "nll_token": float(5 - c), "fertility": 1.0, "joshi_class": c,
                         "note": "distance = 5 - Joshi et al. (2020) class; not a model measurement"})
             for l, c in JOSHI.items()]
    (ROOT / TIER_PROXIES).write_text("\n".join(lines) + "\n")


def allocation(proxies: str) -> dict:
    """The trainer's own closed form on the same inputs it will see (equal client sizes do not enter it)."""
    from dals.fed_train import closed_form_allocation

    rows = {r["locale"]: r for r in map(json.loads, (ROOT / proxies).read_text().splitlines())}
    locs = M16_LOCALES.split(",")
    return closed_form_allocation({l: rows[l]["nll_token"] * rows[l]["fertility"] for l in locs},
                                  {l: 2878.0 for l in locs}, budget=1.75 * 20, floor=20, alpha=1.0)


def cmd(proxies: str, extra: list[str], seed: int, out: Path) -> list[str]:
    return [
        PYTHON, "-m", "dals.fed_train",
        "--model", "models/Qwen2.5-1.5B", "--data-dir", "data/massive-1.0/data", "--task", "massive",
        "--locales", M16_LOCALES, "--clients-per-locale", "2", "--sample", "12",
        "--rounds", "50", "--local-steps", "20", "--batch-size", "16", "--micro-batch", "8",
        "--lr", "3e-3", "--max-length", "256", "--rank", "8", "--alpha", "16",
        "--dev-per-locale", "32", "--train-per-locale", "5757", "--test-per-locale", "500",
        "--eval-every", "10", "--eval-batch", "128", "--max-new-tokens", "128",
        "--proxies", proxies, "--arm", "fedit", *extra, "--seed", str(seed), "--out", str(out),
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--print-only", action="store_true")
    ap.add_argument("--with-steps-only", action="store_true")
    ap.add_argument("--with-reference", action="store_true")
    ap.add_argument("--seeds", default="361,362,363")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    write_tier_proxies()
    a_delta, a_tier = allocation(DELTA_PROXIES), allocation(TIER_PROXIES)
    log("local steps per round   " + " ".join(f"{l.split('-')[0]:>4}" for l in a_delta))
    log("  coverage distance     " + " ".join(f"{a_delta[l]:>4}" for l in a_delta) + f"  sum {sum(a_delta.values())}")
    log("  resource tier         " + " ".join(f"{a_tier[l]:>4}" for l in a_delta) + f"  sum {sum(a_tier.values())}")
    (RUNS).mkdir(parents=True, exist_ok=True)
    (RUNS / "allocations.json").write_text(json.dumps({"delta": a_delta, "tier": a_tier}, indent=1))
    if args.print_only:
        return

    variants = [("poolEBtier175", TIER_PROXIES, STEPS + RESIDUALS)]
    if args.with_steps_only:
        variants.append(("tier175", TIER_PROXIES, STEPS))
    if args.with_reference:
        variants.append(("poolEBlin175", DELTA_PROXIES, STEPS + RESIDUALS))
    jobs = []
    for tag, proxies, extra in variants:
        for seed in map(int, args.seeds.split(",")):
            out = RUNS / f"fedit_{tag}_seed{seed}"
            jobs.append((out.name, cmd(proxies, extra, seed, out), out))

    from concurrent.futures import ThreadPoolExecutor, as_completed

    log(f"=== resource-tier control, MASSIVE-16: {len(jobs)} run(s), {args.workers} in parallel ===")
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for f in as_completed([ex.submit(run_job, n, c, d) for n, c, d in jobs]):
            f.result()
    log("=== done; summarize with: python scripts/summarize_tier_alloc.py ===")


if __name__ == "__main__":
    main()
