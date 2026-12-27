#!/usr/bin/env python3
"""Summarize the TyDi QA GoldP runs of scripts/run_tydiqa.py: test F1 per language, All / High / Low, and the
headroom decision.  Pure Python, so it also runs where torch and pandas are not installed.

Low follows the paper: languages whose coverage distance for Qwen2.5-1.5B (results/proxies_1p5b.jsonl) is above the
average of the federation's languages.  Headroom = FedIT 100 rounds minus the better 50-round FedIT run (chosen on dev
F1, at the same learning rate as the 100-round run).

  python scripts/summarize_tydiqa.py [--runs runs/tydiqa]
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCALES = ["ar-SA", "bn-BD", "en-US", "fi-FI", "id-ID", "ko-KR", "ru-RU", "sw-KE", "te-IN"]
REFERENCE = "for reference, Low headroom was +10.7 on MASSIVE (30.1 -> 40.8) and +2.1 on WikiANN (78.5 -> 80.6)"


def load_run(d: Path) -> dict | None:
    for name in ("result.json", "result_summary.json"):
        if (d / name).exists():
            r = json.loads((d / name).read_text())
            if isinstance(r.get("test"), dict) and "by_locale" in r["test"]:
                cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
                lr = r.get("lr", cfg.get("lr"))
                tag = d.name.split("_lr", 1)[1].rsplit("_seed", 1)[0] if "_lr" in d.name else f"{lr:g}"
                return {"name": d.name, "rounds": r.get("rounds", cfg.get("rounds")), "lr": lr, "lr_tag": tag,
                        "seed": cfg.get("seed"), "dev": 100 * r["dev"]["accuracy"], "seconds": r.get("seconds", 0.0),
                        "f1": {k: 100 * v["exact"] for k, v in r["test"]["by_locale"].items()}}
    return None


def groups(proxies: Path) -> tuple[list[str], list[str]]:
    dist = {}
    for line in proxies.read_text().splitlines():
        r = json.loads(line)
        if r["locale"] in LOCALES:
            dist[r["locale"]] = r["nll_token"] * r["fertility"]
    mean = statistics.fmean(dist[l] for l in LOCALES)
    low = [l for l in LOCALES if dist[l] > mean]
    return [l for l in LOCALES if l not in low], low


def scores(run: dict, high: list[str], low: list[str]) -> tuple[float, float, float]:
    f = run["f1"]
    return (statistics.fmean(f[l] for l in LOCALES), statistics.fmean(f[l] for l in high),
            statistics.fmean(f[l] for l in low))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(ROOT / "runs" / "tydiqa"))
    ap.add_argument("--proxies", default=str(ROOT / "results" / "proxies_1p5b.jsonl"))
    ap.add_argument("--go", type=float, default=5.0, help="Low headroom (F1) that justifies the DALS stage")
    ap.add_argument("--marginal", type=float, default=2.0)
    args = ap.parse_args()

    high, low = groups(Path(args.proxies))
    runs = [r for d in sorted(Path(args.runs).iterdir()) if d.is_dir() and d.name != "smoke"
            for r in [load_run(d)] if r and all(l in r["f1"] for l in LOCALES)]
    short = [l.split("-")[0] for l in LOCALES]
    print(f"High: {', '.join(high)}   Low: {', '.join(low)}\n")
    print(f"{'run':<34}{'dev':>6}{'All':>6}{'High':>6}{'Low':>6}  " + "".join(f"{s:>6}" for s in short) + f"{'h':>6}")
    for r in runs:
        a, h, lo = scores(r, high, low)
        print(f"{r['name']:<34}{r['dev']:>6.1f}{a:>6.1f}{h:>6.1f}{lo:>6.1f}  "
              + "".join(f"{r['f1'][l]:>6.1f}" for l in LOCALES) + f"{r['seconds'] / 3600:>6.1f}")

    base = [r for r in runs if r["name"].startswith("fedit_base_") and r["rounds"] == 50 and r["seed"] in (361, None)]
    r100 = [r for r in runs if r["name"].startswith("fedit_r100_")]
    if not base or not r100:
        print("\nheadroom: waiting for FedIT 50 and 100 rounds (seed 361)")
        return
    best = max(base, key=lambda r: r["dev"])
    match = [r for r in r100 if r["lr"] == best["lr"]]
    if not match:
        print(f"\nThe better 50-round run uses lr {best['lr_tag']}, but no 100-round run does; for a fair headroom "
              f"run:\n  python scripts/run_tydiqa.py --stage headroom --lrs {best['lr_tag']} --r100-lr {best['lr_tag']}")
        return
    (a1, h1, l1), (a2, h2, l2) = scores(best, high, low), scores(match[0], high, low)
    d_low = l2 - l1
    print(f"\nheadroom, FedIT 100 vs 50 rounds at lr {best['lr_tag']}: All {a2 - a1:+.1f}, High {h2 - h1:+.1f}, "
          f"Low {d_low:+.1f} (" + ", ".join(f"{l.split('-')[0]} {match[0]['f1'][l] - best['f1'][l]:+.1f}"
                                            for l in low) + f"); {REFERENCE}")
    if d_low >= args.go:
        # 7 new runs: FedIT seed 362 plus uniform 35, DALS steps and DALS (1.75-1.8x the steps) on two seeds
        hours = best["seconds"] * (1 + 2 * (1.75 + 1.77 + 1.8)) / 2 / 3600
        print(f"GO: longer training still helps the poorly covered languages. Next (about {hours:.0f} h at 2 runs "
              f"in parallel):\n  nohup python scripts/run_tydiqa.py --stage dals --lr {best['lr_tag']} "
              "> runs/tydiqa_dals.log 2>&1 &")
    elif d_low >= args.marginal:
        print("MARGINAL: similar to WikiANN, where DALS led FedIT by 2.5 Low; a DALS run would add a second "
              "WikiANN-sized result, not a large non-parallel gain.")
    else:
        print("STOP: longer training barely helps the poorly covered languages, so DALS gains would be small "
              "(as on Aya and XL-Sum).")

    methods = {}
    for r in runs:
        if r["rounds"] == 50 and r["lr"] == best["lr"]:
            methods.setdefault(r["name"].rsplit("_seed", 1)[0], []).append(r)
    if len(methods) > 1:
        print("\nmean over seeds (n):")
        for m, rs in sorted(methods.items()):
            a = statistics.fmean(scores(r, high, low)[0] for r in rs)
            lo = statistics.fmean(scores(r, high, low)[2] for r in rs)
            print(f"  {m:<32} All {a:5.1f}  Low {lo:5.1f}  ({len(rs)})")


if __name__ == "__main__":
    main()
