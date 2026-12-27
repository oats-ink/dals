#!/usr/bin/env python3
"""Compare resource-tier allocation with DALS's coverage-distance allocation on MASSIVE-16 (scripts/run_tier_alloc.py).

Pairs runs by seed and reports All / High / Low / Worst (Worst = the lowest language of each run, averaged over seeds,
as in Table 5), the per-seed differences and the per-language mean differences.  Low and High are the paper's groups
(coverage distance above / below the average of the 16 languages), whichever allocation a run used.  Reference runs
come from --reference (Table 5's runs) unless runs/tier16 holds reruns made with --with-reference.  Pure Python.

  python scripts/summarize_tier_alloc.py
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCALES = "zh-CN,en-US,ja-JP,ru-RU,fr-FR,id-ID,th-TH,de-DE,hi-IN,fi-FI,ta-IN,sw-KE,mn-MN,my-MM,cy-GB,am-ET".split(",")
RERUN_NOISE = "same-seed reruns of DALS differ by 0.6 Low, 1.4 Worst and up to 2.6 points on one language"
PAIRS = [("tier steps + residuals", "fedit_poolEBtier175", "DALS (coverage distance)", "fedit_poolEBlin175"),
         ("tier steps only", "fedit_tier175", "DALS steps only", "fedit_lin175")]


def test_f1(d: Path) -> dict | None:
    for name in ("result.json", "result_summary.json"):
        if (d / name).exists():
            r = json.loads((d / name).read_text())
            if isinstance(r.get("test"), dict) and "by_locale" in r["test"]:
                return {k: 100 * v["exact"] for k, v in r["test"]["by_locale"].items()}
    return None


def runs_of(prefix: str, dirs: list[Path]) -> dict[int, dict]:
    for base in dirs:  # the first directory that has any seed wins, so reruns replace Table 5's runs as a set
        found = {}
        for d in sorted(base.glob(f"{prefix}_seed*")):
            f = test_f1(d)
            if f and all(l in f for l in LOCALES):
                found[int(d.name.rsplit("_seed", 1)[1])] = f
        if found:
            return found
    return {}


def scores(f: dict, high: list[str], low: list[str]) -> dict:
    return {"All": statistics.fmean(f[l] for l in LOCALES), "High": statistics.fmean(f[l] for l in high),
            "Low": statistics.fmean(f[l] for l in low), "Worst": min(f[l] for l in LOCALES)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(ROOT / "runs" / "tier16"))
    ap.add_argument("--reference", default=str(ROOT / "experiment_logs" / "fed_lang16_20261101"))
    ap.add_argument("--proxies", default=str(ROOT / "results" / "proxies_1p5b.jsonl"))
    ap.add_argument("--decisive", type=float, default=1.0, help="Low difference (points) read as a real gap")
    args = ap.parse_args()

    dist = {r["locale"]: r["nll_token"] * r["fertility"] for r in map(json.loads, Path(args.proxies).read_text().splitlines())}
    mean = statistics.fmean(dist[l] for l in LOCALES)
    low = [l for l in LOCALES if dist[l] > mean]
    high = [l for l in LOCALES if l not in low]
    runs = Path(args.runs)
    alloc = json.loads((runs / "allocations.json").read_text()) if (runs / "allocations.json").exists() else None
    if alloc:
        print("local steps per round " + " ".join(f"{l.split('-')[0]:>4}" for l in LOCALES))
        for k in ("delta", "tier"):
            print(f"  {k:<19} " + " ".join(f"{alloc[k][l]:>4}" for l in LOCALES))
    print(f"Low: {', '.join(l.split('-')[0] for l in low)}; {RERUN_NOISE}\n")

    for name_t, pre_t, name_d, pre_d in PAIRS:
        tier, ref = runs_of(pre_t, [runs]), runs_of(pre_d, [runs, Path(args.reference)])
        seeds = sorted(set(tier) & set(ref))
        if not seeds:
            if tier or pre_t == PAIRS[0][1]:
                print(f"{name_t}: waiting for runs (have seeds {sorted(tier)}, reference seeds {sorted(ref)})\n")
            continue
        st = {s: scores(tier[s], high, low) for s in seeds}
        sd = {s: scores(ref[s], high, low) for s in seeds}
        print(f"{name_t} vs {name_d}, seeds {', '.join(map(str, seeds))}")
        print(f"  {'':<26}{'All':>7}{'High':>7}{'Low':>7}{'Worst':>7}")
        for label, sc in ((name_d, sd), (name_t, st)):
            print(f"  {label:<26}" + "".join(f"{statistics.fmean(sc[s][m] for s in seeds):>7.1f}"
                                            for m in ("All", "High", "Low", "Worst")))
        diff = {m: [sd[s][m] - st[s][m] for s in seeds] for m in ("All", "High", "Low", "Worst")}
        for m in ("All", "Low", "Worst"):
            print(f"  coverage minus tier, {m:<5} per seed " + " ".join(f"{x:+.2f}" for x in diff[m])
                  + f"   mean {statistics.fmean(diff[m]):+.2f}")
        per_lang = {l: statistics.fmean(ref[s][l] - tier[s][l] for s in seeds) for l in LOCALES}
        print("  per language (coverage minus tier): "
              + ", ".join(f"{l.split('-')[0]} {per_lang[l]:+.1f}" for l in LOCALES))
        d_low = statistics.fmean(diff["Low"])
        if d_low >= args.decisive and all(x > 0 for x in diff["Low"]):
            verdict = ("coverage distance better: Delta's model dependence pays off in accuracy; one clause in "
                       "Section 4.3 can say so.")
        elif d_low <= -args.decisive and all(x < 0 for x in diff["Low"]):
            verdict = ("resource tier better: narrow Section 3.3 and the contribution to 'Delta agrees with the "
                       "taxonomy where one exists and follows the model where it does not'.")
        else:
            verdict = ("tie within rerun noise: DALS does not depend on the exact distance; report it in the "
                       "appendix, Section 3.3's argument (no external list, follows the model) stands.")
        print(f"  reading: {verdict}"
              + ("" if len(seeds) >= 3 else f" (only {len(seeds)} seed(s): preliminary)") + "\n")


if __name__ == "__main__":
    main()
