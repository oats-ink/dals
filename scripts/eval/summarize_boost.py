#!/usr/bin/env python3
"""Live progress & statistical summary dashboard for runs/boost."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
BOOST = ROOT / "runs" / "boost"

MASSIVE_HIGH = {"en-US", "de-DE", "zh-CN", "id-ID", "th-TH"}
MASSIVE_LOW = {"sw-KE", "cy-GB", "am-ET"}
WIKIANN_HIGH = {"en-US", "de-DE", "zh-CN", "id-ID"}
WIKIANN_LOW = {"cy-GB", "ta-IN", "ml-IN", "hy-AM"}
AYA36_HIGH = {"en-US", "ja-JP", "pt-PT", "vi-VN"}
AYA36_LOW = {"ms-MY", "tr-TR", "te-IN", "ta-IN"}
AYA1K_HIGH = {"en-US", "zh-CN", "es-ES", "pt-PT"}
AYA1K_LOW = {"te-IN", "ta-IN", "am-ET", "ml-IN"}


def summarize_group(folder: Path, high: set[str], low: set[str], is_aya: bool = False) -> None:
    if not folder.exists():
        return
    groups: dict[str, list[dict]] = defaultdict(list)
    for rf in sorted(folder.glob("*/result.json")):
        base = rf.parent.name.rsplit("_seed", 1)[0]
        groups[base].append(json.loads(rf.read_text()))
    if not groups:
        print(f"  (no completed runs yet in {folder.name})")
        return
    for base, rs in sorted(groups.items()):
        alls, highs, lows, secs, steps = [], [], [], [], []
        extra = []
        for r in rs:
            bl = r["test"]["by_locale"]
            if is_aya:
                alls.append(float(np.mean([v["bpc"] for v in bl.values()])))
                highs.append(float(np.mean([bl[l]["bpc"] for l in high if l in bl])))
                lows.append(float(np.mean([bl[l]["bpc"] for l in low if l in bl])))
                chrfs = [bl[l]["intent"] * 100 for l in bl if bl[l].get("intent") is not None]
                if chrfs:
                    extra.append(float(np.mean(chrfs)))
            else:
                alls.append(float(np.mean([v["exact"] for v in bl.values()])) * 100)
                highs.append(float(np.mean([bl[l]["exact"] for l in high if l in bl])) * 100)
                lows.append(float(np.mean([bl[l]["exact"] for l in low if l in bl])) * 100)
            secs.append(r.get("seconds", 0.0))
            steps.append(r.get("local_steps_total", 0))
        fmt = (lambda xs: f"{np.mean(xs):.3f}±{np.std(xs):.3f}" if is_aya else f"{np.mean(xs):.2f}±{np.std(xs):.2f}")
        suf = f"  chrF={np.mean(extra):.2f}" if extra else ""
        print(f"  {base:34s} n={len(rs)} | All={fmt(alls)}  High={fmt(highs)}  Low={fmt(lows)}{suf} | steps={int(np.mean(steps)):5d}  t={np.mean(secs)/60:.1f}m")


def cohen_kappa(v1: list[str], v2: list[str]) -> float:
    labels = ["WIN1", "WIN2", "TIE"]
    n = len(v1)
    if n == 0:
        return 0.0
    po = sum(a == b for a, b in zip(v1, v2)) / n
    pe = sum((v1.count(l) / n) * (v2.count(l) / n) for l in labels)
    return (po - pe) / max(1.0 - pe, 1e-12)


def summarize_judge() -> None:
    jdir = BOOST / "aya_judge"
    if not jdir.exists():
        return
    files = sorted(p for p in jdir.glob("*.json") if not p.name.startswith("jobs_"))
    if not files:
        print("  (no completed judge outputs yet)")
        return
    by_pair: dict[str, dict[str, dict]] = defaultdict(dict)
    for f in files:
        d = json.loads(f.read_text())
        stem = f.stem
        pair, judge = stem.rsplit("_", 1)
        by_pair[pair][judge] = d
        a, l = d["all"], d["low"]
        print(f"  {stem:42s} | cons={d['position_consistency_pct']:5.1f}% fails={d.get('parse_fails',0):2d} | "
              f"All W1/W2/T={a['win1_rate']:5.1f}/{a['win2_rate']:5.1f}/{a['tie_rate']:5.1f} (p={a['p_value']:.2e}) | "
              f"Low W1/W2/T={l['win1_rate']:5.1f}/{l['win2_rate']:5.1f}/{l['tie_rate']:5.1f} (p={l['p_value']:.2e})")
    # Inter-judge agreement
    for pair, jm in sorted(by_pair.items()):
        if "qwen32b" in jm and "gemma12b" in jm:
            r1 = [x["final"] for x in jm["qwen32b"]["records"]]
            r2 = [x["final"] for x in jm["gemma12b"]["records"]]
            agree = 100.0 * sum(a == b for a, b in zip(r1, r2)) / max(len(r1), 1)
            kap = cohen_kappa(r1, r2)
            print(f"    [Inter-Judge] {pair:32s}: exact_agree={agree:.1f}%, Cohen_kappa={kap:.3f}")


def main() -> None:
    print("=== WAVE 1: Aya LLM-as-a-Judge ===")
    summarize_judge()
    print("\n=== WAVE 2: P0-B MASSIVE 1.5B (B=1.0, q-FFL, Ditto) ===")
    summarize_group(BOOST / "p0_b_massive", MASSIVE_HIGH, MASSIVE_LOW)
    print("\n=== WAVE 3: P0-A2 Aya 1k Auto-Guard & Sanity Checks ===")
    gdir = BOOST / "p0_a_guard"
    if gdir.exists():
        # split by task prefix
        for pref, hi, lo, is_a in [
            ("aya1k_", AYA1K_HIGH, AYA1K_LOW, True),
            ("aya3600_", AYA36_HIGH, AYA36_LOW, True),
            ("massive_", MASSIVE_HIGH, MASSIVE_LOW, False),
        ]:
            tmp = [p for p in sorted(gdir.glob(f"{pref}*/result.json"))]
            if tmp:
                print(f"  -- {pref} --")
                groups = defaultdict(list)
                for rf in tmp:
                    groups[rf.parent.name.rsplit("_seed", 1)[0]].append(json.loads(rf.read_text()))
                for base, rs in sorted(groups.items()):
                    alls = [float(np.mean([v["bpc" if is_a else "exact"] for v in r["test"]["by_locale"].values()])) * (1 if is_a else 100) for r in rs]
                    lows = [float(np.mean([r["test"]["by_locale"][l]["bpc" if is_a else "exact"] for l in lo if l in r["test"]["by_locale"]])) * (1 if is_a else 100) for r in rs]
                    switches = [sum(1 for t in r.get("pool_lambda_trace", []) if t.get("auto_use_cross")) for r in rs]
                    print(f"    {base:34s} n={len(rs)} | All={np.mean(alls):.3f}±{np.std(alls):.3f}  Low={np.mean(lows):.3f}±{np.std(lows):.3f} | switch_rounds={switches}")
    print("\n=== WAVE 4: P1-B Capped Steps & Table 6 Seeds ===")
    summarize_group(BOOST / "p1_b_cap_tab6", MASSIVE_HIGH, MASSIVE_LOW)
    print("\n=== WAVE 5: P1-A Qwen2.5-7B on WikiANN ===")
    summarize_group(BOOST / "p1_a_wikiann7b", WIKIANN_HIGH, WIKIANN_LOW)
    print("\n=== WAVE 6: P0-A3 Aya Data-Size Sweep (500 / 1000 / 2000) ===")
    summarize_group(BOOST / "p0_a_aya_sweep", AYA36_HIGH, AYA36_LOW, is_aya=True)


if __name__ == "__main__":
    main()
