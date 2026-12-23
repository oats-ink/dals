#!/usr/bin/env python3
"""Paired bootstrap of DALS against each comparison method on the same test utterances and the same seeds.

Every result.json keeps one record per test example (locale, id, exact).  For a method pair, records are matched by
(seed, locale, id); a bootstrap sample redraws the test ids of every locale with replacement (the same draw for both
methods and all seeds), and the statistic is the difference in the macro average over languages (All) and over the
poorly covered languages (Low), averaged over the shared seeds.  p is one-sided: the share of samples with a
difference <= 0.  Usage: paired_bootstrap.py <out.csv> <low locales> <ours glob> <name>=<glob> [...]"""
import csv
import glob
import json
import sys
from collections import defaultdict

import numpy as np


def load(pattern):
    runs = {}
    for d in sorted(glob.glob(pattern)):
        try:
            res = json.load(open(f"{d}/result.json"))
        except FileNotFoundError:
            continue
        seed = d.rsplit("_seed", 1)[1]
        table = defaultdict(dict)
        for r in res["test"]["records"]:
            table[r["locale"]][int(r["id"])] = float(r.get("exact", r.get("chrf", 0)))
        runs[seed] = table
    return runs


def main() -> None:
    out, low, ours_glob = sys.argv[1], sys.argv[2].split(","), sys.argv[3]
    ours = load(ours_glob)
    rng = np.random.default_rng(20261103)
    rows = []
    for spec in sys.argv[4:]:
        name, pattern = spec.split("=", 1)
        other = load(pattern)
        seeds = sorted(set(ours) & set(other))
        if not seeds:
            continue
        locales = sorted(ours[seeds[0]])
        ids = {l: sorted(set.intersection(*[set(ours[s][l]) & set(other[s][l]) for s in seeds])) for l in locales}
        diff = {l: np.array([[ours[s][l][i] - other[s][l][i] for i in ids[l]] for s in seeds]).mean(0) for l in locales}
        point_all = np.mean([diff[l].mean() for l in locales]) * 100
        point_low = np.mean([diff[l].mean() for l in low if l in diff]) * 100
        b_all, b_low = [], []
        for _ in range(10000):
            m = {l: diff[l][rng.integers(0, len(diff[l]), len(diff[l]))].mean() for l in locales}
            b_all.append(np.mean(list(m.values())) * 100)
            b_low.append(np.mean([m[l] for l in low if l in m]) * 100)
        b_all, b_low = np.array(b_all), np.array(b_low)
        rows.append({"method": name, "seeds": len(seeds), "d_all": round(point_all, 2),
                     "ci_all": f"[{np.percentile(b_all, 2.5):.2f}, {np.percentile(b_all, 97.5):.2f}]",
                     "p_all": float((b_all <= 0).mean()), "d_low": round(point_low, 2),
                     "ci_low": f"[{np.percentile(b_low, 2.5):.2f}, {np.percentile(b_low, 97.5):.2f}]",
                     "p_low": float((b_low <= 0).mean())})
        print(rows[-1], flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
