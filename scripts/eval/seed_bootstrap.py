#!/usr/bin/env python3
"""Two-level (hierarchical) paired bootstrap of DALS against comparison methods: seeds, then test utterances.

As paired_bootstrap.py, records are matched by (seed, locale, id).  A bootstrap sample first redraws the shared seeds
with replacement, then the test ids of every locale with replacement (the same draw for both methods); the statistic
is the difference in the macro average over languages (All) and over the poorly covered languages (Low), averaged
over the drawn seeds, so the interval covers both the variance across training seeds and across test utterances.
Also reported: the smallest per-seed difference.  Usage: seed_bootstrap.py <out.csv> <low locales> <ours glob>
<name>=<glob> [...]"""
import csv
import sys

import numpy as np

import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent))
from paired_bootstrap import load


def main() -> None:
    out, low, ours_glob = sys.argv[1], sys.argv[2].split(","), sys.argv[3]
    ours = load(ours_glob)
    rng = np.random.default_rng(20261121)
    rows = []
    for spec in sys.argv[4:]:
        name, pattern = spec.split("=", 1)
        other = load(pattern)
        seeds = sorted(set(ours) & set(other))
        if not seeds:
            continue
        locales = sorted(ours[seeds[0]])
        ids = {l: sorted(set.intersection(*[set(ours[s][l]) & set(other[s][l]) for s in seeds])) for l in locales}
        diff = {l: np.array([[ours[s][l][i] - other[s][l][i] for i in ids[l]] for s in seeds]) for l in locales}
        per_seed_all = [np.mean([diff[l][k].mean() for l in locales]) * 100 for k in range(len(seeds))]
        per_seed_low = [np.mean([diff[l][k].mean() for l in low if l in diff]) * 100 for k in range(len(seeds))]
        b_all, b_low = [], []
        for _ in range(10000):
            ks = rng.integers(0, len(seeds), len(seeds))
            m = {}
            for l in locales:
                draw = rng.integers(0, diff[l].shape[1], diff[l].shape[1])
                m[l] = diff[l][ks][:, draw].mean()
            b_all.append(np.mean(list(m.values())) * 100)
            b_low.append(np.mean([m[l] for l in low if l in m]) * 100)
        b_all, b_low = np.array(b_all), np.array(b_low)
        rows.append({"method": name, "seeds": len(seeds), "d_all": round(float(np.mean(per_seed_all)), 2),
                     "ci_all": f"[{np.percentile(b_all, 2.5):.2f}, {np.percentile(b_all, 97.5):.2f}]",
                     "p_all": float((b_all <= 0).mean()), "min_seed_all": round(float(min(per_seed_all)), 2),
                     "d_low": round(float(np.mean(per_seed_low)), 2),
                     "ci_low": f"[{np.percentile(b_low, 2.5):.2f}, {np.percentile(b_low, 97.5):.2f}]",
                     "p_low": float((b_low <= 0).mean()), "min_seed_low": round(float(min(per_seed_low)), 2)})
        print(rows[-1], flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
