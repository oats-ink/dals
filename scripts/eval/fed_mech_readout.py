#!/usr/bin/env python3
"""Per-locale mechanism readout of federated runs made with fed_massive_parse.py --track.

For each run: test exact match per locale; the per-locale dev loss at fractions of training; and, in the second half
of training, the mean per-round change of each locale's dev loss in rounds where one of its clients was sampled
(present) versus not (absent; a positive value means the locale loses ground while away), with the mean share of
its uploads the aggregate keeps, their cosine with the aggregate, their norm and the local loss drop.

Usage: python fed_mech_readout.py <runs dir> [run names...]
"""
import json, os, statistics as st, sys
from collections import defaultdict
os.chdir(sys.argv[1] if len(sys.argv) > 1 else "runs/fed_mech")
RUNS = sys.argv[2:] or ["fedit_base_seed361", "fedit_full_seed361", "fedit_short_seed361"]
order = ["zh-CN", "en-US", "de-DE", "th-TH", "id-ID", "sw-KE", "am-ET", "cy-GB"]
print("TEST exact match")
for d in RUNS:
    if not os.path.exists(d + "/result.json"):
        continue
    r = json.load(open(d + "/result.json")); b = r["test"]["by_locale"]
    v = [100 * b[l]["exact"] for l in order]
    print(f"  {d:22s} all {100 * r['test']['accuracy']:5.1f} | " + " ".join(f"{l[:2]} {x:5.1f}" for l, x in zip(order, v)))
for d in RUNS:
    if not os.path.exists(d + "/log.jsonl"):
        continue
    track = [json.loads(l) for l in open(d + "/log.jsonl")]
    track = [x for x in track if "track" in x]
    R = len(track) - 1
    print(f"\n{d}: per-locale dev loss at fractions of training (round 0 .. {R})")
    for frac in (0, 0.1, 0.25, 0.5, 1.0):
        t = track[int(round(frac * R))]
        print(f"  round {t['round']:3d} " + " ".join(f"{l[:2]} {t['track']['dev_loss'][l]:.3f}" for l in order))
    # change of a locale's dev loss over a round, split by whether the locale had a client in the round
    inn, out = defaultdict(list), defaultdict(list)
    kept, cos, norm, drop = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    for prev, cur in zip(track, track[1:]):
        present = {c["locale"] for c in cur["track"]["clients"]}
        for l in order:
            dl = cur["track"]["dev_loss"][l] - prev["track"]["dev_loss"][l]
            (inn if l in present else out)[l].append((cur["round"], dl))
        for c in cur["track"]["clients"]:
            kept[c["locale"]].append(c["kept"]); cos[c["locale"]].append(c["cos"]); norm[c["locale"]].append(c["norm"])
            drop[c["locale"]].append(c["first_loss"] - c["last_loss"])
    half = R // 2
    print("  mean change of dev loss per round, second half of training: locale present | absent   (absent > 0 = forgetting)")
    for l in order:
        a = [x for r, x in inn[l] if r > half]
        b = [x for r, x in out[l] if r > half]
        print(f"    {l[:2]}  present {st.fmean(a) if a else float('nan'):+.4f} (n={len(a):3d})  absent {st.fmean(b) if b else float('nan'):+.4f} (n={len(b):3d})"
              f"   kept {st.fmean(kept[l]):.3f}  cos {st.fmean(cos[l]):.3f}  norm {st.fmean(norm[l]):.3f}  local drop {st.fmean(drop[l]):.3f}")
