#!/usr/bin/env python3
"""Compare language-specific pooling runs with DALS and MuLA-F + DALS in the same setting (run on the server).
Usage: pool_report.py <stage dir> <run name> [<run name> ...]   e.g. runs/fed_lang16_20261101 fedit_pool0lin175_seed361"""
import json, os, sys

stage, names = sys.argv[1], sys.argv[2:]
LOW = {"sw-KE", "am-ET", "cy-GB", "fi-FI", "ta-IN", "mn-MN", "my-MM"}


def load(name):
    p = f"{stage}/{name}/result.json"
    if not os.path.exists(p):
        log = f"{stage}/{name}/log.jsonl"
        if os.path.exists(log):
            dev = [json.loads(x) for x in open(log) if "dev_accuracy" in x]
            return {"partial": dev[-1] if dev else None}
        return None
    return json.load(open(p))


for name in names:
    r = load(name)
    if r is None:
        print(f"{name}: missing")
        continue
    if "partial" in r:
        print(f"{name}: running, last dev {r['partial']}")
        continue
    by = r["test"]["by_locale"]
    locs = sorted(by)
    low = [100 * by[l]["exact"] for l in locs if l in LOW]
    high = [100 * by[l]["exact"] for l in locs if l not in LOW]
    print(f"{name:32s} all {100 * r['test']['accuracy']:.2f} high {sum(high) / len(high):.2f} low {sum(low) / len(low):.2f} "
          f"worst {min(low + high):.1f} steps {r.get('local_steps_total')}")
    print("   " + " ".join(f"{l[:2]}={100 * by[l]['exact']:.1f}" for l in locs))
    if "pool_lambda_trace" in r:
        tr = r["pool_lambda_trace"]
        acc = {}
        for e in tr[len(tr) // 2:]:
            for l, v in e["lambda"].items():
                acc.setdefault(l, []).append(v)
        print("   lambda (2nd half mean): " + " ".join(f"{l[:2]}={sum(v) / len(v):.3f}" for l, v in sorted(acc.items())))
        print("   residual norm: " + " ".join(f"{l[:2]}={v:.3f}" for l, v in sorted(r.get("resid_norm", {}).items())))
