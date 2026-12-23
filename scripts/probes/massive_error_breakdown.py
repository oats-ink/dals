#!/usr/bin/env python3
"""Where do the gains on MASSIVE come from?  Splits every test prediction of a set of runs into
  format   no 'intent | annotation' structure
  intent   wrong intent label (task semantics)
  slots    right intent, wrong multiset of slot types (task structure)
  values   right intent and slot types, wrong text inside some slot (linking word forms to slots)
  copy     right intent and slots, wrong text outside the slots (reproducing the utterance itself)
  exact    exact match
per locale and run, against the gold annotation in the MASSIVE locale files.

Usage: python3 massive_error_breakdown.py <massive data dir> <out.csv> <run dir>[:test_shared] [...]"""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

SLOT = re.compile(r"\[\s*([^\]:]+?)\s*:\s*([^\]]*?)\s*\]")


def norm(text: str) -> str:
    return " ".join(text.split())


def parse(text: str):
    line = text.split("\n")[0]
    if "|" not in line:
        return None, None
    intent, _, annot = line.partition("|")
    return norm(intent), norm(annot)


def category(pred: str, intent: str, annot: str) -> str:
    p_int, p_ann = parse(pred)
    if p_int is None:
        return "format"
    if p_int != intent:
        return "intent"
    if p_ann == annot:
        return "exact"
    gold_slots, pred_slots = SLOT.findall(annot), SLOT.findall(p_ann)
    if Counter(t for t, _ in gold_slots) != Counter(t for t, _ in pred_slots):
        return "slots"
    if Counter((t, norm(v)) for t, v in gold_slots) != Counter((t, norm(v)) for t, v in pred_slots):
        return "values"
    return "copy"


def main() -> None:
    data_dir, out = Path(sys.argv[1]), sys.argv[2]
    gold = {}
    rows = []
    for spec in sys.argv[3:]:
        run, _, key = spec.partition(":")  # <run dir>[:test_shared] reads the predictions without residuals
        res = json.load(open(Path(run) / "result.json"))
        for r in res[key or "test"]["records"]:
            loc = r["locale"]
            if loc not in gold:
                gold[loc] = {}
                for line in open(data_dir / f"{loc}.jsonl"):
                    g = json.loads(line)
                    gold[loc][int(g["id"])] = (norm(g["intent"]), norm(g["annot_utt"]))
            intent, annot = gold[loc][int(r["id"])]
            cat = category(r["text"], intent, annot)
            if (cat == "exact") != bool(r["exact"]):
                cat = "exact" if r["exact"] else cat  # defer to the evaluator on any parsing disagreement
            rows.append({"run": f"{Path(run).resolve().parent.name}/{Path(run).name}" + (f":{key}" if key else ""),
                         "locale": loc, "category": cat})
    counts = Counter((r["run"], r["locale"], r["category"]) for r in rows)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "locale", "category", "count"])
        for (run, loc, cat), n in sorted(counts.items()):
            w.writerow([run, loc, cat, n])
    print("wrote", out, len(rows), "predictions")


if __name__ == "__main__":
    main()
