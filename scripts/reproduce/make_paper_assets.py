#!/usr/bin/env python3
"""Regenerate all LaTeX tables and matplotlib figures reported in the DALS paper from results/.

Usage:
  python scripts/reproduce/make_paper_assets.py [--results-dir results] [--out-dir outputs]
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import argparse

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "results"
FIG = REPO / "outputs" / "figures"
TAB = REPO / "outputs" / "tables"
runs = pd.read_csv(DATA / "runs.csv")
M8 = ["zh-CN", "en-US", "de-DE", "th-TH", "id-ID", "sw-KE", "am-ET", "cy-GB"]
GROUPS = {  # task -> (high-coverage, low-coverage) locales; low = parallel-sentence NLL above the federation mean
    "massive": (["zh-CN", "en-US", "de-DE", "th-TH", "id-ID"], ["sw-KE", "am-ET", "cy-GB"]),
    "wikiann": (["en-US", "de-DE", "zh-CN", "id-ID"], ["cy-GB", "ta-IN", "ml-IN", "hy-AM"]),
    "aya": (["en-US", "ja-JP", "pt-PT", "vi-VN"], ["ms-MY", "tr-TR", "te-IN", "ta-IN"]),
    "aya1k": (["en-US", "zh-CN", "es-ES", "pt-PT"], ["te-IN", "ta-IN", "am-ET", "ml-IN"]),
    "xlsum": (["en-US", "zh-CN", "fr-FR", "th-TH", "id-ID"], ["sw-KE", "am-ET", "cy-GB"]),
    "massive_mix": (["zh-CN", "en-US", "de-DE", "th-TH", "id-ID"], ["sw-KE", "am-ET", "cy-GB"]),
    "massive_imb": (["zh-CN", "en-US", "de-DE", "th-TH", "id-ID"], ["sw-KE", "am-ET", "cy-GB"]),
    "massive_many": (["zh-CN", "en-US", "de-DE", "th-TH", "id-ID"], ["sw-KE", "am-ET", "cy-GB"]),
    "massive16": (["zh-CN", "en-US", "ja-JP", "ru-RU", "fr-FR", "id-ID", "th-TH", "de-DE", "hi-IN"],
                  ["fi-FI", "ta-IN", "sw-KE", "mn-MN", "my-MM", "cy-GB", "am-ET"]),
}
BASE_STEPS = 6000


def summary(task: str, method: str, model: str = "Qwen2.5-1.5B") -> dict | None:
    d = runs[(runs.task == task) & (runs.method == method) & (runs.model == model)]
    if d.empty:
        return None
    hi, lo = GROUPS[task]
    locs = hi + lo
    per = d[locs]
    allv = per.mean(axis=1)
    out = {"n": len(d), "all": allv.mean(), "all_sd": allv.std(ddof=1) if len(d) > 1 else np.nan,
           "high": per[hi].mean(axis=1).mean(), "low": per[lo].mean(axis=1).mean(),
           "worst": (per.max(axis=1) if task.startswith("aya") else per.min(axis=1)).mean()}
    steps = d.local_steps_total.astype(float)
    ref = runs[(runs.task == task) & (runs.model == model) & runs.method.str.startswith("fedit_base")]
    base_steps = float(ref.local_steps_total.median()) if len(ref) else BASE_STEPS
    legacy = (d.low_coverage_steps > 0) & (steps == base_steps)
    comp = steps / base_steps
    comp[legacy] = (10 / 16) + (6 / 16) * d.low_coverage_steps[legacy] / 20
    out["compute"] = comp.mean() * (d.rounds.mean() / 50 if False else 1)
    out["comm"] = (d.up_mb / runs[(runs.task == task) & (runs.model == model) & runs.method.str.startswith("fedit_base")].up_mb.min()).mean()
    for l in locs:
        out[l] = d[l].mean()
    return out


def fmt(v, sd=np.nan, nd=1):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    return f"{v:.{nd}f}" + (f"\\pmsd{{{sd:.{nd}f}}}" if not np.isnan(sd) else "")


# ---------------------------------------------------------------- tables
DAGGER = "$^\\dagger$"
OURS, RESID, STEPS = "fedit_poolEBlin175", "fedit_poolEB", "fedit_lin175"  # full method / residuals only / steps only
FULLNAME = "\\textbf{DALS (ours)}"
LIN = r"$s\propto\Delta$"
SQRT = r"$s\propto\sqrt{\Delta}$"


def pick(task: str, key: str, fallback: str | None, model: str = "Qwen2.5-1.5B"):
    """Summary of `key` (linear closed form); while it is missing, of the two-level run `fallback`, marked with a dagger."""
    s = summary(task, key, model)
    if s is not None or fallback is None:
        return s, ""
    s = summary(task, fallback, model)
    return s, (DAGGER if s is not None else "")


# Published baselines: (label, run key, venue) -- the venue tag is printed in gray after the name, as in the WWW paper.
BASELINES = [  # (label, run key, venue, group): federated LoRA / server optimization and fairness / multilingual FL
    ("FedIT", "fedit_base", "ICASSP'24", "lora"), ("FFA-LoRA", "ffa_base", "ICLR'24", "lora"),
    ("FLoRA", "fedit_flora", "NeurIPS'24", "lora"), ("FlexLoRA", "fedit_flexlora", "NeurIPS'24", "lora"),
    ("FedSA-LoRA", "fedit_fedsa", "ICLR'25", "lora"),
    ("FedProx", "fedit_prox001", "MLSys'20", "opt"), ("FedAvgM", "fedit_mom03", "ECCV'20", "opt"),
    ("FedAdam", "fedit_fedadam3", "ICLR'21", "opt"), ("FedFV", "fedit_fedfv", "IJCAI'21", "opt"),
    ("Power-of-choice", "fedit_samppoc", "AISTATS'22", "opt"), ("MIFA", "fedit_mifa", "NeurIPS'21", "opt"),
    ("FedLFC", "fedit_fedlfc", "NAACL'24 Findings", "ml"), ("MuLA-F", "fedit_mulaf", "EMNLP'25", "ml")]
VENUE = {k: v for _, k, v, _ in BASELINES}
# Client learning rate swept on MASSIVE / Qwen2.5-1.5B for FedIT and every baseline that changes the adapters (the default
# key ran at 3e-3, FFA-LoRA at 1e-2); the rate with the best seed-361 dev score is used for all seeds and reused in the
# mixed, imbalanced and 16-language federations.  FedProx's mu and FedAdam's server rate were
# swept earlier (fedit_prox*, fedit_fedadam*).
TUNED = {"fedit_base": ("3e-3", ("1e-3", "1e-2")), "fedit_flexlora": ("3e-3", ("1e-3", "1e-2")),
         "fedit_mulaf": ("3e-3", ("1e-3", "1e-2")),
         "ffa_base": ("1e-2", ("3e-3", "3e-2")), "fedit_flora": ("3e-3", ("1e-3", "1e-2")),
         "fedit_fedsa": ("3e-3", ("1e-3", "1e-2")), "fedit_fedlfc": ("3e-3", ("3e-4", "1e-3", "1e-2"))}


def tuned(key: str, task: str = "massive", model: str = "Qwen2.5-1.5B") -> str:
    """Run key of a baseline at the learning rate its seed-361 dev score selects (only for keys in TUNED)."""
    if key not in TUNED:
        return key
    best = None
    for k in [key] + [f"{key}_lr{lr}" for lr in TUNED[key][1]]:
        d = runs[(runs.task == task) & (runs.method == k) & (runs.model == model) & (runs.seed == 361)]
        if d.empty:
            continue
        dev = pd.to_numeric(d["dev"], errors="coerce").mean()
        if best is None or (not np.isnan(dev) and dev > best[1]):
            best = (k, dev)
    return best[0] if best else key


def tuned_lr(key: str) -> str:
    k = tuned(key)
    return TUNED[key][0] if k == key else k.rsplit("_lr", 1)[1]


def venue(v: str) -> str:
    return f"\\venue{{{v}}}"


def ranked(rows: list, ncols: int, higher, nd) -> list[list[str]]:
    """rows: (kind, values, sds) with kind in base/ours/ref; returns the formatted cells, bold = best and underline =
    second best per column among the base and ours rows (ref rows are references, printed in gray, not ranked)."""
    higher = higher if isinstance(higher, list) else [higher] * ncols
    nd = nd if isinstance(nd, list) else [nd] * ncols
    out = [[None] * ncols for _ in rows]
    for j in range(ncols):
        vals = sorted({round(r[1][j], nd[j]) for r in rows if r[0] != "ref" and r[1][j] is not None
                       and not np.isnan(r[1][j])}, reverse=higher[j])
        for i, (kind, v, sd) in enumerate(rows):
            if v[j] is None or np.isnan(v[j]):
                out[i][j] = "--"
                continue
            cell = f"{v[j]:.{nd[j]}f}"
            if kind != "ref" and vals and round(v[j], nd[j]) == vals[0]:
                cell = f"\\textbf{{{cell}}}"
            elif kind != "ref" and len(vals) > 1 and round(v[j], nd[j]) == vals[1]:
                cell = f"\\snd{{{cell}}}"
            if sd is not None and sd[j] is not None and not np.isnan(sd[j]):
                cell += f"\\pmsd{{{sd[j]:.{nd[j]}f}}}"
            if kind == "ref":
                cell = f"\\textcolor{{gray}}{{{cell}}}"
            out[i][j] = cell
    return out


def table_main() -> str:
    spec = [(name + venue(v), tuned(key), None, "base:" + grp) for name, key, v, grp in BASELINES]
    (TAB / "lr_choice.json").write_text(json.dumps({k: tuned_lr(k) for k in TUNED}, indent=1))
    # the same local computation as DALS (35 steps for every client, 1.75x): strongest baselines and plain FedIT
    spec += [("Uniform, 35 steps", "fedit_l35all", None, "base:same"), ("FedAvgM, 35 steps", "fedit_mom03l35", None, "base:same"),
             ("Power-of-choice, 35 steps", "fedit_samppocl35", None, "base:same"),
             ("MuLA-F, 35 steps", "fedit_mulafl35", None, "base:same")]
    spec += [("\\textbf{DALS}, residuals only", RESID, None, "ours"),
             (FULLNAME, OURS, None, "ours"),
             ("FedP$^2$EFT" + venue("AAAI'26"), "p2eft_lr1e-3", None, "ref"),
             ("FedIT, 2$\\times$ rounds (ref.)", "fedit_r100", None, "ref")]
    rows, meta = [], []
    for name, key, fb, kind in spec:
        s, mark = pick("massive", key, fb)
        if s is None:
            continue
        rows.append((kind.split(":")[0], [s["all"], s["high"], s["low"], s["worst"]], [s["all_sd"], None, None, None]))
        meta.append((name + mark, kind, s))
    cells = ranked(rows, 4, True, 1)
    out = [r"\begin{tabular}{@{}lcrrrr@{}}", r"\toprule",
           r"Method & Comp. & All & High & Low & Worst \\", r"\midrule"]
    prev = meta[0][1] if meta else "base"
    for (name, kind, s), c in zip(meta, cells):
        if kind != prev:
            out.append(r"\midrule")
            prev = kind
        lead = r"\oursrow " if kind == "ours" else ""
        comp = f"{s['compute']:.2f}$\\times$"
        if kind == "ref":
            name, comp = (f"\\textcolor{{gray}}{{{x}}}" for x in (name, comp))
        out.append(f"{lead}{name} & {comp} & " + " & ".join(c) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def table_7b(model: str = "Qwen2.5-7B") -> str:
    spec = [("FedIT" + venue("ICASSP'24"), "fedit_base", None, "base"), ("FlexLoRA" + venue("NeurIPS'24"), "fedit_flexlora", None, "base"),
            ("MuLA-F" + venue("EMNLP'25"), "fedit_mulaf", None, "base"), ("Uniform, 35 steps", "fedit_l35all", None, "base"),
            ("DALS, steps only, $B{=}1.4$", "fedit_lin14", "fedit_l40cov", "base"),
            ("DALS, steps only, $B{=}1.75$", "fedit_lin175", "fedit_l60cov", "base"),
            (FULLNAME, OURS, None, "ours")]
    rows, meta = [], []
    for name, key, fb, kind in spec:
        vals, marks = [], set()
        for lr in ("1e-3", "3e-3"):
            s, mark = pick("massive", f"{key}_lr{lr}", fb and f"{fb}_lr{lr}", model=model)
            marks.add(mark)
            vals += [s[k] if s else np.nan for k in ("all", "high", "low", "worst")]
        if all(np.isnan(v) for v in vals):
            continue
        rows.append((kind, vals, None))
        meta.append((name + max(marks), kind))
    cells = ranked(rows, 8, True, 1)
    out = [r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
           r" & \multicolumn{4}{c}{$\eta=10^{-3}$} & \multicolumn{4}{c}{$\eta=3\cdot10^{-3}$} \\",
           r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
           r"Method & All & High & Low & Worst & All & High & Low & Worst \\", r"\midrule"]
    for (name, kind), c in zip(meta, cells):
        out.append((r"\oursrow " if kind == "ours" else "") + name + " & " + " & ".join(c) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


TASKS = [("wikiann", "WikiANN (F1 $\\uparrow$)", "3e-3", 1, True), ("aya", "Aya (bits/char $\\downarrow$)", "3e-3", 2, False),
         ("aya1k", "Aya 1k (bits/char $\\downarrow$)", "1e-3", 2, False), ("xlsum", "XL-Sum (chrF $\\uparrow$)", "1e-3", 1, True)]


def table_tasks() -> str:
    spec = [("FedIT" + venue("ICASSP'24"), "fedit_base", None, "base"), ("FedAvgM" + venue("ECCV'20"), "fedit_mom03", None, "base"),
            ("MuLA-F" + venue("EMNLP'25"), "fedit_mulaf", None, "base"),
            ("Uniform, 35 steps", "fedit_l35all", None, "base"),
            ("DALS, steps only", "fedit_lin175", "fedit_l60cov", "base"),
            ("MuLA-F + DALS steps", "fedit_mulaflin175", None, "base"),
            (FULLNAME, OURS, None, "ours"),
            ("FedIT, 2$\\times$ rounds (ref.)", "fedit_r100", None, "ref")]
    rows, meta = [], []
    for name, key, fb, kind in spec:
        vals, marks = [], []
        for task, _, lr, nd, hi in TASKS:
            s, mark = pick(task, f"{key}_lr{lr}", fb and f"{fb}_lr{lr}")
            vals += [s["all"], s["low"]] if s else [np.nan, np.nan]
            marks += [mark, ""]
        rows.append((kind, vals, None))
        meta.append((name, kind, marks))
    higher = [hi for *_, hi in TASKS for _ in range(2)]
    nd = [t[3] for t in TASKS for _ in range(2)]
    cells = ranked(rows, 2 * len(TASKS), higher, nd)
    out = [r"\begin{tabular}{@{}l" + "rr" * len(TASKS) + "@{}}", r"\toprule",
           " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{t[1]}}}" for t in TASKS) + r" \\",
           "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(TASKS))),
           "Method & " + " & ".join("All & Low" for _ in TASKS) + r" \\", r"\midrule"]
    for (name, kind, marks), c in zip(meta, cells):
        c = [x + m for x, m in zip(c, marks)]
        if kind == "ref":
            name = f"\\textcolor{{gray}}{{{name}}}"
        out.append((r"\oursrow " if kind == "ours" else "") + name + " & " + " & ".join(c) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def _variant_table(rows: list, task: str = "massive") -> str:
    out = [r"\begin{tabular}{@{}lcrrrr@{}}", r"\toprule", r"Variant & Comp. & All & High & Low & Worst \\", r"\midrule"]
    for name, key in rows:
        if key is None:
            if out[-1] != r"\midrule":
                out.append(r"\midrule")
            continue
        s = summary(task, key)
        if s is None:
            continue
        lead = r"\oursrow " if key == OURS else ""
        out.append(f"{lead}{name} & {s['compute']:.2f}$\\times$ & {fmt(s['all'], s['all_sd'])} & {fmt(s['high'])} & "
                   f"{fmt(s['low'])} & {fmt(s['worst'])} \\\\")
    if out[-1] == r"\midrule":
        out.pop()
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def table_ablation() -> str:
    """Components of DALS, the residual rule and the step rule (MASSIVE, 8 languages)."""
    return _variant_table([
        ("FedIT", "fedit_base"), ("Steps only", STEPS), ("Residuals only", RESID),
        ("Residuals + uniform 35 steps", "fedit_poolEBl35"), ("Residuals + two-level steps", "fedit_poolEBl60cov"),
        ("\\textbf{DALS}: steps + residuals", OURS), ("\\textbf{DALS}, distances from FLORES", "fedit_poolEBlinfl175"),
        (None, None),
        ("Residuals keep all ($\\lambda_\\ell{=}0$)", "fedit_pool0lin175"),
        ("Residuals shrunk per round ($H_\\ell{=}1$)", "fedit_poolEBmyolin175"),
        ("Residuals on $B$", "fedit_poolEBblin175"), ("Residuals on $A$ and $B$", "fedit_poolEBablin175"),
        ("MuLA-F's language $A$ + steps", "fedit_mulaflin175"),
        (None, None),
        ("Uniform, 40 steps", "fedit_l40all"), ("Two-level (60 / 20 steps)", "fedit_l60cov"),
        (f"Steps {SQRT}", "fedit_alloc175"), ("Steps, FedNova-normalized", "fedit_lin175nova")])


def table_cross() -> str:
    """Appendix: shrinkage estimated from consecutive deviations of a language (DALS) or only from pairs of different
    clients of the language (cross-client), seed 361, against the steps alone."""
    settings = [("MASSIVE", "massive", "", 1, True), ("Mixed clients", "massive_mix", "", 1, True),
                ("16 languages", "massive16", "", 1, True), ("Aya 1k (bits/char)", "aya1k", "_lr1e-3", 3, False)]
    out = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
           r" & \multicolumn{2}{c}{Steps only} & \multicolumn{2}{c}{\dals{}} & \multicolumn{2}{c}{Cross-client} \\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}", r"Setting & All & Low & All & Low & All & Low \\", r"\midrule"]
    for name, task, suf, nd, hi in settings:
        cells = []
        for key in (STEPS, OURS, "fedit_poolXlin175"):
            d = runs[(runs.task == task) & (runs.method == key + suf) & (runs.model == "Qwen2.5-1.5B") & (runs.seed == 361)]
            if d.empty:
                cells += ["--", "--"]
                continue
            h, lo = GROUPS[task]
            per = d[h + lo]
            cells += [f"{per.mean(axis=1).iloc[0]:.{nd}f}", f"{per[lo].mean(axis=1).iloc[0]:.{nd}f}"]
        out.append(f"{name} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def table_budget() -> str:
    """Appendix: a smaller budget, and remedies that keep FedIT's compute (MASSIVE, 8 languages)."""
    return _variant_table([
        ("Uniform, 28 steps", "fedit_l28all"), ("Two-level (40 / 20 steps)", "fedit_l40cov"),
        (f"Steps {SQRT}, $B{{=}}1.4$", "fedit_alloc14"), (f"Steps {LIN}, $B{{=}}1.4$", "fedit_lin14"), (None, None),
        ("Larger local LR for far languages", "fedit_lrcov2"),
        ("Coverage-weighted sampling", "fedit_sampcov"), ("Server LR $\\times 2$", "fedit_slr2"),
        ("Server weights by \\dals{} steps", "fedit_lin175ampW"), ("Server scales by \\dals{} steps", "fedit_lin175ampS"),
        (f"Steps {SQRT}, $B{{=}}1$, floor 5", "fedit_alloc10")])


def table_lang16() -> str:
    spec = [("FedIT" + venue("ICASSP'24"), "fedit_base", "base"), ("Uniform, 35 steps", "fedit_l35all", "base"),
            ("Two-level (54 / 20 steps)", "fedit_l54cov", "base"), (f"DALS, {SQRT}", "fedit_alloc175", "base"),
            ("DALS, steps only", "fedit_lin175", "base"),
            ("MuLA-F" + venue("EMNLP'25"), "fedit_mulaf", "base"), ("MuLA-F + DALS steps", "fedit_mulaflin175", "base"),
            ("DALS, residuals only", RESID, "ours"), (FULLNAME, OURS, "ours")]
    rows, meta = [], []
    for name, key, kind in spec:
        s = summary("massive16", tuned(key))
        if s is None:
            continue
        rows.append((kind, [s["all"], s["high"], s["low"], s["worst"]], None))
        meta.append((name, kind, s))
    cells = ranked(rows, 4, True, 1)
    out = [r"\begin{tabular}{@{}lcrrrr@{}}", r"\toprule", r"Method & Comp. & All & High & Low & Worst \\", r"\midrule"]
    for (name, kind, s), c in zip(meta, cells):
        out.append((r"\oursrow " if kind == "ours" else "") + f"{name} & {s['compute']:.2f}$\\times$ & " + " & ".join(c) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def table_many() -> str:
    """Six clients per language (48 clients, 12 per round) holding the same data per language as the main setting."""
    spec = [("FedIT" + venue("ICASSP'24"), "fedit_base", "base"), ("Uniform, 35 steps", "fedit_l35all", "base"),
            ("DALS, steps only", STEPS, "base"), ("DALS, residuals only", RESID, "ours"), (FULLNAME, OURS, "ours")]
    rows, meta = [], []
    for name, key, kind in spec:
        s = summary("massive_many", key)
        if s is None:
            continue
        rows.append((kind, [s["all"], s["high"], s["low"], s["worst"]], None))
        meta.append((name, kind, s))
    cells = ranked(rows, 4, True, 1)
    out = [r"\begin{tabular}{@{}lcrrrr@{}}", r"\toprule", r"Method & Comp. & All & High & Low & Worst \\", r"\midrule"]
    for (name, kind, s), c in zip(meta, cells):
        out.append((r"\oursrow " if kind == "ours" else "") + f"{name} & {s['compute']:.2f}$\\times$ & " + " & ".join(c) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def table_mix() -> str:
    """Harder federations: mixed-language clients, and an imbalanced federation in which the poorly covered languages
    have one client with a third of their data while the others have three clients."""
    spec = [("FedIT" + venue("ICASSP'24"), "fedit_base", "base"), ("FlexLoRA" + venue("NeurIPS'24"), "fedit_flexlora", "base"),
            ("FedSA-LoRA" + venue("ICLR'25"), "fedit_fedsa", "base"), ("FedLFC$^\\ast$" + venue("NAACL'24 Findings"), "fedit_fedlfc", "base"),
            ("Power-of-choice" + venue("AISTATS'22"), "fedit_samppoc", "base"),
            ("MuLA-F$^\\ast$" + venue("EMNLP'25"), "fedit_mulaf", "base"), ("Uniform, 35 steps", "fedit_l35all", "base"),
            ("DALS, steps only", "fedit_lin175", "base"), ("MuLA-F$^\\ast$ + DALS steps", "fedit_mulaflin175", "base"),
            ("DALS, residuals only", RESID, "ours"), (FULLNAME, OURS, "ours")]
    tasks = ("massive_mix", "massive_imb")
    rows, meta = [], []
    for name, key, kind in spec:
        key = tuned(key)  # the rate selected on MASSIVE is reused here
        vals = []
        for task in tasks:
            s = summary(task, key)
            vals += [s[k] if s else np.nan for k in ("all", "low", "worst")]
        if all(np.isnan(v) for v in vals):
            continue
        rows.append((kind, vals, None))
        meta.append((name, kind))
    cells = ranked(rows, 6, True, 1)
    out = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
           r" & \multicolumn{3}{c}{Mixed-language clients} & \multicolumn{3}{c}{Imbalanced languages} \\",
           r"\cmidrule(lr){2-4}\cmidrule(l){5-7}", r"Method & All & Low & Worst & All & Low & Worst \\", r"\midrule"]
    for (name, kind), c in zip(meta, cells):
        out.append((r"\oursrow " if kind == "ours" else "") + name + " & " + " & ".join(c) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


MODELS = ["Qwen2.5-7B", "Qwen2.5-14B", "LLaMA-3.1-8B", "Mistral-7B", "Gemma-2-9B"]
LOWLR = "$^\\ddagger$"


def pick_lr(key: str, model: str, lrs=("1e-3", "3e-3")) -> str | None:
    """Learning rate of a method on a model: the one with the higher mean final dev score among the rates run, over the
    seeds run at every one of those rates (run_eqseed.sh evened most of them; Qwen2.5-14B DALS at 1e-3 has seed 361 only)."""
    best = None
    ds = {lr: runs[(runs.task == "massive") & (runs.method == f"{key}_lr{lr}") & (runs.model == model)] for lr in lrs}
    ds = {lr: d for lr, d in ds.items() if not d.empty}
    common = set.intersection(*(set(d.seed) for d in ds.values())) if ds else set()
    for lr in lrs:
        if lr not in ds:
            continue
        d = ds[lr][ds[lr].seed.isin(common)] if common else ds[lr]
        dev = pd.to_numeric(d["dev"], errors="coerce").mean() if "dev" in d else np.nan
        if best is None or (not np.isnan(dev) and (np.isnan(best[1]) or dev > best[1])):
            best = (lr, dev)
    return best[0] if best else None


def table_models() -> str:
    spec = [("FedIT" + venue("ICASSP'24"), "fedit_base", "base"), ("FlexLoRA" + venue("NeurIPS'24"), "fedit_flexlora", "base"),
            ("MuLA-F" + venue("EMNLP'25"), "fedit_mulaf", "base"), ("Uniform, 35 steps", "fedit_l35all", "base"),
            ("DALS, steps only", "fedit_lin175", "base"),
            (FULLNAME, OURS, "ours")]
    rows, meta, marks_all = [], [], []
    for name, key, kind in spec:
        vals, marks = [], []
        for model in MODELS:
            lr = pick_lr(key, model)
            s = summary("massive", f"{key}_lr{lr}", model=model) if lr else None
            vals += [s[k] if s else np.nan for k in ("all", "low")]
            marks += [LOWLR if (s and lr == "1e-3") else "", ""]
        if all(np.isnan(v) for v in vals):
            continue
        rows.append((kind, vals, None))
        meta.append((name, kind))
        marks_all.append(marks)
    cells = ranked(rows, 2 * len(MODELS), True, 1)
    short = {"Qwen2.5-7B": "Qwen2.5-7B", "Qwen2.5-14B": "Qwen2.5-14B", "LLaMA-3.1-8B": "LLaMA-3.1-8B",
             "Mistral-7B": "Mistral-7B", "Gemma-2-9B": "Gemma-2-9B"}
    out = [r"\begin{tabular}{@{}l" + "rr" * len(MODELS) + "@{}}", r"\toprule",
           " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{short[m]}}}" for m in MODELS) + r" \\",
           "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(MODELS))),
           "Method & " + " & ".join("All & Low" for _ in MODELS) + r" \\", r"\midrule"]
    for (name, kind), c, mk in zip(meta, cells, marks_all):
        c = [x + m if x != "--" else x for x, m in zip(c, mk)]
        out.append((r"\oursrow " if kind == "ours" else "") + name + " & " + " & ".join(c) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def table_sens() -> str:
    out = [r"\begin{tabular}{@{}llcrrrr@{}}", r"\toprule", r"Setting & Method & Comp. & All & High & Low & Worst \\", r"\midrule"]
    for label, rows in ((r"LoRA $r{=}8$, $\alpha{=}16$", [("FedIT", "fedit_base"), ("DALS, steps only", "fedit_lin175")]),
                        (r"LoRA $r{=}16$, $\alpha{=}32$", [("FedIT", "fedit_base_r16"), ("DALS, steps only", "fedit_lin175_r16")]),
                        (r"LoRA $r{=}32$, $\alpha{=}64$", [("FedIT", "fedit_base_r32"), ("DALS, steps only", "fedit_lin175_r32")]),
                        (r"Floor $s_{\min}$", [("10", "fedit_lin175_f10"), ("20 (default)", "fedit_lin175"), ("30", "fedit_lin175_f30")])):
        for i, (name, key) in enumerate(rows):
            s = summary("massive", key)
            if s is None:
                continue
            out.append(f"{label if i == 0 else ''} & {name} & {s['compute']:.2f}$\\times$ & {fmt(s['all'])} & {fmt(s['high'])} & "
                       f"{fmt(s['low'])} & {fmt(s['worst'])} \\\\")
        out.append(r"\midrule")
    out[-1] = r"\bottomrule"
    out.append(r"\end{tabular}")
    return "\n".join(out) + "\n"


def table_proxy_n() -> str:
    """Distances and DALS steps (B = 1.75) when the proxy uses fewer parallel sentences."""
    order = ["zh-CN", "en-US", "id-ID", "th-TH", "de-DE", "sw-KE", "cy-GB", "am-ET"]
    files = [("25", DATA / "proxies_extra" / "n25.jsonl"), ("50", DATA / "proxies_extra" / "n50.jsonl"),
             ("100", DATA / "proxies_extra" / "n100.jsonl"), ("200", DATA / "proxies_1p5b.jsonl")]
    out = [r"\begin{tabular}{@{}l" + "r" * len(order) + "@{}}", r"\toprule",
           "Sentences & " + " & ".join(f"\\texttt{{{l[:2]}}}" for l in order) + r" \\", r"\midrule"]
    for n, f in files:
        if not f.exists():
            continue
        c = {r["locale"]: r["nll_token"] * r["fertility"] for r in map(json.loads, open(f))}
        b = min(c[l] for l in order)
        steps = allocate({l: c[l] for l in order}, 1.75 * 20, 20)
        out.append(f"{n} & " + " & ".join(f"{c[l] - b:.1f} ({steps[l]})" for l in order) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def allocate(c: dict, budget: float, floor: float) -> dict:
    """Linear closed form with water-filling (same as closed_form_allocation, alpha = 1), integer by largest remainder."""
    base = min(c.values())
    d = {l: c[l] - base for l in c}
    k = len(d)
    order = sorted(d, key=d.get, reverse=True)
    steps = {l: float(floor) for l in d}
    for m in range(1, k + 1):
        act = order[:m]
        g = (budget * k - floor * (k - m)) / sum(d[l] for l in act)
        if all(g * d[l] >= floor for l in act) and all(g * d[l] < floor for l in order[m:]):
            steps = {l: (g * d[l] if l in act else float(floor)) for l in d}
            break
    ints = {l: int(np.floor(v)) for l, v in steps.items()}
    rest = int(round(sum(steps.values()))) - sum(ints.values())
    for l in sorted(d, key=lambda x: steps[x] - ints[x], reverse=True)[:max(rest, 0)]:
        ints[l] += 1
    return ints


def table_errors() -> str:
    """Error categories of the poorly covered languages, FedIT -> DALS, mean over the seeds available; with the larger
    models each method at the learning rate its dev score selects (as in Table models)."""
    files = [pd.read_csv(DATA / "errors.csv").assign(run=lambda d: "fed_mech_20261028/" + d.run)]
    files += [pd.read_csv(DATA / f) for f in ("errors2.csv", "errors3.csv", "errors4.csv", "errors5.csv", "errors6.csv") if (DATA / f).exists()]
    e = pd.concat(files).drop_duplicates(["run", "locale", "category"])  # errors5.csv: seeds missing before 2026-11-21; errors6.csv: 16-language seed 363
    e["stage"] = e.run.str.split("/").str[0]
    e["method"] = e.run.str.split("/").str[1].str.replace(r"_seed\d+", "", regex=True)
    low16 = {"fi-FI", "ta-IN", "sw-KE", "mn-MN", "my-MM", "cy-GB", "am-ET"}
    e = e[[(l in low16) if st.startswith("fed_lang16") else (l in {"sw-KE", "am-ET", "cy-GB"}) for st, l in zip(e.stage, e.locale)]]
    settings = [("MASSIVE, 1.5B", "fed_mech_20261028", None), ("16 languages", "fed_lang16_20261101", None),
                ("Mixed clients", "fed_mix_20261101", None), ("Qwen2.5-7B", "fed_7b_20261029", "Qwen2.5-7B"),
                ("Qwen2.5-14B", "fed_qwen14b_20261101", "Qwen2.5-14B"), ("LLaMA-3.1-8B", "fed_llama8b_20261101", "LLaMA-3.1-8B"),
                ("Mistral-7B", "fed_mistral7b_20261104", "Mistral-7B"), ("Gemma-2-9B", "fed_gemma9b_20261104", "Gemma-2-9B")]
    cats = ["exact", "intent", "slots", "values"]
    out = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
           r"Setting & Exact & Wrong intent & Wrong slot types & Wrong slot values \\", r"\midrule"]
    for name, stage, model in settings:
        keys = ("fedit_base", OURS) if model is None else (f"fedit_base_lr{pick_lr('fedit_base', model)}", f"{OURS}_lr{pick_lr(OURS, model)}")
        share = {}
        for m in keys:
            d = e[(e.stage == stage) & (e.method == m)]
            if d.empty:
                break
            tot = d.groupby("run")["count"].sum()
            per = d.groupby(["run", "category"])["count"].sum()
            sh = per / tot.reindex(per.index.get_level_values(0)).values * 100
            share[m] = sh.groupby("category").sum() / d.run.nunique()
        if len(share) < 2:
            continue
        cells = [f"{share[keys[0]].get(c, 0.0):.1f} $\\rightarrow$ {share[keys[1]].get(c, 0.0):.1f}" for c in cats]
        out.append(f"{name} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def table_proxies() -> str:
    """How well candidate language properties predict the federated gap and the return on extra steps."""
    from scipy.stats import pearsonr
    pr = {json.loads(x)["locale"]: json.loads(x) for x in open(DATA / "proxies_1p5b.jsonl")}
    nonlatin = {"zh-CN", "th-TH", "ja-JP", "ru-RU", "hi-IN", "ta-IN", "mn-MN", "my-MM", "am-ET"}
    l16 = ["zh-CN", "en-US", "ja-JP", "ru-RU", "fr-FR", "id-ID", "th-TH", "de-DE", "hi-IN", "fi-FI", "ta-IN", "sw-KE",
           "mn-MN", "my-MM", "cy-GB", "am-ET"]
    feats = [(r"Sentence NLL ($\Delta_\ell$)", lambda l: pr[l]["nll_token"] * pr[l]["fertility"]),
             ("Per-token NLL", lambda l: pr[l]["nll_token"]), ("Per-character NLL", lambda l: pr[l]["nll_char"]),
             ("Fertility (tokens per English token)", lambda l: pr[l]["fertility"]),
             ("Non-Latin script", lambda l: float(l in nonlatin))]
    dose = pd.read_csv(DATA / "dose.csv")
    central = dose[dose.arm == "full"].groupby("locale").test.mean()
    def mean(task, key, locs):
        return runs[(runs.task == task) & (runs.method == key) & (runs.model == "Qwen2.5-1.5B")][locs].mean()
    f8, u8 = mean("massive", "fedit_base", M8), mean("massive", "fedit_l35all", M8)
    f16, u16 = mean("massive16", "fedit_base", l16), mean("massive16", "fedit_l35all", l16)
    gap8 = [central[l] - f8[l] for l in M8]; ret8 = [u8[l] - f8[l] for l in M8]; ret16 = np.array([u16[l] - f16[l] for l in l16])
    out = [r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
           r" & \multicolumn{2}{c}{8 languages ($r$)} & 16 languages \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-4}",
           r"Property & Gap & Return & Return ($R^2$) \\", r"\midrule"]
    for name, f in feats:
        x8 = [f(l) for l in M8]; x16 = np.array([f(l) for l in l16])
        r16 = pearsonr(x16, ret16)[0]
        out.append(f"{name} & {pearsonr(x8, gap8)[0]:+.2f} & {pearsonr(x8, ret8)[0]:+.2f} & {r16 ** 2:.2f} \\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def table_sig(big: bool = False) -> str:
    """Paired bootstrap of DALS (steps + residuals, B = 1.75) against every method, same test utterances and seeds."""
    names = {"FedIT": "FedIT", "FFA-LoRA": "FFA-LoRA", "FLoRA": "FLoRA", "FlexLoRA": "FlexLoRA", "FedSA-LoRA": "FedSA-LoRA",
             "FedSA": "FedSA-LoRA", "FedProx": "FedProx", "FedAvgM": "FedAvgM", "FedAdam": "FedAdam", "FedFV": "FedFV",
             "PoC": "Power-of-choice", "MIFA": "MIFA", "FedLFC": "FedLFC", "MuLA-F": "MuLA-F",
             "Uniform35": "Uniform, 35 steps", "Uniform40": "Uniform, 40 steps ($2\\times$)", "sqrt175": r"DALS, $s\propto\sqrt{\Delta}$",
             "sqrt": r"DALS, $s\propto\sqrt{\Delta}$", "TwoLevel60": "Two-level (60 / 20)", "TwoLevel54": "Two-level (54 / 20)",
             "Rounds2x": "FedIT, 2$\\times$ rounds", "StepsOnly": "\\dals{}, steps only", "MuLAFsteps": "MuLA-F + \\dals{} steps",
             "Uniform35big": "Uniform, 35 steps", "FedIT1e3": "FedIT at $\\eta=10^{-3}$",
             "FedAvgM35": "FedAvgM, 35 steps", "PoC35": "Power-of-choice, 35 steps", "MuLAF35": "MuLA-F, 35 steps",
             "Res35": "Residuals + uniform 35 steps", "ResTwoLevel": "Residuals + two-level steps",
             "StepsNova": "Steps, FedNova-normalized", "FLORES": "\\dals{}, FLORES distances",
             "ResOnly": "\\dals{}, residuals only", "FedP2EFT": "FedP$^2$EFT", "LoRAPers": "LoRA personalization"}
    # one column wide: the setting is a group row, intervals to one decimal
    out = [r"\begin{tabular}{@{}lcrr@{}}", r"\toprule",
           r"\dals{} vs. & Seeds & $\Delta$All [95\% CI] & $\Delta$Low [95\% CI] \\"]
    star = lambda pv: "$^{\\ast}$" if pv < 0.001 else ""
    ci = lambda c: "[" + ", ".join(f"{float(x):.1f}" for x in str(c).strip("[] ").split(",")) + "]"
    small = (("MASSIVE", "sig_massive.csv"), ("Mixed clients", "sig_mix.csv"), ("Imbalanced languages", "sig_imb.csv"),
             ("16 languages", "sig_16.csv"), ("Six clients per language", "sig_many.csv"))
    large = (("Qwen2.5-7B", "sig_qwen7b.csv"), ("Qwen2.5-14B", "sig_qwen14b.csv"), ("LLaMA-3.1-8B", "sig_llama8b.csv"),
             ("Mistral-7B", "sig_mistral7b.csv"), ("Gemma-2-9B", "sig_gemma9b.csv"))
    for setting, f in (large if big else small):
        path = DATA / "significance" / f
        if not path.exists():
            continue
        d = pd.read_csv(path)
        out += [r"\midrule", f"\\multicolumn{{4}}{{@{{}}l}}{{\\textit{{{setting}}}}} \\\\"]
        for r in d.itertuples():
            out.append(f"{names.get(r.method, r.method)} & {r.seeds} & "
                       f"{r.d_all:+.1f}{star(r.p_all)} {ci(r.ci_all)} & {r.d_low:+.1f}{star(r.p_low)} {ci(r.ci_low)} \\\\")
    out.append(r"\bottomrule")
    out.append(r"\end{tabular}")
    return "\n".join(out) + "\n"


HEAT_CAP, HEAT_MAX = 15.0, 45  # shortfall (points) at which the shading saturates; strongest tint in percent


def heat(shortfall: float) -> str:
    """Cell shading for a method's shortfall to centralized training in one language (white below one point)."""
    if shortfall < 1.0:
        return ""
    tint = round(min(shortfall, HEAT_CAP) / HEAT_CAP * HEAT_MAX)
    return f"\\cellcolor{{heat!{tint}}}"


def table_perlang() -> str:
    proxy = nll_sent()
    order = sorted(M8, key=lambda l: proxy[l])
    base = proxy[order[0]]
    dose = pd.read_csv(DATA / "dose.csv")
    central = dose[dose.arm == "full"].groupby("locale").test.mean()
    out = [r"\begin{tabular}{@{}l" + "r" * len(order) + "@{}}", r"\toprule",
           "& " + " & ".join(f"\\texttt{{{l[:2]}}}" for l in order) + r" \\", r"\midrule",
           r"Distance $\Delta_\ell$ & " + " & ".join(f"{proxy[l] - base:.2f}" for l in order) + r" \\"]
    for key, label in (("fedit_lin175", f"Steps, {LIN}"), ("fedit_alloc175", f"Steps, {SQRT}")):
        path = DATA / "allocations.json"
        alloc = json.loads(path.read_text()).get(key) if path.exists() else None
        if alloc:
            out.append(label + " ($B{=}1.75$) & " + " & ".join(str(alloc[l]) for l in order) + r" \\")
    out += [r"\midrule", r"Centralized & " + " & ".join(fmt(central[l]) for l in order) + r" \\"]
    for name, key in (("FedIT", "fedit_base"), ("FedIT, 2$\\times$ rounds", "fedit_r100"), ("MuLA-F", "fedit_mulaf"),
                      ("Uniform, 28 steps", "fedit_l28all"), ("Two-level (60 / 20 steps)", "fedit_l60cov"),
                      (f"Steps {SQRT} ($B{{=}}1.75$)", "fedit_alloc175"), (f"Steps {LIN} ($B{{=}}1.4$)", "fedit_lin14"),
                      (f"Steps {LIN} ($B{{=}}1.75$)", "fedit_lin175"), (f"Steps {SQRT} ($B{{=}}1$, floor 5)", "fedit_alloc10"),
                      ("Residuals only", RESID), ("DALS", OURS)):
        s_ = summary("massive", key)
        if s_ is not None:
            out.append(name + " & " + " & ".join(heat(central[l] - s_[l]) + fmt(s_[l]) for l in order) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def table_assume() -> str:
    """Quantities the steps take as given, measured per language (Qwen2.5-1.5B, MASSIVE): the distance, the gradient
    norm of the sequence loss at w0 on the 200 parallel sentences (grad_norm_probe.py), the dev loss per sequence at
    w0 and its attainable value f* fitted to each language trained alone (Appendix probe), and the steps of the
    closed form from Delta and from Delta / G (G relative to its mean)."""
    proxy = nll_sent()
    order = sorted(M8, key=lambda l: proxy[l])
    base = proxy[order[0]]
    delta = {l: proxy[l] - base for l in order}
    g = json.loads((DATA / "grad_norm_w0.json").read_text())
    gm = np.mean([g[l]["grad_dense_seq"] for l in order])
    cur, fits = fit_probe()
    f0 = cur.loc[0]
    s1 = allocate(delta, 35, 20)
    s2 = allocate({l: delta[l] * gm / g[l]["grad_dense_seq"] for l in order}, 35, 20)
    row = lambda name, vals: name + " & " + " & ".join(vals) + r" \\"
    out = [r"\begin{tabular}{@{}l" + "r" * len(order) + "@{}}", r"\toprule",
           "& " + " & ".join(f"\\texttt{{{l[:2]}}}" for l in order) + r" \\", r"\midrule",
           row(r"Distance $\Delta_\ell$", [f"{delta[l]:.1f}" for l in order]),
           row(r"Gradient norm $G_\ell/\bar G$", [f"{g[l]['grad_dense_seq'] / gm:.2f}" for l in order]),
           r"\midrule",
           row(r"Loss at $w_0$", [f"{f0[l]:.1f}" for l in order]),
           row(r"Attainable loss $f^\star_\ell$", [f"{fits[l]['f_star']:.1f}" for l in order]),
           row(r"Excess loss", [f"{f0[l] - fits[l]['f_star']:.1f}" for l in order]),
           r"\midrule",
           row(r"Steps from $\Delta_\ell$", [str(s1[l]) for l in order]),
           row(r"Steps from $\Delta_\ell\bar G/G_\ell$", [str(s2[l]) for l in order]),
           r"\bottomrule", r"\end{tabular}"]
    ex = np.array([f0[l] - fits[l]["f_star"] for l in order]); d = np.array([delta[l] for l in order])
    slope, icept = np.polyfit(d, ex, 1)
    gv = np.array([g[l]["grad_dense_seq"] for l in order])
    (TAB / "assume.json").write_text(json.dumps({
        "excess_r": float(np.corrcoef(d, ex)[0, 1]), "excess_slope": float(slope), "excess_intercept": float(icept),
        "fstar_range": float(max(fits[l]["f_star"] for l in order) - min(fits[l]["f_star"] for l in order)),
        "g_cv": float(gv.std() / gv.mean()), "g_ratio": float(gv.max() / gv.min()), "g_r_delta": float(np.corrcoef(d, gv)[0, 1]),
        "steps_max_change": int(max(abs(s2[l] - s1[l]) for l in order))}, indent=1))
    return "\n".join(out) + "\n"


def table_swap() -> str:
    """Residual swap (two reruns of DALS that save the adapters, fed_massive_parse.py --pool-eval-swap 500): each
    language's first 500 test utterances evaluated with every language's residual and with none, mean of the seeds.
    Also writes the language-ID routing numbers (--pool-eval-route) to swap.json."""
    d = json.loads((DATA / "probe_swap_route.json").read_text())
    seeds = sorted(d)
    proxy = nll_sent()
    order = sorted(M8, key=lambda l: proxy[l])
    high, low = GROUPS["massive"]
    m = {l: {k: 100 * np.mean([d[s]["swap"]["matrix"][l][k] for s in seeds]) for k in order} for l in order}
    none = {l: 100 * np.mean([d[s]["swap"]["none"][l] for s in seeds]) for l in order}
    out = [r"\begin{tabular}{@{}l" + "r" * len(order) + "r@{}}", r"\toprule",
           r"Test & \multicolumn{" + str(len(order)) + r"}{c}{Residual of} & None \\",
           r"\cmidrule(lr){2-" + str(len(order) + 1) + "}",
           " & " + " & ".join(f"\\texttt{{{k[:2]}}}" for k in order) + r" & \\", r"\midrule"]
    for l in order:
        cells = [(f"\\textbf{{{m[l][k]:.1f}}}" if k == l else heat(none[l] - m[l][k]) + f"{m[l][k]:.1f}") for k in order]
        out.append(f"\\texttt{{{l[:2]}}} & " + " & ".join(cells) + f" & {none[l]:.1f} \\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    grp = lambda L, f: float(np.mean([f(l) for l in L]))
    others = lambda l, K: np.mean([m[l][k] for k in K if k != l])
    below = sum(max(d[s]["swap"]["matrix"][l][k] for k in order if k != l) < d[s]["swap"]["none"][l] for s in seeds for l in low)
    rt = {s: d[s]["route"] for s in seeds}
    stats = {
        "low_own": grp(low, lambda l: m[l][l]), "low_none": grp(low, lambda l: none[l]),
        "low_other": grp(low, lambda l: others(l, order)),
        "high_own": grp(high, lambda l: m[l][l]), "high_none": grp(high, lambda l: none[l]),
        "high_other": grp(high, lambda l: others(l, order)), "high_other_low": grp(high, lambda l: others(l, low)),
        "high_other_high": grp(high, lambda l: others(l, high)),
        "low_best_other_below_none": f"{below}/{len(low) * len(seeds)}",
        "lid_min": min(min(rt[s]["lid_accuracy"].values()) for s in seeds),
        "lid_max": max(max(rt[s]["lid_accuracy"].values()) for s in seeds),
        "routed_all": {s: 100 * np.mean(list(rt[s]["exact"].values())) for s in seeds},
        "declared_all": {s: 100 * d[s]["declared_all"] for s in seeds},
        "routed_low": {s: 100 * np.mean([rt[s]["exact"][l] for l in low]) for s in seeds},
        "declared_low": {s: 100 * np.mean([d[s]["declared"][l] for l in low]) for s in seeds},
        "max_abs_diff_lang": max(abs(rt[s]["exact"][l] - d[s]["declared"][l]) * 100 for s in seeds for l in order)}
    (TAB / "swap.json").write_text(json.dumps(stats, indent=1))
    return "\n".join(out) + "\n"


def table_diag() -> str:
    """Gain on low-coverage languages from 2x rounds vs from DALS: DALS helps where extra rounds help."""
    tasks = [("massive", "MASSIVE (EM)", "", 1, 1), ("wikiann", "WikiANN (F1)", "_lr3e-3", 1, 1),
             ("aya", "Aya (bits/char)", "_lr3e-3", 2, -1), ("aya1k", "Aya 1k (bits/char)", "_lr1e-3", 2, -1),
             ("xlsum", "XL-Sum (chrF)", "_lr1e-3", 1, 1)]
    out = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule", r"Task & FedIT & \multicolumn{3}{c}{Gain on poorly covered languages} \\",
           r"\cmidrule(l){3-5}", r" & Low & 2$\times$ rounds & Steps only & DALS \\", r"\midrule"]
    for task, name, suf, nd, sign in tasks:
        b, r = summary(task, "fedit_base" + suf), summary(task, "fedit_r100" + suf)
        d, mark = pick(task, "fedit_lin175" + suf, "fedit_l60cov" + suf)
        f = summary(task, OURS + suf)
        g = lambda x: "--" if x is None else f"{sign * (x['low'] - b['low']):+.{nd}f}"
        out.append(f"{name} & {fmt(b['low'], nd=nd)} & {g(r)} & {g(d)}{mark} & {g(f)} \\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 8,
                     "pdf.fonttype": 42, "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "stix"})
BLUE, RED, GRAY = "#27348b", "#b5121b", "#8a8a8a"


def nll_sent() -> dict:
    rows = [json.loads(x) for x in open(DATA / "proxies_1p5b.jsonl")]
    return {r["locale"]: r["nll_token"] * r["fertility"] for r in rows}


def fig_teaser() -> None:
    """Page-1 example (one column): under FedAvg the poorly covered languages are still improving when training stops,
    and their shortfall against centralized training follows the distance measured before training."""
    hi, lo = GROUPS["massive"]
    curves = pd.read_csv(DATA / "curves.csv")
    curves = curves[curves.stage == "fed_mech_20261028"]
    dose = pd.read_csv(DATA / "dose.csv")
    central = dose[dose.arm == "full"].groupby("locale").test.mean()
    proxy = nll_sent()
    base = min(proxy[l] for l in M8)
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.15, 1.5), gridspec_kw={"width_ratios": [1, 1.08]})

    for group, colour, name in ((hi, RED, "well covered"), (lo, BLUE, "poorly covered")):
        d = curves[(curves.method == "fedit_base") & curves.locale.isin(group)].groupby("round").dev.mean()
        a.plot(d.index, d.values, color=colour, lw=1.1, marker="o", ms=2.0, label=name)
    a.set_xlabel("Round"); a.set_ylabel("Dev exact match (%)")
    a.set_title("(a) Equal local steps", loc="left", fontsize=7.5, fontweight="bold")
    a.set_ylim(0, 72)
    a.annotate("still rising", xy=(49, 26), xytext=(22, 4), fontsize=6.3, color=BLUE,
               arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.6))
    a.legend(frameon=False, fontsize=6.2, loc="center right", bbox_to_anchor=(1.02, 0.55), handlelength=1.4)

    fed = runs[(runs.task == "massive") & (runs.method == "fedit_base") & (runs.model == "Qwen2.5-1.5B")][M8].mean()
    xs = np.array([proxy[l] - base for l in M8]); ys = np.array([central[l] - fed[l] for l in M8])
    cols = [BLUE if l in lo else RED for l in M8]
    b.scatter(xs, ys, s=12, c=cols, zorder=3)
    k, c0 = np.polyfit(xs, ys, 1)
    g = np.linspace(-0.3, xs.max() + 0.4, 10)
    b.plot(g, k * g + c0, color=GRAY, lw=0.7, ls="--", zorder=1)
    off = {"en": (2, -7), "de": (2, -6), "id": (-9, 2), "th": (2, 1), "zh": (2, 2), "sw": (-10, 2), "cy": (2, -6), "am": (-11, -2)}
    for l, x, y in zip(M8, xs, ys):
        b.annotate(l[:2], (x, y), xytext=off.get(l[:2], (2, 2)), textcoords="offset points", fontsize=5.8)
    b.text(0.04, 0.96, f"$r = {np.corrcoef(xs, ys)[0, 1]:.2f}$", transform=b.transAxes, va="top", fontsize=6.8)
    b.axhline(0, color="black", lw=0.4)
    b.set_xlabel(r"Distance $\Delta_\ell$"); b.set_ylabel("Centralized $-$ fed. (pts)")
    b.set_title("(b) Gap follows distance", loc="left", fontsize=7.5, fontweight="bold")
    fig.tight_layout(w_pad=0.8, pad=0.2)
    fig.savefig(FIG / "teaser_plot.pdf")  # plain version; the paper uses teaser.pdf from teaser.tex (TikZ)
    plt.close(fig)


def fig_steps() -> None:
    hi, lo = GROUPS["massive"]
    ks = [("fedit_base", 20), ("fedit_l40cov", 40), ("fedit_l60cov", 60), ("fedit_l80cov", 80)]
    fig, ax = plt.subplots(figsize=(3.0, 1.9))
    for col, colour, name in (("low", BLUE, "poorly covered"), ("high", RED, "well covered")):
        ax.plot([k for _, k in ks], [summary("massive", m)[col] for m, _ in ks], color=colour, marker="o", ms=3, lw=1.1,
                label=name)
    for key, x, name in (("fedit_l28all", 40, "uniform, same compute"),):
        s = summary("massive", key)
        ax.scatter([x], [s["low"]], marker="^", color=BLUE, facecolor="white", s=20, zorder=3)
        ax.annotate(name, (x, s["low"]), xytext=(5, -8), textcoords="offset points", fontsize=6, color=BLUE)
    ax.set_xticks([20, 40, 60, 80])
    ax.set_xlabel("Local steps of poorly covered clients (others 20)", fontsize=7)
    ax.set_ylabel("Test exact match (%)")
    ax.legend(frameon=False, fontsize=6.5, loc="center right")
    fig.tight_layout()
    fig.savefig(FIG / "steps.pdf")
    plt.close(fig)


def fit_probe() -> tuple[pd.DataFrame, dict]:
    from scipy.optimize import curve_fit
    rows = [json.loads(x) for f in sorted((DATA / "rate_probe").glob("seed*.jsonl")) for x in open(f)]
    cur = pd.DataFrame(rows).pivot_table(index="step", columns="locale", values="dev_nll_seq", aggfunc="mean")
    fits = {}
    for l in cur.columns:
        t, y = cur.index.values.astype(float), cur[l].values
        stop = int(np.argmin(y)) + 1
        f = lambda t, f0, a, t0, al: f0 + a * (t + t0) ** (-al)
        p, _ = curve_fit(f, t[:stop], y[:stop], p0=(y[:stop].min() * 0.95, (y[0] - y[:stop].min()) * 10, 10.0, 0.7),
                         bounds=([0, 0, 0.5, 0.05], [np.inf, np.inf, 500, 5]), maxfev=200000)
        fits[l] = {"f_star": p[0], "a": p[1], "t0": p[2], "alpha": p[3], "t_min": float(t[stop - 1])}
    return cur, fits


def fig_probe() -> None:
    cur, fits = fit_probe()
    proxy = nll_sent()
    base = min(proxy[l] for l in M8)
    hi, lo = GROUPS["massive"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.15, 1.65), gridspec_kw={"width_ratios": [1.25, 1]})
    for l in sorted(M8, key=proxy.get):
        colour = BLUE if l in lo else RED
        d = cur[l][cur.index >= 25]
        a.plot(d.index, d.values, color=colour, lw=0.9, alpha=0.9)
        if l in lo:
            a.annotate(l[:2], (d.index[-1], d.values[-1]), xytext=(2, 0), textcoords="offset points", fontsize=5.5,
                       color=colour, va="center")
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("Steps (one language alone)", fontsize=6.5); a.set_ylabel("Dev NLL per sequence", fontsize=6.5)
    a.tick_params(labelsize=6)
    a.text(0.97, 0.97, "well covered", color=RED, transform=a.transAxes, ha="right", va="top", fontsize=5.5)
    a.text(0.97, 0.86, "poorly covered", color=BLUE, transform=a.transAxes, ha="right", va="top", fontsize=5.5)
    a.set_title("(a) Convergence", loc="left", fontsize=7, fontweight="bold")
    xs = [proxy[l] - base for l in M8]; ys = [fits[l]["alpha"] for l in M8]
    b.scatter(xs, ys, s=10, color=[BLUE if l in lo else RED for l in M8], zorder=3)
    for l, x, y in zip(M8, xs, ys):
        b.annotate(l[:2], (x, y), xytext=(2, 2), textcoords="offset points", fontsize=5.5)
    b.axhline(1.0, color=GRAY, lw=0.5, ls="--")
    b.set_xlabel(r"Distance $\Delta_\ell$", fontsize=6.5); b.set_ylabel(r"Fitted rate $\alpha_\ell$", fontsize=6.5)
    b.tick_params(labelsize=6)
    b.set_title("(b) Rate", loc="left", fontsize=7, fontweight="bold")
    fig.tight_layout(w_pad=0.8)
    fig.savefig(FIG / "probe.pdf")
    plt.close(fig)
    (TAB / "probe_fits.json").write_text(json.dumps(fits, indent=1))


def rounds_to(curve: pd.Series, target: float) -> float:
    """First round at which the (linearly interpolated) dev curve reaches target."""
    xs, ys = curve.index.values.astype(float), curve.values
    for i in range(len(xs)):
        if ys[i] >= target:
            if i == 0:
                return xs[0]
            return xs[i - 1] + (target - ys[i - 1]) * (xs[i] - xs[i - 1]) / (ys[i] - ys[i - 1])
    return float("nan")


def fig_rounds() -> dict:
    hi, lo = GROUPS["massive"]
    c = pd.read_csv(DATA / "curves.csv")
    c = c[(c.stage == "fed_mech_20261028") & (c["round"] <= 50)]
    spec = [("fedit_base", "FedIT", GRAY, "-"), ("fedit_mulaf", "MuLA-F", "#6a8caf", "-"),
            ("fedit_l35all", "Uniform, 35 steps", "#c08a2b", "--"), ("fedit_lin175", "DALS, steps only", "#7f8fd6", "--"),
            (OURS, "DALS (ours)", BLUE, "-")]
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(3.15, 1.7))
    for ax, group, title in ((axes[0], lo, "(a) Poorly covered"), (axes[1], hi + lo, "(b) All languages")):
        base = None
        for key, name, colour, ls in spec:
            d = c[c.method == key]
            if d.empty:
                continue
            g = d[d.locale.isin(group)].groupby(["seed", "round"]).dev.mean().groupby("round").mean()
            ax.plot(g.index, g.values, color=colour, ls=ls, lw=1.1, marker="o", ms=2, label=name)
            if key == "fedit_base":
                base = g
        ax.axhline(base.iloc[-1], color=GRAY, lw=0.5, ls=":")
        ax.set_title(title, loc="left", fontsize=7, fontweight="bold")
        ax.set_xlabel("Communication round", fontsize=6.5)
        ax.tick_params(labelsize=6)
        g = c[(c.method == OURS) & c.locale.isin(group)].groupby(["seed", "round"]).dev.mean().groupby("round").mean()
        out[title] = {"fedit_final": float(base.iloc[-1]), "dals_rounds_to_fedit_final": rounds_to(g, float(base.iloc[-1]))}
    axes[0].set_ylabel("Dev exact match (%)", fontsize=6.5)
    axes[1].legend(frameon=False, fontsize=5.2, loc="lower right")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(FIG / "rounds.pdf")
    plt.close(fig)
    (TAB / "rounds.json").write_text(json.dumps(out, indent=1))
    return out


def fig_returns() -> dict:
    """(a) Return on extra local steps per language (35 uniform steps minus FedIT) against the distance;
    (b) alignment of the base model's task representation with English against the distance."""
    from scipy.stats import pearsonr
    proxy = nll_sent()
    l16 = ["zh-CN", "en-US", "ja-JP", "ru-RU", "fr-FR", "id-ID", "th-TH", "de-DE", "hi-IN", "fi-FI", "ta-IN", "sw-KE",
           "mn-MN", "my-MM", "cy-GB", "am-ET"]
    base16 = min(proxy[l] for l in l16)
    out, pts, bound = {}, {}, None
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.15, 1.75))
    for task, locs, marker, face, name in (("massive", M8, "o", BLUE, "8 languages"), ("massive16", l16, "o", "white", "16 languages")):
        g1 = runs[(runs.task == task) & (runs.method == "fedit_l35all") & (runs.model == "Qwen2.5-1.5B")][locs].mean()
        g0 = runs[(runs.task == task) & (runs.method == "fedit_base") & (runs.model == "Qwen2.5-1.5B")][locs].mean()
        xs = np.array([proxy[l] - base16 for l in locs]); ys = np.array([g1[l] - g0[l] for l in locs])
        a.scatter(xs, ys, s=12, marker=marker, facecolor=face, edgecolor=BLUE, lw=0.7, zorder=3, label=name)
        out[f"returns_{task}"] = {"r": float(pearsonr(xs, ys)[0]), "gains": {l: float(g1[l] - g0[l]) for l in locs}}
        pts[task] = {l: (float(x), float(y)) for l, x, y in zip(locs, xs, ys)}
        if task == "massive":
            for l, x, y in zip(locs, xs, ys):
                a.annotate(l[:2], (x, y), xytext=(2, 1.5), textcoords="offset points", fontsize=5)
            # The bound predicts gain = E(20) - E(35) proportional to D^2; with D ~ Delta (Lemma 1, far end): c0 + c Delta^2.
            X = np.column_stack([np.ones(len(xs)), xs ** 2])
            beta = np.linalg.lstsq(X, ys, rcond=None)[0]
            grid = np.linspace(0, xs.max() * 1.03, 50)
            a.plot(grid, beta[0] + beta[1] * grid ** 2, color=BLUE, lw=0.7, ls="--", zorder=2)
            bound = (float(beta[0]), float(beta[1]), float(grid.max()))
            from scipy.optimize import curve_fit
            pfit = curve_fit(lambda x, c0, c, q: c0 + c * x ** q, xs, ys, p0=(0, 0.1, 1.5),
                             bounds=([-5, 0, 0.1], [5, 10, 4]), maxfev=100000)[0]
            r2 = lambda q: 1 - ((ys - np.column_stack([np.ones(len(xs)), xs ** q]) @ np.linalg.lstsq(
                np.column_stack([np.ones(len(xs)), xs ** q]), ys, rcond=None)[0]) ** 2).sum() / ((ys - ys.mean()) ** 2).sum()
            out["exponent_massive"] = {"fitted": float(pfit[2]), "r2_delta": float(r2(1.0)), "r2_delta2": float(r2(2.0))}
    a.axhline(0, color="black", lw=0.4)
    a.set_xlabel(r"Distance $\Delta_\ell$", fontsize=6.5); a.set_ylabel("Gain from extra steps (pts)", fontsize=6.5)
    a.set_title("(a) Return on training", loc="left", fontsize=7, fontweight="bold")
    a.legend(frameon=False, fontsize=5, loc="upper left", handletextpad=0.2)
    a.tick_params(labelsize=6)
    al = pd.read_csv(DATA / "alignment_base16.csv")
    al = al[(al.run == "base") & (al.layer == al.layer.max()) & (al.locale != "en-US")]
    xs = np.array([proxy[l] - base16 for l in al.locale]); ys = al.retrieval.values * 100
    b.scatter(xs, ys, s=12, color=GRAY, zorder=3)
    for l, x, y in zip(al.locale, xs, ys):
        b.annotate(l[:2], (x, y), xytext=(2, 1.5), textcoords="offset points", fontsize=5)
    out["alignment_r"] = float(pearsonr(xs, ys)[0])
    align = {l: (float(x), float(y)) for l, x, y in zip(al.locale, xs, ys)}
    b.set_xlabel(r"Distance $\Delta_\ell$", fontsize=6.5); b.set_ylabel("Retrieval of English (%)", fontsize=6.5)
    b.set_title("(b) Base-model alignment", loc="left", fontsize=7, fontweight="bold")
    b.tick_params(labelsize=6)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(FIG / "returns_mpl.pdf")
    plt.close(fig)
    (TAB / "returns.json").write_text(json.dumps(out, indent=1))
    write_returns_tikz(pts, bound, align, out)
    return out


def _tikz_panel(sets, labels=(), fits=()) -> str:
    """pgfplots body of one scatter panel: dashed fits, point sets and language codes (offsets in pt; a leader line when
    the code sits away from its point)."""
    body = [f"\\addplot[{st}, domain={lo:.3f}:{hi:.3f}] {{{expr}}};" for st, expr, lo, hi in fits]
    for st, pts in sets:
        body.append(f"\\addplot[{st}] coordinates {{" + " ".join(f"({x:.3f},{y:.4f})" for x, y in pts.values()) + "};")
    for st, code, (x, y), (dx, dy), lead in labels:
        if lead:
            body.append(f"\\draw[leadln] (axis cs:{x:.3f},{y:.4f}) -- ([xshift={0.6 * dx:.1f}pt,yshift={0.6 * dy:.1f}pt]axis cs:{x:.3f},{y:.4f});")
        body.append(f"\\node[{st}] at ([xshift={dx}pt,yshift={dy}pt]axis cs:{x:.3f},{y:.4f}) {{{code}}};")
    return "\n".join(body)


def _linfit(pts: dict):
    x = np.array([v[0] for v in pts.values()]); y = np.array([v[1] for v in pts.values()])
    m, c = np.polyfit(x, y, 1)
    return f"{m:.6f}*x+({c:.6f})", float(x.min()), float(x.max())


def _write_tikz_data(path: Path, macros: dict, scalars: dict) -> None:
    out = [f"% generated by make_assets.py for {path.stem.replace('_data', '')}.tex; do not edit"]
    out += [f"\\newcommand{{\\{k}}}{{%\n{v}}}" for k, v in macros.items()]
    out += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in scalars.items()]
    path.write_text("\n".join(out) + "\n")


def _rfmt(r: float) -> str:
    return f"{r:.2f}".replace("-", "$-$")


def _labels(st: str, pts: dict, spec: dict) -> list:
    """spec: locale -> (dx, dy) or (dx, dy, lead)."""
    return [(st, l[:2], pts[l], v[:2], len(v) > 2 and v[2]) for l, v in spec.items() if l in pts]


def write_residual_tikz(pts: dict, stats: dict) -> None:
    """Data of Figure fig:residual for figures/residual.tex (style of Figures 1-2; navy 8 languages, orange 16)."""
    p8a, p16a = pts["massive"]["lam"], pts["massive16"]["lam"]
    p8b, p16b = pts["massive"]["gain"], pts["massive16"]["gain"]
    lin = lambda st, d: (st,) + _linfit(d)
    a = _tikz_panel([("p16", p16a), ("p8", p8a)],
                    _labels("lab8", p8a, {"zh-CN": (-7, 2), "en-US": (0, 5), "de-DE": (7, 2), "sw-KE": (-7, 3),
                                          "cy-GB": (7, 2), "am-ET": (0, -6)}),
                    [lin("fit16", p16a), lin("fit8", p8a)])
    b = _tikz_panel([("p16", p16b), ("p8", p8b)],
                    _labels("lab16", p16b, {"fi-FI": (-7, 2), "ta-IN": (-7, 2), "sw-KE": (-7, 2), "mn-MN": (7, 1),
                                            "my-MM": (-7, 1), "cy-GB": (7, -1), "am-ET": (7, 0)})
                    + _labels("lab8", p8b, {"sw-KE": (-7, 2), "cy-GB": (2, -6), "am-ET": (7, 0)}),
                    [lin("fit16", p16b), lin("fit8", p8b)])
    _write_tikz_data(FIG / "residual_data.tex", {"resPanelA": a, "resPanelB": b},
                     {"resRlamEight": _rfmt(stats["lambda_massive"]["r"]), "resRlamSixteen": _rfmt(stats["lambda_massive16"]["r"]),
                      "resRgainEight": _rfmt(stats["resid_gain_massive"]["r"]),
                      "resRgainSixteen": _rfmt(stats["resid_gain_massive16"]["r"])})


def write_returns_tikz(pts: dict, bound: tuple, align: dict, stats: dict) -> None:
    """Data of Figure fig:returns for figures/returns.tex: (a) gain from 35 instead of 20 steps with the bound's
    c0 + c Delta^2 fitted to the 8 languages; (b) the base model's retrieval of English for the 16 languages."""
    p8, p16 = pts["massive"], pts["massive16"]
    c0, c, hi = bound
    a = _tikz_panel([("p16", p16), ("p8", p8)],
                    _labels("lab8", p8, {"zh-CN": (-7, 0), "en-US": (6, -4), "de-DE": (7, -2), "sw-KE": (-7, 2),
                                         "cy-GB": (6, -5), "am-ET": (7, 1)}),
                    [("fit8", f"{c0:.5f}+{c:.6f}*x^2", 0.0, hi)])
    b = _tikz_panel([("p16", align)],
                    _labels("lab16", align, {"zh-CN": (6, 2), "fr-FR": (-6, 3), "de-DE": (7, 1), "ja-JP": (-7, 1),
                                             "ru-RU": (7, 3), "id-ID": (7, -1), "th-TH": (7, -3), "hi-IN": (-7, 0),
                                             "fi-FI": (7, 1), "ta-IN": (-7, 1), "sw-KE": (-6, 7, True), "mn-MN": (3, 10, True),
                                             "cy-GB": (8, 5, True), "my-MM": (-3, -7, True), "am-ET": (7, 0)}),
                    [("fit16",) + _linfit(align)])
    _write_tikz_data(FIG / "returns_data.tex", {"retPanelA": a, "retPanelB": b},
                     {"retREight": _rfmt(stats["returns_massive"]["r"]), "retRSixteen": _rfmt(stats["returns_massive16"]["r"]),
                      "alignR": _rfmt(stats["alignment_r"])})


def fig_residual() -> dict:
    """(a) Shrinkage lambda_l that the language residuals estimate during training, against the distance (never given
    to them); (b) gain from the residuals alone (FedIT's compute) per language, against the distance."""
    from scipy.stats import pearsonr
    proxy = nll_sent()
    l16 = GROUPS["massive16"][0] + GROUPS["massive16"][1]
    base16 = min(proxy[l] for l in l16)
    lam = pd.read_csv(DATA / "lambdas.csv")
    out, pts = {}, {}
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.15, 1.75))
    for task, locs, face, name in (("massive", M8, BLUE, "8 languages"), ("massive16", l16, "white", "16 languages")):
        d = lam[(lam.task == task) & (lam.method == OURS) & (lam.model == "Qwen2.5-1.5B")].groupby("locale")["lambda"].mean()
        locs = [l for l in locs if l in d.index]
        if not locs:
            continue
        xs = np.array([proxy[l] - base16 for l in locs]); ys = np.array([d[l] for l in locs])
        pts.setdefault(task, {})["lam"] = {l: (float(x), float(y)) for l, x, y in zip(locs, xs, ys)}
        a.scatter(xs, ys, s=12, facecolor=face, edgecolor=BLUE, lw=0.7, zorder=3, label=name)
        out[f"lambda_{task}"] = {"r": float(pearsonr(xs, ys)[0]), "lambda": {l: float(d[l]) for l in locs}}
        if task == "massive":
            off = {"sw-KE": (-9, 2), "cy-GB": (3, 1), "am-ET": (3, -4), "th-TH": (3, -5), "de-DE": (3, 1), "id-ID": (-7, 3),
                   "zh-CN": (3, 1), "en-US": (3, 1)}
            for l, x, y in zip(locs, xs, ys):
                a.annotate(l[:2], (x, y), xytext=off.get(l, (2, 1.5)), textcoords="offset points", fontsize=5)
        g1 = runs[(runs.task == task) & (runs.method == RESID) & (runs.model == "Qwen2.5-1.5B")]
        g0 = runs[(runs.task == task) & (runs.method == "fedit_base") & (runs.model == "Qwen2.5-1.5B")]
        if len(g1):
            seeds = sorted(set(g1.seed) & set(g0.seed)) or sorted(set(g1.seed))
            m1 = g1[g1.seed.isin(seeds)][locs].mean(); m0 = g0[g0.seed.isin(seeds)][locs].mean() if len(g0[g0.seed.isin(seeds)]) else g0[locs].mean()
            ys2 = np.array([m1[l] - m0[l] for l in locs])
            pts[task]["gain"] = {l: (float(x), float(y)) for l, x, y in zip(locs, xs, ys2)}
            b.scatter(xs, ys2, s=12, facecolor=face, edgecolor=BLUE, lw=0.7, zorder=3, label=name)
            out[f"resid_gain_{task}"] = {"r": float(pearsonr(xs, ys2)[0]), "seeds": seeds,
                                         "gain": {l: float(m1[l] - m0[l]) for l in locs}}
            if task == "massive16":
                off = {"my-MM": (-9, 2), "cy-GB": (3, -1), "mn-MN": (3, 0), "sw-KE": (3, 0), "ta-IN": (3, 0), "am-ET": (3, 0),
                       "fi-FI": (3, -3)}
                for l, x, y in zip(locs, xs, ys2):
                    if y > 5 or x > 6:
                        b.annotate(l[:2], (x, y), xytext=off.get(l, (2, 1.5)), textcoords="offset points", fontsize=5)
    a.set_xlabel(r"Distance $\Delta_\ell$", fontsize=6.5); a.set_ylabel(r"Estimated $\lambda_\ell$ (share pooled)", fontsize=6.5)
    a.set_title("(a) What each language keeps", loc="left", fontsize=7, fontweight="bold")
    a.legend(frameon=False, fontsize=5, loc="lower left", handletextpad=0.2)
    a.tick_params(labelsize=6)
    b.axhline(0, color="black", lw=0.4)
    b.set_xlabel(r"Distance $\Delta_\ell$", fontsize=6.5); b.set_ylabel("Gain from residuals (pts)", fontsize=6.5)
    b.set_title("(b) Who gains from it", loc="left", fontsize=7, fontweight="bold")
    b.tick_params(labelsize=6)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(FIG / "residual_mpl.pdf")
    plt.close(fig)
    (TAB / "residual.json").write_text(json.dumps(out, indent=1))
    write_residual_tikz(pts, out)
    return {k: v["r"] for k, v in out.items()}


def generate_all(results_dir: Path | None = None, out_dir: Path | None = None) -> dict:
    global DATA, FIG, TAB, runs
    if results_dir is not None:
        DATA = Path(results_dir)
        runs = pd.read_csv(DATA / "runs.csv")
    if out_dir is not None:
        FIG = Path(out_dir) / "figures"
        TAB = Path(out_dir) / "tables"
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / "main.tex").write_text(table_main())
    (TAB / "qwen7b.tex").write_text(table_7b())
    (TAB / "llama.tex").write_text(table_7b("LLaMA-3.1-8B"))
    (TAB / "gemma.tex").write_text(table_7b("Gemma-2-9B"))
    (TAB / "tasks.tex").write_text(table_tasks())
    (TAB / "ablation.tex").write_text(table_ablation())
    (TAB / "budget.tex").write_text(table_budget())
    (TAB / "cross.tex").write_text(table_cross())
    (TAB / "perlang.tex").write_text(table_perlang())
    (TAB / "assume.tex").write_text(table_assume())
    (TAB / "swap.tex").write_text(table_swap())
    (TAB / "diag.tex").write_text(table_diag())
    (TAB / "lang16.tex").write_text(table_lang16())
    (TAB / "many.tex").write_text(table_many())
    (TAB / "mix.tex").write_text(table_mix())
    (TAB / "errors.tex").write_text(table_errors())
    (TAB / "proxies.tex").write_text(table_proxies())
    (TAB / "sig.tex").write_text(table_sig())
    (TAB / "sig_big.tex").write_text(table_sig(big=True))
    (TAB / "models.tex").write_text(table_models())
    (TAB / "sens.tex").write_text(table_sens())
    (TAB / "proxy_n.tex").write_text(table_proxy_n())
    fig_teaser()
    fig_steps()
    fig_probe()
    print(fig_rounds())
    r = fig_returns(); print({k: v.get('r', v) if isinstance(v, dict) else v for k, v in r.items()})
    print(fig_residual())
    print("tables:", sorted(p.name for p in TAB.iterdir()), "figures:", sorted(p.name for p in FIG.iterdir()))
    return {"tables": sorted(p.name for p in TAB.iterdir()), "figures": sorted(p.name for p in FIG.iterdir())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate paper tables and figures from results/")
    ap.add_argument("--results-dir", type=Path, default=REPO / "results")
    ap.add_argument("--out-dir", type=Path, default=REPO / "outputs")
    args = ap.parse_args()
    generate_all(args.results_dir, args.out_dir)
