"""Fast CPU unit tests for DALS core algorithms, task utilities, configs, and asset generation."""

from __future__ import annotations

import importlib.util
import json
import math
import tempfile
from pathlib import Path

import pandas as pd
import torch

from dals.basis import generalized_top_rows, orthonormalize_rows, scale_to_reference, top_eigen_rows
from dals.centralized import LoRALinear, parse
from dals.fed_train import closed_form_allocation
from dals.tasks.wikiann import _entities
from dals.tasks.xlsum import chrf

REPO = Path(__file__).resolve().parents[1]


def test_closed_form_allocation_massive_matches_paper():
    """Proposition 1 linear closed form on MASSIVE (Qwen2.5-1.5B, B=1.75) preserves budget and floor."""
    locales = ["zh-CN", "en-US", "id-ID", "th-TH", "de-DE", "sw-KE", "cy-GB", "am-ET"]
    rows = [json.loads(line) for line in (REPO / "results" / "proxies_1p5b.jsonl").read_text().splitlines()]
    nll = {r["locale"]: r["nll_token"] * r["fertility"] for r in rows if r["locale"] in locales}
    counts = {loc: 5757 for loc in locales}

    steps = closed_form_allocation(
        nll_sent=nll,
        n=counts,
        budget=1.75 * 20,
        floor=20.0,
        alpha=1.0,
        kappa1=0.0,
    )

    assert len(steps) == 8
    assert sum(steps.values()) == int(round(8 * 20 * 1.75))
    assert all(v >= 20 for v in steps.values())
    # Monotonic in distance Delta_l
    ordered = sorted(locales, key=lambda l: nll[l])
    vals = [steps[l] for l in ordered]
    assert vals == sorted(vals)
    # Match paper Table 9 / Section 3.5 allocation exactly
    expected = json.loads((REPO / "results" / "allocations.json").read_text())["fedit_lin175"]
    assert steps == {l: expected[l] for l in locales}


def test_orthonormalize_and_lora_linear():
    g = torch.Generator().manual_seed(0)
    raw = torch.randn(8, 32, generator=g, dtype=torch.float64)
    q = orthonormalize_rows(raw)
    gram = q @ q.T
    assert torch.allclose(gram, torch.eye(8, dtype=torch.float64), atol=1e-6)

    base = torch.nn.Linear(32, 16, bias=False)
    lora = LoRALinear(base, q.float(), rank=8, alpha=16.0, train_a=True)
    x = torch.randn(4, 32)
    # B initialized to zeros => exact base output at step 0
    assert torch.allclose(lora(x), base(x), atol=1e-6)

    with torch.no_grad():
        lora.lora_b.normal_(0.0, 0.1)
    y = lora(x)
    assert y.shape == (4, 16)
    y.sum().backward()
    assert lora.lora_a.grad is not None and lora.lora_b.grad is not None


def test_generalized_eigen_helpers():
    torch.manual_seed(42)
    x = torch.randn(64, 16, dtype=torch.float64)
    m = x.T @ x / 64.0
    s = torch.eye(16, dtype=torch.float64) + 0.2 * m
    top, _ = top_eigen_rows(m, rank=4)
    assert top.shape == (4, 16)
    gen, _ = generalized_top_rows(m, s, rank=4, ridge=1e-3)
    scaled = scale_to_reference(gen, s)
    assert scaled.shape == (4, 16)
    assert torch.isfinite(scaled).all()


def test_task_metrics_and_parsers():
    assert parse("alarm_set | wake me up at [time : five am]\nextra") == (
        "alarm_set",
        "wake me up at [time : five am]",
    )
    assert math.isclose(chrf("hello world", "hello world"), 100.0, rel_tol=1e-6)
    assert chrf("", "hello") == 0.0
    assert 0.0 < chrf("hello worl", "hello world") < 100.0

    ents = _entities(["Barack", "Obama", "visited", "Paris"], [1, 2, 0, 5], "en-US")
    assert ents == [("PER", "Barack Obama"), ("LOC", "Paris")]


def test_paper_configs_match_runs_csv_and_have_no_private_paths():
    cfg_text = (REPO / "configs" / "paper_runs.json").read_text()
    for forbidden in ("/data/home/", "/Users/", "/root/", "<HOME>"):
        assert forbidden not in cfg_text

    configs = json.loads(cfg_text)
    runs_df = pd.read_csv(REPO / "results" / "runs.csv")
    assert len(configs) == len(runs_df) == 474


def test_raw_experiment_logs_match_runs_csv():
    spec = importlib.util.spec_from_file_location("verify_logs", REPO / "scripts" / "eval" / "verify_logs.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    mod.main()


def test_make_paper_assets_end_to_end():
    if importlib.util.find_spec("scipy") is None or importlib.util.find_spec("matplotlib") is None:
        return
    spec = importlib.util.spec_from_file_location(
        "make_paper_assets", REPO / "scripts" / "reproduce" / "make_paper_assets.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        out = mod.generate_all(REPO / "results", tmp_path)
        assert len(out["tables"]) >= 22
        assert "main.tex" in out["tables"]
        assert "models.tex" in out["tables"]
        assert "sig.tex" in out["tables"]
        assert (tmp_path / "figures" / "steps.pdf").exists()
        assert (tmp_path / "figures" / "rounds.pdf").exists()


def test_tydiqa_squad_f1():
    """TyDi QA GoldP scoring follows SQuAD v1.1: normalized token F1 and exact match."""
    from dals.tasks.tydiqa import exact_match, normalize_answer, token_f1

    assert normalize_answer("The  Eiffel Tower!") == "eiffel tower"
    assert exact_match("eiffel tower", "The Eiffel Tower.")
    assert math.isclose(token_f1("the tower in Paris", "Eiffel Tower"), 0.4)
    assert token_f1("", "Nairobi") == 0.0


def test_tydiqa_cut_keeps_only_answers_inside():
    """prepare_tydiqa.py keeps a question only if its answer ends inside the first k passage tokens."""
    spec = importlib.util.spec_from_file_location("prepare_tydiqa", REPO / "scripts" / "prepare_tydiqa.py")
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)
    context = "Nairobi ni mji mkuu wa Kenya."
    offsets = [(0, 7), (7, 10), (10, 14), (14, 19), (19, 22), (22, 28), (28, 29)]
    cut = prep.cut_position(context, offsets, 3)
    assert context[:cut] == "Nairobi ni mji"
    assert prep.answer_inside(context, ["Nairobi"], [0], cut) == ["Nairobi"]
    assert prep.answer_inside(context, ["Kenya"], [23], cut) == []
    assert prep.answer_inside(context, ["Nairobi"], [5], cut) == ["Nairobi"]  # wrong offset: falls back to find()
    assert prep.cut_position(context, offsets, 10) == len(context)
    assert prep.language_of("swahili-123-0") == "swahili"
