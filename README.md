# DALS: Distance-Aware, Language-Specific Federated LLM Fine-Tuning

Official implementation, run configurations, and aggregated experimental results for:

> **Equal Steps, Equal Shares, Unequal Languages: Closing the Coverage Gap in Federated LLM Fine-Tuning**

## Overview

Standard federated LoRA fine-tuning treats every language alike—giving every client equal local steps and averaging all updates equally. For languages poorly covered by the pretrained LLM (e.g., Swahili, Amharic, Welsh), equal steps **under-train** the mapping from input sentences to task meanings, while averaging **dilutes** language-specific updates by $1/K$.

**DALS** fixes both failures in closed form with zero per-language hyperparameter tuning and no extra communication:
1. **Distance-Aware Local Steps (Proposition 1):** Before training, measure each language's excess sentence NLL $\Delta_\ell = c_\ell - \min_k c_k$ on 200 parallel sentences and allocate local steps $s_\ell = \max(s_{\min}, \gamma \Delta_\ell)$ under compute budget $B$.
2. **Empirical-Bayes Language Residuals (Proposition 2):** Maintain a per-language residual $r_\ell$ on LoRA factor $A$ updated by $(1 - \lambda_\ell) d_\ell$, where the James–Stein shrinkage $\lambda_\ell = 1 / (1 + H_\ell \hat{\rho}_\ell)$ is estimated online from consecutive deviations of the same language.

## Repository Structure

```text
.
├── dals/                          # Core Python package
│   ├── fed_train.py               # Federated fine-tuning engine (DALS + 14 baselines + ablations)
│   ├── fedp2eft.py                # FedP^2EFT (AAAI'26) & plain LoRA personalization
│   ├── centralized.py             # Shared LoRALinear, MASSIVE loader/evaluator, centralized reference
│   ├── basis.py                   # Deterministic QR/eigen LoRA initialization helpers
│   └── tasks/                     # Multilingual task adapters
│       ├── wikiann.py             # WikiANN NER (entity F1)
│       ├── aya.py                 # Aya instruction following (bits/char & chrF)
│       └── xlsum.py               # XL-Sum summarization & pure-Python chrF
├── scripts/
│   ├── probes/                    # Distance proxies, gradient norms, rate probe, alignment & error taxonomy
│   ├── eval/                      # Paired & hierarchical bootstrap significance tests, readout helpers
│   └── reproduce/                 # End-to-end training & paper table/figure reproduction scripts
├── configs/
│   └── paper_runs.json            # Exact sanitized configurations and runtimes for all 474 paper runs
├── experiment_logs/               # Raw sanitized per-round training logs (log.jsonl), stdout (run.log), status.json, result_summary.json & master timeline across all paper stages
├── results/                       # Aggregated paper CSV/JSON/JSONL results (curves, proxies, significance)
└── tests/                         # Fast CPU unit tests
```

## Installation

Python $\ge 3.10$ and CUDA GPU (tested on NVIDIA A800 80GB with PyTorch 2.8.0 and Transformers 4.56.2):

```bash
pip install -r requirements.txt
pip install -e .
```

Verify the installation with CPU unit tests:

```bash
pytest -q
```

## Datasets

Place the datasets under `data/` (or pass `--data-dir` to any script):

| Task | Source & License | Expected Layout under `--data-dir` |
|---|---|---|
| **MASSIVE** | `amazon-massive-dataset-1.0` (CC BY 4.0) | `data/massive-1.0/data/<locale>.jsonl` (e.g., `en-US.jsonl`, `sw-KE.jsonl`) |
| **WikiANN** | `rahimi2019` / Hugging Face `wikiann` | `data/wikiann/<code>/{train,validation,test}.parquet` (`en`, `de`, `zh`, `id`, `cy`, `ta`, `ml`, `hy`) |
| **Aya** | `CohereForAI/aya_dataset` (Apache 2.0) | `data/aya_dataset/data/train-00000-of-00001.parquet` |
| **XL-Sum** | `csebuetnlp/xlsum` (CC BY-NC-SA 4.0) | `data/xlsum/<lang>/<lang>_{train,val,test}.jsonl` |
| **FLORES-200** | `facebook/flores` (CC BY-SA 4.0) | `data/flores200_dataset/dev/<iso>.dev` (optional, for FLORES distance probe) |

Pretrained base models (`Qwen/Qwen2.5-1.5B`, `Qwen/Qwen2.5-7B`, `Qwen/Qwen2.5-14B`, `meta-llama/Llama-3.1-8B`, `mistralai/Mistral-7B-v0.3`, `google/gemma-2-9b`) can be passed either as Hugging Face model IDs or local checkpoint directories.

## Quick Start & Reproducing Experiments

### 1. Measure Base-Model Language Distances ($\Delta_\ell$)

```bash
python scripts/probes/massive_lang_proxy.py \
  --model Qwen/Qwen2.5-1.5B \
  --data-dir data/massive-1.0/data \
  --out runs/proxy_1p5b \
  --locales en-US,de-DE,zh-CN,id-ID,th-TH,sw-KE,cy-GB,am-ET \
  --samples 200
```

Pre-computed distances for Qwen2.5-1.5B/7B/14B, LLaMA-3.1-8B, and FLORES-200 are already included in `results/`.

### 2. Run DALS on MASSIVE (Table 1)

```bash
# Single run (smoke test: add --smoke for a 2-round verification)
python -m dals.fed_train \
  --model Qwen/Qwen2.5-1.5B \
  --data-dir data/massive-1.0/data \
  --locales en-US,de-DE,zh-CN,id-ID,th-TH,sw-KE,cy-GB,am-ET \
  --clients-per-locale 2 --sample 6 --rounds 50 --local-steps 20 \
  --batch-size 16 --micro-batch 8 --lr 3e-3 --rank 8 --alpha 16 \
  --proxies results/proxies_1p5b.jsonl \
  --alloc-budget 1.75 --alloc-floor 20 --alloc-alpha 1.0 \
  --personalize pool --pool-eb \
  --seed 361 --out runs/dals_massive_seed361
```

Or run the full reproduction scripts:

```bash
# Main MASSIVE comparison (FedIT, Uniform-35, DALS steps/residuals/full across seeds 361-363)
bash scripts/reproduce/run_dals_massive.sh

# All 14 published baselines on MASSIVE (Table 1)
bash scripts/reproduce/run_baselines.sh

# Harder federations, other tasks, and 7B-14B models (Tables 2-5, 10, 19)
bash scripts/reproduce/run_tasks_and_models.sh mix      # or: imb, lang16, many, wikiann, aya, aya1k, xlsum
bash scripts/reproduce/run_tasks_and_models.sh qwen7b   # or: llama8b, mistral7b, gemma9b, qwen14b, swap
```

### 3. Reconstruct Any of the 474 Paper Run Configurations & Audit Raw Training Logs

Every completed paper run configuration across all 15 experimental stages is archived in `configs/paper_runs.json`. Use `scripts/eval/replicate_args.py` to print exact CLI flags from any saved `config.json`.

Raw sanitized server execution logs for all completed runs across the 20 paper stages (474 federated runs + centralized reference + rate probes + saved-adapter probes) are archived under `experiment_logs/`:
- `experiment_logs/master_timeline.log`: chronological execution log across all runs
- `experiment_logs/probes/`: raw distance-proxy, FLORES-200, and alignment probe logs
- `experiment_logs/<stage>/<run>/`: per-round training logs (`log.jsonl`), stdout/stderr (`run.log`), completion status & wall-clock seconds (`status.json`), allocated steps (`allocation.json`), client splits (`clients.json`), and full metrics summary (`result_summary.json` including `dev_curve`, per-locale metrics, `pool_lambda_trace`, `pool_snr`, `resid_norm`, and SHA-256 checksums of the per-utterance test prediction records).

### 4. Diagnostics & Statistical Tests

- **Cross-lingual alignment (Fig. 3b, Table 16):** `scripts/probes/massive_alignment.py`
- **First-error taxonomy (Table 17):** `scripts/probes/massive_error_breakdown.py`
- **Single-language convergence probe (Fig. 7, Appendix G):** `scripts/probes/massive_rate_probe.py`
- **Gradient norm check at $w_0$ (Table 18, Appendix H):** `scripts/probes/grad_norm_probe.py`
- **FLORES-200 distance probe:** `scripts/probes/flores_proxy.py`
- **Paired & hierarchical bootstrap significance (Tables 14–15, Appendix H):** `scripts/eval/paired_bootstrap.py` and `scripts/eval/seed_bootstrap.py`

### 5. Regenerate All Paper Tables and Figures

To regenerate all 22 LaTeX tables and matplotlib figures directly from `results/` without re-running GPU training:

```bash
python scripts/reproduce/make_paper_assets.py --results-dir results --out-dir outputs
```

## Compute & Runtime Summary

All experiments were executed on **1× NVIDIA A800 80GB PCIe GPU** (with up to 4 small-model runs sharing the GPU concurrently).

| Experiment Scope | Completed Runs | Sum of Process Hours | Merged Wall-Clock A800 GPU-Hours |
|---|---:|---:|---:|
| 15 main federated stages (`configs/paper_runs.json`) | 474 | 627.8 h | 244.6 h |
| Auxiliary paper runs (centralized reference, rate probes, saved adapters) | 41 | 38.7 h | 12.6 h (incremental) |
| **Total reported paper experiments** | **515** | **666.5 h** | **257.3 h** |

Per-model breakdown across the 15 federated stages:
- **Qwen2.5-1.5B:** 376 runs (462.7 process-h; ~0.66 h/run for FedIT, ~1.11 h/run for DALS steps-only, ~1.52 h/run for full DALS under GPU sharing)
- **Qwen2.5-7B:** 26 runs (40.8 process-h, ~1.57 h/run)
- **LLaMA-3.1-8B:** 21 runs (40.1 process-h, ~1.91 h/run)
- **Mistral-7B-v0.3:** 16 runs (31.5 process-h, ~1.97 h/run)
- **Gemma-2-9B:** 19 runs (29.9 process-h, ~1.57 h/run)
- **Qwen2.5-14B:** 16 runs (22.8 process-h, ~1.43 h/run)

## License

Code is released under the [MIT License](LICENSE). Downstream datasets and pretrained models retain their respective original licenses.
