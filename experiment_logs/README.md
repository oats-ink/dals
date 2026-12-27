# Raw Experiment Logs

This directory archives sanitized raw training and evaluation logs collected directly from the NVIDIA A800 80GB server across all 20 original paper stages (474 federated runs + centralized reference runs + single-language rate probes + saved-adapter diagnostic runs) plus 7 supplementary strengthening waves in `boost_20261224/` (92 additional federated runs + 16 bidirectional LLM-as-a-Judge evaluations across `Qwen3-32B` and `Gemma-3-12B-IT`).

## Contents

- `master_timeline.log`: Chronological execution log recording completion timestamps and exit codes (`rc=0`) across runs.
- `boost_20261224/`: Sanitized logs for all 7 supplementary waves:
  - `aya_judge/`: Bidirectional A/B + B/A LLM-judge summaries (`Qwen3-32B`, `Gemma-3-12B-IT`) on Aya and Aya 1k generations.
  - `p0_b_massive/`: `q-FFL`, `Ditto` (`1.00×` and `2.00×`), `DALS (B=1.0)` (floor 5 and floor 10), and `DALS (B=1.4)` (3 seeds each).
  - `p0_a_guard/` & `p0_a_aya_sweep/`: Self-diagnostic auto-guard (`--pool-auto switch`) on MASSIVE, Aya 3.6k, Aya 1k, and the 4-size Aya sweep ($n_\ell \in \{500, 1{,}000, 2{,}000, 3{,}600\}$, 2 seeds each).
  - `p1_b_cap_tab6/`: Upper-capped step allocation ($s_{\max} \in \{40, 45\}$) and full 3-seed Table 6 residual ablations.
  - `p1_a_wikiann7b/`: `Qwen2.5-7B` cross-task validation on WikiANN (5 methods × 2 seeds + dual learning rates).
  - `wave7_polish/`: `MASSIVE-16` `Residuals + two-level (54/20)` (3 seeds), `WikiANN 1.5B` auto-guard (2 seeds), and independent small-shard `MASSIVE-500` auto-guard (2 seeds).
  - `tier16/`: `MASSIVE-16` model-independent resource-tier allocation control (`5 - Joshi class`, 3 seeds).
  - `tydiqa/`: Non-parallel TyDi QA GoldP headroom probe (9 languages, 448-token passages, 50 vs. 100 rounds + smoke test).
- `probes/`: Raw stdout logs from the parallel-sentence distance probes (`massive_lang_proxy`, `flores_proxy`) and cross-lingual representation alignment evaluations.
- `<stage>/<run>/`:
  - `log.jsonl`: Per-round training loss, learning rate, cumulative upload/download bytes, online estimated James–Stein shrinkage $\lambda_\ell$ (`pool_lambda`), and periodic dev evaluations.
  - `run.log`: Raw stdout/stderr with training start timestamp, trainable parameter count (`numel`), and final metrics.
  - `status.json`: Completion status (`COMPLETE`), final dev/test scores, and exact wall-clock runtime (`seconds`).
  - `result_summary.json`: Complete structured output (`dev_curve`, per-locale dev/test breakdowns, `local_steps_by_locale`, `pool_lambda_trace`, `pool_horizon`, `pool_snr`, `resid_norm`, `swap`/`route` matrices where applicable, and `records_sha256` checksums of the per-utterance test prediction lists).
  - `allocation.json` & `clients.json`: Closed-form allocated local steps per language and client data partitions.

## End-to-End Verification

Run the included audit script to verify that every single row and per-language score in `results/runs.csv` matches the raw logs down to floating-point machine precision ($<10^{-12}$):

```bash
python scripts/eval/verify_logs.py
```
