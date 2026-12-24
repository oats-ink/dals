# Raw Experiment Logs

This directory archives sanitized raw training and evaluation logs collected directly from the NVIDIA A800 80GB server across all 20 paper stages (474 federated runs + centralized reference runs + single-language rate probes + saved-adapter diagnostic runs).

## Contents

- `master_timeline.log`: Chronological execution log recording completion timestamps and exit codes (`rc=0`) across runs.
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
