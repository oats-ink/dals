#!/usr/bin/env bash
# Reproduce the core MASSIVE 8-language experiments (Table 1 & Table 6):
#   1) Base-model distance probe (Delta_l on 200 parallel sentences)
#   2) FedIT (1.00x), Uniform 35 steps (1.75x), DALS steps only, DALS residuals only, and Full DALS (B = 1.75)
#
# Usage:
#   MODEL=Qwen/Qwen2.5-1.5B DATA_DIR=data/massive-1.0/data bash scripts/reproduce/run_dals_massive.sh
set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen2.5-1.5B}
DATA_DIR=${DATA_DIR:-data/massive-1.0/data}
OUT_DIR=${OUT_DIR:-runs/massive_1p5b}
SEEDS=${SEEDS:-"361 362 363"}
LOCALES="en-US,de-DE,zh-CN,id-ID,th-TH,sw-KE,cy-GB,am-ET"
PROXY_DIR="$OUT_DIR/proxy"
PROXIES="$PROXY_DIR/proxies.jsonl"

mkdir -p "$OUT_DIR"

if [ ! -f "$PROXIES" ]; then
  echo "[1/6] Computing parallel-sentence distances (Delta_l)..."
  python scripts/probes/massive_lang_proxy.py \
    --model "$MODEL" \
    --data-dir "$DATA_DIR" \
    --out "$PROXY_DIR" \
    --locales "$LOCALES" \
    --samples 200
fi

COMMON=(
  --model "$MODEL"
  --data-dir "$DATA_DIR"
  --locales "$LOCALES"
  --clients-per-locale 2
  --sample 6
  --rounds 50
  --local-steps 20
  --batch-size 16
  --micro-batch 8
  --lr 3e-3
  --max-length 256
  --rank 8
  --alpha 16
  --dev-per-locale 64
  --train-per-locale 5757
  --test-per-locale 1000
  --eval-every 10
  --proxies "$PROXIES"
)

for SEED in $SEEDS; do
  echo "[2/6] FedIT (seed=$SEED)..."
  python -m dals.fed_train "${COMMON[@]}" --arm fedit --seed "$SEED" \
    --out "$OUT_DIR/fedit_base_seed${SEED}"

  echo "[3/6] Uniform 35 steps (seed=$SEED)..."
  python -m dals.fed_train "${COMMON[@]}" --arm fedit --local-steps 35 --seed "$SEED" \
    --out "$OUT_DIR/fedit_l35all_seed${SEED}"

  echo "[4/6] DALS, steps only (B=1.75, seed=$SEED)..."
  python -m dals.fed_train "${COMMON[@]}" --arm fedit --seed "$SEED" \
    --alloc-budget 1.75 --alloc-floor 20 --alloc-alpha 1.0 \
    --out "$OUT_DIR/dals_steps_seed${SEED}"

  echo "[5/6] DALS, residuals only (1.00x compute, seed=$SEED)..."
  python -m dals.fed_train "${COMMON[@]}" --arm fedit --seed "$SEED" \
    --personalize pool --pool-eb \
    --out "$OUT_DIR/dals_residuals_seed${SEED}"

  echo "[6/6] DALS full (steps + empirical-Bayes residuals, B=1.75, seed=$SEED)..."
  python -m dals.fed_train "${COMMON[@]}" --arm fedit --seed "$SEED" \
    --alloc-budget 1.75 --alloc-floor 20 --alloc-alpha 1.0 \
    --personalize pool --pool-eb \
    --out "$OUT_DIR/dals_full_seed${SEED}"
done
