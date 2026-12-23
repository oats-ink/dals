#!/usr/bin/env bash
# Reproduce all 14 published baselines on MASSIVE (Qwen2.5-1.5B, Table 1), each at its dev-selected learning rate.
#
# Usage:
#   MODEL=Qwen/Qwen2.5-1.5B DATA_DIR=data/massive-1.0/data PROXIES=results/proxies_1p5b.jsonl \
#     bash scripts/reproduce/run_baselines.sh
set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen2.5-1.5B}
DATA_DIR=${DATA_DIR:-data/massive-1.0/data}
PROXIES=${PROXIES:-results/proxies_1p5b.jsonl}
OUT_DIR=${OUT_DIR:-runs/massive_baselines}
SEEDS=${SEEDS:-"361 362 363"}
LOCALES="en-US,de-DE,zh-CN,id-ID,th-TH,sw-KE,cy-GB,am-ET"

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
  # Federated LoRA baselines
  python -m dals.fed_train "${COMMON[@]}" --arm fedit --lr 3e-3 --seed "$SEED" --save-adapters \
    --out "$OUT_DIR/fedit_seed${SEED}"
  python -m dals.fed_train "${COMMON[@]}" --arm random --lr 1e-2 --seed "$SEED" \
    --out "$OUT_DIR/ffa_lora_seed${SEED}"
  python -m dals.fed_train "${COMMON[@]}" --arm fedit --lr 3e-3 --aggregation flora --seed "$SEED" \
    --out "$OUT_DIR/flora_seed${SEED}"
  python -m dals.fed_train "${COMMON[@]}" --arm fedit --lr 3e-3 --aggregation flexlora --seed "$SEED" \
    --out "$OUT_DIR/flexlora_seed${SEED}"
  python -m dals.fed_train "${COMMON[@]}" --arm fedit --lr 3e-3 --personalize fedsa --seed "$SEED" \
    --out "$OUT_DIR/fedsa_lora_seed${SEED}"

  # Server optimization, fairness, and participation baselines
  python -m dals.fed_train "${COMMON[@]}" --arm fedit --lr 3e-3 --prox-mu 1e-3 --seed "$SEED" \
    --out "$OUT_DIR/fedprox_seed${SEED}"
  python -m dals.fed_train "${COMMON[@]}" --arm fedit --lr 3e-3 --server-momentum 0.3 --seed "$SEED" \
    --out "$OUT_DIR/fedavgm_seed${SEED}"
  python -m dals.fed_train "${COMMON[@]}" --arm fedit --lr 3e-3 --server-adam --server-lr 3e-3 --seed "$SEED" \
    --out "$OUT_DIR/fedadam_seed${SEED}"
  python -m dals.fed_train "${COMMON[@]}" --arm fedit --lr 3e-3 --aggregation fedfv --fv-tau 10 --seed "$SEED" \
    --out "$OUT_DIR/fedfv_seed${SEED}"
  python -m dals.fed_train "${COMMON[@]}" --arm fedit --lr 3e-3 --sampling poc --poc-d 12 --seed "$SEED" \
    --out "$OUT_DIR/poc_seed${SEED}"
  python -m dals.fed_train "${COMMON[@]}" --arm fedit --lr 3e-3 --aggregation mifa --seed "$SEED" \
    --out "$OUT_DIR/mifa_seed${SEED}"

  # Multilingual / personalized FL baselines
  python -m dals.fed_train "${COMMON[@]}" --arm fedit --lr 1e-3 --personalize fedlfc --seed "$SEED" \
    --out "$OUT_DIR/fedlfc_seed${SEED}"
  python -m dals.fed_train "${COMMON[@]}" --arm fedit --lr 3e-3 --personalize mulaf --seed "$SEED" \
    --out "$OUT_DIR/mulaf_seed${SEED}"
  python -m dals.fed_train "${COMMON[@]}" --arm fedit --lr 3e-3 --seed "$SEED" \
    --load-adapters "$OUT_DIR/fedit_seed${SEED}/adapters.pt" \
    --fedp2eft fedp2eft --p2-rounds 50 --p2-rinit 16 --p2-budget 8 --p2-epochs 2.0 --p2-lr 1e-3 \
    --out "$OUT_DIR/fedp2eft_seed${SEED}"
done
