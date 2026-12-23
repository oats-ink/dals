#!/usr/bin/env bash
# Reproduce DALS across harder federations (Tables 3, 5, 10), additional tasks (Table 2),
# and larger/other model families (Table 4).
#
# Select a target by passing an argument:
#   bash scripts/reproduce/run_tasks_and_models.sh mix|imb|lang16|many|wikiann|aya|aya1k|xlsum|qwen7b|llama8b|mistral7b|gemma9b|qwen14b|swap
set -euo pipefail

SETTING=${1:?Usage: $0 <mix|imb|lang16|many|wikiann|aya|aya1k|xlsum|qwen7b|llama8b|mistral7b|gemma9b|qwen14b|swap>}
SEED=${SEED:-361}
OUT_DIR=${OUT_DIR:-runs/generality}
M8="en-US,de-DE,zh-CN,id-ID,th-TH,sw-KE,cy-GB,am-ET"
M16="zh-CN,en-US,ja-JP,ru-RU,fr-FR,id-ID,th-TH,de-DE,hi-IN,fi-FI,ta-IN,sw-KE,mn-MN,my-MM,cy-GB,am-ET"

case "$SETTING" in
  mix)
    python -m dals.fed_train --model Qwen/Qwen2.5-1.5B --data-dir data/massive-1.0/data \
      --locales "$M8" --clients-per-locale 2 --sample 6 --rounds 50 --local-steps 20 \
      --lr 3e-3 --primary-share 0.7 --proxies results/proxies_1p5b.jsonl \
      --alloc-budget 1.75 --alloc-floor 20 --alloc-alpha 1.0 --personalize pool --pool-eb \
      --seed "$SEED" --out "$OUT_DIR/mix_dals_seed${SEED}"
    ;;
  imb)
    python -m dals.fed_train --model Qwen/Qwen2.5-1.5B --data-dir data/massive-1.0/data \
      --locales "$M8" --clients-per-locale 3 --locale-clients "sw-KE:1,am-ET:1,cy-GB:1" \
      --locale-keep "sw-KE:0.3333,am-ET:0.3333,cy-GB:0.3333" --sample 6 --rounds 50 --local-steps 20 \
      --lr 3e-3 --proxies results/proxies_1p5b.jsonl \
      --alloc-budget 1.75 --alloc-floor 20 --alloc-alpha 1.0 --personalize pool --pool-eb \
      --seed "$SEED" --out "$OUT_DIR/imb_dals_seed${SEED}"
    ;;
  lang16)
    python -m dals.fed_train --model Qwen/Qwen2.5-1.5B --data-dir data/massive-1.0/data \
      --locales "$M16" --clients-per-locale 2 --sample 12 --rounds 50 --local-steps 20 \
      --dev-per-locale 32 --test-per-locale 500 --eval-every 25 --lr 3e-3 \
      --proxies results/proxies_1p5b.jsonl \
      --alloc-budget 1.75 --alloc-floor 20 --alloc-alpha 1.0 --personalize pool --pool-eb \
      --seed "$SEED" --out "$OUT_DIR/lang16_dals_seed${SEED}"
    ;;
  many)
    python -m dals.fed_train --model Qwen/Qwen2.5-1.5B --data-dir data/massive-1.0/data \
      --locales "$M8" --clients-per-locale 6 --sample 12 --rounds 50 --local-steps 20 \
      --lr 3e-3 --proxies results/proxies_1p5b.jsonl \
      --alloc-budget 1.75 --alloc-floor 20 --alloc-alpha 1.0 --personalize pool --pool-eb \
      --seed "$SEED" --out "$OUT_DIR/many48_dals_seed${SEED}"
    ;;
  wikiann)
    python -m dals.fed_train --model Qwen/Qwen2.5-1.5B --task wikiann --data-dir data/wikiann \
      --locales "en-US,de-DE,zh-CN,id-ID,cy-GB,ta-IN,ml-IN,hy-AM" \
      --clients-per-locale 2 --sample 6 --rounds 50 --local-steps 20 --lr 3e-3 \
      --train-per-locale 5000 --dev-per-locale 64 --test-per-locale 1000 --eval-every 25 --max-new-tokens 96 \
      --proxies results/proxies_1p5b.jsonl \
      --alloc-budget 1.75 --alloc-floor 20 --alloc-alpha 1.0 --personalize pool --pool-eb \
      --seed "$SEED" --out "$OUT_DIR/wikiann_dals_seed${SEED}"
    ;;
  aya)
    python -m dals.fed_train --model Qwen/Qwen2.5-1.5B --task aya --data-dir data/aya_dataset/data \
      --locales "en-US,ja-JP,pt-PT,vi-VN,ms-MY,tr-TR,te-IN,ta-IN" \
      --clients-per-locale 2 --sample 6 --rounds 50 --local-steps 20 --batch-size 8 --max-length 512 --lr 3e-3 \
      --train-per-locale 3600 --dev-per-locale 32 --eval-every 25 --max-new-tokens 256 \
      --proxies results/proxies_1p5b.jsonl \
      --alloc-budget 1.75 --alloc-floor 20 --alloc-alpha 1.0 --personalize pool --pool-eb \
      --seed "$SEED" --out "$OUT_DIR/aya_dals_seed${SEED}"
    ;;
  aya1k)
    python -m dals.fed_train --model Qwen/Qwen2.5-1.5B --task aya --data-dir data/aya_dataset/data \
      --locales "en-US,zh-CN,es-ES,pt-PT,te-IN,ta-IN,am-ET,ml-IN" \
      --clients-per-locale 2 --sample 6 --rounds 50 --local-steps 20 --batch-size 8 --max-length 512 --lr 1e-3 \
      --train-per-locale 1000 --dev-per-locale 32 --eval-every 25 --max-new-tokens 256 \
      --proxies results/proxies_1p5b.jsonl \
      --alloc-budget 1.75 --alloc-floor 20 --alloc-alpha 1.0 --personalize pool --pool-eb \
      --seed "$SEED" --out "$OUT_DIR/aya1k_dals_seed${SEED}"
    ;;
  xlsum)
    python -m dals.fed_train --model Qwen/Qwen2.5-1.5B --task xlsum --data-dir data/xlsum \
      --locales "en-US,zh-CN,fr-FR,th-TH,id-ID,sw-KE,am-ET,cy-GB" \
      --clients-per-locale 2 --sample 6 --rounds 50 --local-steps 20 --batch-size 8 --max-length 512 --lr 1e-3 \
      --train-per-locale 4000 --dev-per-locale 32 --test-per-locale 500 --eval-every 25 --max-new-tokens 96 \
      --proxies results/proxies_1p5b.jsonl \
      --alloc-budget 1.75 --alloc-floor 20 --alloc-alpha 1.0 --personalize pool --pool-eb \
      --seed "$SEED" --out "$OUT_DIR/xlsum_dals_seed${SEED}"
    ;;
  qwen7b|llama8b|mistral7b|gemma9b|qwen14b)
    case "$SETTING" in
      qwen7b)    MODEL="Qwen/Qwen2.5-7B"; LR="3e-3"; PROXY="results/proxies_7b.jsonl" ;;
      qwen14b)   MODEL="Qwen/Qwen2.5-14B"; LR="3e-3"; PROXY="results/proxies_extra/qwen14b.jsonl" ;;
      llama8b)   MODEL="meta-llama/Llama-3.1-8B"; LR="1e-3"; PROXY="results/proxies_extra/llama8b.jsonl" ;;
      mistral7b) MODEL="mistralai/Mistral-7B-v0.3"; LR="1e-3"; PROXY="$OUT_DIR/proxy_mistral7b/proxies.jsonl" ;;
      gemma9b)   MODEL="google/gemma-2-9b"; LR="1e-3"; PROXY="$OUT_DIR/proxy_gemma9b/proxies.jsonl" ;;
    esac
    if [ ! -f "$PROXY" ]; then
      python scripts/probes/massive_lang_proxy.py --model "$MODEL" --data-dir data/massive-1.0/data \
        --out "$(dirname "$PROXY")" --locales "$M8" --samples 200
    fi
    python -m dals.fed_train --model "$MODEL" --data-dir data/massive-1.0/data \
      --locales "$M8" --clients-per-locale 2 --sample 6 --rounds 50 --local-steps 20 \
      --dev-per-locale 32 --test-per-locale 500 --eval-every 25 --lr "$LR" --proxies "$PROXY" \
      --alloc-budget 1.75 --alloc-floor 20 --alloc-alpha 1.0 --personalize pool --pool-eb \
      --seed "$SEED" --out "$OUT_DIR/${SETTING}_dals_seed${SEED}"
    ;;
  swap)
    python -m dals.fed_train --model Qwen/Qwen2.5-1.5B --data-dir data/massive-1.0/data \
      --locales "$M8" --clients-per-locale 2 --sample 6 --rounds 50 --local-steps 20 \
      --lr 3e-3 --proxies results/proxies_1p5b.jsonl \
      --alloc-budget 1.75 --alloc-floor 20 --alloc-alpha 1.0 --personalize pool --pool-eb \
      --pool-eval-shared --pool-eval-swap 500 --pool-eval-route --save-adapters \
      --seed "$SEED" --out "$OUT_DIR/swap_route_seed${SEED}"
    ;;
  *)
    echo "Unknown setting: $SETTING" >&2; exit 1 ;;
esac
