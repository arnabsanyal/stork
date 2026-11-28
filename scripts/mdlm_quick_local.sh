#!/usr/bin/env bash
# Route B go/no-go on one local GPU: reduced C_o(beta) tables (n=64 blocks/split, G=32 rates, 5 options), then DP.
set -euo pipefail
cd "$(dirname "$0")/.."
export TOKENIZERS_PARALLELISM=false   # add HF_HUB_OFFLINE=1 once LLaDA-8B-Base is in the Hugging Face cache
OPTS=${OPTS:-fp,w4g128,a4mx,a6mx,prune0.5}
for split in select eval; do
  python scripts/mdlm_table.py --options "$OPTS" --split $split --n 64 --L 1024 --G 32 --batch 8 --out-dir tables/mdlm_quick
done
python scripts/mdlm_dp.py --tag llada-8b-base --table-dir tables/mdlm_quick --K 4,8,16,32 --smooth-deg 5
