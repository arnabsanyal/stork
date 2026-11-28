#!/usr/bin/env bash
# chi-schedule experiment worker: claims "<kind> <alloc-json> <offset> [backbone]" jobs from $JOBS (default
# configs/chi_jobs.txt) via atomic mkdir locks under data/chi_locks; resumable (generate.py skips finished batches).
# Jobs whose allocation file does not exist yet are skipped and retried on the next pass; the worker exits when a
# pass finds nothing left to claim and nothing waiting.
# usage: scripts/chi_worker.sh <gpu> <worker-name>   env: PY, N_SHARD (default 250), JOBS, WBITS; job line may end in a weight-bits field
GPU=$1; NAME=$2
cd "$(dirname "$(readlink -f "$0")")/.."   # repo root
PY=${PY:-python}; N_SHARD=${N_SHARD:-250}; JOBS=${JOBS:-configs/chi_jobs.txt}
mkdir -p data/chi_locks
while true; do
  WAITING=0
  while read -r KIND ALLOC OFF BB WB; do
    [ -z "$KIND" ] && continue
    BB=${BB:-pixart_alpha}
    ID="$(basename "$ALLOC" .json)_${KIND}_o${OFF}"
    [ -e "data/chi_locks/$ID.done" ] && continue
    [ -e "$ALLOC" ] || { WAITING=1; continue; }
    mkdir "data/chi_locks/$ID" 2>/dev/null || continue          # another worker has it
    echo "[$(date)] $NAME gpu$GPU start $ID"
    if [ "$KIND" = fp ]; then ARM=(--fp-same "$ALLOC"); else ARM=(--alloc "$ALLOC"); fi
    CUDA_VISIBLE_DEVICES=$GPU "$PY" scripts/generate.py --backbone "$BB" --wbits "${WB:-${WBITS:-8}}" "${ARM[@]}" \
        --pool eval --offset "$OFF" --N "$N_SHARD" --batch 4 --experiment "${EXPERIMENT:-CHI}"
    RC=$?
    echo "[$(date)] $NAME end $ID rc=$RC"
    if [ $RC -eq 0 ]; then touch "data/chi_locks/$ID.done"; else rmdir "data/chi_locks/$ID"; WAITING=1; sleep 60; fi
    [ -e data/chi_locks/STOP ] && { echo "STOP file found"; exit 0; }
  done < "$JOBS"
  [ $WAITING -eq 0 ] && break
  sleep 120
done
echo "[$(date)] $NAME queue empty"
