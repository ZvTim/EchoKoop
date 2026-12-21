#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Edit the external data directory, device and seed list here.
DATA_ROOT="${DATA_ROOT:-/path/to/physical_simulation}"
DEVICE="${DEVICE:-cuda:0}"
PYTHON_BIN="${PYTHON_BIN:-python}"
SEEDS="${SEEDS:-0 1 2}"
TASK="${1:-cylinder}"
case "$TASK" in
  cylinder) BATCH_SIZE=2; HALF_LIVES="4,8,16,32,64,128" ;;
  dam) BATCH_SIZE=4; HALF_LIVES="1,2,4,8,16,32" ;;
  *) echo "Choose cylinder or dam" >&2; exit 1 ;;
esac

for SEED in $SEEDS; do
  "$PYTHON_BIN" -u run_cfd.py \
    --task "$TASK" --data-root "$DATA_ROOT" --seed "$SEED" --device "$DEVICE" \
    --seq-len 12 --pred-len 20 --latent-dim 512 \
    --lift-dim 256 --modal-dim 96 --decoder-dim 96 \
    --resolutions "1,2,4" --half-lives "$HALF_LIVES" \
    --selector-init "1,1,1,1,1,1" --dropout 0.1 --spatial-dropout 0.1 \
    --batch-size "$BATCH_SIZE" --validation-fraction 0.1 \
    --stage-epochs "30,120,30" --stage-lrs "0.001,0.0005,0.0001" \
    --stage-patience "10,20,10" --weight-decay 0.0001 --grad-clip 1.0 \
    --loss-weights "1,0.1,0.1,0.05" --output-root "outputs/cfd"
done
