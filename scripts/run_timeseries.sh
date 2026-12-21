#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Edit the external dataset directory, device and seed list here.
DATA_ROOT="${DATA_ROOT:-/path/to/dataset}"
DEVICE="${DEVICE:-cuda:0}"
PYTHON_BIN="${PYTHON_BIN:-python}"
SEEDS="${SEEDS:-0 1 2}"
DATASET="${1:-ETTh1}"

SEQ_LEN=96
MODAL_DIM=96
BATCH_SIZE=32
HALF_LIVES="24,96,360,1440,5760,23040"
SPLIT=ratio
TRAIN_RATIO=0.7
VAL_RATIO=0.1
HORIZONS="96 192 336 720"
SCALE_EPSILON=0

case "$DATASET" in
  ETTh1|ETTh2) DATA_FILE="ETT-small/$DATASET.csv"; SPLIT=etth ;;
  ETTm1|ETTm2) DATA_FILE="ETT-small/$DATASET.csv"; SPLIT=ettm ;;
  Weather) DATA_FILE="weather/weather.csv" ;;
  Exchange) DATA_FILE="exchange_rate/exchange_rate.csv"; HORIZONS="48 96 192 336" ;;
  PEMS03|PEMS04|PEMS07|PEMS08)
    DATA_FILE="$DATASET/$DATASET.npz"
    SEQ_LEN=12; MODAL_DIM=128; TRAIN_RATIO=0.6; VAL_RATIO=0.2
    HALF_LIVES="3,12,48,192,768,3072"; HORIZONS="12 24 48 96"; SCALE_EPSILON=0.000001
    case "$DATASET" in
      PEMS03|PEMS04) BATCH_SIZE=8 ;;
      PEMS07) BATCH_SIZE=4 ;;
      PEMS08) BATCH_SIZE=16 ;;
    esac ;;
  *) echo "Unknown dataset: $DATASET" >&2; exit 1 ;;
esac

for SEED in $SEEDS; do
  for HORIZON in $HORIZONS; do
    "$PYTHON_BIN" -u run_timeseries.py \
      --data "$DATA_ROOT/$DATA_FILE" --split "$SPLIT" \
      --train-ratio "$TRAIN_RATIO" --val-ratio "$VAL_RATIO" --feature 0 \
      --seq-len "$SEQ_LEN" --pred-len "$HORIZON" \
      --lift-dim 256 --modal-dim "$MODAL_DIM" --decoder-dim 96 \
      --resolutions "1,2,4" --half-lives "$HALF_LIVES" \
      --selector-init "0.025,0.075,0.30,0.25,0.20,0.15" --dropout 0.1 \
      --epochs 25 --patience 3 --batch-size "$BATCH_SIZE" \
      --optimizer adam --learning-rate 0.00005 --weight-decay 0.00001 \
      --loss smooth_l1 --huber-delta 0.15 --lradj type3 --grad-clip 1.0 \
      --scale-epsilon "$SCALE_EPSILON" --seed "$SEED" --device "$DEVICE" \
      --output "outputs/$DATASET/H$HORIZON/seed$SEED"
  done
done
