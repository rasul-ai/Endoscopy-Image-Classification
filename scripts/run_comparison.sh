#!/usr/bin/env bash
# Fusion comparison: 4 configurations x 3 seeds, same data and training settings.
#
#   bash scripts/run_comparison.sh            # print the commands only
#   bash scripts/run_comparison.sh --run      # train and test (needs a GPU)
#
# Override with e.g. SEEDS="0 1 2 3 4" MODELS="cgle_tokens global_only".
# Started again, the script skips finished training runs and resumes interrupted ones.
set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS=${SEEDS:-"0 1 2"}
MODELS=${MODELS:-"global_only fusion_no_ca cgle_residual cgle_tokens"}

case "${1:-}" in
    --run) run() { echo "+ $*"; "$@"; } ;;
    "")    run() { echo "$*"; } ;;
    *)     echo "usage: $0 [--run]" >&2; exit 2 ;;
esac

for seed in $SEEDS; do
    for model in $MODELS; do
        out="runs/comparison/$model/seed$seed"
        # train.py writes this plot last, so it marks a finished training run
        if [ ! -f "$out/plots/confusion_matrix.png" ]; then
            run python scripts/train.py --model "$model" --seed "$seed" --out "$out"
        fi
        run python scripts/test.py --model "$model" --ckpt "$out/checkpoints/best_model.pth" --out "$out/test"
    done
done
