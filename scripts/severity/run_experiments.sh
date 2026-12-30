#!/usr/bin/env bash
# Prints the training commands. Add --run to execute them; finished runs are skipped.
#   STEP=2 bash scripts/severity/run_experiments.sh          strong baselines
#   STEP=3 bash scripts/severity/run_experiments.sh --run    decisive LIMUC test and OCP-PLL comparison
#   FOLDS="0" STEP=3 ...                                     one fold first, to time it
set -euo pipefail
cd "$(dirname "$0")/../.."
STEP="${STEP:-3}"; FOLDS="${FOLDS:-0 1 2 3 4}"; BACKBONE="${BACKBONE:-resnet50}"; SIZE="${SIZE:-448}"
SEED="${SEED:-0}"; OUT="${OUT:-runs/severity}"; RUN="${1:-}"

both="--sources hyperkvasir limuc"
case "$STEP" in
  2) configs=(
      "flat_resnet50_224|--model flat --backbone resnet50 --size 224"
      "flat_resnet50_448|--model flat --backbone resnet50 --size 448"
      "flat_resnet50_448_raw|--model flat --backbone resnet50 --size 448 --raw_frames"
      "flat_convnext_224|--model flat --backbone convnext_tiny --size 224"
      "flat_convnext_448|--model flat --backbone convnext_tiny --size 448"
      "cgle|--model flat --backbone cgle --size 448"
      "concat|--model flat --backbone fusion_no_ca --size 448") ;;
  3) b="--backbone $BACKBONE --size $SIZE"; c="$both --limuc_coarse 0.8"
     configs=(
      "hk_only|$b"
      "limuc_per_source|$b $both --uc_heads per_source"
      "limuc_shared|$b $both"
      "coarse_drop|$b $c --policy drop"
      "coarse_force|$b $c --policy force"
      "coarse_set|$b $c --policy set"
      # comparison with OCP-PLL (Ju et al. 2027); ocp_* are one model for the UC scale alone
      "coarse_pop_ord|$b $c --loss pop_ord"
      "ocp_uc_pooled|$b $c --loss pop_ord --only uc"
      "ocp_uc_hk|$b --loss pop_ord --only uc --epochs 100") ;;
  4) b="--backbone $BACKBONE --size $SIZE"
     configs=(
      "ordinal|$b $both --grade_head ordinal"
      "ordinal_gastrovision|$b $both gastrovision --grade_head ordinal"
      "nominal_gastrovision|$b $both gastrovision") ;;
  *) echo "STEP must be 2, 3 or 4" >&2; exit 1 ;;
esac

for c in "${configs[@]}"; do
  for k in $FOLDS; do
    dir="$OUT/seed$SEED/${c%%|*}/fold$k"
    cmd="python scripts/severity/train.py ${c#*|} --fold $k --seed $SEED --out $dir"
    if [[ -f "$dir/predictions_test.npz" ]]; then echo "# done: $dir"
    elif [[ "$RUN" == "--run" ]]; then echo "+ $cmd"; $cmd
    else echo "$cmd"; fi
  done
done
