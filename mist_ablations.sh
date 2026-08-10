#!/bin/bash
# MIST ablations for KIRC-CPTAC, seed 0.
#
# Runs:
#   full_mist           full MIST: WSI token + genomic-guided histology attention + VRM + WSI dropout + InfoNCE
#   no_infonce          full MIST with InfoNCE weight set to 0
#   no_wsi_dropout      full MIST with WSI dropout disabled
#   no_vrm              full MIST without artificial VRM masking
#   no_hist_attn        WSI summary token only: [CLS, w, E], no cross-attention enrichment
#
# Usage:
#   CUDA_VISIBLE_DEVICES=<gpu> bash mist_ablations.sh 2>&1 | tee logs/mist_ablations.log

set -euo pipefail
mkdir -p logs

PYTHON="$HOME/miniconda3/envs/mist/bin/python"
SEEDS=(${SEEDS:-0})

RESULTS_DIR_ROOT="results_ablation/kirc_cptac"
EVAL_DIR_ROOT="eval_ablation/kirc_cptac"

KIRC_SPLITS=5foldcv4KIRC_CPTAC_b_mist
KIRC_TASK=updated_kirc_mist_survival
KIRC_MIST_TCGA="dataset_pathology/TCGA/KIRC"
KIRC_MIST_CPTAC="dataset_pathology/CPTAC/CCRCC"

SHARED_FLAGS="
  --mode omic
  --split_mode train_val_test
  --k 5
  --max_epochs 200 --batch_size 16
  --lr 5e-4 --reg 1e-5
  --bag_loss nll_surv --n_classes 4 --alpha_surv 0.6
  --reg_type all --lambda_reg 1e-4
  --enc_layers 2 --n_heads 4 --embd_dim 128
  --mask_strategy exact_k --exact_k_max_frac 0.5
  --early_stopping --overwrite
"

SHARED_EVAL="
  --split_mode train_val_test
  --enc_layers 2 --n_heads 4 --embd_dim 128
  --alpha_surv 0.6 --overwrite
"

DEFAULT_VARIANTS=(
  "full_mist"
  "no_infonce"
  "no_wsi_dropout"
  "no_vrm"
  "no_hist_attn"
)

if [ -n "${VARIANTS:-}" ]; then
  read -r -a VARIANTS <<< "${VARIANTS}"
else
  VARIANTS=("${DEFAULT_VARIANTS[@]}")
fi

train_extra_for_variant() {
  case "$1" in
    full_mist)
      echo "--apply_miss --use_wsi --wsi_cross_attn --wsi_n_context 4 --wsi_dropout_p 0.3"
      ;;
    no_infonce)
      echo "--apply_miss --use_wsi --wsi_cross_attn --wsi_n_context 4 --wsi_dropout_p 0.3 --infonce_lambda 0"
      ;;
    no_wsi_dropout)
      echo "--apply_miss --use_wsi --wsi_cross_attn --wsi_n_context 4 --wsi_dropout_p 0"
      ;;
    no_vrm)
      echo "--use_wsi --wsi_cross_attn --wsi_n_context 4 --wsi_dropout_p 0.3"
      ;;
    no_hist_attn)
      echo "--apply_miss --use_wsi --wsi_dropout_p 0.3"
      ;;
    *)
      echo "Unknown variant: $1" >&2
      exit 1
      ;;
  esac
}

eval_extra_for_variant() {
  case "$1" in
    full_mist|no_infonce|no_wsi_dropout|no_vrm)
      echo "--use_wsi --wsi_cross_attn --wsi_n_context 4"
      ;;
    no_hist_attn)
      echo "--use_wsi"
      ;;
    *)
      echo "Unknown variant: $1" >&2
      exit 1
      ;;
  esac
}

echo "╔══════════════════════════════════════════════════════╗"
echo "║  KIRC-CPTAC ablations                               ║"
echo "╚══════════════════════════════════════════════════════╝"

for variant in "${VARIANTS[@]}"; do
  train_extra=$(train_extra_for_variant "$variant")
  eval_extra=$(eval_extra_for_variant "$variant")
  train_dir="${RESULTS_DIR_ROOT}/${variant}/train"

  for seed in "${SEEDS[@]}"; do
    echo ""
    echo "══════ [KIRC-CPTAC] ${variant} seed=${seed} ══════"
    echo "[$(date +%H:%M:%S)] Training..."
    $PYTHON main.py $SHARED_FLAGS \
      --cancer_type kidney --task "${KIRC_TASK}" --which_splits "${KIRC_SPLITS}" \
      --model_type max_net_attn --seed "${seed}" \
      --mist_data_dir "${KIRC_MIST_TCGA}" --results_dir "${train_dir}" \
      $train_extra

    model=$(find "${train_dir}/kidney/${KIRC_SPLITS}/${KIRC_TASK}" -maxdepth 1 -type d -name "OMICS_ATTN_*_s${seed}" 2>/dev/null | head -1 || true)
    [ -z "$model" ] && echo "ERROR: model not found for ${variant} seed=${seed}" && exit 1

    echo "[$(date +%H:%M:%S)] Eval — CPTAC..."
    $PYTHON eval.py $SHARED_EVAL \
      --which_splits "${KIRC_SPLITS}" --model_path "$model" \
      --results_dir "${EVAL_DIR_ROOT}/${variant}/s${seed}/cptac" \
      --mist_data_dir "${KIRC_MIST_TCGA}:${KIRC_MIST_CPTAC}" \
      $eval_extra

    echo "[$(date +%H:%M:%S)] ${variant} seed=${seed} DONE"
  done
done

echo ""
echo "=== KIRC-CPTAC ABLATIONS DONE ==="
