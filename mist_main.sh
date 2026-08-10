#!/bin/bash
# COMPAYL Workshop (MICCAI 2026) — MIST main results, seed 0
# Method : MIST (ctx4_wsic) — cross-attention, 4 context tokens, WSI dropout p=0.3
# Seeds  : 0
# Cancers: KIDNEY · COAD
#
# GBM (German) and LUSC (US) are private external cohorts and are not included
# in this release
#
# Results: results_compayl/
# Evals  : eval_compayl/
#
# Usage:
#   CUDA_VISIBLE_DEVICES=<gpu> bash mist_main.sh 2>&1 | tee logs/mist_main.log

set -euo pipefail
mkdir -p logs

PYTHON="$HOME/miniconda3/envs/mist/bin/python"
SEEDS=(0)
TAG="ctx4_wsic"

RESULTS_COMPAYL="results_compayl"
EVAL_COMPAYL="eval_compayl"

# ── Shared flags ───────────────────────────────────────────────────────────────
SHARED_FLAGS="
  --mode omic
  --split_mode train_val_test
  --k 5
  --max_epochs 200 --batch_size 16
  --lr 5e-4 --reg 1e-5
  --bag_loss nll_surv --n_classes 4 --alpha_surv 0.6
  --reg_type all --lambda_reg 1e-4
  --enc_layers 2 --n_heads 4 --embd_dim 128
  --apply_miss --mask_strategy exact_k --exact_k_max_frac 0.5
  --early_stopping --overwrite
"

SHARED_EVAL="
  --split_mode train_val_test
  --enc_layers 2 --n_heads 4 --embd_dim 128
  --alpha_surv 0.6 --overwrite
"

MIST_TRAIN="--use_wsi --wsi_cross_attn --wsi_n_context 4 --wsi_dropout_p 0.3"
MIST_EVAL="--use_wsi --wsi_cross_attn --wsi_n_context 4"

# ── Config ─────────────────────────────────────────────────────────────────────
# KIDNEY
KIRC_SPLITS=5foldcv4KIRC_CPTAC_b_mist
KIRC_TASK=updated_kirc_mist_survival
KIRC_MIST_TCGA="dataset_pathology/TCGA/KIRC"
KIRC_MIST_CPTAC="dataset_pathology/CPTAC/CCRCC"

# COAD
COAD_SPLITS=5foldcv4COAD_CPTAC_b_mist
COAD_TASK=coad_combined_survival
COAD_MIST_TCGA="dataset_pathology/TCGA/COAD"
COAD_MIST_CPTAC="dataset_pathology/CPTAC/COAD"

# ── Runners ────────────────────────────────────────────────────────────────────

# Generic: single CPTAC eval target
# Args: cancer_type  task  splits  mist_train  mist_eval
run_cancer() {
    local cancer_type=$1 task=$2 splits=$3 mist_train=$4 mist_eval=$5
    local train_dir="${RESULTS_COMPAYL}/${cancer_type}/${TAG}/train"
    for seed in "${SEEDS[@]}"; do
        echo ""; echo "══════ [${cancer_type^^}] seed=${seed} ══════"
        echo "[$(date +%H:%M:%S)] Training..."
        $PYTHON main.py $SHARED_FLAGS \
            --cancer_type ${cancer_type} --task ${task} --which_splits ${splits} \
            --model_type max_net_attn --seed ${seed} \
            --mist_data_dir "${mist_train}" --results_dir "${train_dir}" \
            $MIST_TRAIN
        local model
        model=$(find "${train_dir}/${cancer_type}/${splits}/${task}" -maxdepth 1 -type d -name "OMICS_ATTN_*_s${seed}" 2>/dev/null | head -1 || true)
        [ -z "$model" ] && echo "ERROR: ${cancer_type} model not found for seed=${seed}" && exit 1
        echo "[$(date +%H:%M:%S)] Eval — CPTAC..."
        $PYTHON eval.py $SHARED_EVAL \
            --which_splits ${splits} --model_path "$model" \
            --results_dir "${EVAL_COMPAYL}/${cancer_type}/${TAG}/s${seed}/cptac" \
            --mist_data_dir "${mist_eval}" \
            $MIST_EVAL
        echo "[$(date +%H:%M:%S)] ${cancer_type} seed=${seed} DONE"
    done
}

# ══════════════════════════════════════════════════════════════════════════════
# Run all cancers — seed 0
# ══════════════════════════════════════════════════════════════════════════════
echo "╔══════════════════════════════════════════════════════╗"
echo "║  COMPAYL Seed-0 Runs  (seed: 0)                     ║"
echo "╚══════════════════════════════════════════════════════╝"

run_cancer kidney "${KIRC_TASK}"  "${KIRC_SPLITS}"  "${KIRC_MIST_TCGA}"  "${KIRC_MIST_TCGA}:${KIRC_MIST_CPTAC}"
run_cancer coad   "${COAD_TASK}"  "${COAD_SPLITS}"  "${COAD_MIST_TCGA}"  "${COAD_MIST_TCGA}:${COAD_MIST_CPTAC}"

echo ""
echo "=== COMPAYL SEED-0 RUNS DONE ==="
