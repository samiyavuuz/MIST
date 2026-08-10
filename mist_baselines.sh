#!/bin/bash
# COMPAYL Workshop (MICCAI 2026) — fusion + unimodal baselines, seed 0
# Fusion methods  : fusion_concat, fusion_bilinear, fusion_coattn, fusion_concat_mask, fusion_bilinear_mask, fusion_coattn_mask
# Unimodal methods: genomics_shift, wsi_titan
# Seeds  : 0
# Cancers: KIDNEY · COAD
#
# GBM (German) and LUSC (US) baselines are trained/evaled on private external
# cohorts and are not included in this release.
#
# Results: results_compayl_baselines/, results_compayl_unimodal/
# Evals  : eval_compayl_baselines/, eval_compayl_unimodal/
#
# Usage:
#   CUDA_VISIBLE_DEVICES=<gpu> bash mist_baselines.sh 2>&1 | tee logs/mist_baselines.log

set -euo pipefail
mkdir -p logs

PYTHON="$HOME/miniconda3/envs/mist/bin/python"
SEEDS=(0)

RESULTS_COMPAYL_BASELINES="results_compayl_baselines"
EVAL_COMPAYL_BASELINES="eval_compayl_baselines"
RESULTS_COMPAYL_UNIMODAL="results_compayl_unimodal"
EVAL_COMPAYL_UNIMODAL="eval_compayl_unimodal"

FUSION_TAGS=("fusion_concat"   "fusion_bilinear"   "fusion_coattn"   "fusion_concat_mask"   "fusion_bilinear_mask"   "fusion_coattn_mask")
FUSION_TYPES=("wsi_concat"     "wsi_bilinear"      "wsi_coattn"      "wsi_concat_mask"      "wsi_bilinear_mask"      "wsi_coattn_mask")

UNIMODAL_TAGS=("genomics_shift" "wsi_titan")
UNIMODAL_TYPES=("omic_mlp"      "wsi_mlp")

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

# ── Fusion baseline runner (concat/bilinear/coattn x plain/mask) ──────────────
# Args: cancer_type  task  splits  mist_train  mist_eval
run_fusion_baselines() {
    local cancer_type=$1 task=$2 splits=$3 mist_train=$4 mist_eval=$5
    for i in "${!FUSION_TAGS[@]}"; do
        local tag="${FUSION_TAGS[$i]}" model_type="${FUSION_TYPES[$i]}"
        local train_dir="${RESULTS_COMPAYL_BASELINES}/${cancer_type}/${tag}/train"
        for seed in "${SEEDS[@]}"; do
            echo ""; echo "══════ [${cancer_type^^}] ${tag} seed=${seed} ══════"
            echo "[$(date +%H:%M:%S)] Training..."
            $PYTHON main.py $SHARED_FLAGS \
                --cancer_type ${cancer_type} --task ${task} --which_splits ${splits} \
                --model_type ${model_type} --seed ${seed} \
                --use_wsi --wsi_dropout_p 0.3 \
                --mist_data_dir "${mist_train}" --results_dir "${train_dir}"
            local model
            model=$(find "${train_dir}/${cancer_type}/${splits}/${task}" -maxdepth 1 -type d -name "OMICS_ATTN_*_s${seed}" 2>/dev/null | head -1 || true)
            [ -z "$model" ] && echo "ERROR: ${cancer_type} ${tag} model not found for seed=${seed}" && exit 1
            echo "[$(date +%H:%M:%S)] Eval — CPTAC..."
            $PYTHON eval.py $SHARED_EVAL \
                --which_splits ${splits} --model_path "$model" \
                --model_type ${model_type} --use_wsi \
                --results_dir "${EVAL_COMPAYL_BASELINES}/${cancer_type}/${tag}/s${seed}/cptac" \
                --mist_data_dir "${mist_eval}"
            echo "[$(date +%H:%M:%S)] ${cancer_type} ${tag} seed=${seed} DONE"
        done
    done
}

# ── Unimodal baseline runner (genomics_shift, wsi_titan) ──────────────────────
# Args: cancer_type  task  splits  mist_train  mist_eval
run_unimodal_baselines() {
    local cancer_type=$1 task=$2 splits=$3 mist_train=$4 mist_eval=$5
    for i in "${!UNIMODAL_TAGS[@]}"; do
        local tag="${UNIMODAL_TAGS[$i]}" model_type="${UNIMODAL_TYPES[$i]}"
        local train_dir="${RESULTS_COMPAYL_UNIMODAL}/${cancer_type}/${tag}/train"
        for seed in "${SEEDS[@]}"; do
            echo ""; echo "══════ [${cancer_type^^}] ${tag} seed=${seed} ══════"
            echo "[$(date +%H:%M:%S)] Training..."
            if [ "${tag}" = "genomics_shift" ]; then
                $PYTHON main.py $SHARED_FLAGS \
                    --cancer_type ${cancer_type} --task ${task} --which_splits ${splits} \
                    --model_type ${model_type} --seed ${seed} \
                    --results_dir "${train_dir}"
            else
                $PYTHON main.py $SHARED_FLAGS \
                    --cancer_type ${cancer_type} --task ${task} --which_splits ${splits} \
                    --model_type ${model_type} --seed ${seed} \
                    --wsi_dropout_p 0.0 \
                    --mist_data_dir "${mist_train}" --results_dir "${train_dir}"
            fi
            local model
            model=$(find "${train_dir}/${cancer_type}/${splits}/${task}" -maxdepth 1 -type d -name "OMICS_ATTN_*_s${seed}" 2>/dev/null | head -1 || true)
            [ -z "$model" ] && echo "ERROR: ${cancer_type} ${tag} model not found for seed=${seed}" && exit 1
            echo "[$(date +%H:%M:%S)] Eval — CPTAC..."
            if [ "${tag}" = "genomics_shift" ]; then
                $PYTHON eval.py $SHARED_EVAL \
                    --which_splits ${splits} --model_path "$model" \
                    --model_type ${model_type} \
                    --results_dir "${EVAL_COMPAYL_UNIMODAL}/${cancer_type}/${tag}/s${seed}/cptac"
            else
                $PYTHON eval.py $SHARED_EVAL \
                    --which_splits ${splits} --model_path "$model" \
                    --model_type ${model_type} \
                    --results_dir "${EVAL_COMPAYL_UNIMODAL}/${cancer_type}/${tag}/s${seed}/cptac" \
                    --mist_data_dir "${mist_eval}"
            fi
            echo "[$(date +%H:%M:%S)] ${cancer_type} ${tag} seed=${seed} DONE"
        done
    done
}

# ══════════════════════════════════════════════════════════════════════════════
echo "╔══════════════════════════════════════════════════════╗"
echo "║  COMPAYL Fusion + Unimodal Baselines (seed: 0)       ║"
echo "╚══════════════════════════════════════════════════════╝"

run_fusion_baselines   kidney "${KIRC_TASK}" "${KIRC_SPLITS}" "${KIRC_MIST_TCGA}" "${KIRC_MIST_TCGA}:${KIRC_MIST_CPTAC}"
run_fusion_baselines   coad   "${COAD_TASK}" "${COAD_SPLITS}" "${COAD_MIST_TCGA}" "${COAD_MIST_TCGA}:${COAD_MIST_CPTAC}"
run_unimodal_baselines kidney "${KIRC_TASK}" "${KIRC_SPLITS}" "${KIRC_MIST_TCGA}" "${KIRC_MIST_TCGA}:${KIRC_MIST_CPTAC}"
run_unimodal_baselines coad   "${COAD_TASK}" "${COAD_SPLITS}" "${COAD_MIST_TCGA}" "${COAD_MIST_TCGA}:${COAD_MIST_CPTAC}"

echo ""
echo "=== ALL COMPAYL BASELINE + UNIMODAL SEED-0 RUNS DONE ==="
