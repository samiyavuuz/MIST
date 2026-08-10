#!/bin/bash
# Minimal single-run example: MIST on KIRC, TCGA -> CPTAC.
# Matches what mist_main.sh runs internally for the kidney cohort.
#
# Usage:
#   bash example_single_run.sh

set -euo pipefail

python main.py \
  --mode omic --split_mode train_val_test --k 5 \
  --cancer_type kidney --task updated_kirc_mist_survival --which_splits 5foldcv4KIRC_CPTAC_b_mist \
  --model_type max_net_attn \
  --bag_loss nll_surv --n_classes 4 --alpha_surv 0.6 \
  --reg_type all --lambda_reg 1e-4 --enc_layers 2 --n_heads 4 --embd_dim 128 \
  --apply_miss --mask_strategy exact_k --exact_k_max_frac 0.5 \
  --use_wsi --wsi_cross_attn --wsi_n_context 4 --wsi_dropout_p 0.3 \
  --mist_data_dir dataset_pathology/TCGA/KIRC \
  --results_dir results_compayl --early_stopping --overwrite

model_path=$(find results_compayl/kidney -maxdepth 3 -type d -name "OMICS_ATTN_*" | head -1)

python eval.py \
  --split_mode train_val_test --which_splits 5foldcv4KIRC_CPTAC_b_mist \
  --model_path "$model_path" --results_dir eval_compayl \
  --enc_layers 2 --n_heads 4 --embd_dim 128 --alpha_surv 0.6 \
  --use_wsi --wsi_cross_attn --wsi_n_context 4 \
  --mist_data_dir dataset_pathology/TCGA/KIRC:dataset_pathology/CPTAC/CCRCC --overwrite
