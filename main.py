from __future__ import print_function

import argparse
import pdb
import os
import math
import sys

# pytorch imports
import torch
from torch.utils.data import DataLoader, sampler
import torch.nn as nn
import torch.nn.functional as F

import pandas as pd
import numpy as np

from timeit import default_timer as timer

# internal imports
from utils.file_utils import save_pkl, load_pkl
from utils.utils import *
from utils.core_utils import train
from datasets.dataset_survival import Generic_MIL_Survival_Dataset


def main(args):
    # create results directory if necessary
    if not os.path.isdir(args.results_dir):
        os.mkdir(args.results_dir)

    if args.k_start == -1:
        start = 0
    else:
        start = args.k_start
    if args.k_end == -1:
        end = args.k
    else:
        end = args.k_end

    val_cindex, test_cindex = [], []
    val_ibs,    test_ibs   = [], []
    val_auc,    test_auc   = [], []
    folds = np.arange(start, end)

    for i in folds:
      start = timer()
      seed_torch(args.seed)

      if args.split_mode == 'train_val':
        train_dataset, val_dataset = dataset.return_train_val_splits(from_id=False,
          csv_path='{}/splits_{}.csv'.format(args.split_dir, i))
        print('training: {}, validation: {}'.format(len(train_dataset), len(val_dataset)))
        args.omic_input_dim = train_dataset.genomic_features.shape[1]
        print("Genomic Dimension", args.omic_input_dim)
        datasets = (train_dataset, val_dataset)
        val_df, val_c, vi, va = train(datasets, i, args)
        val_cindex.append(val_c); val_ibs.append(vi); val_auc.append(va)

      elif args.split_mode == 'train_val_test':
        train_dataset, val_dataset, test_dataset = dataset.return_train_val_test_splits(from_id=False,
          csv_path='{}/splits_{}.csv'.format(args.split_dir, i))
        print('training: {}, validation: {}, test: {}'.format(len(train_dataset), len(val_dataset),len(test_dataset)))
        if 'omic' in args.mode:
          args.omic_input_dim = train_dataset.genomic_features.shape[1]
          print("Genomic Dimension", args.omic_input_dim)
        if getattr(args, 'train_no_genomics', False):
          import numpy as _np
          for _ds in (train_dataset, val_dataset, test_dataset):
            _f = _np.array(_ds.genomic_features, dtype=float); _f[:] = _np.nan; _ds.genomic_features = _f
          print('  train_no_genomics: all genomic features set to NaN (WSI-only training)')
        datasets = (train_dataset, val_dataset, test_dataset)
        val_df, val_c, vi, va, test_df, test_c, ti, ta = train(datasets, i, args)
        val_cindex.append(val_c);  val_ibs.append(vi);  val_auc.append(va)
        test_cindex.append(test_c); test_ibs.append(ti); test_auc.append(ta)

      else:
        raise NotImplementedError

      #write results to pkl
      save_pkl(os.path.join(args.results_dir, 'split_train_val_{}_results.pkl'.format(i)), val_df)

      if args.split_mode == 'train_val_test':
        save_pkl(os.path.join(args.results_dir, 'split_train_test_{}_results.pkl'.format(i)), test_df)
      end = timer()
      print('Fold %d Time: %f seconds' % (i, end - start))

    print(f'\nAverage val  c_index: {np.mean(val_cindex):.4f}  IBS: {np.nanmean(val_ibs):.4f}  AUC: {np.nanmean(val_auc):.4f}')
    if args.split_mode == 'train_val_test':
      print(f'Average test c_index: {np.mean(test_cindex):.4f}  IBS: {np.nanmean(test_ibs):.4f}  AUC: {np.nanmean(test_auc):.4f}')

    if len(folds) != args.k: save_name = 'summary_partial_{}_{}.csv'.format(start, end)
    else: save_name = 'summary.csv'

    if args.split_mode == 'train_val':
      results_df = pd.DataFrame({'folds': folds, 'val_cindex': val_cindex,
                                  'val_ibs': val_ibs, 'val_auc': val_auc})
    elif args.split_mode == 'train_val_test':
      results_df = pd.DataFrame({'folds': folds,
                                  'val_cindex':  val_cindex,  'val_ibs':  val_ibs,  'val_auc':  val_auc,
                                  'test_cindex': test_cindex, 'test_ibs': test_ibs, 'test_auc': test_auc})
    results_df.to_csv(os.path.join(args.results_dir, 'summary.csv'))

# Training settings
parser = argparse.ArgumentParser(description='Configurations for MMF Training')
parser.add_argument('--data_root_dir', type=str, default='data_dir', help='data directory')
parser.add_argument('--which_splits', type=str, default='5foldcv4CombinedInt', help='Path to splits directory.')
parser.add_argument('--k', type=int, default=10, help='number of folds (default: 5)')
parser.add_argument('--results_dir', default='./results', help='results directory (default: ./results)')
parser.add_argument('--mode', type=str, default='omic')
parser.add_argument('--modality', type = str, default = 'T1,T2,T1Gd,FLAIR')
parser.add_argument('--task', type=str, default='tcga_gbmlggSurvival_all_clean', help='Which csv.')
parser.add_argument('--cancer_type', choices=['brain','lung','kidney','ucec','paad','brca','coad'], type=str, default='brain', help='which cancer type')
parser.add_argument('--train_type', type=str, default = "only-omic" ,help='type of data used for training')
parser.add_argument('--seed', type=int, default=0, help='random seed for reproducible experiment (default: 1)')
parser.add_argument('--split',type = str, default = None)

#MODEL
parser.add_argument('--model_type', type=str, default='max_net_attn', help='type of model (max_net_attn | wsi_concat | wsi_bilinear | wsi_coattn | wsi_concat_mask | wsi_bilinear_mask | wsi_coattn_mask | wsi_mlp | omic_mlp)')
parser.add_argument('--n_classes', type=int, default=4)
parser.add_argument('--split_mode', type=str, choices = ['train_val', 'train_val_test'], default = 'train_val',help='train_val/train_val_test')
parser.add_argument('--max_epochs', type=int, default=200, help='maximum number of epochs to train (default: 20)')
parser.add_argument('--lr', type=float, default=2e-5, help='learning rate (default: 0.00001)')
parser.add_argument('--reg', type=float, default=1e-5, help='weight decay (default: 1e-5)')
parser.add_argument('--early_stopping', action='store_true', default=False, help='enable early stopping')
parser.add_argument('--select_on_surv_loss', action='store_true', help='Select best checkpoint using val_loss_surv only')
parser.add_argument('--opt', type=str, choices = ['adam', 'sgd','adamw','adamax'], default='adam')
parser.add_argument('--bag_loss', type=str, choices=['svm', 'ce', 'ce_surv', 'nll_surv', 'nll_surv_alt', 'nll_surv_binw', 'cox_surv','ranking_surv','ranking_nll_surv','nll_cox_surv'], default='nll_surv', help='slide-level classification loss function (default: ce)')
parser.add_argument('--nll_ratio', type=float, default=0.5, help='Weight of NLL loss in ranking_nll_surv (default: 0.5)')
parser.add_argument('--top_k_features', type=int, default=0, help='Select top-k features by univariate concordance before training (0 = use all)')
parser.add_argument('--alpha_surv', type=float, default=0.6, help='How much to weigh uncensored patients')
parser.add_argument('--reg_type', type=str, choices=['None','all','omic_mm'], default='all', help='Reg Type (default: None)')
parser.add_argument('--lambda_reg', type=float, default=1e-4, help='Regularization Strength')
parser.add_argument('--weighted_sample', action='store_true', default=False, help='enable weighted sampling')
parser.add_argument('--model_size_omic', type=str, default='small', help='Size of SNN Model.')
parser.add_argument('--gc', type=int, default=1, help='gradient accumulation step')
parser.add_argument('--batch_size', type=int, default=4, help='Batch Size')

parser.add_argument('--k_start', type=int, default=-1, help='start fold (default: -1, last fold)')
parser.add_argument('--k_end', type=int, default=-1, help='end fold (default: -1, first fold)')
parser.add_argument('--log_data', action='store_true', default=True, help='log data using tensorboard')
parser.add_argument('--overwrite', action='store_true', default=False, help='Current experiment results already exists. Overwrite?')
parser.add_argument('--test',type = str, default = '')
parser.add_argument('--scheduler', type=str, default='none', choices=['none', 'cosine', 'plateau'], help='LR scheduler: none, cosine (CosineAnnealingLR), or plateau (ReduceLROnPlateau)')
parser.add_argument('--swa', action='store_true', default=False, help='Stochastic Weight Averaging: average model weights from 60%% of training onward')

### SHIFT MODEL PARAMETERS

parser.add_argument('--enc_layers', type=int, default=2, help='Number of sub-encoder layers in the transformer encoder')
parser.add_argument('--n_heads', type=int, default=4, help='Number of attention heads in the multihead attention mechanism')
parser.add_argument('--miss_rate', type=int, default=0, help='Rate of missing data')
parser.add_argument('--apply_miss', action='store_true', default=False, help='Apply missing data handling to the input data')
parser.add_argument('--mask_strategy', type=str, default='uniform', choices=['uniform', 'exact_k'], help='Masking strategy: uniform (fixed rate) or exact_k (k ~ Uniform[0,d] per sample)')
parser.add_argument('--exact_k_max_frac', type=float, default=1.0, help='Max fraction of features to mask in exact_k (1.0=up to 100%%)')
parser.add_argument('--dropout',        type=float, default=0.25, help='AlphaDropout rate in SNN blocks (default: 0.25)')
parser.add_argument('--bin_extra_prefixes', nargs='*', default=None, help='Extra cohort ID prefixes to include in bin generation alongside TCGA (e.g. BL-)')
parser.add_argument('--embd_dim', type=int, default=128, help='Dimension of embedding before using for transformer encoder')
parser.add_argument('--embedding_type', type=str, default='independent', choices=['independent', 'shared', 'shared_pos'], help='Type of feature embedding (independent | shared | shared_pos)')
parser.add_argument('--is_training', action='store_false', default=True, help='Set model to training mode (default: True), use flag to disable')

### WSI-guided contrastive learning
parser.add_argument('--mist_data_dir', type=str, default='', help='Path to MIST directory containing WSI (TITAN) embeddings')
parser.add_argument('--use_wsi', action='store_true', default=False, help='Enable contrastive alignment between genomic and WSI representations')
parser.add_argument('--wsi_input_dim', type=int, default=768, help='Dimensionality of TITAN WSI embeddings (default: 768)')
parser.add_argument('--wsi_dropout_p', type=float, default=0.5, help='Probability of dropping WSI per batch during training (modality dropout, default: 0.5)')
parser.add_argument('--infonce_tau', type=float, default=0.07, help='Temperature for InfoNCE contrastive loss (default: 0.07)')
parser.add_argument('--infonce_lambda', type=float, default=1.0, help='Weight for InfoNCE contrastive loss (default: 1.0)')
parser.add_argument('--cohort_mask_path', type=str, default='', help='Path to .npy boolean mask (True=always missing in target cohort) for CPAT augmentation')

### TITAN cross-attention enrichment
# Multi-context cross-attention — genomic tokens attend over K TITAN context vectors
# before entering the transformer encoder. More expressive than a single prepended WSI token.
parser.add_argument('--wsi_cross_attn',   action='store_true', default=False, help='Enrich genomic tokens via cross-attention over K TITAN context vectors')
parser.add_argument('--wsi_mlp_proj',     action='store_true', default=False, help='Use 2-layer MLP (768→768→out) instead of linear for TITAN cross-attention context projection')
parser.add_argument('--wsi_n_context',    type=int,   default=4, help='Number of TITAN context vectors for cross-attention (default: 4)')
parser.add_argument('--wsi_n_tokens',     type=int,   default=1, help='Number of WSI tokens prepended to transformer sequence (default: 1)')
parser.add_argument('--wsi_slide_pool',   type=str,   default='pre', choices=['pre', 'post_attn'], help='Slide aggregation: pre=avg embeddings before projection (default), post_attn=cross-attn per slide then avg enriched tokens')
# Per-slide cross-attention: treat each slide as a separate context token rather than mean-pooling
parser.add_argument('--train_no_genomics', action='store_true', default=False, help='NaN all genomic features during training/val/test (WSI-only training)')

args = parser.parse_args()
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

#specific cancer type folder
dataset_path = os.path.join('dataset_csv',args.cancer_type)
args.results_dir = os.path.join(args.results_dir,args.cancer_type)
args.split_dir = os.path.join('./splits',args.cancer_type,args.which_splits)
args.modality = [m for m in args.modality.split(',') if m]
if args.cancer_type in ('kidney', 'ucec', 'paad', 'brca', 'coad'):
    args.modality = []  # no MRI modalities for kidney/ucec/paad

#experiment name
param_code = ''

if args.model_type == 'max_net_attn':
  param_code += 'OMICS_ATTN'
elif args.model_type in ('wsi_concat', 'wsi_bilinear', 'wsi_coattn', 'wsi_concat_mask', 'wsi_bilinear_mask', 'wsi_coattn_mask', 'wsi_mlp', 'omic_mlp'):
  param_code += 'OMICS_ATTN'
else:
  raise NotImplementedError

param_code += '_%s' % args.bag_loss
if args.bag_loss == 'ranking_nll_surv':
  param_code += '_n%s' % str(args.nll_ratio)
if args.bag_loss == 'nll_surv':
  param_code += '_a%s' % str(args.alpha_surv)

param_code += '_bs%s' % str(args.batch_size)
param_code += '_ed%s' % str(args.embd_dim)
if args.train_type != None:
  param_code += '_%s' % str(args.train_type)
  print(param_code)
#print(param_code) 

if args.model_type == 'max_net_attn':
    param_code += '_encLayers%s' % str(args.enc_layers)
    param_code += '_nHeads%s' % str(args.n_heads)
    if args.embedding_type != 'independent':
        param_code += '_emb%s' % str(args.embedding_type)
param_code += '_mEp%s' % str(args.max_epochs)

# CPAT: load cohort mask if provided
args._cohort_augmenter = None
if args.cohort_mask_path and os.path.exists(args.cohort_mask_path):
    from utils.core_utils import CohortPatternAugmenter
    _cmask = np.load(args.cohort_mask_path)
    args._cohort_augmenter = CohortPatternAugmenter(_cmask, prob=0.5)
    param_code += '_cpat'
    print(f'CPAT enabled: mask={args.cohort_mask_path} ({_cmask.sum()} features masked, prob=0.5)')

if args.apply_miss:
   param_code += '_mRrate%s' % str(args.miss_rate)
   if args.mask_strategy != 'uniform':
       param_code += f'_mask{args.mask_strategy}'
   if args.exact_k_max_frac != 1.0:
       param_code += f'_kfrac{args.exact_k_max_frac}'

if args.opt != 'adam':
  param_code += '_opt%s' % str(args.opt)
  
if args.lr != 2e-4:
  param_code += '_lr%s' % format(args.lr, '.0e')

if args.reg_type != 'None':
  param_code += '_reg%s' % format(args.lambda_reg, '.0e')

if args.gc != 1:
  param_code += '_gc%s' % str(args.gc)
if args.top_k_features > 0:
  param_code += '_topk%d' % args.top_k_features
if args.scheduler != 'none':
  param_code += '_sch%s' % args.scheduler
if args.swa:
  param_code += '_swa'

if args.use_wsi:
  param_code += '_wsiC'
  if args.wsi_dropout_p != 0.5:
    param_code += f'_drop{str(args.wsi_dropout_p).replace("0.", "")}'
  if args.infonce_lambda != 1.0:
    param_code += f'_cl{args.infonce_lambda}'
  if args.infonce_tau != 0.07:
    param_code += f'_tau{args.infonce_tau}'
if getattr(args, 'wsi_cross_attn', False):
  param_code += f'_m3ctx{args.wsi_n_context}'
  if getattr(args, 'wsi_slide_pool', 'pre') == 'post_attn':
    param_code += '_postattn'
if getattr(args, 'wsi_mlp_proj', False):
  param_code += '_mlpproj'

param_code += '_s%s' % str(args.seed)

if args.test != '':
  param_code += f'_{args.test}'


args.exp_code = param_code

print("Experiment Name:", param_code)

#set seed
def seed_torch(seed=7):
    import random
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    # Required by torch.use_deterministic_algorithms for cublas ops on CUDA >= 10.2
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed) # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

seed_torch(args.seed)

# InfoNCE loss for genomic-WSI contrastive alignment
if args.use_wsi:
    from utils.loss_utils import InfoNCELoss
    args._infonce_fn = InfoNCELoss(temperature=args.infonce_tau)
else:
    args._infonce_fn = None

settings = {'data_root_dir':args.data_root_dir,
            'csv_path':os.path.join(dataset_path,f'{args.task}.csv'),
            'split_dir': os.path.join('./splits',args.cancer_type ,args.which_splits),
            'cancer_type':args.cancer_type,
            'mode':args.mode,
            'num_splits': args.k,
            'n_classes':args.n_classes,
            'k_start': args.k_start,
            'k_end': args.k_end,
            'task': args.task,
            'max_epochs': args.max_epochs,
            'results_dir': args.results_dir,
            'lr': args.lr,
            'reg': args.reg,
            'bag_loss': args.bag_loss,
            'seed': args.seed,
            'model_type': args.model_type,
            'model_size_omic': args.model_size_omic,
            'weighted_sample': args.weighted_sample,
            'gc': args.gc,
            'opt': args.opt,
            'radio_modality': args.modality,
            'embedding_type': args.embedding_type,
            'use_wsi': args.use_wsi,
            'train_no_genomics': getattr(args, 'train_no_genomics', False),
            'wsi_cross_attn': getattr(args, 'wsi_cross_attn', False),
            'wsi_n_context': getattr(args, 'wsi_n_context', 4),
            'wsi_n_tokens': getattr(args, 'wsi_n_tokens', 1),
            'mist_data_dir': args.mist_data_dir,
            'nll_ratio': args.nll_ratio,
            'top_k_features': args.top_k_features,
            'scheduler': args.scheduler}
print('\nLoad Dataset')

#print(os.path.join(dataset_path,f'{args.task}.csv'))
dataset = Generic_MIL_Survival_Dataset(csv_path =  os.path.join(dataset_path,f'{args.task}.csv'),
                            data_dir = args.data_root_dir,
                            mode = args.mode,
                            modalities = args.modality,
                            n_bins = args.n_classes,
                            label_col = 'survival_months',
                            k = args.k,
                            split = args.split,
                            split_dir = args.split_dir,
                            shuffle = False,
                            seed = args.seed,
                            print_info = True,
                            ignore = [],
                            bin_extra_prefixes = getattr(args, 'bin_extra_prefixes', None),
                            mist_data_dir = args.mist_data_dir if args.mist_data_dir else None,
                            )
args.bins = dataset.bins
dataset.wsi_slide_pool = getattr(args, 'wsi_slide_pool', 'pre')

#create result dir
if not os.path.isdir(args.results_dir):
    os.makedirs(args.results_dir)

args.results_dir = os.path.join(args.results_dir, args.which_splits,args.task, param_code)
if not os.path.isdir(args.results_dir):
    os.makedirs(args.results_dir)

if ('summary.csv' in os.listdir(args.results_dir)) and (not args.overwrite):
  print("Exp Code <%s> already exists! Exiting script. set overwrite or rename using test" % args.exp_code)
  sys.exit()


with open(args.results_dir + '/experiment_{}.txt'.format(args.exp_code), 'w') as f:
    print(settings, file=f)
f.close()

print("################# Settings ###################")
for key, val in settings.items():
    print("{}:  {}".format(key, val))        

if __name__ == "__main__":

    start = timer()
    results = main(args)
    end = timer()
    print("finished!")
    print("end script")
    print('Script Time: %f seconds' % (end - start))


