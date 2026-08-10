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
import pickle

from timeit import default_timer as timer

# internal imports
from utils.file_utils import save_pkl, load_pkl
from utils.utils import *
from utils.core_utils import eval_model
from datasets.dataset_survival import Generic_MIL_Survival_Dataset

try:
    from sksurv.metrics import (
        integrated_brier_score,
        cumulative_dynamic_auc,
        brier_score as _brier_score,
    )
    _SKSURV_AVAILABLE = True
except ImportError:
    _SKSURV_AVAILABLE = False


def _make_surv_array(event_times, censorships):
    """Structured array required by sksurv (event=True means event occurred)."""
    return np.array(
        [(bool(1 - c), float(t)) for c, t in zip(censorships, event_times)],
        dtype=[('event', bool), ('time', float)]
    )


def _compute_ibs_auc(train_results, eval_results, bins):
    """
    Compute IBS and time-dependent mean-AUC for one split.
    Returns dict with keys: ibs, mean_auc (NaN if sksurv unavailable or error).
    """
    out = {'ibs': float('nan'), 'mean_auc': float('nan')}
    if not _SKSURV_AVAILABLE:
        return out

    sa_train = _make_surv_array(train_results['survival'], train_results['censorship'])
    sa_eval  = _make_surv_array(eval_results['survival'],  eval_results['censorship'])
    risks    = eval_results['risk']
    pred_surv = eval_results.get('pred_survival')

    times = np.array(bins[1:-1], dtype=float)
    t_min = max(sa_train['time'].min(), sa_eval['time'].min())
    t_max = min(sa_train['time'].max(), sa_eval['time'].max())
    valid = (times > t_min) & (times < t_max)
    if valid.sum() < 1 or pred_surv is None or len(pred_surv) == 0:
        return out

    valid_times     = times[valid]
    valid_pred_surv = pred_surv[:, np.where(valid)[0]]

    # IBS and AUC require all eval patient times <= training max (IPCW constraint, Graf 1999)
    train_max = sa_train['time'].max()
    mask = sa_eval['time'] <= train_max
    sa_eval_f = sa_eval[mask]
    vp_f      = valid_pred_surv[mask]
    risks_f   = risks[mask] if hasattr(risks, '__len__') else risks

    try:
        out['ibs'] = float(integrated_brier_score(
            sa_train, sa_eval_f, vp_f, valid_times
        )) if mask.sum() >= 2 else float('nan')
    except Exception as e:
        print(f'  [IBS warning] {e}')

    try:
        _, out['mean_auc'] = cumulative_dynamic_auc(sa_train, sa_eval_f, risks_f, valid_times)
        out['mean_auc'] = float(out['mean_auc'])
    except Exception as e:
        print(f'  [AUC warning] {e}')

    return out


def _expand_slides_as_patients(split):
    """Expand multi-slide patients so each slide becomes its own test entry.

    Genomics/label/survival are duplicated from the original patient.
    Fake subject IDs preserve the original prefix (e.g. C3L-03969__s0).
    Only modifies slides_radio_data, slides_dict, and genomic_features.
    """
    rows, feat_rows, new_slides_dict, new_radio_dict = [], [], {}, {}
    feats = np.array(split.genomic_features, dtype=float)
    for idx, row in split.slides_radio_data.iterrows():
        pid = row['subject_id']
        slide_ids = split.slides_dict.get(pid, np.array(['nan']))
        radio_entry = split.radio_dict.get(pid, {})
        valid = [s for s in slide_ids if s != 'nan']
        if len(valid) <= 1:
            new_slides_dict[pid] = slide_ids
            new_radio_dict[pid] = radio_entry
            rows.append(row)
            feat_rows.append(feats[idx])
        else:
            for k, sid in enumerate(valid):
                new_pid = f"{pid}__s{k}"
                new_row = row.copy()
                new_row['subject_id'] = new_pid
                new_slides_dict[new_pid] = np.array([sid])
                new_radio_dict[new_pid] = radio_entry
                rows.append(new_row)
                feat_rows.append(feats[idx])
    split.slides_radio_data = pd.DataFrame(rows).reset_index(drop=True)
    split.slides_dict = new_slides_dict
    split.radio_dict = new_radio_dict
    split.genomic_features = np.array(feat_rows)
    split.slide_cls_ids = [
        np.where(split.slides_radio_data['label'] == i)[0]
        for i in range(split.num_classes)
    ]
    return split


def main(args):
    # create results directory if necessary
    if not os.path.isdir(args.results_dir):
        os.makedirs(args.results_dir)

    val_cindex, train_cindex, test_cindex = [], [], []
    val_ibs,    test_ibs                  = [], []
    val_auc,    test_auc                  = [], []
    folds = np.arange(args.k)
    print(folds)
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
        val_df, val_c, train_df, train_c = eval_model(datasets, i, args)
        val_cindex.append(val_c)
        train_cindex.append(train_c)
        m = _compute_ibs_auc(train_df, val_df, args.bins)
        val_ibs.append(m['ibs']); val_auc.append(m['mean_auc'])

      elif args.split_mode == 'train_val_test':
        train_dataset, val_dataset, test_dataset = dataset.return_train_val_test_splits(from_id=False,
          csv_path='{}/splits_{}.csv'.format(args.split_dir, i))
        print('training: {}, validation: {}, test: {}'.format(len(train_dataset), len(val_dataset),len(test_dataset)))
        args.omic_input_dim = train_dataset.genomic_features.shape[1]
        print("Genomic Dimension", args.omic_input_dim)

        # Eval-time imputation: fill missing features in test set using fold-specific imputer
        if getattr(args, 'eval_impute', False):
            imputer_path = os.path.join(args.model_path, f'imputer_fold{i}.pkl')
            if os.path.exists(imputer_path):
                with open(imputer_path, 'rb') as fp:
                    _imputer = pickle.load(fp)
                _test_feats = np.array(test_dataset.genomic_features, dtype=float)
                _test_feats = _imputer.transform(_test_feats)
                test_dataset.genomic_features = _test_feats
                print(f'  Eval imputation applied (fold {i}): {imputer_path}')
            else:
                print(f'  Warning: imputer not found at {imputer_path}, skipping eval imputation')

        # Eval-time panel simulation: NaN out features absent from a target deployment panel.
        # panel_mask.npy = bool (d,), True = feature present in deployment panel.
        # This isolates panel-transfer error from cohort-shift error (e.g. CPTAC + US panel).
        if getattr(args, 'eval_no_genomics', False):
            _test_feats = np.array(test_dataset.genomic_features, dtype=float)
            _test_feats[:] = np.nan
            test_dataset.genomic_features = _test_feats
            print('  eval_no_genomics: all genomic features set to NaN (WSI-only inference)')

        _eval_panel_path = getattr(args, 'eval_panel_mask', '')
        if _eval_panel_path:
            _panel = np.load(_eval_panel_path).astype(bool)
            _test_feats = np.array(test_dataset.genomic_features, dtype=float)
            _test_feats[:, ~_panel] = np.nan
            test_dataset.genomic_features = _test_feats
            print(f'  Panel simulation: {_panel.sum()}/{len(_panel)} features visible (fold {i})')

        if getattr(args, 'slide_as_patient', False):
            n_before = len(test_dataset)
            test_dataset = _expand_slides_as_patients(test_dataset)
            print(f'  slide_as_patient: {n_before} patients → {len(test_dataset)} slide entries')

        datasets = (train_dataset, val_dataset, test_dataset)

        val_df, val_c, test_df, test_c, train_df, train_c = eval_model(datasets, i, args)
        val_cindex.append(val_c)
        test_cindex.append(test_c)
        train_cindex.append(train_c)
        vm = _compute_ibs_auc(train_df, val_df,  args.bins)
        tm = _compute_ibs_auc(train_df, test_df, args.bins)
        val_ibs.append(vm['ibs']);  val_auc.append(vm['mean_auc'])
        test_ibs.append(tm['ibs']); test_auc.append(tm['mean_auc'])

      else:
        raise NotImplementedError

      #write results to pkl
      save_pkl(os.path.join(args.results_dir, 'split_train_{}_results.pkl'.format(i)), train_df)
      save_pkl(os.path.join(args.results_dir, 'split_train_val_{}_results.pkl'.format(i)), val_df)
      if args.split_mode == 'train_val_test':
        save_pkl(os.path.join(args.results_dir, 'split_train_test_{}_results.pkl'.format(i)), test_df)
      end = timer()
      print('Fold %d Time: %f seconds' % (i, end - start))

    print(f'\nAverage train  c_index : {np.mean(train_cindex):.4f}')
    print(f'Average val    c_index : {np.mean(val_cindex):.4f}  IBS : {np.nanmean(val_ibs):.4f}  AUC : {np.nanmean(val_auc):.4f}')

    if args.split_mode == 'train_val_test':
      print(f'Average test   c_index : {np.mean(test_cindex):.4f}  IBS : {np.nanmean(test_ibs):.4f}  AUC : {np.nanmean(test_auc):.4f}')

    if len(folds) != args.k: save_name = 'summary_partial_{}_{}.csv'.format(start, end)
    else: save_name = 'summary.csv'

    if args.split_mode == 'train_val':
      results_df = pd.DataFrame({'folds': folds, 'val_cindex': val_cindex, 'val_ibs': val_ibs,
                                  'val_auc': val_auc, 'train_cindex': train_cindex})
    elif args.split_mode == 'train_val_test':
      results_df = pd.DataFrame({'folds': folds,
                                  'val_cindex':  val_cindex,  'val_ibs':  val_ibs,  'val_auc':  val_auc,
                                  'test_cindex': test_cindex, 'test_ibs': test_ibs, 'test_auc': test_auc,
                                  'train_cindex': train_cindex})
    results_df.to_csv(os.path.join(args.results_dir, 'summary.csv'))

# Training settings
parser = argparse.ArgumentParser(description='Configurations for SHIFT MODEL Evaluation')
parser.add_argument('--which_splits', type=str, default='5foldcv4CombinedIntUS', help='Path to splits directory.')
parser.add_argument('--model_path', type=str, default=None, help='Path to model.')
parser.add_argument('--split_mode', type=str, default = 'train_val_test',help='train_val/train_val_test')
parser.add_argument('--batch_size', type=int, default = 1, help='Batch Size')
parser.add_argument('--overwrite', action='store_true', default=False, help='Current experiment results already exists. Overwrite?')
parser.add_argument('--results_dir', default='./results_eval', help='results directory (default: ./results)')
parser.add_argument('--split',type = str, default = None)
parser.add_argument('--alpha_surv', type=float, default=0.6, help='How much to weigh uncensored patients')
parser.add_argument('--train_type', type=str, default = None,help='types of training')


parser.add_argument('--model_size_omic', type=str, default='small', help='Size of SNN Model.')

### ATTENTION SNN

parser.add_argument('--enc_layers', type=int, default=2, help='the number of sub-encoder-layers in the encoder')
parser.add_argument('--n_heads', type=int, default=4, help='the number of heads in the multiheadattention models')
parser.add_argument('--miss_rate', type=int, default=0, help='the number of sub-encoder-layers in the encoder')
parser.add_argument('--apply_miss', action='store_true', default=False, help='Use genes with median absolute deviation.')
parser.add_argument('--embd_dim', type=int, default=128, help='the number of heads in the multiheadattention models')
parser.add_argument('--embedding_type', type=str, default='independent', choices=['independent', 'shared', 'shared_pos'], help='Type of feature embedding')
parser.add_argument('--use_wsi', action='store_true', default=False, help='Enable WSI token + reconstruction head (loaded from experiment args if saved)')
parser.add_argument('--mist_data_dir', type=str, default='', help='Path to MIST WSI embeddings directory (overrides experiment args)')
# Training-only args accepted here so eval can be called with the same SHARED flags
parser.add_argument('--model_type',          type=str,   default='max_net_attn')
parser.add_argument('--cancer_type',         type=str,   default='lung')
parser.add_argument('--task',                type=str,   default='')
parser.add_argument('--k',                   type=int,   default=5)
parser.add_argument('--bag_loss',            type=str,   default='nll_surv')
parser.add_argument('--n_classes',           type=int,   default=4)
parser.add_argument('--mask_strategy',       type=str,   default='exact_k')
parser.add_argument('--select_on_surv_loss', action='store_true', default=False)
parser.add_argument('--is_training', action='store_true', default=False, help='Checking for training or else')
parser.add_argument('--top_k_features', type=int, default=0, help='Load top-k feature mask from model_path/feature_mask.npy (0 = use all)')
parser.add_argument('--eval_impute', action='store_true', default=False,
                    help='Apply fold-specific imputer (saved during training) to fill missing features at eval time (e.g. LUSC US BL-1 cohort)')
parser.add_argument('--eval_panel_mask', type=str, default='',
                    help='Path to .npy bool mask (d,): True = feature present. NaNs out all other features at eval time to simulate a deployment panel.')
# must match flags used during training
parser.add_argument('--wsi_cross_attn',   action='store_true', default=False, help='Cross-attention enrichment of genomic tokens')
parser.add_argument('--wsi_n_context',    type=int,   default=4,   help='Number of TITAN context vectors')
parser.add_argument('--wsi_n_tokens',     type=int,   default=1,   help='Number of WSI tokens prepended to transformer sequence (default: 1)')
parser.add_argument('--wsi_slide_pool',   type=str,   default='pre', choices=['pre', 'post_attn'], help='Slide aggregation: pre=avg before projection (default), post_attn=cross-attn per slide then avg')
parser.add_argument('--wsi_mlp_proj',     action='store_true', default=False, help='Use 2-layer MLP instead of linear for TITAN cross-attention context projection')
parser.add_argument('--eval_no_wsi',      action='store_true', default=False, help='Zero out WSI features at inference (simulate no-slide deployment scenario)')
parser.add_argument('--eval_no_genomics', action='store_true', default=False, help='NaN all genomic features at inference (WSI-only evaluation)')
parser.add_argument('--slide_as_patient', action='store_true', default=False, help='Expand multi-slide patients into one entry per slide at test time')



args = parser.parse_args()

file_name = f'experiment_{os.path.basename(args.model_path)}.txt'
# Extract the part before the '.txt'
exp_name = os.path.splitext(file_name)[0]

with open( os.path.join(args.model_path,f'experiment_{os.path.basename(args.model_path)}.txt'),'rb') as f:
    experiment_args_dict = eval(f.read())

args.data_root_dir = experiment_args_dict['data_root_dir']
args.csv_path = experiment_args_dict['csv_path']
args.cancer_type = experiment_args_dict['cancer_type']
args.seed = experiment_args_dict['seed']
args.n_classes = experiment_args_dict['n_classes']
args.bag_loss = experiment_args_dict['bag_loss']
#import time; time.sleep(10)
args.mode = experiment_args_dict['mode']
args.k = experiment_args_dict['num_splits']
args.task = experiment_args_dict['task']
args.model_type = experiment_args_dict['model_type']
args.embedding_type = experiment_args_dict.get('embedding_type', args.embedding_type)
args.nll_ratio      = experiment_args_dict.get('nll_ratio',      0.5)
args.use_wsi         = experiment_args_dict.get('use_wsi',          args.use_wsi)
args.wsi_input_dim   = experiment_args_dict.get('wsi_input_dim',   768)
args.wsi_cross_attn  = experiment_args_dict.get('wsi_cross_attn',  getattr(args, 'wsi_cross_attn', False))
args.wsi_n_context   = experiment_args_dict.get('wsi_n_context',   getattr(args, 'wsi_n_context',  4))
args.wsi_n_tokens    = experiment_args_dict.get('wsi_n_tokens',    getattr(args, 'wsi_n_tokens',   1))
args.wsi_slide_pool  = experiment_args_dict.get('wsi_slide_pool',  getattr(args, 'wsi_slide_pool', 'pre'))
args.wsi_mlp_proj    = experiment_args_dict.get('wsi_mlp_proj',    getattr(args, 'wsi_mlp_proj',   False))
# mist_data_dir: CLI arg takes priority, otherwise fall back to what was saved during training
# (older experiment_args files predate the mist_data_dir rename and only have 'zio_data_dir')
if not args.mist_data_dir:
    args.mist_data_dir = experiment_args_dict.get('mist_data_dir', experiment_args_dict.get('zio_data_dir', ''))
# --eval_no_wsi: zero out all WSI features regardless of what's on disk
if getattr(args, 'eval_no_wsi', False):
    args.mist_data_dir = ''
# Load feature mask if top_k was used during training
_fm_path = os.path.join(args.model_path, 'feature_mask.npy')
args._feature_mask = np.load(_fm_path) if os.path.exists(_fm_path) else None
if args._feature_mask is not None:
    print(f'Loaded feature mask: {args._feature_mask.sum()} features selected')
args.split_dir = os.path.join('./splits',args.cancer_type,args.which_splits)
args.modality = experiment_args_dict['radio_modality']
args.results_dir = os.path.join(args.results_dir,args.cancer_type)

#create result dir
if not os.path.isdir(args.results_dir):
    os.makedirs(args.results_dir)
if args.apply_miss:
   exp_name = f"{exp_name}_test_m_{args.miss_rate}"
      
args.results_dir = os.path.join(args.results_dir, args.which_splits,args.task, exp_name)
   
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

def seed_torch(seed=7):
    import random
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

seed_torch(args.seed)

print('\nLoad Dataset')
dataset = Generic_MIL_Survival_Dataset(csv_path =  args.csv_path,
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
                            mist_data_dir = args.mist_data_dir if args.mist_data_dir else None,
                            )
args.bins = dataset.bins
dataset.wsi_slide_pool = getattr(args, 'wsi_slide_pool', 'pre')

if not os.path.isdir(args.results_dir):
    os.makedirs(args.results_dir)

print("---------------------------------------------------------------------")
print("result_dir",args.results_dir)
if ('summary.csv' in os.listdir(args.results_dir)) and (not args.overwrite):
  print("Exp Code <%s> already exists! Exiting script." % args.exp_name)
  sys.exit()
  
if __name__ == "__main__":
    start = timer()
    results = main(args)
    end = timer()
    print("finished!")
    print("end script")
    print('Script Time: %f seconds' % (end - start))


