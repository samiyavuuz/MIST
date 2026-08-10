import numpy as np
import torch
import torch.nn.functional as F
import pickle
import os
import glob
from collections import OrderedDict
import pandas as pd
import time
import matplotlib.pyplot as plt
from torch.optim.swa_utils import AveragedModel

#from datasets.dataset_generic import save_splits
from sklearn.metrics import roc_auc_score


class CohortPatternAugmenter:
    """Cohort-Pattern Aware Training (CPAT): with probability `prob`, apply the
    exact missingness pattern of a target test cohort (e.g. US) to the batch.
    This explicitly trains the model on the real test-time feature availability.

    cohort_mask: boolean array of shape (n_features,), True = always missing in
                 the target cohort (these positions are set to NaN).
    prob:        probability of applying the cohort mask instead of passing through.
                 Default 0.5 → half of batches see the cohort pattern.
    """

    def __init__(self, cohort_mask: np.ndarray, prob: float = 0.5):
        # Accept boolean mask (n_features,) OR integer index array
        self.cohort_mask = cohort_mask
        self.prob        = prob

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if np.random.random() > self.prob:
            return x                                  # skip — normal batch
        device = x.device
        x_np = x.detach().cpu().numpy().copy()
        mask = self.cohort_mask
        if mask.dtype.kind in ('i', 'u'):             # integer indices → fancy index
            x_np[:, mask] = np.nan
        else:                                         # boolean mask
            x_np[:, mask.astype(bool)] = np.nan
        return torch.tensor(x_np, dtype=torch.float32, device=device)


from models.model_genomic_attn import SNN_Attn
from utils.utils import *
from utils.loss_utils import *


from argparse import Namespace

from lifelines.utils import concordance_index
from sksurv.metrics import concordance_index_censored, integrated_brier_score,cumulative_dynamic_auc
from sksurv.util import Surv



def _to_numpy_list(values):
    """Convert list of values to numpy-compatible list."""
    result = []
    for v in values:
        if hasattr(v, 'detach'):
            result.append(float(v.detach().cpu().numpy()))
        elif hasattr(v, 'item'):
            result.append(v.item())
        else:
            result.append(float(v))
    return result


def save_training_visualizations(results_dir, fold, train_history, val_history, test_history=None):
    """
    Save training visualizations to disk after training completes.

    Args:
        results_dir: Directory to save visualizations
        fold: Current fold number
        train_history: Dict with 'loss', 'c_index' lists
        val_history: Dict with 'loss', 'c_index' lists
        test_history: Optional dict with 'c_index' list
    """
    viz_dir = os.path.join(results_dir, str(fold), 'visualizations')
    os.makedirs(viz_dir, exist_ok=True)

    # Convert all values to plain Python floats
    train_loss = _to_numpy_list(train_history['loss'])
    train_cindex = _to_numpy_list(train_history['c_index'])
    val_loss = _to_numpy_list(val_history['loss'])
    val_cindex = _to_numpy_list(val_history['c_index'])
    test_cindex = _to_numpy_list(test_history['c_index']) if test_history else None

    epochs = range(1, len(train_loss) + 1)

    # Plot 1: Loss curves
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, train_loss, 'b-', label='Train Loss', linewidth=2)
    ax.plot(epochs, val_loss, 'r-', label='Val Loss', linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title(f'Training and Validation Loss - Fold {fold}', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, 'loss_curves.png'), dpi=150)
    plt.close()

    # Plot 2: C-index curves
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, train_cindex, 'b-', label='Train C-index', linewidth=2)
    ax.plot(epochs, val_cindex, 'r-', label='Val C-index', linewidth=2)
    if test_cindex:
        ax.plot(epochs, test_cindex, 'g-', label='Test C-index', linewidth=2)
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Random (0.5)')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('C-index', fontsize=12)
    ax.set_title(f'C-index Over Training - Fold {fold}', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0.3, 1.0])
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, 'cindex_curves.png'), dpi=150)
    plt.close()

    # Plot 3: Combined metrics
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs, train_loss, 'b-', label='Train')
    axes[0].plot(epochs, val_loss, 'r-', label='Val')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, train_cindex, 'b-', label='Train')
    axes[1].plot(epochs, val_cindex, 'r-', label='Val')
    if test_cindex:
        axes[1].plot(epochs, test_cindex, 'g-', label='Test')
    axes[1].axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('C-index')
    axes[1].set_title('C-index')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, 'training_summary.png'), dpi=150)
    plt.close()

    print(f"\n  Visualizations saved to: {viz_dir}/")

    return viz_dir


def save_risk_distribution(results_dir, fold, risk_scores, event_times, censorships, split_name='val'):
    """
    Save risk score distribution visualization.

    Args:
        results_dir: Directory to save
        fold: Fold number
        risk_scores: Array of predicted risk scores
        event_times: Array of survival times
        censorships: Array of censorship indicators (1=censored)
        split_name: 'train', 'val', or 'test'
    """
    viz_dir = os.path.join(results_dir, str(fold), 'visualizations')
    os.makedirs(viz_dir, exist_ok=True)

    # Ensure numpy arrays (handle tensors)
    if hasattr(risk_scores, 'detach'):
        risk_scores = risk_scores.detach().cpu().numpy()
    if hasattr(event_times, 'detach'):
        event_times = event_times.detach().cpu().numpy()
    if hasattr(censorships, 'detach'):
        censorships = censorships.detach().cpu().numpy()

    risk_scores = np.asarray(risk_scores).flatten()
    event_times = np.asarray(event_times).flatten()
    censorships = np.asarray(censorships).flatten()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Risk score distribution by event
    events = (1 - censorships).astype(bool)

    axes[0].hist(risk_scores[events], bins=30, alpha=0.6, label='Events', color='red', density=True)
    axes[0].hist(risk_scores[~events], bins=30, alpha=0.6, label='Censored', color='blue', density=True)
    axes[0].set_xlabel('Risk Score', fontsize=12)
    axes[0].set_ylabel('Density', fontsize=12)
    axes[0].set_title(f'Risk Score Distribution ({split_name})', fontsize=14)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)

    # Plot 2: Risk vs Survival Time
    scatter = axes[1].scatter(risk_scores, event_times, c=censorships,
                               cmap='coolwarm', alpha=0.6, s=30)
    axes[1].set_xlabel('Risk Score', fontsize=12)
    axes[1].set_ylabel('Survival Time (months)', fontsize=12)
    axes[1].set_title(f'Risk vs Survival ({split_name})', fontsize=14)
    cbar = plt.colorbar(scatter, ax=axes[1])
    cbar.set_label('Censored')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, f'risk_distribution_{split_name}.png'), dpi=150)
    plt.close()

    return os.path.join(viz_dir, f'risk_distribution_{split_name}.png')

try:
    from sksurv.metrics import integrated_brier_score as _ibs_fn, cumulative_dynamic_auc as _auc_fn
    _SKSURV_OK = True
except ImportError:
    _SKSURV_OK = False

def _surv_metrics(train_res, eval_res, bins):
    """Compute IBS and mean time-dependent AUC. Returns (ibs, mean_auc) floats."""
    nan = float('nan')
    if not _SKSURV_OK:
        return nan, nan
    def _sa(times, censors):
        return np.array([(bool(1-c), float(t)) for c, t in zip(censors, times)],
                        dtype=[('event', bool), ('time', float)])
    sa_train = _sa(train_res['survival'], train_res['censorship'])
    sa_eval  = _sa(eval_res['survival'],  eval_res['censorship'])
    pred_surv = eval_res.get('pred_survival')
    risks     = eval_res['risk']
    times = np.array(bins[1:-1], dtype=float)
    t_min = max(sa_train['time'].min(), sa_eval['time'].min())
    t_max = min(sa_train['time'].max(), sa_eval['time'].max())
    valid = (times > t_min) & (times < t_max)
    if valid.sum() < 1 or pred_surv is None or len(pred_surv) == 0:
        return nan, nan
    vt = times[valid]
    vp = pred_surv[:, np.where(valid)[0]]
    # IBS and AUC require all eval patient times <= training max (IPCW constraint, Graf 1999)
    train_max = sa_train['time'].max()
    mask = sa_eval['time'] <= train_max
    sa_eval_f = sa_eval[mask]
    vp_f      = vp[mask]
    risks_f   = risks[mask] if hasattr(risks, '__len__') else risks
    try:
        ibs = float(_ibs_fn(sa_train, sa_eval_f, vp_f, vt)) if mask.sum() >= 2 else nan
    except Exception:
        ibs = nan
    try:
        _, mean_auc = _auc_fn(sa_train, sa_eval_f, risks_f, vt)
        mean_auc = float(mean_auc)
    except Exception:
        mean_auc = nan
    return ibs, mean_auc

def train(datasets: tuple, cur: int, args: Namespace, eval_mode: bool = False):
    """
        train for a single fold
        eval_mode: evaluation if true
    """
    print('\nTraining Fold {}!'.format(cur))
    writer_dir = os.path.join(args.results_dir, str(cur))
    if not os.path.isdir(writer_dir):
        os.mkdir(writer_dir)

    if args.log_data:
        from tensorboardX import SummaryWriter
        writer = SummaryWriter(writer_dir, flush_secs=15)

    else:
        writer = None


    print('\nInit train/val/test splits...', end=' ')
    if args.split_mode == 'train_val_test':
        train_split, val_split, test_split = datasets
    elif args.split_mode == 'train_val':
        train_split, val_split = datasets

    #save_splits(datasets, ['train', 'val'], os.path.join(args.results_dir, 'splits_{}.csv'.format(cur)))
    print('Done!')
    print("Training on {} samples".format(len(train_split)))
    print("Validating on {} samples".format(len(val_split)))
    if args.split_mode == 'train_val_test':
        print("Testing on {} samples".format(len(test_split)))

    print('\nInit loss function...', end=' ')
    if args.bag_loss == 'ce_surv':
        loss_fn = CrossEntropySurvLoss(alpha=args.alpha_surv)
    elif args.bag_loss == 'nll_surv':
        loss_fn = NLLSurvLoss(alpha=args.alpha_surv)
    elif args.bag_loss == 'nll_surv_alt':
        loss_fn = NLLSurvLossAlt(alpha=args.alpha_surv)
    elif args.bag_loss == 'nll_surv_binw':
        loss_fn = NLLSurvLossBinWeighted(alpha=args.alpha_surv)
    elif args.bag_loss == 'cox_surv':
        loss_fn = CoxSurvLoss()
    elif args.bag_loss == 'ranking_surv':
        loss_fn = RankingSurvLoss()
    elif args.bag_loss == 'ranking_nll_surv':
        loss_fn = RankingNLLSurvLoss(alpha=args.alpha_surv, nll_ratio = args.nll_ratio)
    elif args.bag_loss == 'nll_cox_surv':
        loss_fn = CoxNLLSurvLoss(alpha=args.alpha_surv)
    else:
        raise NotImplementedError


    if args.reg_type == 'all':
        reg_fn = l1_reg_all
    elif args.reg_type == 'omic_mm':
        reg_fn = l1_reg_modules
    else:
        reg_fn = None

    print('Done!')

    print('\nInit Model...', end=' ')
    model_dict = { 'n_classes': args.n_classes}

    if args.model_type =='max_net_attn':
        model_dict = {'input_dim': args.omic_input_dim, 'model_size_omic': args.model_size_omic,'bag_loss': args.bag_loss,'enc_layers': args.enc_layers,'n_heads': args.n_heads,'miss_rate':args.miss_rate,'apply_miss':args.apply_miss,'embd_dim': args.embd_dim,'embedding_type': args.embedding_type,'mask_strategy': getattr(args, 'mask_strategy', 'uniform'), 'exact_k_max_frac': getattr(args, 'exact_k_max_frac', 1.0), 'n_classes': args.n_classes, 'dropout': getattr(args, 'dropout', 0.25), 'use_wsi': getattr(args, 'use_wsi', False), 'wsi_input_dim': getattr(args, 'wsi_input_dim', 768), 'wsi_n_tokens': getattr(args, 'wsi_n_tokens', 1), 'wsi_cross_attn': getattr(args, 'wsi_cross_attn', False), 'wsi_n_context': getattr(args, 'wsi_n_context', 4), 'wsi_slide_pool': getattr(args, 'wsi_slide_pool', 'pre'), 'wsi_mlp_proj': getattr(args, 'wsi_mlp_proj', False)}

        model = SNN_Attn(**model_dict)

    elif args.model_type in ('wsi_concat', 'wsi_bilinear', 'wsi_coattn', 'wsi_concat_mask', 'wsi_bilinear_mask', 'wsi_coattn_mask', 'wsi_mlp', 'omic_mlp'):
        from models.model_wsi_fusion import ConcatFusionSurv, BilinearFusionSurv, CoAttnFusionSurv, MaskAwareConcatFusionSurv, MaskAwareBilinearFusionSurv, MaskAwareCoAttnFusionSurv, WSIOnlySurv, GenomicOnlySurv
        model_dict = {'input_dim': args.omic_input_dim, 'model_size_omic': args.model_size_omic, 'bag_loss': args.bag_loss, 'enc_layers': args.enc_layers, 'n_heads': args.n_heads, 'miss_rate': args.miss_rate, 'apply_miss': args.apply_miss, 'embd_dim': args.embd_dim, 'embedding_type': args.embedding_type, 'mask_strategy': getattr(args, 'mask_strategy', 'uniform'), 'exact_k_max_frac': getattr(args, 'exact_k_max_frac', 1.0), 'n_classes': args.n_classes, 'dropout': getattr(args, 'dropout', 0.25)}
        cls_map = {'wsi_concat': ConcatFusionSurv, 'wsi_bilinear': BilinearFusionSurv, 'wsi_coattn': CoAttnFusionSurv, 'wsi_concat_mask': MaskAwareConcatFusionSurv, 'wsi_bilinear_mask': MaskAwareBilinearFusionSurv, 'wsi_coattn_mask': MaskAwareCoAttnFusionSurv, 'wsi_mlp': WSIOnlySurv, 'omic_mlp': GenomicOnlySurv}
        model = cls_map[args.model_type](model_dict=model_dict, wsi_input_dim=getattr(args, 'wsi_input_dim', 768))

    else:
        raise NotImplementedError

    model.relocate()
    #model2.relocate()
    print('Done!')
    print_network(model)

    # Top-k feature selection: univariate concordance per feature on training data
    _feature_mask = None
    top_k = getattr(args, 'top_k_features', 0)
    if top_k > 0:
        print(f'\nTop-k feature selection (k={top_k})...', end=' ')
        X_all = np.array(train_split.genomic_features, dtype=float)
        t_all = train_split.slides_radio_data['survival_months'].values.astype(float)
        e_all = (1 - train_split.slides_radio_data['censorship'].values).astype(bool)
        scores = []
        for j in range(X_all.shape[1]):
            col = X_all[:, j]
            valid = ~np.isnan(col)
            if valid.sum() < 10:
                scores.append(0.0); continue
            try:
                c = concordance_index_censored(e_all[valid], t_all[valid], col[valid])[0]
                scores.append(abs(c - 0.5))
            except Exception:
                scores.append(0.0)
        top_k_idx = np.argsort(scores)[::-1][:top_k]
        _feature_mask = np.zeros(X_all.shape[1], dtype=bool)
        _feature_mask[top_k_idx] = True
        np.save(os.path.join(args.results_dir, 'feature_mask.npy'), _feature_mask)
        print(f'Done! ({_feature_mask.sum()} features selected)')
    args._feature_mask = _feature_mask

    print('\nInit Loaders...', end=' ')
    train_loader = get_split_loader(train_split, training=True, weighted = args.weighted_sample, batch_size=args.batch_size, radio_modality = args.modality, seed=args.seed)
    val_loader = get_split_loader(val_split, batch_size=args.batch_size, radio_modality = args.modality, seed=args.seed)
    if args.split_mode == 'train_val_test':
        test_loader = get_split_loader(test_split, batch_size=args.batch_size, radio_modality = args.modality, seed=args.seed)
    print('Done!')

    if eval_mode:
        ckpt = torch.load(os.path.join(args.results_dir, "s_{}_minloss_checkpoint.pt".format(cur)))
        model.load_state_dict(ckpt, strict=False)
        model.eval()

        results = {}
        results_val_dict, val_c_index = summary_survival(model,train_loader, args.n_classes, args.mode, args.bins,isTraining = args.is_training)

        if args.split_mode == 'train_val_test':
            results_val_dict, val_c_index = summary_survival(model,val_loader, args.n_classes, args.mode, args.bins,isTraining = args.is_training)
            results_test_dict, test_c_index = summary_survival(model,test_loader, args.n_classes, args.mode, args.bins,isTraining = args.is_training)
            print('Val c-Index: {:.4f}'.format(val_c_index))
            print('Test c-Index: {:.4f}'.format(test_c_index))
            return results_val_dict, val_c_index, results_test_dict, test_c_index

        elif args.split_mode == 'train_val':
            results_val_dict, val_c_index = summary_survival(model,val_loader, args.n_classes, args.mode, args.bins,isTraining = args.is_training)
            print('Val c-Index: {:.4f}'.format(val_c_index))
            return results_val_dict, val_c_index

    else:
        print('\nInit optimizer ...', end=' ')
        optimizer = get_optim(model, args)
        print('Done!')

        # ── SWA setup ─────────────────────────────────────────────────────────
        _use_swa = getattr(args, 'swa', False)
        if _use_swa:
            swa_model = AveragedModel(model)
            _swa_start = max(20, int(0.6 * args.max_epochs))  # start averaging at 60% of max epochs
            print(f'\nSWA enabled: averaging from epoch {_swa_start}')

        print('\nInit Scheduler ...', end=' ')
        _sched_type = getattr(args, 'scheduler', 'none')
        if _sched_type == 'cosine':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.max_epochs, eta_min=1e-6)
        elif _sched_type == 'plateau':
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5, min_lr=1e-6)
        else:
            scheduler = None
        print('Done!')
        print('\nSetup EarlyStopping...', end=' ')
        if args.early_stopping:
            early_stopping = EarlyStopping(warmup=0, patience=15, stop_epoch=20, verbose = True)
            #early_stopping = EarlyStopping(warmup=0, patience=10, stop_epoch=2, verbose = True)

        else:
            early_stopping = None
        print('Done!')

        # Initialize training history for visualizations
        train_history = {'loss': [], 'c_index': []}
        val_history = {'loss': [], 'c_index': []}
        test_history = {'c_index': []} if args.split_mode == 'train_val_test' else None
        best_val_cindex = 0.0
        epoch_times = []

        stop = False
        for epoch in range(args.max_epochs):
            epoch_start_time = time.time()

            train_loss, train_cindex, train_risks, train_times, train_censor = train_loop_survival(
                epoch, model, train_loader, optimizer, args.n_classes, args.mode, writer,
                loss_fn, reg_fn, args.lambda_reg, args.gc, args.bins,
                cohort_augmenter=getattr(args, '_cohort_augmenter', None),
                wsi_dropout_p=getattr(args, 'wsi_dropout_p', 0.0),
                infonce_fn=getattr(args, '_infonce_fn', None),
                infonce_lambda=getattr(args, 'infonce_lambda', 1.0),
                model_type=args.model_type)

            # Track training history
            train_history['loss'].append(train_loss)
            train_history['c_index'].append(train_cindex)

            if not stop:
                stop_result = validate_survival(cur, epoch, model, val_loader, scheduler, args.n_classes, args.mode,
                    early_stopping, writer, loss_fn, reg_fn, args.lambda_reg, args.results_dir, args.bins, testFlag=False,
                    select_on_surv_loss=getattr(args, 'select_on_surv_loss', False))

                # Unpack validation results
                stop, val_loss, val_cindex, val_risks, val_times, val_censor = stop_result

                # Step LR scheduler
                if scheduler is not None:
                    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                        scheduler.step(val_loss)
                    else:
                        scheduler.step()

                # Track validation history
                val_history['loss'].append(val_loss)
                val_history['c_index'].append(val_cindex)

                # Track best validation c-index
                if val_cindex > best_val_cindex:
                    best_val_cindex = val_cindex
                    if writer:
                        writer.add_scalar('val/best_c_index', best_val_cindex, epoch)

                # Test set evaluation
                if args.split_mode == 'train_val_test':
                    test_result = validate_survival(cur, epoch, model, test_loader, scheduler, args.n_classes, args.mode,
                        early_stopping, writer, loss_fn, reg_fn, args.lambda_reg, args.results_dir, args.bins, testFlag=True)
                    _, _, test_cindex_epoch, test_risks, test_times, test_censor = test_result
                    test_history['c_index'].append(test_cindex_epoch)

                # Track epoch time
                epoch_time = time.time() - epoch_start_time
                epoch_times.append(epoch_time)
                if writer:
                    writer.add_scalar('time/epoch_seconds', epoch_time, epoch)

                # SWA: accumulate model weights after warmup
                if _use_swa and epoch >= _swa_start:
                    swa_model.update_parameters(model)

                if stop:
                    print(f"Early stopping triggered at epoch {epoch}")
                    break
            else:
                break

        # ── SWA: update BN stats and save averaged model ──────────────────────
        if _use_swa and swa_model.n_averaged > 0:
            print(f'\nSWA: averaging {swa_model.n_averaged.item()} snapshots, updating BN...')
            torch.optim.swa_utils.update_bn(train_loader, swa_model)
            swa_path = os.path.join(args.results_dir, f's_{cur}_swa_checkpoint.pt')
            torch.save(swa_model.module.state_dict(), swa_path)
            print(f'SWA model saved: {swa_path}')

        print(f"EPOCH: {epoch}")
        print(f"Average epoch time: {np.mean(epoch_times):.2f}s")

        # Save training visualizations
        try:
            save_training_visualizations(args.results_dir, cur, train_history, val_history, test_history)

            # Save final risk distributions
            if len(val_risks) > 0:
                save_risk_distribution(args.results_dir, cur, val_risks, val_times, val_censor, 'val')
            if args.split_mode == 'train_val_test' and len(test_risks) > 0:
                save_risk_distribution(args.results_dir, cur, test_risks, test_times, test_censor, 'test')
        except Exception as e:
            print(f"Warning: Could not save visualizations: {e}")
        # ── Save final-epoch checkpoint and report its val performance ────────
        torch.save(model.state_dict(), os.path.join(args.results_dir, "s_{}_checkpoint.pt".format(cur)))
        model.load_state_dict(torch.load(os.path.join(args.results_dir, "s_{}_checkpoint.pt".format(cur))))
        final_results_val_dict, final_val_cindex = summary_survival(model, val_loader, args.n_classes, args.mode, args.bins, isTraining=args.is_training, loss_fn=loss_fn)
        print('Final-epoch Val c-Index: {:.4f}'.format(final_val_cindex))

        # ── Load the checkpoint used for reporting ────────────────────────────
        swa_ckpt = os.path.join(args.results_dir, f's_{cur}_swa_checkpoint.pt')
        if _use_swa and os.path.exists(swa_ckpt):
            model.load_state_dict(torch.load(swa_ckpt))
            ckpt_label = 'SWA'
        elif args.early_stopping:
            model.load_state_dict(torch.load(os.path.join(args.results_dir, "s_{}_minloss_checkpoint.pt".format(cur))))
            ckpt_label = 'BestVal'
        else:
            ckpt_label = 'FinalEpoch'

        # ── All metrics computed from the same reporting checkpoint ──────────
        results_train_dict, _ = summary_survival(model, train_loader, args.n_classes, args.mode, args.bins, isTraining=args.is_training, loss_fn=loss_fn)
        results_val_dict, val_cindex = summary_survival(model, val_loader, args.n_classes, args.mode, args.bins, isTraining=args.is_training, loss_fn=loss_fn)
        val_ibs, val_auc = _surv_metrics(results_train_dict, results_val_dict, args.bins)
        print(f'[{ckpt_label}] Val  c-Index: {val_cindex:.4f}  IBS: {val_ibs:.4f}  AUC: {val_auc:.4f}')

        test_ibs, test_auc = float('nan'), float('nan')
        if args.split_mode == 'train_val_test':
            results_test_dict, test_cindex = summary_survival(model, test_loader, args.n_classes, args.mode, args.bins, isTraining=args.is_training, loss_fn=loss_fn)
            test_ibs, test_auc = _surv_metrics(results_train_dict, results_test_dict, args.bins)
            print(f'[{ckpt_label}] Test c-Index: {test_cindex:.4f}  IBS: {test_ibs:.4f}  AUC: {test_auc:.4f}')

        writer.close()

        if args.split_mode == 'train_val':
            return results_val_dict, val_cindex, val_ibs, val_auc
        elif args.split_mode == 'train_val_test':
            return results_val_dict, val_cindex, val_ibs, val_auc, results_test_dict, test_cindex, test_ibs, test_auc

def train_loop_survival(epoch, model, loader, optimizer, n_classes, mode, writer=None, loss_fn=None, reg_fn=None, lambda_reg=0., gc=16, t_bin=None, cohort_augmenter=None, wsi_dropout_p=0.0, infonce_fn=None, infonce_lambda=1.0, model_type=''):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.train()
    train_loss_surv, train_loss = 0., 0.

    print('\n')
    all_risk_scores = []
    all_censorships = []
    all_event_times = []
    all_pred_survival = []

    for batch_idx, (radio_features ,path_features, genomic_features, label, event_time, c, is_external, mist_features) in enumerate(loader):
        #print(genomic_features)
        if 'omic' in mode and torch.equal(genomic_features.float(),torch.zeros((1,1))):
            continue

        all_features = {i: r.to(device) for i, r in radio_features.items() }
        all_features['path_features'] = path_features.to(device)
        #print(path_features)
        all_features['genomic_features'] = genomic_features.to(device).float()
        all_features['is_external'] = is_external.to(device)
        all_features['wsi_features'] = mist_features.to(device).float()

        # Per-patient WSI modality dropout: with probability wsi_dropout_p, zero
        # this patient's WSI features for the batch.
        if wsi_dropout_p > 0:
            wf = all_features['wsi_features']
            r = torch.rand(wf.shape[0], device=wf.device)
            drop_wsi = r < wsi_dropout_p

            if drop_wsi.any():
                wf = wf.clone()
                wf[drop_wsi] = 0.0
                all_features['wsi_features'] = wf

        if cohort_augmenter is not None:
            all_features['genomic_features'] = cohort_augmenter(all_features['genomic_features'])
        recon_target = None  # kept for compat; reconstruction replaced by InfoNCE
        #print("-----label-----")
        #print(label)
        label = label.to(device)
        #print("path features shapee")
        #print(path_features.shape)
        c = c.to(device)
        #print(path_features.shape)
        #model.eval()
        hazards, S, _, _, contrastive = model(**all_features)
        #print(hazards)
        if isinstance(loss_fn ,CoxSurvLoss) or isinstance(loss_fn, RankingSurvLoss):
            risk = hazards
            #print(risk.shape)
            #print("event time", event_time)
            #print("label", label)
            loss = loss_fn(risks=risk, times =torch.tensor(event_time).to(device), c=c)

        elif isinstance(loss_fn , RankingNLLSurvLoss):
            risk = -torch.sum(S, dim=1)
            loss = loss_fn(hazards=hazards, risks=risk, S=S, Y=label, c=c)

        elif isinstance(loss_fn , CoxNLLSurvLoss):
            risk = -torch.sum(S, dim=1)
            loss = loss_fn(hazards=hazards, S=S, Y=label, c=c,
                           times=torch.tensor(event_time).to(device))

        elif isinstance(loss_fn, (NLLSurvLoss, NLLSurvLossAlt, NLLSurvLossBinWeighted)):
            risk = -torch.sum(S, dim=1)
            loss = loss_fn(hazards=hazards, S=S, Y=label, c=c)

        # InfoNCE contrastive loss
        if infonce_fn is not None and contrastive is not None and isinstance(contrastive, tuple):
            z_gen, z_wsi, has_wsi, has_genomics = contrastive
            valid = has_wsi & has_genomics  # exclude patients with no genomic data at all
            if valid.sum() >= 2:
                loss = loss + infonce_lambda * infonce_fn(z_gen[valid], z_wsi[valid])

        loss_value = loss.item()

        if reg_fn is None:
            loss_reg = 0
        else:
            loss_reg = reg_fn(model) * lambda_reg
        #import pdb;pdb.set_trace()
        all_risk_scores.append(risk.detach().cpu().numpy().flatten())
        all_censorships.append(c.detach().cpu().numpy())#.item()
        all_event_times.append(event_time)
        #all_pred_survival.append(S.detach().cpu().numpy())
        #print(f'-------batch {batch_idx}-------')


        train_loss_surv += loss_value
        train_loss += loss_value + loss_reg

        bag_size = ''
        if 'path' in mode:
            bag_size = bag_size + 'Path ' + str(path_features.size(0)) + ' '
        #import pdb;pdb.set_trace()
        if 'radio' in mode:
            bag_size = bag_size + 'Radio ' + str(list(radio_features.values())[0].size(0))

        if (batch_idx + 1) % 50 == 0:
            print('batch {}, loss: {:.4f}, risk:{:4f} bag_size: {}'.format(batch_idx, loss_value + loss_reg, risk.detach().cpu().numpy()[0], bag_size))
        # backward pass
        loss = loss / gc + loss_reg
        loss.backward()

        if (batch_idx + 1) % gc == 0:
            #print("step") 
            optimizer.step()
            optimizer.zero_grad()

    # calculate loss and error for epoch
    train_loss_surv /= len(loader)
    train_loss /= len(loader)

    all_risk_scores = np.concatenate(all_risk_scores).flatten()
    all_event_times = np.concatenate(all_event_times).flatten()
    all_censorships = np.concatenate(all_censorships).flatten()


    c_index = concordance_index_censored((1-all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]
    print('Epoch: {}, train_loss_surv: {:.4f}, train_loss: {:.4f}, train_c_index: {:.4f}'.format(epoch, train_loss_surv, train_loss, c_index))

    if writer:
        writer.add_scalar('train/loss_surv', train_loss_surv, epoch)
        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar('train/c_index', c_index, epoch)

        # Log risk score histogram periodically
        if epoch % 10 == 0:
            writer.add_histogram('train/risk_scores', all_risk_scores, epoch)

    return train_loss, c_index, all_risk_scores, all_event_times, all_censorships


def eval_model(datasets: tuple, cur: int, args):
    """   
        train for a single fold
    """
    print('\nEvaluating Fold {}!'.format(cur))

    print('\nInit train/val/test splits...', end=' ')
    if args.split_mode == 'train_val_test':
        train_split, val_split, test_split = datasets
    elif args.split_mode == 'train_val':
        train_split, val_split = datasets    

    print('Done!')
    #print(args.train_type)
    print("Validating on {} samples".format(len(val_split)))
    if args.split_mode == 'train_val_test':
        print("Testing on {} samples".format(len(test_split)))


    print('\nInit loss function...', end=' ')
    if args.bag_loss == 'ce_surv':
        loss_fn = CrossEntropySurvLoss(alpha=args.alpha_surv)
    elif args.bag_loss == 'nll_surv':
        loss_fn = NLLSurvLoss(alpha=args.alpha_surv)
    elif args.bag_loss == 'nll_surv_alt':
        loss_fn = NLLSurvLossAlt(alpha=args.alpha_surv)
    elif args.bag_loss == 'nll_surv_binw':
        loss_fn = NLLSurvLossBinWeighted(alpha=args.alpha_surv)
    elif args.bag_loss == 'cox_surv':
        loss_fn = CoxSurvLoss()
    elif args.bag_loss == 'ranking_surv':
        loss_fn = RankingSurvLoss()
    elif args.bag_loss == 'ranking_nll_surv':
        loss_fn = RankingNLLSurvLoss(alpha=args.alpha_surv, nll_ratio = args.nll_ratio)
    elif args.bag_loss == 'nll_cox_surv':
        loss_fn = CoxNLLSurvLoss(alpha=args.alpha_surv)
    else:
        raise NotImplementedError
    print('Done!')

    print('\nInit Model...', end=' ')
    model_dict = { 'n_classes': args.n_classes}

    if args.model_type =='max_net_attn':
        model_dict = {'input_dim': args.omic_input_dim, 'model_size_omic': args.model_size_omic,'bag_loss': args.bag_loss,'enc_layers': args.enc_layers,'n_heads': args.n_heads,'miss_rate':args.miss_rate,'apply_miss':args.apply_miss,'embd_dim': args.embd_dim,'embedding_type': args.embedding_type,'mask_strategy': getattr(args, 'mask_strategy', 'uniform'), 'exact_k_max_frac': getattr(args, 'exact_k_max_frac', 1.0), 'n_classes': args.n_classes, 'dropout': getattr(args, 'dropout', 0.25), 'use_wsi': getattr(args, 'use_wsi', False), 'wsi_input_dim': getattr(args, 'wsi_input_dim', 768), 'wsi_n_tokens': getattr(args, 'wsi_n_tokens', 1), 'wsi_cross_attn': getattr(args, 'wsi_cross_attn', False), 'wsi_n_context': getattr(args, 'wsi_n_context', 4), 'wsi_slide_pool': getattr(args, 'wsi_slide_pool', 'pre'), 'wsi_mlp_proj': getattr(args, 'wsi_mlp_proj', False)}
        model = SNN_Attn(**model_dict)
    elif args.model_type in ('wsi_concat', 'wsi_bilinear', 'wsi_coattn', 'wsi_concat_mask', 'wsi_bilinear_mask', 'wsi_coattn_mask', 'wsi_mlp', 'omic_mlp'):
        from models.model_wsi_fusion import ConcatFusionSurv, BilinearFusionSurv, CoAttnFusionSurv, MaskAwareConcatFusionSurv, MaskAwareBilinearFusionSurv, MaskAwareCoAttnFusionSurv, WSIOnlySurv, GenomicOnlySurv
        model_dict = {'input_dim': args.omic_input_dim, 'model_size_omic': args.model_size_omic, 'bag_loss': args.bag_loss, 'enc_layers': args.enc_layers, 'n_heads': args.n_heads, 'miss_rate': args.miss_rate, 'apply_miss': args.apply_miss, 'embd_dim': args.embd_dim, 'embedding_type': args.embedding_type, 'mask_strategy': getattr(args, 'mask_strategy', 'uniform'), 'exact_k_max_frac': getattr(args, 'exact_k_max_frac', 1.0), 'n_classes': args.n_classes, 'dropout': getattr(args, 'dropout', 0.25)}
        cls_map = {'wsi_concat': ConcatFusionSurv, 'wsi_bilinear': BilinearFusionSurv, 'wsi_coattn': CoAttnFusionSurv, 'wsi_concat_mask': MaskAwareConcatFusionSurv, 'wsi_bilinear_mask': MaskAwareBilinearFusionSurv, 'wsi_coattn_mask': MaskAwareCoAttnFusionSurv, 'wsi_mlp': WSIOnlySurv, 'omic_mlp': GenomicOnlySurv}
        model = cls_map[args.model_type](model_dict=model_dict, wsi_input_dim=getattr(args, 'wsi_input_dim', 768))
    else:
        raise NotImplementedError

    model.relocate()
    print('Done!')
    #print_network(model)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(os.path.join(args.model_path, "s_{}_minloss_checkpoint.pt".format(cur)),
                  map_location=device)
    model.load_state_dict(ckpt, strict=False)
    model.eval()

    print('\nInit Loaders...', end=' ')
    train_loader = get_split_loader(train_split, training=False, batch_size=args.batch_size, radio_modality = args.modality, seed=args.seed)
    val_loader = get_split_loader(val_split, batch_size=args.batch_size, radio_modality = args.modality, seed=args.seed)
    if args.split_mode == 'train_val_test':
        test_loader = get_split_loader(test_split,   batch_size=args.batch_size, radio_modality = args.modality, seed=args.seed)
    print('Done!')
    _fmask = getattr(args, '_feature_mask', None)
    results_train_dict, train_cindex = summary_survival(model, train_loader, args.n_classes, args.mode, args.bins,isTraining = args.is_training, loss_fn=loss_fn,bag_loss=args.bag_loss,model_type = args.model_type,save_dir = args.results_dir, test_type ="tra", feature_mask=_fmask)
    results_val_dict, val_cindex = summary_survival(model, val_loader, args.n_classes, args.mode, args.bins,isTraining = args.is_training, loss_fn=loss_fn,bag_loss=args.bag_loss,model_type = args.model_type,save_dir = args.results_dir,test_type ="val", feature_mask=_fmask)
    if args.split_mode == 'train_val_test':
        results_test_dict, test_cindex = summary_survival(model,test_loader, args.n_classes, args.mode, args.bins,isTraining = args.is_training, loss_fn=loss_fn,bag_loss=args.bag_loss, model_type = args.model_type,save_dir = args.results_dir,test_type ="test", feature_mask=_fmask)

    print('EarlyStoppig Val c-Index: {:.4f}'.format(val_cindex))
    if args.split_mode == 'train_val_test':
        print('EarlyStoppig Test c-Index: {: .4f}'.format(test_cindex))

    if args.split_mode == 'train_val':
        return results_val_dict, val_cindex,results_train_dict,train_cindex
    elif args.split_mode == 'train_val_test':
        return results_val_dict, val_cindex, results_test_dict, test_cindex,results_train_dict,train_cindex

def validate_survival(cur, epoch, model, loader, scheduler, n_classes, mode, early_stopping=None, writer=None,
    loss_fn=None, reg_fn=None, lambda_reg=0., results_dir=None, t_bin = None, testFlag = False,
    select_on_surv_loss=False):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    # loader.dataset.update_mode(True)
    val_loss_surv, val_loss = 0., 0.
    all_risk_scores = []
    all_censorships = []
    all_event_times = []
    all_pred_survival = []
    # model.alpha.requires_grad=True

    for batch_idx, (radio_features ,path_features, genomic_features, label, event_time, c, _is_external, mist_features) in enumerate(loader):
        if 'omic' in mode and torch.equal(genomic_features.float(),torch.zeros((1,1))):
            continue

        if 'path' in mode and torch.equal(path_features,torch.zeros((1,1))):
            continue

        if 'radio' in mode and all([torch.equal(r,torch.zeros((1,1))) for i, r in radio_features.items()]):
            continue

        all_features = {i: r.to(device) for i, r in radio_features.items() }
        all_features['path_features'] = path_features.to(device)
        all_features['genomic_features'] = genomic_features.to(device).float()
        all_features['wsi_features'] = mist_features.to(device).float()
        label = label.to(device)
        c = c.to(device)

        with torch.no_grad():
            hazards, S, Y_hat, _, _ = model(**all_features)

        if isinstance(loss_fn ,CoxSurvLoss) or isinstance(loss_fn, RankingSurvLoss):
            risk = hazards
            loss = loss_fn(risks=risk, times =torch.tensor(event_time).to(device), c=c)
            #import pdb;pdb.set_trace()

        elif isinstance(loss_fn , RankingNLLSurvLoss):
            risk = -torch.sum(S, dim=1)
            loss = loss_fn(hazards=hazards, risks=risk, S=S, Y=label, c=c)

        elif isinstance(loss_fn , CoxNLLSurvLoss):
            risk = -torch.sum(S, dim=1)
            loss = loss_fn(hazards=hazards, S=S, Y=label, c=c,
                           times=torch.tensor(event_time).to(device))

        elif isinstance(loss_fn, (NLLSurvLoss, NLLSurvLossAlt, NLLSurvLossBinWeighted)):
            risk = -torch.sum(S, dim=1)
            loss = loss_fn(hazards=hazards, S=S, Y=label, c=c)

        loss_value = loss.item()
        #import pdb; pdb.set_trace()
        all_risk_scores.append(risk.detach().cpu().numpy().flatten())
        all_censorships.append(c.detach().cpu().numpy())#.item()
        all_event_times.append(event_time)


        if reg_fn is None:
            loss_reg = 0
        else:
            loss_reg = reg_fn(model) * lambda_reg
        #risk = -torch.sum(S, dim=1).cpu().numpy()

        val_loss_surv += loss_value
        val_loss += loss_value + loss_reg

    val_loss_surv /= len(loader)
    val_loss /= len(loader)

    all_risk_scores = np.concatenate(all_risk_scores).flatten()
    all_event_times = np.concatenate(all_event_times).flatten()
    all_censorships = np.concatenate(all_censorships).flatten()

    c_index = concordance_index_censored((1-all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]


    if writer:
        if not testFlag:
            writer.add_scalar('val/loss_surv', val_loss_surv, epoch)
            writer.add_scalar('val/loss', val_loss, epoch)
            writer.add_scalar('val/c-index', c_index, epoch)
        elif testFlag:
            writer.add_scalar('test/c-index', c_index, epoch)

    if not testFlag:
        if epoch == 10:
            torch.save(model.state_dict(), os.path.join(results_dir, 's_%d_mid_checkpoint.pt' % cur))
        print('\nVal Set, val_loss_surv: {:.4f}, val_loss: {:.4f}, val c-index: {:.4f}'.format(val_loss_surv, val_loss, c_index))
        if early_stopping:
            assert results_dir
            # Select checkpoint based on survival loss only when auxiliary losses
            # are present — avoids auxiliary terms dominating selection.
            select_loss = val_loss_surv if select_on_surv_loss else val_loss
            early_stopping(epoch, select_loss, model, ckpt_name=os.path.join(results_dir, "s_{}_minloss_checkpoint.pt".format(cur)))

            if early_stopping.early_stop:
                print("Early stopping")
                return True, val_loss, c_index, all_risk_scores, all_event_times, all_censorships

    # model.alpha.requires_grad=False
    return False, val_loss, c_index, all_risk_scores, all_event_times, all_censorships


def summary_survival(model, loader, n_classes,mode, t_bin,isTraining=True, loss_fn = None,bag_loss="nll_surv", model_type =None, save_dir = None,test_type= None, feature_mask=None):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    test_loss = 0.

    all_subject_ids = []
    all_risk_scores = []
    all_censorships = []
    all_event_times = []
    all_pred_survival = []
    all_labels = []

    subject_ids = loader.dataset.slides_radio_data['subject_id']
    subject_count = 0
    cnt_tmp = 0
    for batch_idx, (radio_features ,path_features, genomic_features, label, event_time, c, _is_external, mist_features) in enumerate(loader):
        subject_id = loader.dataset.slides_radio_data['subject_id'][subject_count:(subject_count+len(label))]
        all_subject_ids.append(subject_id)
        subject_count += len(label)

        if 'omic' in mode and torch.equal(genomic_features.float(),torch.zeros((1,1))):
            continue

        if 'path' in mode and torch.equal(path_features,torch.zeros((1,1))):
            print(path_features)
            continue

        if 'radio' in mode and all([torch.equal(r,torch.zeros((1,1))) for i, r in radio_features.items()]):
            continue

        all_features = {i: r.to(device) for i, r in radio_features.items() }
        all_features['path_features'] = path_features.to(device)
        all_features['wsi_features'] = mist_features.to(device).float()
        geno_f = genomic_features.to(device).float()
        # Top-k feature masking: zero out non-selected features
        if feature_mask is not None:
            fm = torch.tensor(feature_mask, device=device, dtype=torch.bool)
            geno_f = geno_f.clone()
            geno_f[:, ~fm] = 0.0
        all_features['genomic_features'] = geno_f
        label = label.to(device)
        c = c.to(device)

        subject_id = subject_ids.iloc[batch_idx]

        #print("--------- INSIDE SUMMARY SURVIVAL ---------------")
        with torch.no_grad():
            #print("isTraining, ",isTraining)
            if not isTraining:
                #print("Model is Evaluating....")
                _nll_like = bag_loss in ("nll_surv", "nll_surv_alt", "nll_surv_binw", "ranking_nll_surv", "nll_cox_surv")
                if (model_type == 'max_net_attn') and not torch.isnan(geno_f).any():
                    if _nll_like:
                        hazards, survival, _, _, _ = model(**all_features)
                    elif bag_loss == "cox_surv":
                        hazards, _, _, _, _ = model(**all_features)
                        survival = torch.zeros(1, 1, device=device)
                elif (model_type == 'max_net_attn') and torch.isnan(geno_f).any():
                    #import time; time.sleep(1)
                    #print("MISSING FEATURES WITHIN A COHORT")
                    hazards, survival, Y_hat, _, _ = model(**all_features)

                else:
                    # fusion model types (wsi_concat, wsi_bilinear, wsi_coattn) — simple forward pass
                    hazards, survival, Y_hat, _, _ = model(**all_features)

            else:
                #print("model is training")
                hazards, survival, Y_hat, _, _ = model(**all_features)


        if isinstance(loss_fn ,CoxSurvLoss) or isinstance(loss_fn, RankingSurvLoss):
            risk = hazards

        elif isinstance(loss_fn, (NLLSurvLoss, NLLSurvLossAlt, NLLSurvLossBinWeighted)):
            risk = -torch.sum(survival, dim=1)

        elif isinstance(loss_fn , RankingNLLSurvLoss):
            risk = -torch.sum(survival, dim=1)
        elif isinstance(loss_fn , CoxNLLSurvLoss):
            risk = -torch.sum(survival, dim=1)
        #print("hazards", hazards)
        #print("risk-------------------")
        #print(risk)
        all_risk_scores.append(risk.detach().cpu().numpy().flatten())
        # collect per-sample survival probability curves — always keep all samples
        sv_np = survival.detach().cpu().numpy()
        if sv_np.ndim == 1:
            sv_np = sv_np[np.newaxis, :]   # (n_bins,) → (1, n_bins) for batch_size=1
        all_pred_survival.append(sv_np)
        all_censorships.append(c.detach().cpu().numpy())
        all_event_times.append(event_time)
        all_labels.append(label.detach().cpu().numpy())


    all_risk_scores = np.concatenate(all_risk_scores).flatten()
    all_labels = np.concatenate(all_labels).flatten()
    all_event_times = np.concatenate(all_event_times).flatten()
    all_censorships = np.concatenate(all_censorships).flatten()
    all_subject_ids = np.concatenate(all_subject_ids).flatten()


    pred_surv_arr = np.vstack(all_pred_survival) if all_pred_survival else np.zeros((0, n_classes))
    patient_results={'subject_id':all_subject_ids,'disc_label': all_labels,'risk': all_risk_scores,
        'survival': all_event_times, 'censorship': all_censorships,
        'pred_survival': pred_surv_arr}

    c_index = concordance_index_censored((1-all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]

    return patient_results, c_index
