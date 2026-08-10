import torch
import numpy as np
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler, RandomSampler, SequentialSampler
import torch.optim as optim
import math
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

class collate_MIL_survival(object):
    def __init__(self, radio_modality):
        self.radio_modality =radio_modality
    def __call__(self, batch):
        radio_features = {modality: torch.cat([item[0][modality] for item in batch], dim = 0) for modality in self.radio_modality}
        path_features = torch.cat([item[1] for item in batch], dim = 0)
        genomic_features = torch.cat([item[2].unsqueeze(0) for item in batch], dim = 0)
        label = torch.LongTensor([item[3] for item in batch])
        event_time = np.array([item[4] for item in batch])
        c = torch.FloatTensor([item[5] for item in batch])
        is_external = torch.stack([item[6] for item in batch])
        item7_list = [item[7] for item in batch]
        if item7_list[0].dim() == 2:  # post_attn: each item is (N_slides, 768)
            max_n = max(t.shape[0] for t in item7_list)
            padded = []
            for t in item7_list:
                n = t.shape[0]
                if n < max_n:
                    t = torch.cat([t, torch.zeros(max_n - n, t.shape[1])], dim=0)
                padded.append(t)
            mist_features = torch.stack(padded)  # (B, max_N, 768)
        else:                          # pre: each item is (768,)
            mist_features = torch.stack(item7_list)  # (B, 768)
        return [radio_features, path_features, genomic_features, label, event_time, c, is_external, mist_features]

def collate_features(batch):
    img = torch.cat([item[0] for item in batch], dim = 0)
    coords = np.vstack([item[1] for item in batch])
    return [img, coords]

def make_weights_for_balanced_classes_split(dataset):
    """Compute per-sample weights inversely proportional to survival bin frequency."""
    # __getitem__ returns (radio, path, genomic, disc_label, event_time, censorship)
    labels = np.array([dataset[i][3] for i in range(len(dataset))])
    n_classes = int(labels.max()) + 1
    class_counts = np.bincount(labels, minlength=n_classes)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    weights = class_weights[labels]
    return torch.DoubleTensor(weights)

def _seed_worker(worker_id):
    """Seed DataLoader workers so multi-process loading is deterministic."""
    import random
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def get_split_loader(split_dataset, training = False, weighted = False,  batch_size=1, radio_modality = ['T1','T2','T1Gd','FLAIR'], seed=0):
    """
        return either the validation loader or training loader
    """
    g = torch.Generator()
    g.manual_seed(seed)
    worker_kwargs = {'num_workers': 4, 'worker_init_fn': _seed_worker, 'generator': g} if device.type == "cuda" else {}
    collate_function = collate_MIL_survival(radio_modality)
    if training:
        if weighted:
            weights = make_weights_for_balanced_classes_split(split_dataset)
            loader = DataLoader(split_dataset, batch_size=batch_size, sampler = WeightedRandomSampler(weights, len(weights)), collate_fn = collate_function,shuffle=False, **worker_kwargs)
        else:
            loader = DataLoader(split_dataset, batch_size=batch_size, sampler = RandomSampler(split_dataset), collate_fn = collate_function, **worker_kwargs)
        print("training-loader")
        print(len(loader.dataset))
    else:
        loader = DataLoader(split_dataset, batch_size=batch_size, sampler = SequentialSampler(split_dataset), collate_fn = collate_function,shuffle=False, **worker_kwargs)
    return loader


def get_optim(model, args):
    if args.opt == "adam":
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.reg)
    elif args.opt == 'sgd':
        optimizer = optim.SGD(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, momentum=0.9, weight_decay=args.reg)
    elif args.opt == 'adamw':
        optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.reg)
    elif args.opt == 'adamax':
        optimizer = optim.Adamax(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.reg)

    else:
        raise NotImplementedError
    return optimizer

def print_network(net):
    num_params = 0
    num_params_train = 0
    print(net)
    
    for param in net.parameters():
        n = param.numel()
        num_params += n
        if param.requires_grad:
            num_params_train += n
    
    print('Total number of parameters: %d' % num_params)
    print('Total number of trainable parameters: %d' % num_params_train)

class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""
    def __init__(self, warmup=5, patience=15, stop_epoch=50, verbose=False):
        """
        Args:
            patience (int): How long to wait after last time validation loss improved.
                            Default: 20
            stop_epoch (int): Earliest epoch possible for stopping
            verbose (bool): If True, prints a message for each validation loss improvement. 
                            Default: False
        """
        self.warmup = warmup
        self.patience = patience
        self.stop_epoch = stop_epoch
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.best_ckpt = None

    def __call__(self, epoch, val_loss, model, ckpt_name = None):

        score = -val_loss
        print(epoch)
        if epoch < self.warmup:
            pass
        elif self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, ckpt_name)
        elif score < self.best_score:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience and epoch > self.stop_epoch:
                print("EARLY STOPPING TRUE")
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, ckpt_name)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, ckpt_name):
        '''Saves model when validation loss decrease.'''
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
            print("model name:") 
            print(ckpt_name)
        if ckpt_name is not None:
            torch.save(model.state_dict(), ckpt_name)
        self.best_ckpt = model.state_dict()
        self.val_loss_min = val_loss


def initialize_weights(module):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            m.bias.data.zero_()
            #nn.init.kaiming_normal_(m.weight, mode = 'fan_out',non_linearity = 'relu')
        
        elif isinstance(m, nn.BatchNorm1d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

def init_max_weights(module):
    for m in module.modules():
        if type(m) == nn.Linear:
            stdv = 1. / math.sqrt(m.weight.size(1))
            m.weight.data.normal_(0, stdv)
            m.bias.data.zero_()

def dfs_freeze(model):
    for name, child in model.named_children():
        for param in child.parameters():
            param.requires_grad = False
        dfs_freeze(child)


def dfs_unfreeze(model):
    for name, child in model.named_children():
        for param in child.parameters():
            param.requires_grad = True
        dfs_unfreeze(child)


def l1_reg_all(model, reg_type=None):
    l1_reg = None

    for W in model.parameters():
        if l1_reg is None:
            l1_reg = torch.abs(W).sum()
        else:
            l1_reg = l1_reg + torch.abs(W).sum() # torch.abs(W).sum() is equivalent to W.norm(1)
    return l1_reg

def l1_reg_modules(model, reg_type=None):
    l1_reg = 0

    l1_reg += l1_reg_all(model.fc_omic)
    l1_reg += l1_reg_all(model.MM)

    return l1_reg    
