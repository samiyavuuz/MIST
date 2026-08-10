import torch
import torch.nn as nn
import torch.nn.functional as F

def SNN_Block(dim1, dim2, dropout=0.25):
    return nn.Sequential(
            nn.Linear(dim1, dim2),
            nn.SELU(),
            nn.AlphaDropout(p=dropout, inplace=False))
    