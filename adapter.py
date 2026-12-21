"""Rank-eight update to a jointly projected query, key and value matrix."""
import math
import torch
from torch import nn


class LowRank(nn.Module):
    def __init__(self, base, rank=8):
        super().__init__()
        self.base=base.requires_grad_(False)
        self.down=nn.Linear(base.in_features,rank,bias=False)
        self.up=nn.Linear(rank,base.out_features,bias=False)
        nn.init.kaiming_uniform_(self.down.weight,a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self,x):
        return self.base(x)+2*self.up(self.down(x))


def adapt(model):
    model.requires_grad_(False)
    targets=[(name,m) for name,m in model.named_modules()
             if name.endswith('.Wqkv') and isinstance(m,nn.Linear)]
    if len(targets)!=model.config.num_hidden_layers:
        raise ValueError('Expected one combined QKV projection per encoder layer')
    for name,layer in targets:
        parent,key=name.rsplit('.',1)
        setattr(model.get_submodule(parent),key,LowRank(layer))
