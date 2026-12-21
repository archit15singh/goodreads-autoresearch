"""One GPU per worker. Only development splits are accessible from this entry point."""
import argparse
import json
import time

import numpy as np
import torch
import transformers
from torch import nn
from transformers import AutoModel, AutoTokenizer

from adapter import adapt
from evaluate import ROOT, read, save_search

MODEL='answerdotai/ModernBERT-base'
REV='8949b909ec900327062f0ebf497f51aef5e6f0c8'


class Classifier(nn.Module):
    def __init__(self,frozen=False):
        super().__init__()
        self.encoder=AutoModel.from_pretrained(MODEL,revision=REV,attn_implementation='sdpa')
        self.encoder.requires_grad_(not frozen)
        self.head=nn.Linear(self.encoder.config.hidden_size,1)

    def forward(self,ids,mask):
        hidden=self.encoder(input_ids=ids,attention_mask=mask).last_hidden_state
        return self.head(hidden[:,0]).flatten().float()


def encode(rows,tok,depth):
    prompts=[r['text']+((' '+tok.sep_token+' '+' '.join(r['prev'][-depth:])) if depth else '')
             for r in rows]
    return tok(prompts,truncation=True,max_length=256,return_attention_mask=False)['input_ids']


def batch(tokens,idx,pad):
    seq=[tokens[i] for i in idx]
    width=(max(map(len,seq))+7)//8*8
    ids=torch.tensor([s+[pad]*(width-len(s)) for s in seq],device='cuda')
    return ids,ids.ne(pad).long()


@torch.no_grad()
def predict(model,tokens,pad):
    model.eval()
    out=np.zeros(len(tokens),dtype=np.float32)
    order=sorted(range(len(tokens)),key=lambda i:len(tokens[i]))
    for j in range(0,len(order),64):
        idx=order[j:j+64]
        with torch.autocast('cuda',dtype=torch.float16):
            out[idx]=model(*batch(tokens,idx,pad)).cpu().numpy()
    return out


def mask_history(rows,seed):
    rng=np.random.default_rng(seed+1000)
    return [dict(r,prev=[]) if rng.random()<.25 else r for r in rows]


def train(depth,frozen,seed,weight=1.,mode="full"):
    if frozen:
        mode='frozen'
    name=f"{mode}-{depth}-{seed}-w{weight:g}"
    torch.manual_seed(seed)
    print('START',name,torch.cuda.get_device_name(),torch.__version__,transformers.__version__,flush=True)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
    model=Classifier(frozen)
    if mode=='random':
        # Replace only the backbone, preserving the exact classifier initialization.
        with torch.random.fork_rng(devices=[]):
            model.encoder=AutoModel.from_config(model.encoder.config,attn_implementation='sdpa')
    if mode=='lora':
        with torch.random.fork_rng(devices=[]):
            adapt(model.encoder)
    model.cuda()
    opt=torch.optim.AdamW([{'params':model.head.parameters(),'lr':1e-3},
                           {'params':model.encoder.parameters(),'lr':2e-5}])
    scaler=torch.amp.GradScaler('cuda',init_scale=1024)
    train_rows=read('train')
    if mode=='masked':
        train_rows=mask_history(train_rows,seed)
    labels=torch.tensor([r['y'] for r in train_rows],device='cuda',dtype=torch.float32)
    loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight,device='cuda'))
    tokens=encode(train_rows,tok,depth)
    order=np.random.default_rng(seed).permutation(len(tokens))
    model.train()
    start=time.monotonic()
    losses=[]
    skipped=0
    for step,j in enumerate(range(0,len(order),32),1):
        idx=order[j:j+32]
        x=batch(tokens,idx,tok.pad_token_id)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            loss=loss_fn(model(*x),labels[idx.tolist()])
        if not torch.isfinite(loss):
            raise FloatingPointError(step)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        old=scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        skipped+=scaler.get_scale()<old
        losses.append(loss.item())
        if step in (100,500,1000,1500):
            print('STEP',name,step,round(time.monotonic()-start,1),np.mean(losses[-100:]),skipped,flush=True)
    elapsed=time.monotonic()-start
    val=read('search')
    test_tokens=encode(val,tok,depth)
    scores=predict(model,test_tokens,tok.pad_token_id)
    path=ROOT/(name+'.pt')
    torch.save(model.state_dict(),path)
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    np.testing.assert_allclose(predict(model,test_tokens[:64],tok.pad_token_id),scores[:64],atol=.04,rtol=.01)
    np.save(ROOT/(name+'.npy'),losses)
    save_search(name,val,scores,fit_seconds=round(elapsed,2),steps=len(losses),skipped=int(skipped),
                peak_gib=round(torch.cuda.max_memory_allocated()/2**30,3),seed=seed,
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                revision=REV,torch_version=str(torch.__version__),transformers=transformers.__version__)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--depth',type=int,choices=[0,1,3],default=0)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--weight',type=float,default=1.)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--frozen',action='store_true')
    group.add_argument('--mode',choices=['full','random','lora','masked'],default='full')
    train(**vars(parser.parse_args()))
