"""Fixed MiniLM training and scoring protocol. Run from the parent project root."""
import argparse
import gzip
import hashlib
import importlib.util
import json
import pathlib
import sys
import time

import numpy as np
import torch
from torch import nn

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evaluate import threshold, report
from summarize import rank_auc

DATA = pathlib.Path('.private/cycle2')
REV = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
MODEL = 'sentence-transformers/all-MiniLM-L6-v2'


def read(part):
    raw = gzip.open(DATA/(part+'.gz')).read()
    expected = json.loads((HERE/'manifest.txt').read_text())[part]
    if hashlib.sha256(raw).hexdigest() != expected['sha256']:
        raise ValueError('unexpected manifest')
    return json.loads(raw)


def study(name):
    source = HERE.parents[1]/('spoiler-'+name)/'train.py'
    spec = importlib.util.spec_from_file_location('recipe', source)
    recipe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recipe)
    return recipe


class Classifier(nn.Module):
    def __init__(self, recipe, variant):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained(MODEL, revision=REV, add_pooling_layer=False)
        self.head = nn.Linear(self.encoder.config.hidden_size, 1)
        self.variant = variant
        self.recipe = recipe
        if hasattr(recipe, 'adapt'):
            recipe.adapt(self.encoder, variant)

    def forward(self, ids, mask, segment):
        x = self.encoder(input_ids=ids, attention_mask=mask, token_type_ids=segment).last_hidden_state
        weights = mask.unsqueeze(-1).float()
        if hasattr(self.recipe, 'pool'):
            pooled = self.recipe.pool(x, weights, segment, self.variant)
        else:
            pooled = (x*weights).sum(1)/weights.sum(1)
        return self.head(pooled).squeeze(-1).float()


def encode(rows, tok, recipe, variant, training, seed):
    text = [r['text'] for r in rows]
    if hasattr(recipe, 'inputs'):
        return recipe.inputs(rows, tok, variant, training, seed)
    return tok(text, truncation=True, max_length=128, return_attention_mask=False)


def batch(enc, idx):
    sequences = [enc['input_ids'][i] for i in idx]
    segments = [enc['token_type_ids'][i] for i in idx]
    width = (max(map(len, sequences))+7)//8*8
    def pad(x):
        return torch.tensor([a+[0]*(width-len(a)) for a in x], device='cuda')
    ids = pad(sequences)
    return ids, ids.ne(0).long(), pad(segments)


@torch.no_grad()
def predict(model, enc):
    model.eval()
    scores = np.zeros(len(enc['input_ids']), dtype=np.float32)
    order = sorted(range(len(scores)), key=lambda i: len(enc['input_ids'][i]))
    for j in range(0, len(scores), 128):
        idx = order[j:j+128]
        with torch.autocast('cuda', dtype=torch.float16):
            scores[idx] = model(*batch(enc, idx)).cpu().numpy()
    return scores


def stats(rows, scores, cut):
    m = report(rows, scores, cut)
    y = np.array([r['y'] for r in rows], bool)
    np.testing.assert_allclose(m['auc'], rank_auc(y, scores))
    return m


def train(track, variant, seed):
    recipe = study(track)
    if variant not in recipe.IDS:
        raise ValueError(variant)
    name = f'{track}-{variant}-{seed}'
    path = DATA/name
    if path.with_suffix('.json').exists():
        print('RESUME',name)
        return
    print('START2', name, torch.cuda.get_device_name(), flush=True)
    torch.manual_seed(seed)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    assert tok.pad_token_id == 0
    model = Classifier(recipe, variant).cuda()
    params = [p for p in model.encoder.parameters() if p.requires_grad]
    lr = recipe.lr(variant) if hasattr(recipe,'lr') else 3e-5
    optimizer = torch.optim.AdamW([dict(params=params,lr=lr),dict(params=model.head.parameters(),lr=1e-3)])
    scaler = torch.amp.GradScaler('cuda', init_scale=512)
    rows = read('train')
    enc = encode(rows,tok,recipe,variant,True,seed)
    labels = torch.tensor([r['y'] for r in rows],dtype=torch.float32,device='cuda')
    order = np.random.default_rng(seed).permutation(len(rows))
    model.train()
    start = time.monotonic()
    losses = []
    skipped = 0
    for j in range(0,len(order),64):
        idx = order[j:j+64].tolist()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            logits = model(*batch(enc,idx))
        y = labels[idx]
        loss = (recipe.loss(logits,y,variant) if hasattr(recipe,'loss')
                else nn.functional.binary_cross_entropy_with_logits(logits,y))
        if not torch.isfinite(loss):
            raise FloatingPointError(name)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        old = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        skipped += int(scaler.get_scale()<old)
        losses.append(loss.item())
    elapsed = time.monotonic()-start
    val = read('search')
    values = encode(val,tok,recipe,variant,False,seed)
    scores = predict(model,values)
    cut = threshold([r['y'] for r in val],scores)
    assert np.isfinite(cut)
    result = stats(val,scores,cut)
    result.update(name=name,cut=float(cut),seconds=round(elapsed,2),skipped=skipped,
                  trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
    torch.save({k:p.detach().cpu() for k,p in model.named_parameters() if p.requires_grad},
               path.with_suffix('.pt'))
    np.savez_compressed(path.with_suffix('.npz'),scores=scores,losses=losses)
    path.with_suffix('.json').write_text(json.dumps(result,allow_nan=False))
    print('SCORE',name,*[round(result[k],6) for k in
          ('auc','ap','recall','fpr','seconds','peak_mib','trainable','skipped')],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('track',choices=['context','losses','adapters'])
    parser.add_argument('variant')
    parser.add_argument('seed',type=int,nargs='?',default=42)
    train(**vars(parser.parse_args()))
