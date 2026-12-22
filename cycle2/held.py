"""Freeze all participants before opening a holdout. Never tune on test."""
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import torch

from run import DATA, HERE, MODEL, REV, Classifier, encode, predict, read, stats, study
from uncertainty import paired_intervals


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def names_for(stage, picks):
    if stage not in ('confirm','test') or len(picks)!=3:
        raise ValueError('expected three challengers in context, losses, adapters order')
    names = ['context-solo', *picks]
    if len(set(names)) != 4 or [n.split('-')[0] for n in picks]!=['context','losses','adapters']:
        raise ValueError('invalid shortlist')
    seeds = [42,17,73] if stage=='confirm' else [42]
    return [f'{name}-{seed}' for seed in seeds for name in names]


def lock(stage,picks):
    names = names_for(stage,picks)
    files = [DATA/(name+ext) for name in names for ext in ('.pt','.json','.npz')]
    files += [HERE/'run.py',HERE/'held.py',HERE/'manifest.txt']
    prereq = DATA/'confirm-report.json'
    if stage=='test':
        if not prereq.exists():
            raise ValueError('confirmation incomplete')
        previous = json.loads((DATA/'confirm.lock').read_text())
        if previous['names'][:4]!=names:
            raise ValueError('the test set must match the frozen confirmation shortlist')
    hashes = {p.name:sha(p) for p in files}
    for track in ['context','losses','adapters']:
        hashes[track] = sha(HERE.parents[1]/('spoiler-'+track)/'train.py')
    if stage=='test' and any(previous['hashes'][k]!=v for k,v in hashes.items()):
        raise ValueError('inputs changed since confirmation')
    plan = dict(names=names,hashes=hashes)
    path = DATA/(stage+'.lock')
    if path.exists():
        if plan != json.loads(path.read_text()):
            raise ValueError('locked to a different plan')
    else:
        with path.open('x') as f:
            json.dump(plan,f)
    print('LOCKED2',stage,sha(path),flush=True)
    return names


def restore(name,tok,dev):
    track,variant,seed = name.split('-')
    recipe = study(track)
    model = Classifier(recipe,variant)
    learned = torch.load(DATA/(name+'.pt'),weights_only=True,map_location='cpu')
    assert set(learned)=={k for k,p in model.named_parameters() if p.requires_grad}
    model.load_state_dict(learned,strict=False)
    model.cuda()
    check = predict(model,encode(dev,tok,recipe,variant,False,int(seed)))
    np.testing.assert_allclose(check,np.load(DATA/(name+'.npz'))['scores'],atol=1e-4,rtol=1e-5)
    return model


def worker(gpu,stage,names):
    torch.cuda.set_device(gpu)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL,revision=REV)
    dev,rows = read('search'),read(stage)
    for name in names:
        dest = DATA/stage/(name+'.npy')
        if dest.exists():
            continue
        model = restore(name,tok,dev)
        scores = predict(model,encode(rows,tok,model.recipe,model.variant,False,int(name.split('-')[-1])))
        assert np.isfinite(scores).all()
        tmp = dest.with_suffix('.tmp.npy')
        np.save(tmp,scores)
        tmp.replace(dest)
        del model
        print('DONE2',stage,name,flush=True)


def evaluate(stage,picks):
    names = lock(stage,picks)
    (DATA/stage).mkdir(exist_ok=True)
    with ProcessPoolExecutor(2,mp_context=get_context('spawn')) as pool:
        jobs = [pool.submit(worker,i,stage,names[i::2]) for i in range(2)]
        for job in jobs:
            job.result()
    rows = read(stage)
    scores = {n:np.load(DATA/stage/(n+'.npy')) for n in names}
    ci = paired_intervals([r['work'] for r in rows],[r['y'] for r in rows],scores)
    results = {}
    for n,s in scores.items():
        cut = json.loads((DATA/(n+'.json')).read_text())['cut']
        m = stats(rows,s,cut)
        m.update(ci[n],cut=cut)
        results[n] = m
        print('HELD2',stage,n,*[round(x,6) for x in (m['auc'],m['ap'],m['recall'],m['fpr'],
              m['missed_reviews'],*m['ci'],*m['delta_ci'],cut)],flush=True)
    (DATA/(stage+'-report.json')).write_text(json.dumps(results,allow_nan=False))
    print('FINISH',stage,flush=True)


if __name__ == '__main__':
    evaluate(sys.argv[1],sys.argv[2:])
