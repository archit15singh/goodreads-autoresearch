"""Run a locked list of models. Only numerical outputs leave the private worker."""
import os
import argparse
import hashlib
import json
import re
import time
import zipfile
from pathlib import Path

import numpy as np

from evaluate import ROOT, read


def load_model(name):
    import torch
    from encoder import AutoTokenizer, Classifier, MODEL, REV, adapt

    mode,depth,_,_=name.split('-')
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
    model=Classifier()
    if mode=='lora':
        adapt(model.encoder)
    model.load_state_dict(torch.load(ROOT/(name+'.pt'),map_location='cpu',weights_only=True))
    return model.cuda().eval(),tok,int(depth)


def run(name,rows):
    from encoder import encode, predict
    import torch

    model,tok,depth=load_model(name)
    def infer(examples):
        return predict(model,encode(examples,tok,depth),tok.pad_token_id)
    timings=[]
    for row in rows[:110]:
        start=time.perf_counter()
        infer([row])
        timings.append((time.perf_counter()-start)*1000)
    previous=np.load(ROOT/(name+'.npz'))
    check=read('search')[:64]
    np.testing.assert_allclose(infer(check),previous['scores'][:64],atol=.04,rtol=.01)
    values=infer(rows)
    meta=dict(cut=float(previous['cut']),p50_ms=float(np.median(timings[10:])),
              p95_ms=float(np.percentile(timings[10:],95)),bytes=(ROOT/(name+'.pt')).stat().st_size,
              gpu=torch.cuda.get_device_name(),depth=depth)
    return values,meta


def validate(part,names):
    if part not in ('confirm','test') or len(names)!=len(set(names)) or not names:
        raise ValueError('invalid evaluation')
    if not all(re.fullmatch(r'(?:full|lora|random|frozen|masked)-[013]-(?:42|17|73)-w[0-9.]+',n) for n in names):
        raise ValueError('unknown run ID')
    if part=='test' and (len(names)!=2 or not all('-42-' in n for n in names)):
        raise ValueError('test requires two preselected seed 42 models')


def worker(gpu,part,names):
    os.environ['CUDA_VISIBLE_DEVICES']=str(gpu)
    score_subset(ROOT/part,read(part),names)


def score_subset(folder,rows,names):
    for name in names:
        out=folder/(name+'.npz')
        if not out.exists():
            values,meta=run(name,rows)
            assert len(values)==len(rows) and np.isfinite(values).all()
            tmp=out.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,scores=values,**meta)
            tmp.replace(out)
        print('Evaluated',name,flush=True)


def evaluate(part,names,destination):
    validate(part,names)
    for name in names:
        for ext in ('.pt','.npz'):
            if not (ROOT/(name+ext)).exists():
                raise FileNotFoundError(name+ext)
    manifest=json.loads((ROOT/'audit.json').read_text())
    hashes={}
    for name in names:
        for ext in ('.pt','.npz'):
            with (ROOT/(name+ext)).open('rb') as f:
                hashes[name+ext]=hashlib.file_digest(f,'sha256').hexdigest()
    plan=dict(names=names,part=part,digest=manifest[part]['sha256'],hashes=hashes)
    lock=ROOT/(part+'.lock')
    if lock.exists():
        if json.loads(lock.read_text())!=plan:
            raise ValueError('holdout already locked to a different set')
    else:
        with lock.open('x') as f:
            json.dump(plan,f)
    rows=read(part)
    folder=ROOT/part
    folder.mkdir(exist_ok=True)
    if os.getenv('PAIR_INFERENCE')=='1':
        # Lock the complete ordered list before assigning any model to a GPU.
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing
        del rows
        with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
            jobs=[pool.submit(worker,gpu,part,names[gpu::2]) for gpu in (0,1)]
            for job in jobs:
                job.result()
    else:
        score_subset(folder,rows,names)
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED) as archive:
        archive.write(lock,'plan.json')
        for n in names:
            archive.write(folder/(n+'.npz'),n+'.npz')
    print('Complete',part,hashlib.sha256(Path(destination).read_bytes()).hexdigest(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('part',choices=['confirm','test'])
    parser.add_argument('destination')
    parser.add_argument('names',nargs='+')
    evaluate(**vars(parser.parse_args()))
