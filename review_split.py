"""Secondary fixed-recipe comparison, executed only after primary model selection."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from prepare import MARKUP, ROOT, WARNING, keys


def sample(folder):
    path=ROOT/'reviews.gz'
    with gzip.open(path) as f:
        count=sum(1 for _ in f)
    rng=np.random.default_rng(42)
    order=rng.permutation(count)
    end=count//5
    # Keep a uniform subset of each portion in its own random order.
    portions={'train':order[end+10000:end+24000],'search':order[end:end+10000],
              'secondary':order[:end][:14000]}
    wanted={int(i) for ids in portions.values() for i in ids}
    with gzip.open(path) as f:
        records={i:line for i,line in enumerate(f) if i in wanted}
    prior=set()
    report={}
    for part,ids in portions.items():
        rows=[]
        current=set()
        for i in ids:
            if len(rows)>=(50000 if part=='train' else 80000):
                break
            r=json.loads(records[int(i)])
            history=[]
            for y,text in r['review_sentences']:
                s=' '.join(MARKUP.sub(' ',text).split())
                fp=[hash(k) for k in keys(s)]
                if not fp or any(k in prior for k in fp):
                    history=[]
                    continue
                current.update(fp)
                rows.append(dict(y=y,text=s,prev=history[-3:],known=False,
                                 warning=bool(WARNING.search(s)),review=r['review_id']))
                history.append(s)
        prior.update(current)
        data=json.dumps(rows).encode()
        report[part]=dict(sha256=hashlib.sha256(data).hexdigest(),n=len(rows))
        with gzip.open(folder/(part+'.gz'),'wb') as f:
            f.write(data)
    (folder/'audit.json').write_text(json.dumps(report))


def secondary(name,destination):
    lock=json.loads((ROOT/'test.lock').read_text())
    if name!=lock['names'][1]:
        raise ValueError('use the locked primary winner only')
    work=Path('secondary')
    folder=work/ROOT
    folder.mkdir(parents=True,exist_ok=True)
    sample(folder)
    os.chdir(work)
    from encoder import train, encode, predict
    from evaluate import read, report
    from holdout import load_model
    from summarize import rank_auc
    mode,depth,seed,weight=name.split('-')
    train(int(depth),False,int(seed),float(weight[1:]),mode)
    rows=read('secondary')
    model,tok,d=load_model(name)
    s=predict(model,encode(rows,tok,d),tok.pad_token_id)
    m=report(rows,s,float(np.load(ROOT/(name+'.npz'))['cut']))
    y=np.array([x['y'] for x in rows],dtype=bool)
    np.testing.assert_allclose(m['auc'],rank_auc(y,s))
    del m['auc_without_known']
    m.update(n=len(y),positive=int(y.sum()),name=name)
    destination.write_text(json.dumps(m))
    print('REVIEW SPLIT',m,flush=True)


if __name__=='__main__':
    secondary(sys.argv[1],Path(sys.argv[2]).resolve())
