"""Continuous scores and frozen operating points. No fitting on evaluation data."""
import gzip
import hashlib
import json

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from prepare import ROOT


def read(part):
    payload = gzip.open(ROOT/(part+'.gz')).read()
    manifest = json.loads((ROOT/'audit.json').read_text())
    if hashlib.sha256(payload).hexdigest()!=manifest[part]['sha256']:
        raise ValueError('split digest mismatch')
    return json.loads(payload)


def threshold(y,s):
    fpr,tpr,cut = roc_curve(y,s,drop_intermediate=False)
    return float(cut[np.argmax(np.where(fpr<=.05,tpr,-1))])


def report(rows,s,cut):
    s=np.asarray(s).reshape(-1)
    y=np.array([x['y'] for x in rows])
    if len(s)!=len(y) or not np.isfinite(s).all():
        raise ValueError('missing or nonfinite scores')
    hit=s>=cut
    positive={x['review'] for x in rows if x['y']}
    missed={x['review'] for x,h in zip(rows,hit) if x['y'] and not h}
    out=dict(auc=float(roc_auc_score(y,s)),ap=float(average_precision_score(y,s)),
             recall=float(hit[y==1].mean()),fpr=float(hit[y==0].mean()),
             missed_reviews=len(missed)/len(positive))
    for field in ('known','warning'):
        mask=np.array([not x[field] for x in rows])
        if len(np.unique(y[mask]))==2:
            out['auc_without_'+field]=float(roc_auc_score(y[mask],s[mask]))
    return out


def save_search(name,rows,s,**extra):
    cut=threshold([r['y'] for r in rows],s)
    result=dict(name=name,cut=cut if np.isfinite(cut) else None,**report(rows,s,cut),**extra)
    np.savez_compressed(ROOT/(name+'.npz'),scores=s,cut=cut)
    (ROOT/(name+'.json')).write_text(json.dumps(result,allow_nan=False))
    print(json.dumps(result),flush=True)
    return result
