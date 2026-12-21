"""Paired work-cluster bootstrap, accounting for ties and unequal work sizes."""
import numpy as np


def paired_intervals(groups,labels,scores,draws=1000,seed=42):
    # Counts, weighted by the number of times a work was resampled.
    group,index=np.unique(groups,return_inverse=True)
    y=np.asarray(labels,dtype=bool)
    if len(index)!=len(y) or not y.any() or y.all():
        raise ValueError('need aligned groups and both classes')
    rng=np.random.default_rng(seed)
    weights=rng.multinomial(len(group),np.full(len(group),1/len(group)),size=draws)
    aucs={}
    for name,values in scores.items():
        s=np.asarray(values)
        if s.shape!=y.shape or not np.isfinite(s).all():
            raise ValueError('invalid continuous scores')
        _,bins=np.unique(s,return_inverse=True)
        positive,negative=bins[y],bins[~y]
        size=bins.max()+1
        results=[]
        for w in weights:
            pos=np.bincount(positive,weights=w[index[y]],minlength=size)
            neg=np.bincount(negative,weights=w[index[~y]],minlength=size)
            denom=pos.sum()*neg.sum()
            results.append(np.sum(pos*(neg.cumsum()-.5*neg))/denom if denom else np.nan)
        aucs[name]=np.asarray(results)
    reference=next(iter(aucs.values()))
    return {name:dict(ci=np.nanpercentile(v,[2.5,97.5]).tolist(),
                      delta_ci=np.nanpercentile(v-reference,[2.5,97.5]).tolist(),
                      valid=int(np.isfinite(v).sum())) for name,v in aucs.items()}
