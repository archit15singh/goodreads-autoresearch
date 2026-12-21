"""Verify scores and thresholds, then resample by work against the first reference."""
import io
import json
import sys
import zipfile

import numpy as np

from evaluate import ROOT, read, report
from holdout import validate
from summarize import rank_auc
from uncertainty import paired_intervals


def analyze(path):
    with zipfile.ZipFile(path) as z:
        plan=json.loads(z.read('plan.json'))
        part,names=plan['part'],plan['names']
        validate(part,names)
        if plan['digest']!=json.loads((ROOT/'audit.json').read_text())[part]['sha256']:
            raise ValueError('split mismatch')
        rows=read(part)
        truth=np.array([r['y'] for r in rows],dtype=bool)
        scores,results={},{}
        for name in names:
            data=np.load(io.BytesIO(z.read(name+'.npz')),allow_pickle=False)
            cut=float(data['cut'])
            if cut!=float(np.load(ROOT/(name+'.npz'))['cut']):
                raise ValueError('threshold changed')
            s=scores[name]=data['scores']
            m=results[name]=report(rows,s,cut)
            np.testing.assert_allclose(m['auc'],rank_auc(truth,s))
            tp=int((truth & (s>=cut)).sum())
            fp=int((~truth & (s>=cut)).sum())
            m.update(tp=tp,fp=fp,fn=int(truth.sum()-tp),tn=int((~truth).sum()-fp),
                     p50=float(data['p50_ms']),p95=float(data['p95_ms']),size=int(data['bytes']))
        intervals=paired_intervals([r['work'] for r in rows],truth,scores)
        for k,v in results.items():
            v.update(intervals[k])
            print(k,v)
        (ROOT/(part+'-metrics.json')).write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    analyze(sys.argv[1])
