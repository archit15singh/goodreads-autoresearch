"""Report aggregate validation results only, verifying score files independently."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from evaluate import ROOT, read, report


def rank_auc(y,s):
    pos=y.sum()
    return (rankdata(s)[y].sum()-pos*(pos+1)/2)/(pos*(len(y)-pos))


def main():
    rows=read('search')
    truth=np.array([x['y'] for x in rows],dtype=bool)
    lines=['# Search validation', '', 'Frozen sample, seed 42. The final test is excluded.', '',
           '|Trial|ROC-AUC|AP|Recall|FPR|AUC on unseen reviewers|AUC without warning words|',
           '|---|---:|---:|---:|---:|---:|---:|']
    scores=[]
    for path in sorted(ROOT.glob('*.npz')):
        info=json.loads(path.with_suffix('.json').read_text())
        data=np.load(path)
        s,cut=data['scores'],float(data['cut'])
        metrics=report(rows,s,cut)
        np.testing.assert_allclose(rank_auc(truth,s),metrics['auc'])
        for key,value in metrics.items():
            np.testing.assert_allclose(value,info[key])
        if info.get("seed",42)!=42:
            continue
        scores.append((metrics['auc'],path.stem,metrics))
    for _,name,m in sorted(scores,reverse=True):
        lines.append('|'+name+'|'+ '|'.join(f'{m[k]:.4f}' for k in
            ('auc','ap','recall','fpr','auc_without_known','auc_without_warning'))+'|')
    lines.extend(['','## Split audit','','|Split|Sentences|Marked|Works|Quarantined|SHA-256|',
                  '|---|---:|---:|---:|---:|---|'])
    audit=json.loads((ROOT/'audit.json').read_text())
    for part in ('train','search','confirm','test'):
        x=audit[part]
        lines.append(f"|{part}|{x['sentences']}|{x['positive']}|{x['works']}|{x['quarantined']}|{x['sha256']}|")
    Path('RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
