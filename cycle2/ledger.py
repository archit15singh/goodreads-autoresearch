"""Print a private worker's development scores as a public aggregate table."""
import json
from pathlib import Path

import numpy as np
from run import DATA, read, stats, threshold


def summarize():
    rows = read('search')
    y = [r['y'] for r in rows]
    lines = []
    for path in sorted(DATA.glob('*-42.json')):
        m = json.loads(path.read_text())
        f = np.load(path.with_suffix('.npz'))
        s = f['scores']
        assert np.isfinite(f['losses']).all() and len(f['losses'])==782
        cut = threshold(y,s)
        assert cut==m['cut']
        for key, value in stats(rows,s,cut).items():
            np.testing.assert_allclose(m[key],value)
        lines.append(m)
    print('|Variant|AUC|AP|Recall|FPR|Train s|MiB|Trainable|Skipped|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for m in sorted(lines,key=lambda x:-x['auc']):
        print('|'+m['name'][:-3]+'|'+
              '|'.join(f'{m[k]:.5f}' for k in ('auc','ap','recall','fpr'))+'|'+
              '|'.join(str(m[k]) for k in ('seconds','peak_mib','trainable','skipped'))+'|')


if __name__=='__main__':
    summarize()
