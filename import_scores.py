"""Validate private development exports against the local labels before storing."""
import io
import json
import re
import sys
import zipfile

import numpy as np

from evaluate import ROOT, read, report, threshold
from summarize import rank_auc


def ingest(path):
    rows=read('search')
    y=np.array([r['y'] for r in rows],dtype=bool)
    expected=json.loads((ROOT/'audit.json').read_text())['search']['sha256']
    with zipfile.ZipFile(path) as z:
        if z.read('split.sha256').decode()!=expected:
            raise ValueError('foreign validation manifest')
        for filename in z.namelist():
            if not re.fullmatch('[a-z0-9-]+[.]npz',filename):
                continue
            raw=z.read(filename)
            values=np.load(io.BytesIO(raw),allow_pickle=False)
            scores=values['scores']
            cut=threshold(y,scores)
            stats=report(rows,scores,cut)
            np.testing.assert_allclose(stats['auc'],rank_auc(y,scores))
            np.testing.assert_allclose(cut,values['cut'])
            name=filename[:-4]
            info=json.loads(z.read(name+'.json'))
            if info['name']!=name:
                raise ValueError('name mismatch')
            for k,v in stats.items():
                np.testing.assert_allclose(info[k],v)
            if (ROOT/filename).exists():
                np.testing.assert_array_equal(scores,np.load(ROOT/filename)['scores'])
            else:
                (ROOT/filename).write_bytes(raw)
                (ROOT/(name+'.json')).write_text(json.dumps(info))
            print(name,stats)


if __name__=='__main__':
    ingest(sys.argv[1])
