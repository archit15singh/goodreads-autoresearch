"""Run from repository root after bash prepare.sh. Rebuild the prior exclusion set."""
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare import ROOT, MARKUP, keys, WARNING, digest

OUT = ROOT / 'cycle2'
SIZES = dict(train=50000, search=40000, confirm=50000, test=80000)


def old_works(mapping):
    blocked = set()
    for part in SIZES:
        with gzip.open(ROOT / (part+'.gz')) as f:
            blocked.update(r['work'] for r in json.load(f))
    # Superset of all reviews sampled for the earlier secondary comparison.
    order = np.random.default_rng(42).permutation(1378033)
    end = len(order)//5
    used = set(order[:14000]) | set(order[end:end+24000])
    with gzip.open(ROOT/'reviews.gz') as f:
        for i, line in enumerate(f):
            if i in used:
                blocked.add(mapping.get(json.loads(line)['book_id']))
    assert i+1 == len(order)
    return blocked


def prepare():
    OUT.mkdir(exist_ok=True)
    with gzip.open(ROOT/'map.gz','rt') as f:
        mapping = dict(r.split() for r in f)
    blocked = old_works(mapping)
    pools = {p: [] for p in SIZES}
    with gzip.open(ROOT/'reviews.gz') as f:
        for line in f:
            r = json.loads(line)
            work = mapping.get(r['book_id'])
            if work and work not in blocked:
                slot = int(digest('next/'+work),16)%10
                part = (['train']*4+['search']*2+['confirm']*2+['test']*2)[slot]
                pools[part].append((digest('next/'+r['review_id']), work, line))
    del mapping
    prior, reviews, users = set(), set(), set()
    audit = {}
    for part, limit in SIZES.items():
        rows, current, works = [], set(), set()
        for _, work, line in sorted(pools[part]):
            if len(rows) >= limit:
                break
            assert work not in blocked
            r = json.loads(line)
            if r['review_id'] in reviews:
                continue
            reviews.add(r['review_id'])
            if part == 'train':
                users.add(r['user_id'])
            history = []
            for index, (y, text) in enumerate(r['review_sentences']):
                text = ' '.join(MARKUP.sub(' ',text).split())
                fingerprints = set(map(hash, keys(text)))
                if not fingerprints or not prior.isdisjoint(fingerprints):
                    history.clear()
                    continue
                current.update(fingerprints)
                works.add(work)
                rows.append(dict(work=work,review=r['review_id'],index=index,
                                 text=text,prev=history[-3:],y=y,known=r['user_id'] in users,
                                 warning=bool(WARNING.search(text))))
                history.append(text)
        assert len(rows) >= limit and len(works) >= 200
        blocked.update(works)
        prior.update(current)
        raw = json.dumps(rows,separators=(',',':')).encode()
        audit[part] = dict(n=len(rows),works=len(works),positive=sum(x['y'] for x in rows),
                           sha256=hashlib.sha256(raw).hexdigest())
        print(part,audit[part],flush=True)
        with gzip.open(OUT/(part+'.gz'),'wb') as f:
            f.write(raw)
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')


if __name__ == '__main__':
    prepare()
