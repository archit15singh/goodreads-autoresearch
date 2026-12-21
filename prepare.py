"""Deterministic whole-review sampling across disjoint works."""
import gzip
import hashlib
import heapq
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path('.private')
SIZES = dict(train=50000, search=80000, confirm=80000, test=80000)
MARKUP = re.compile(r'<[^>]{1,150}>|\[/?spoilers?\]|\(?(?:view|hide) spoilers?\)?', re.I)
WARNING = re.compile(r'\bspoilers?\b', re.I)


def digest(s):
    return hashlib.sha256(('42:'+s).encode()).hexdigest()


def split(work):
    return (['train']*7+['search','confirm','test'])[int(digest(work),16)%10]


def keys(text):
    words = re.findall(r'\w+', text.casefold())
    if words:
        yield ' '.join(words)
        if len(words)>10:
            for i in range(len(words)-9):
                yield ' '.join(words[i:i+10])


def prepare():
    with gzip.open(ROOT/'map.gz','rt') as file:
        mapping = dict(line.split() for line in file)
    pools = {s:[] for s in SIZES}
    audit = Counter()
    with gzip.open(ROOT/'reviews.gz') as file:
        for line in file:
            r = json.loads(line)
            audit['reviews'] += 1
            if not all(r.get(k) for k in ('review_id','user_id','book_id','review_sentences')):
                audit['missing'] += 1
                continue
            work = mapping.get(str(r['book_id']))
            if not work:
                audit['unmapped'] += 1
                continue
            pool = pools[split(work)]
            item = (-int(digest(r['review_id']),16),work,line)
            if len(pool)<14000:
                heapq.heappush(pool,item)
            elif item>pool[0]:
                heapq.heapreplace(pool,item)
    del mapping
    seen, reviews, users, works = set(), set(), set(), set()
    report = dict(source=dict(audit))
    for part, target in SIZES.items():
        current, groups, rows, counts = set(),set(),[],Counter()
        for _,work,line in sorted(pools[part],reverse=True):
            if len(rows)>=target:
                break
            r=json.loads(line)
            rid, uid = r['review_id'],r['user_id']
            assert work not in works
            if rid in reviews:
                counts['duplicate_review_ids']+=1
                continue
            reviews.add(rid)
            groups.add(work)
            if part=='train':
                users.add(uid)
            history=[]
            for i,(y,text) in enumerate(r['review_sentences']):
                assert y in (0,1)
                text=' '.join(MARKUP.sub(' ',text).split())
                fingerprints=[hash(k) for k in keys(text)]
                if not fingerprints or any(k in seen for k in fingerprints):
                    counts['quarantined']+=1
                    history=[]
                    continue
                current.update(fingerprints)
                rows.append(dict(work=work,review=rid,index=i,position=i/(i+10),
                                 text=text,prev=history[-3:],y=y,known=uid in users,
                                 warning=bool(WARNING.search(text))))
                history.append(text)
        assert not current.intersection(seen)
        seen.update(current)
        works.update(groups)
        counts.update(sentences=len(rows),positive=sum(x['y'] for x in rows),
                      works=len(groups),known_reviewer_rows=sum(x['known'] for x in rows),
                      warnings=sum(x['warning'] for x in rows))
        content=json.dumps(rows,separators=(',',':')).encode()
        report[part]=dict(**counts,sha256=hashlib.sha256(content).hexdigest())
        print(part,report[part],flush=True)
        with gzip.open(ROOT/(part+'.gz'),'wb') as f:
            f.write(content)
    (ROOT/'audit.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    prepare()
