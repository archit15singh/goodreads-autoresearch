import time

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from evaluate import read, save_search, ROOT


def inputs(rows,depth):
    return [' '.join((x['prev'][-depth:] if depth else [])+[x['text']]) for x in rows]


def run():
    train, val=read('train'),read('search')
    labels=[x['y'] for x in train]
    save_search('prior',val,np.full(len(val),np.mean(labels)))
    save_search('position',val,np.array([x['position'] for x in val]))
    with threadpool_limits(limits=2):
        for name,analyzer,grams,depth in [('word','word',(1,2),0),('char','char_wb',(3,5),0),
                                          ('word-prev','word',(1,2),1)]:
            model=make_pipeline(TfidfVectorizer(analyzer=analyzer,ngram_range=grams,
                                min_df=3,max_features=80000,sublinear_tf=True),
                                LogisticRegression(C=4,max_iter=500,random_state=42))
            start=time.monotonic()
            model.fit(inputs(train,depth),labels)
            elapsed=time.monotonic()-start
            scores=model.decision_function(inputs(val,depth))
            path=ROOT/(name+'.joblib')
            joblib.dump(model,path)
            sample=inputs(val[:100],depth)
            np.testing.assert_allclose(joblib.load(path).decision_function(sample),scores[:100])
            save_search(name,val,scores,fit_seconds=round(elapsed,2))


if __name__=='__main__':
    run()
