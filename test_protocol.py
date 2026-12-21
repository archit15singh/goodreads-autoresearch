import unittest
import numpy as np

from prepare import split, keys, MARKUP
from evaluate import threshold, report


class Protocol(unittest.TestCase):
    def test_work(self):
        self.assertEqual(split('42'),split('42'))
        self.assertEqual(len({split(str(i)) for i in range(1000)}),4)

    def test_duplicates(self):
        text='One two three four five six seven eight nine ten'
        self.assertTrue(set(keys(text)) & set(keys('Hello '+text.upper()+'!')))

    def test_tags(self):
        self.assertEqual(MARKUP.sub('', '[spoiler]a[/spoiler]'), 'a')

    def test_ties(self):
        y=[0]*20+[1,1]
        scores=np.array([0]*18+[1,1,1,2])
        cut=threshold(y,scores)
        self.assertEqual(cut,2)
        rows=[dict(review=i,y=v,known=False,warning=False) for i,v in enumerate(y)]
        m=report(rows,scores,cut)
        self.assertEqual(m['fpr'],0)
        self.assertEqual(m['recall'],.5)
        self.assertEqual(m['missed_reviews'],.5)
        self.assertGreater(m['auc'],.9)
        with self.assertRaises(ValueError):
            report(rows,[float('nan')]*len(y),cut)

    def test_paired(self):
        from uncertainty import paired_intervals
        groups=['a','a','b','b']
        labels=[0,1,1,0]
        scores={'tie':[1,1,1,1],'perfect':labels,'reverse':[1,0,0,1]}
        result=paired_intervals(groups,labels,scores,draws=50)
        self.assertEqual(result['tie']['ci'],[.5,.5])
        self.assertEqual(result['perfect']['delta_ci'],[.5,.5])
        self.assertEqual(result['reverse']['ci'],[0.,0.])

    def test_import_rejects_stale_split(self):
        import tempfile
        import zipfile
        from pathlib import Path
        from unittest.mock import patch
        from import_scores import ingest
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            (folder/'audit.json').write_text('{"search":{"sha256":"expected"}}')
            with zipfile.ZipFile(folder/'stale.zip','w') as z:
                z.writestr('split.sha256','wrong')
            with patch('import_scores.read',return_value=[]),patch('import_scores.ROOT',folder):
                with self.assertRaisesRegex(ValueError,'foreign validation manifest'):
                    ingest(folder/'stale.zip')

    def test_adapter(self):
        import torch
        from adapter import LowRank
        base=torch.nn.Linear(12,36)
        x=torch.randn(2,5,12)
        layer=LowRank(base)
        torch.testing.assert_close(layer(x),base(x))
        layer(x).square().mean().backward()
        self.assertIsNone(base.weight.grad)
        self.assertGreater(layer.up.weight.grad.norm().item(),0)
