import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import holdout
import json


class Lock(unittest.TestCase):
    def test_rejects_test_sweep(self):
        with self.assertRaises(ValueError):
            holdout.validate('test',['full-0-17-w1','full-1-42-w1'])
        with self.assertRaises(ValueError):
            holdout.validate('test',['full-0-42-w1']*2)

    def test_resume_only_exact_pair(self):
        names=['full-0-42-w1','full-1-42-w1']
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'audit.json').write_text(json.dumps({'test':dict(sha256='fixture')}))
            for name in names:
                for ext in ('.pt','.npz'):
                    (root/(name+ext)).touch()
            with patch.object(holdout,'ROOT',root),patch.object(holdout,'read',return_value=[{}]),\
                    patch.object(holdout,'run',return_value=(np.array([0.1]),{})) as mock:
                for _ in range(2):
                    holdout.evaluate('test',names,root/'out.zip')
                self.assertEqual(mock.call_count,2)
                with self.assertRaisesRegex(ValueError,'already locked'):
                    holdout.evaluate('test',names[::-1],root/'out.zip')

    def test_masked_checkpoint_names(self):
        holdout.validate('test',['full-0-42-w1','masked-1-42-w1'])

    def test_seed_schedule(self):
        from shortlist import replications
        jobs=replications(['masked-1-42-w1','full-1-42-w8'])
        self.assertEqual(len(jobs),6)
        self.assertEqual(jobs[-1][0],'full-1-73-w8')
        self.assertEqual(len(replications(['full-0-42-w1','full-1-42-w1'])),4)

    def test_reveal_threshold_and_escaping(self):
        from demo import render
        html=render(['<em>','hidden'],[-1,0],0)
        self.assertIn('&lt;em&gt;',html)
        self.assertIn('</summary>hidden</details>',html)
        self.assertEqual(html.count('<summary>'),1)

    def test_preview_distinguishes_manual_warning_from_prediction(self):
        from demo import preview
        lines = ["Opening", "Question", "Twist", "End"]
        missed = preview("model", lines, [-1] * 4, 0)
        self.assertIn("Reader warning", missed)
        self.assertNotIn("Possible spoiler", missed)
        caught = preview("model", lines, [-1, -1, 1, -1], 0)
        self.assertNotIn("Reader warning", caught)
        self.assertIn("Possible spoiler", caught)
