import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import held
from run import study


class Design(unittest.TestCase):
    def test_confirmation_schedule(self):
        picks = ['context-pair','losses-focal','adapters-last']
        self.assertEqual(held.names_for('confirm',picks)[:4],held.names_for('test',picks))
        self.assertEqual(len(held.names_for('confirm',picks)),12)
        for bad in (picks[::-1],picks[:1],['context-solo',*picks[1:]]):
            with self.assertRaises(ValueError):
                held.names_for('test',bad)

    def test_seal(self):
        with tempfile.TemporaryDirectory() as d, patch.object(held,'DATA',Path(d)):
            picks = ['context-pair','losses-focal','adapters-last']
            for name in held.names_for('confirm',picks):
                for ext in ('.pt','.json','.npz'):
                    (Path(d)/(name+ext)).touch()
            with self.assertRaises(ValueError):
                held.lock('test',picks)
            held.lock('confirm',picks)
            (Path(d)/'confirm-report.json').write_text('{}')
            held.lock('test',picks)
            (Path(d)/'context-solo-42.pt').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                held.lock('test',picks)

    def test_target_pool(self):
        x = torch.tensor([[[1.],[3.],[50.],[100.]]])
        w = torch.tensor([[[1.],[1.],[1.],[0.]]])
        seg = torch.tensor([[0,0,1,0]])
        self.assertEqual(study('context').pool(x,w,seg,'target').item(),2.)

    def test_loss_gradients(self):
        recipe = study('losses')
        for variant in recipe.IDS:
            x = torch.tensor([-2.,3.,.2,-.1],requires_grad=True)
            y = torch.tensor([0.,1.,0.,1.])
            loss = recipe.loss(x,y,variant)
            loss.backward()
            self.assertTrue(torch.isfinite(x.grad).all())

    def test_low_rank_start(self):
        base = torch.nn.Linear(8,8).requires_grad_(False)
        x = torch.rand(3,8)
        update = study('adapters').Update(base,4)
        torch.testing.assert_close(update(x),base(x))


if __name__ == '__main__':
    unittest.main()
