import unittest

from confirmation import FINALISTS, REFERENCE, replications, select


class Selection(unittest.TestCase):
    def setUp(self):
        names = [REFERENCE, *FINALISTS, *(n for n, _ in replications(FINALISTS))]
        self.metrics = {n: dict(auc=.8, recall=.3, fpr=.05, p50=10) for n in names}
        self.metrics[REFERENCE]["auc"] = .99
        for name in names:
            if name.startswith("masked"):
                self.metrics[name].update(auc=.799, p50=7)

    def test_latency_breaks_exploratory_tie(self):
        self.assertEqual(select(self.metrics)[0], FINALISTS[1])

    def test_mean_outranks_latency_outside_margin(self):
        self.metrics[FINALISTS[0]]["auc"] = .81
        self.assertEqual(select(self.metrics)[0], FINALISTS[0])

    def test_incomplete_rejected(self):
        del self.metrics[REFERENCE]
        with self.assertRaises(ValueError):
            select(self.metrics)
