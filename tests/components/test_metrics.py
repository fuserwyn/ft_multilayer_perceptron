import numpy as np

from helpers import ROOT  # noqa: F401
from mlp import Metrics


class TestMetrics:
    def test_perfect_prediction(self):
        m = Metrics([0, 1, 1, 0], [0, 1, 1, 0])
        assert (m['precision'], m['recall'], m['f1']) == (1.0, 1.0, 1.0)

    def test_no_positive_prediction_does_not_divide_by_zero(self):
        m = Metrics([1, 1, 0], [0, 0, 0])
        assert (m['tp'], m['fn'], m['tn']) == (0, 2, 1)
        assert (m['precision'], m['recall'], m['f1']) == (0.0, 0.0, 0.0)

    def test_precision_recall_differ(self):
        m = Metrics([1, 1, 1, 0], [1, 0, 0, 0])
        assert m['precision'] == 1.0
        assert np.isclose(m['recall'], 1 / 3)
        assert np.isclose(m['f1'], 0.5)
