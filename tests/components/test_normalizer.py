import numpy as np

from helpers import ROOT  # noqa: F401
from mlp import Normalizer


class TestNormalizer:
    def test_fit_gives_zero_mean_unit_std(self):
        X = np.random.default_rng(0).normal(50, 7, size=(100, 4))
        n = Normalizer(4)
        n.fit(X)
        Xn = n.transform(X)
        assert np.allclose(Xn.mean(axis=0), 0, atol=1e-12)
        assert np.allclose(Xn.std(axis=0), 1)

    def test_constant_column_has_no_nan(self):
        X = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
        n = Normalizer(2)
        n.fit(X)
        Xn = n.transform(X)
        assert np.isfinite(Xn).all()
        assert np.allclose(Xn[:, 1], 0)

    def test_transform_uses_training_statistics(self):
        n = Normalizer(1)
        n.fit(np.array([[0.0], [2.0]]))     # mean 1, std 1
        assert np.allclose(n.transform(np.array([[3.0]])), [[2.0]])
