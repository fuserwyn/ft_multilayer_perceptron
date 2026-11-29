import numpy as np

from helpers import ROOT  # noqa: F401
from mlp import BinaryCrossentropy, CategoricalCrossentropy


class TestLosses:
    def test_categorical_known_value(self):
        Y = np.array([[1.0, 0.0], [0.0, 1.0]])
        P = np.array([[0.5, 0.5], [0.5, 0.5]])
        assert np.isclose(CategoricalCrossentropy()(Y, P), np.log(2))

    def test_binary_known_value(self):
        assert np.isclose(BinaryCrossentropy()(np.array([1]), np.array([0.25])), -np.log(0.25))

    def test_no_infinity_on_certain_mistakes(self):
        assert np.isfinite(BinaryCrossentropy()(np.array([1, 0]), np.array([0.0, 1.0])))
        assert np.isfinite(CategoricalCrossentropy()(np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])))

    def test_loss_is_never_negative(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 50)
        p = rng.uniform(size=50)
        assert BinaryCrossentropy()(y, p) >= 0

    def test_confident_mistake_costs_more(self):
        bce = BinaryCrossentropy()
        y = np.array([1])
        assert bce(y, np.array([0.01])) > bce(y, np.array([0.4])) > bce(y, np.array([0.9]))
