import numpy as np

from helpers import ROOT  # noqa: F401
from mlp import MLP, EarlyStopping


class TestEarlyStopping:
    def test_stops_after_patience_epochs_without_improvement(self):
        model = MLP([2, 3, 3, 2])
        early = EarlyStopping(patience=2)
        assert early.update(1, 0.5, model) is False
        assert early.update(2, 0.4, model) is False
        assert early.update(3, 0.45, model) is False
        assert early.update(4, 0.41, model) is True
        assert early.best_epoch == 2 and early.best == 0.4

    def test_improvement_resets_the_counter(self):
        model = MLP([2, 3, 3, 2])
        early = EarlyStopping(patience=2)
        early.update(1, 0.5, model)
        early.update(2, 0.6, model)
        early.update(3, 0.3, model)
        assert early.wait == 0 and early.best_epoch == 3

    def test_patience_zero_never_stops(self):
        model = MLP([2, 3, 3, 2])
        early = EarlyStopping(patience=0)
        early.update(1, 0.1, model)
        assert not any(early.update(e, 1.0, model) for e in range(2, 50))

    def test_restore_gives_back_best_weights(self):
        model = MLP([2, 3, 3, 2], seed=0)
        early = EarlyStopping(patience=1)
        early.update(1, 0.1, model)
        best = [W.copy() for W in model.W]
        model.W = [W + 1.0 for W in model.W]
        early.restore(model)
        assert all(np.array_equal(a, b) for a, b in zip(best, model.W))
