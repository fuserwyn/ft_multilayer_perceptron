import numpy as np

from helpers import ROOT  # noqa: F401
from mlp import MLP, SGD, Adam


class TestOptimizers:
    def test_adam_first_step_has_size_lr(self):
        # after bias correction the first Adam update is lr * sign(grad) (up to eps)
        model = MLP([2, 3, 3, 2], optimizer='adam', seed=0)
        before = [W.copy() for W in model.W]
        dW = [np.full_like(W, 0.37) for W in model.W]
        db = [np.full_like(b, -2.0) for b in model.b]
        b_before = [b.copy() for b in model.b]
        model.step(dW, db, 0.01)
        for W0, W1 in zip(before, model.W):
            assert np.allclose(W0 - W1, 0.01, atol=1e-6)
        for b0, b1 in zip(b_before, model.b):
            assert np.allclose(b1 - b0, 0.01, atol=1e-6)

    def test_adam_keeps_state_between_steps(self):
        opt = Adam()
        model = MLP([2, 3, 3, 2], seed=0)
        grads = ([np.ones_like(W) for W in model.W], [np.ones_like(b) for b in model.b])
        opt.step(model.layers, *grads, 0.01)
        opt.step(model.layers, *grads, 0.01)
        assert opt.t == 2 and opt.ready

    def test_sgd_with_zero_gradient_changes_nothing(self):
        model = MLP([2, 3, 3, 2], seed=0)
        before = [W.copy() for W in model.W]
        SGD().step(model.layers, [np.zeros_like(W) for W in model.W],
                   [np.zeros_like(b) for b in model.b], 1.0)
        assert all(np.array_equal(a, b) for a, b in zip(before, model.W))
