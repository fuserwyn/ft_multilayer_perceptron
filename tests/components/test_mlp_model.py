import os
import tempfile

import numpy as np

from helpers import ROOT  # noqa: F401
from mlp import MLP, Dataset, ReLU


class TestMLP:
    def test_rejects_bad_configuration(self):
        bad = [
            dict(layer_sizes=[3, 2]),
            dict(layer_sizes=[3, 4, 2], activation='nope'),
            dict(layer_sizes=[3, 4, 2], weights_init='nope'),
            dict(layer_sizes=[3, 4, 2], optimizer='nope'),
        ]
        for kwargs in bad:
            try:
                MLP(**kwargs)
            except ValueError:
                continue
            raise AssertionError(f'MLP({kwargs}) should raise ValueError')

    def test_hidden_layers_use_chosen_activation(self):
        model = MLP([3, 4, 4, 2], activation='relu')
        assert all(isinstance(layer.activation, ReLU) for layer in model.layers[:-1])
        assert model.layers[-1].output and not any(l.output for l in model.layers[:-1])

    def test_predict_outputs(self):
        model = MLP([3, 5, 5, 2], seed=0)
        X = np.random.default_rng(0).normal(size=(10, 3))
        P = model.predict_proba(X)
        pred = model.predict(X)
        assert np.allclose(P.sum(axis=1), 1.0)
        assert pred.shape == (10,) and set(np.unique(pred)) <= {0, 1}
        assert np.array_equal(pred, P.argmax(axis=1))

    def test_different_seeds_give_different_weights(self):
        a, b = MLP([3, 4, 4, 2], seed=1), MLP([3, 4, 4, 2], seed=2)
        assert not np.allclose(a.W[0], b.W[0])

    def test_output_gradient_is_p_minus_y(self):
        model = MLP([3, 4, 4, 2], seed=0)
        X = np.random.default_rng(0).normal(size=(6, 3))
        Y = Dataset.encode(np.array([0, 1, 1, 0, 1, 0]))
        P = model.forward(X)
        dW, db = model.backward(Y)
        assert np.allclose(db[-1], ((P - Y) / 6).sum(axis=0))

    def test_sgd_step_is_w_minus_lr_grad(self):
        model = MLP([3, 4, 4, 2], seed=0)
        X = np.random.default_rng(0).normal(size=(6, 3))
        Y = Dataset.encode(np.array([0, 1, 1, 0, 1, 0]))
        before_W = [W.copy() for W in model.W]
        before_b = [b.copy() for b in model.b]
        model.forward(X)
        dW, db = model.backward(Y)
        model.step(dW, db, 0.1)
        for W0, W1, g in zip(before_W, model.W, dW):
            assert np.allclose(W1, W0 - 0.1 * g)
        for b0, b1, g in zip(before_b, model.b, db):
            assert np.allclose(b1, b0 - 0.1 * g)

    def test_saved_file_contains_topology(self):
        model = MLP([3, 6, 5, 2], activation='tanh', weights_init='xavierUniform', optimizer='adam')
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'm.npz')
            model.save(path, extra={'epochs': 7})
            loaded = MLP.load(path)
        t = loaded.topology
        assert t['layer_sizes'] == [3, 6, 5, 2]
        assert t['activation'] == 'tanh' and t['output_activation'] == 'softmax'
        assert t['weights_init'] == 'xavierUniform' and t['optimizer'] == 'adam'
        assert t['classes'] == ['B', 'M'] and t['training'] == {'epochs': 7}

    def test_load_restores_normalization(self):
        model = MLP([2, 3, 3, 2])
        model.fit_normalization(np.array([[1.0, 10.0], [3.0, 30.0]]))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'm.npz')
            model.save(path)
            loaded = MLP.load(path)
        assert np.allclose(loaded.mean, [2.0, 20.0]) and np.allclose(loaded.std, [1.0, 10.0])
