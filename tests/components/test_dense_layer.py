import numpy as np

from helpers import ROOT  # noqa: F401
from mlp import DenseLayer, Sigmoid
from mlp.initializers import INITIALIZERS


class TestDenseLayer:
    def make(self, output=False):
        return DenseLayer(4, 3, Sigmoid(), INITIALIZERS['heUniform'], np.random.default_rng(0), output)

    def test_forward_is_weighted_sum_then_activation(self):
        layer = self.make()
        layer.b = np.array([[0.1, -0.2, 0.3]])
        X = np.random.default_rng(1).normal(size=(5, 4))
        A = layer.forward(X)
        assert np.allclose(layer.Z, X @ layer.W + layer.b)
        assert np.allclose(A, Sigmoid()(layer.Z))

    def test_output_layer_uses_softmax(self):
        layer = self.make(output=True)
        A = layer.forward(np.random.default_rng(1).normal(size=(5, 4)))
        assert np.allclose(A.sum(axis=1), 1.0)

    def test_backward_shapes_and_values(self):
        layer = self.make()
        X = np.random.default_rng(2).normal(size=(5, 4))
        layer.forward(X)
        dZ = np.random.default_rng(3).normal(size=(5, 3))
        dW, db, dA_prev = layer.backward(dZ)
        assert dW.shape == layer.W.shape and db.shape == layer.b.shape and dA_prev.shape == X.shape
        assert np.allclose(dW, X.T @ dZ)
        assert np.allclose(db, dZ.sum(axis=0))
        assert np.allclose(dA_prev, dZ @ layer.W.T)
