import numpy as np

from helpers import ROOT, numeric_derivative  # noqa: F401
from mlp import ReLU, Sigmoid, Softmax, Tanh


class TestActivations:
    Z = np.array([-3.0, -0.5, 0.5, 2.0])

    def test_relu_values_and_derivative(self):
        relu = ReLU()
        assert np.array_equal(relu(np.array([-2.0, 0.0, 3.0])), [0.0, 0.0, 3.0])
        assert np.allclose(relu.derivative(self.Z), numeric_derivative(relu, self.Z))

    def test_tanh_values_and_derivative(self):
        tanh = Tanh()
        assert tanh(0.0) == 0.0
        assert np.allclose(tanh(self.Z), -tanh(-self.Z))  # odd function
        assert np.allclose(tanh.derivative(self.Z), numeric_derivative(tanh, self.Z), atol=1e-8)

    def test_sigmoid_range_and_symmetry(self):
        s = Sigmoid()(np.linspace(-50, 50, 101))
        assert np.all((s >= 0) & (s <= 1))
        assert np.allclose(s + s[::-1], 1.0)  # sigmoid(-z) = 1 - sigmoid(z)

    def test_softmax_is_shift_invariant(self):
        softmax = Softmax()
        Z = np.random.default_rng(0).normal(size=(4, 3))
        assert np.allclose(softmax(Z), softmax(Z + 123.0))

    def test_softmax_rows_are_independent(self):
        softmax = Softmax()
        Z = np.array([[0.0, 0.0], [10.0, -10.0]])
        P = softmax(Z)
        assert np.allclose(P[0], [0.5, 0.5])
        assert np.allclose(P[1], softmax(Z[1:2])[0])
        assert np.isfinite(softmax(np.array([[1e6, -1e6]]))).all()
