import numpy as np

from helpers import ROOT  # noqa: F401
from mlp.initializers import INITIALIZERS


class TestInitializers:
    def test_shapes(self):
        rng = np.random.default_rng(0)
        for name, init in INITIALIZERS.items():
            assert init(30, 24, rng).shape == (30, 24), name

    def test_uniform_bounds(self):
        rng = np.random.default_rng(0)
        he = INITIALIZERS['heUniform'](50, 40, rng)
        xavier = INITIALIZERS['xavierUniform'](50, 40, rng)
        assert np.abs(he).max() <= np.sqrt(6 / 50)
        assert np.abs(xavier).max() <= np.sqrt(6 / 90)

    def test_he_normal_std(self):
        W = INITIALIZERS['heNormal'](200, 400, np.random.default_rng(0))
        assert abs(W.std() - np.sqrt(2 / 200)) < 0.005
        assert abs(W.mean()) < 0.005

    def test_not_all_equal(self):
        # equal weights would keep every neuron of a layer identical (symmetry problem)
        for name, init in INITIALIZERS.items():
            W = init(10, 10, np.random.default_rng(1))
            assert len(np.unique(W)) == W.size, name
