import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mlp import MLP, CategoricalCrossentropy, Dataset  # noqa: E402


class GradientCheck:
    def __init__(self, activation):
        self.activation = activation
        self.loss = CategoricalCrossentropy()

    def run(self):
        rng = np.random.default_rng(1)
        model = MLP([4, 5, 3, 2], activation=self.activation, seed=1)
        X = rng.normal(size=(6, 4))
        Y = Dataset.encode(rng.integers(0, 2, 6))

        model.forward(X)
        dW, db = model.backward(Y)

        eps = 1e-6
        for params, grads in ((model.W, dW), (model.b, db)):
            for P, G in zip(params, grads):
                num = np.zeros_like(P)
                for idx in np.ndindex(P.shape):
                    old = P[idx]
                    P[idx] = old + eps
                    plus = self.loss(Y, model.forward(X))
                    P[idx] = old - eps
                    minus = self.loss(Y, model.forward(X))
                    P[idx] = old
                    num[idx] = (plus - minus) / (2 * eps)
                rel = np.linalg.norm(G - num) / max(np.linalg.norm(G) + np.linalg.norm(num), 1e-12)
                assert rel < 1e-6, f'{self.activation}: gradient mismatch, relative error {rel:.2e}'
