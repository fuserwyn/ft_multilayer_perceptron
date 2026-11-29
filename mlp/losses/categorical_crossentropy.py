import numpy as np


class CategoricalCrossentropy:
    EPS = 1e-15

    def __call__(self, Y, P):
        P = np.clip(P, self.EPS, 1.0)
        return float(-np.mean(np.sum(Y * np.log(P), axis=1)))
