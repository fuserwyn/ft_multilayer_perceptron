import numpy as np


class BinaryCrossentropy:
    EPS = 1e-15

    def __call__(self, y, p):
        p = np.clip(p, self.EPS, 1.0 - self.EPS)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
