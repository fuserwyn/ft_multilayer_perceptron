import numpy as np


class HeNormal:
    def __call__(self, n_in, n_out, rng):
        return rng.normal(0.0, np.sqrt(2.0 / n_in), (n_in, n_out))
