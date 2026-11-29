import numpy as np


class HeUniform:
    def __call__(self, n_in, n_out, rng):
        limit = np.sqrt(6.0 / n_in)
        return rng.uniform(-limit, limit, (n_in, n_out))
