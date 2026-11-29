import numpy as np


from .activation import Activation


class Sigmoid(Activation):
    def __call__(self, z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    def derivative(self, z):
        s = self(z)
        return s * (1.0 - s)
