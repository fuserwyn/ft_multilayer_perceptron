import numpy as np


from .activation import Activation


class ReLU(Activation):
    def __call__(self, z):
        return np.maximum(0.0, z)

    def derivative(self, z):
        return (z > 0).astype(float)
