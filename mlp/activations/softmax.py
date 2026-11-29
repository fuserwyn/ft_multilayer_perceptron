import numpy as np


from .activation import Activation


class Softmax(Activation):
    def __call__(self, z):
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)
