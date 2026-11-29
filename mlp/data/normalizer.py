import numpy as np


class Normalizer:
    def __init__(self, n_features):
        self.mean = np.zeros(n_features)
        self.std = np.ones(n_features)

    def fit(self, X):
        self.mean = X.mean(axis=0)
        std = X.std(axis=0)
        self.std = np.where(std == 0, 1.0, std)

    def transform(self, X):
        return (X - self.mean) / self.std
