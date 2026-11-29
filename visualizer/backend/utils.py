import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STATIC = os.path.join(ROOT, 'visualizer', 'static')
DATA = os.path.join(ROOT, 'data', 'data.csv')


def histogram(values, edges):
    counts, _ = np.histogram(values, bins=edges)
    return counts.tolist()


def rounded(a, digits=5):
    return np.round(np.asarray(a, dtype=float), digits).tolist()
