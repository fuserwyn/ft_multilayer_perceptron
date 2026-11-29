from .adam import Adam
from .sgd import SGD

OPTIMIZERS = {
    'sgd': SGD,
    'adam': Adam,
}

__all__ = ['Adam', 'OPTIMIZERS', 'SGD']
