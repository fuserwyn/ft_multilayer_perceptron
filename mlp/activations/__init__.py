from .activation import Activation
from .relu import ReLU
from .sigmoid import Sigmoid
from .softmax import Softmax
from .tanh import Tanh

ACTIVATIONS = {
    'sigmoid': Sigmoid(),
    'relu': ReLU(),
    'tanh': Tanh(),
}

__all__ = ['ACTIVATIONS', 'Activation', 'ReLU', 'Sigmoid', 'Softmax', 'Tanh']
