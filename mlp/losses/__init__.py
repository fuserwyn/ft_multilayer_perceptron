from .binary_crossentropy import BinaryCrossentropy
from .categorical_crossentropy import CategoricalCrossentropy

LOSSES = {
    'categoricalCrossentropy': CategoricalCrossentropy(),
}

__all__ = ['BinaryCrossentropy', 'CategoricalCrossentropy', 'LOSSES']
