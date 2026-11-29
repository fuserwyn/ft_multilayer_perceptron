from .he_normal import HeNormal
from .he_uniform import HeUniform
from .xavier_uniform import XavierUniform

INITIALIZERS = {
    'heUniform': HeUniform(),
    'heNormal': HeNormal(),
    'xavierUniform': XavierUniform(),
}
WEIGHT_INITS = list(INITIALIZERS)

__all__ = ['HeNormal', 'HeUniform', 'INITIALIZERS', 'WEIGHT_INITS', 'XavierUniform']
