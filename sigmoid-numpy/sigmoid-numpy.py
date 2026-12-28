import numpy as np

_tanh = np.tanh
_mul  = np.multiply
_nd   = np.ndarray

def sigmoid(x):
    t = type(x)
    if t is _nd or t is float or t is int:
        return 0.5 + 0.5 * _tanh(0.5 * x)
    return 0.5 + 0.5 * _tanh(_mul(x, 0.5))