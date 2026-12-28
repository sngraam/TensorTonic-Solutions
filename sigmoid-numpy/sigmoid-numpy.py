import numpy as np

_tanh = np.tanh
_mul = np.multiply

def sigmoid(x):
    return 0.5 + 0.5 * _tanh(_mul(x, 0.5))