import numpy as np

_tanh = np.tanh
_mul = np.multiply

def sigmoid(x):
    out = _mul(x, 0.5)
    try:
        _tanh(out, out)
        out *= 0.5
        out += 0.5
        return out
    except TypeError:
        return 0.5 + 0.5 * _tanh(out)