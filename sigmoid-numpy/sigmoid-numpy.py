import numpy as np

_neg  = np.negative
_exp  = np.exp
_tanh = np.tanh
_rec  = np.reciprocal
_arr  = np.array
_f64  = np.float64
_nd   = np.ndarray

def sigmoid(x):
    t = type(x)
    if t is float or t is int:
        return 0.5 + 0.5 * _tanh(0.5 * x)
    if t is _nd:
        return 1.0 / (1.0 + _exp(-x))
    out = _arr(x, _f64)
    _neg(out, out)
    _exp(out, out)
    out += 1.0
    _rec(out, out)
    return out