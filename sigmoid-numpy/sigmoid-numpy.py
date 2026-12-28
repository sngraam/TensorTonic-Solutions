import numpy as np

_arr = np.array
_neg = np.negative
_exp = np.exp
_rec = np.reciprocal
_f64 = np.float64

def sigmoid(x):
    out = _arr(x, _f64)
    _neg(out, out)
    _exp(out, out)
    out += 1.0
    _rec(out, out)
    return out