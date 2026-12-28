import numpy as np

_exp = np.exp
_neg = np.negative

def sigmoid(x):
    return 1.0 / (1.0 + _exp(_neg(x)))