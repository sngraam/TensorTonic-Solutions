import numpy as np

def sigmoid(x):
    out = np.array(x, dtype=np.float64, copy=True)
    np.negative(out, out=out)
    np.exp(out, out=out)
    np.add(out, 1.0, out=out)
    np.reciprocal(out, out=out)
    return out
