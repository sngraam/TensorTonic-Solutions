import numpy as np

def sigmoid(x):
    print("b:", x)
    x = np.asarray(x, dtype=float)
    print("after:",x)
    return 1 / (1 + np.exp(-x))