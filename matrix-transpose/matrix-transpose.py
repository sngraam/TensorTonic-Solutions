import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    arr = np.asarray(A)
    N, M = arr.shape 
    out = np.empty((M, N), dtype=arr.dtype)

    for i in range(N):
        out[:, i] = arr[i]
            
    return out