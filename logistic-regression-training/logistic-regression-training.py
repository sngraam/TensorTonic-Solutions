import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))



def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    N, D = X.shape

    W = np.zeros(D)
    bais = 0.0 

    for _ in range(steps):
        # 
        z = X @ W + bais
        p = _sigmoid(z)

        # up. grad 
        error = p-y
        grad_w = (X.T@error)/N
        grad_b = np.mean(error)

        # update weight
        W-=lr*grad_w
        bais-=lr*grad_b


    return W, float(bais)
        