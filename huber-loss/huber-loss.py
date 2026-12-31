import numpy as np

def huber_loss(y_true: list, y_pred: list, delta: float = 1.0) -> float:
    """
    Returns the loss as a float.
    """
    y_ = np.asarray(y_true, dtype=float)
    prob = np.asarray(y_pred, dtype=float)

    er = np.abs(y_ - prob)

    loss = np.where(
        er <= delta,
        0.5 * (er ** 2),
        delta * er - 0.5 * (delta ** 2)
    )
    return float(np.mean(loss))