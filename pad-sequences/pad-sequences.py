import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = 0 for an empty batch. Otherwise use max_len or, if omitted, the longest sequence length.
    """
    if len(seqs) == 0:
        return np.empty((0, 0), dtype=int)

    N = len(seqs)
    L = max_len if max_len is not None else max(len(s) for s in seqs)

    out = np.full((N, L), pad_value, dtype=int)
    for i, seq in enumerate(seqs):
        t_l=min(len(seq), L)
        if t_l>0:
            out[i, :t_l] = seq[:t_l]
    return out