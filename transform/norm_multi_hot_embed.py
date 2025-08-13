import numpy as np


def norm_multi_hot_embed(A, max_value):
    # A = np.asarray(A, dtype=np.float32)

    num_rows = A.shape[0]
    num_columns = max_value

    col_indices = np.arange(num_columns).reshape(1, -1)
    col_indices = np.repeat(col_indices, num_rows, axis=0)

    A_expanded = A.reshape(-1, 1)
    A_expanded = np.repeat(A_expanded, num_columns, axis=1)

    condition_mask = col_indices < A_expanded

    divisor = np.asarray(A_expanded, dtype=np.float32)
    divisor[A_expanded < 1.] = 1.

    B = np.where(condition_mask, 1 / divisor, 0.0)
    return B
