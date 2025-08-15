import numpy as np

def min_max_scale(X):
    X = np.array(X, dtype=float)
    min_ = X.min(axis=0)
    max_ = X.max(axis=0)
    denom = (max_ - min_)
    denom[denom == 0] = 1.0
    return (X - min_) / denom
