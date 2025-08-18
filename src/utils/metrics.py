import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def binarize(scores, thresh=0.5):
    scores = np.asarray(scores).reshape(-1)
    return (scores >= thresh).astype(int)

def evaluate(y_true, y_scores, thresh=0.5):
    y_pred = binarize(y_scores, thresh)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
