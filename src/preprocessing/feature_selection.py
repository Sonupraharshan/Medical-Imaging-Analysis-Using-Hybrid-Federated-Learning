"""
Select top features using RandomForest and ExtraTrees; return intersection of top-k.
Requires: data (X numpy) and labels (y numpy)
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

def select_top_features(X, y, top_k=10, random_state=42):
    rf = RandomForestClassifier(n_estimators=200, random_state=random_state)
    et = ExtraTreesClassifier(n_estimators=200, random_state=random_state)

    rf.fit(X, y)
    et.fit(X, y)

    rf_idx = np.argsort(rf.feature_importances_)[::-1][:top_k]
    et_idx = np.argsort(et.feature_importances_)[::-1][:top_k]

    intersect = np.intersect1d(rf_idx, et_idx)
    # if intersection too small, pad with rf top features
    if len(intersect) < top_k:
        needed = top_k - len(intersect)
        candidates = [i for i in rf_idx if i not in intersect]
        intersect = np.concatenate([intersect, candidates[:needed]])

    selected_indices = np.sort(intersect)  # return sorted indices
    return selected_indices
