import numpy as np
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

def select_top_features(X, y, top_k=10):
    """
    Uses RandomForest + ExtraTrees to rank features and select top_k
    """
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    et = ExtraTreesClassifier(n_estimators=100, random_state=42)
    rf.fit(X, y)
    et.fit(X, y)
    importances = rf.feature_importances_ + et.feature_importances_
    idx = np.argsort(importances)[::-1][:top_k]
    return X[:, idx]
