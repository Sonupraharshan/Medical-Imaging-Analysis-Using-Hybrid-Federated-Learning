from sklearn.preprocessing import StandardScaler

def normalize_data(X):
    scaler = StandardScaler()
    return scaler.fit_transform(X)
