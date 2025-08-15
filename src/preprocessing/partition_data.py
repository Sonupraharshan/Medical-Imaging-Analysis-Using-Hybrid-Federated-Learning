"""
Simple IID and non-IID partition helpers.
Expect X (n_samples, n_features) and y (n_samples,)
Outputs: list of (X_client, y_client) for num_clients
"""
import numpy as np
from math import ceil
from pathlib import Path
import os

def partition_iid(X, y, num_clients=14, seed=42):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(y))
    Xs = np.array_split(X[idx], num_clients)
    ys = np.array_split(y[idx], num_clients)
    return list(zip(Xs, ys))

def partition_noniid_label_skew(X, y, num_clients=14):
    # sort by label then chunk to create label-skew non-iid split
    idx_sorted = np.argsort(y)
    sorted_X, sorted_y = X[idx_sorted], y[idx_sorted]
    # chunk in unequal pieces to introduce skew
    client_data = []
    n = len(y)
    # create skew sizes: many small, few large
    sizes = [1]*num_clients
    # distribute remaining
    remaining = n - num_clients
    i = 0
    while remaining > 0:
        sizes[i % num_clients] += 1
        remaining -= 1
        i += 1
    start = 0
    for s in sizes:
        end = start + s
        client_data.append((sorted_X[start:end], sorted_y[start:end]))
        start = end
    return client_data

# small utility to save client files
def save_clients_npz(clients, out_dir="data/processed/clients"):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for i, (Xc, yc) in enumerate(clients):
        npz_path = Path(out_dir)/f"client_{i}.npz"
        np.savez_compressed(npz_path, X=Xc, y=yc)
    return out_dir

def load_clients_npz(in_dir="data/processed/clients", num_clients=None):
    files = sorted(Path(in_dir).glob("client_*.npz"))
    if num_clients is not None:
        files = files[:num_clients]
    clients = []
    for f in files:
        data = np.load(f)
        clients.append((data['X'], data['y']))
    return clients
