import numpy as np
import os

def partition_iid(X, y, num_clients):
    data_per_client = len(X) // num_clients
    clients = []
    for i in range(num_clients):
        start, end = i * data_per_client, (i + 1) * data_per_client
        clients.append((X[start:end], y[start:end]))
    return clients

def partition_noniid_label_skew(X, y, num_clients, n_classes=2):
    # simple non-IID by sorting by label
    idx = np.argsort(y)
    X, y = X[idx], y[idx]
    data_per_client = len(X) // num_clients
    clients = []
    for i in range(num_clients):
        start, end = i * data_per_client, (i + 1) * data_per_client
        clients.append((X[start:end], y[start:end]))
    return clients

def save_clients_npz(clients, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for i, (X, y) in enumerate(clients):
        np.savez(f"{out_dir}/client_{i}.npz", x=X, y=y)

def load_clients_npz(data_dir, num_clients):
    clients = []
    for i in range(num_clients):
        data = np.load(f"{data_dir}/client_{i}.npz")
        clients.append((data["x"], data["y"]))
    return clients
