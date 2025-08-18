import os
import numpy as np
from src.config import *
from src.preprocessing.load_wesad import load_wesad
from src.preprocessing.feature_selection import select_top_features
from src.preprocessing.normalize import normalize_data
from src.preprocessing.partition_data import partition_iid, partition_noniid_label_skew, save_clients_npz

if __name__ == "__main__":
    print("Loading WESAD dataset...")
    X, y = load_wesad(RAW_DIR)

    print("Selecting top features...")
    X_selected = select_top_features(X, y, top_k=10)

    print("Normalizing data...")
    X_norm = normalize_data(X_selected)

    print(f"Partitioning into {NUM_CLIENTS} clients ({PARTITION_TYPE})...")
    if PARTITION_TYPE == "iid":
        clients = partition_iid(X_norm, y, num_clients=NUM_CLIENTS)
    else:
        clients = partition_noniid_label_skew(X_norm, y, num_clients=NUM_CLIENTS, n_classes=2)

    print("Saving processed clients...")
    save_clients_npz(clients, out_dir=CLIENTS_DIR)
    print(f"Preprocessing complete. Saved to {CLIENTS_DIR}")
