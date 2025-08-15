"""
Run a quick FedAvg smoke test using synthetic data if real data is not present.
"""
import numpy as np
from src.config import *
from src.federated.base_fl import fedavg_train
from src.preprocessing.partition_data import partition_iid, partition_noniid_label_skew, save_clients_npz

def make_synthetic_data(n_samples=1000, n_features=20):
    rng = np.random.RandomState(42)
    X = rng.randn(n_samples, n_features)
    # simple separable labels
    y = (X[:, 0] + X[:, 1] * 0.5 > 0).astype(int)
    return X, y

if __name__ == "__main__":
    # try to load processed clients; if none exist, run synthetic smoke test
    try:
        import os
        from src.preprocessing.partition_data import load_clients_npz
        clients = load_clients_npz("data/processed/clients", num_clients=NUM_CLIENTS)
        if not clients:
            raise FileNotFoundError
        print("Loaded processed client files.")
    except Exception:
        print("No processed clients found; creating synthetic data for smoke test.")
        X, y = make_synthetic_data(n_samples=2000, n_features=20)
        clients = partition_iid(X, y, num_clients=NUM_CLIENTS)
        save_clients_npz(clients, out_dir="data/processed/clients")

    input_dim = clients[0][0].shape[1]
    global_model, logs = fedavg_train(clients, input_dim, comm_rounds=COMM_ROUNDS,
                                      local_epochs=LOCAL_EPOCHS, batch_size=BATCH_SIZE, lr=LEARNING_RATE)
    # save model
    import os
    os.makedirs("results/models", exist_ok=True)
    global_model.save("results/models/global_fl.h5")
    print("Saved global model to results/models/global_fl.h5")
