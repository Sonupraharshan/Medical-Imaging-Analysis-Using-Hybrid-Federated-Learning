import json
from pathlib import Path
from src.config import *
from src.preprocessing.partition_data import load_clients_npz
from src.federated.qfl_fl import qfl_train
from src.utils.visualization import plot_metrics
import numpy as np

if __name__ == "__main__":
    clients = load_clients_npz(CLIENTS_DIR, num_clients=NUM_CLIENTS)
    if not clients:
        raise RuntimeError("No client data. Run preprocessing first.")
    input_dim = clients[0][0].shape[1]

    qnn, logs = qfl_train(
        clients, input_dim,
        comm_rounds=QFL_COMM_ROUNDS,
        local_epochs=QFL_LOCAL_EPOCHS,
        batch_size=QFL_BATCH_SIZE,
        lr=QFL_LR,
        n_qubits=QFL_N_QUBITS,
        n_layers=QFL_N_LAYERS,
        verbose=1
    )

    Path(MODELS_DIR).mkdir(parents=True, exist_ok=True)
    Path(LOGS_DIR).mkdir(parents=True, exist_ok=True)
    Path(PLOTS_DIR).mkdir(parents=True, exist_ok=True)

    np.save(f"{MODELS_DIR}/qfl_theta.npy", qnn.get_weights())
    with open(f"{LOGS_DIR}/qfl_metrics.json", "w") as f:
        json.dump(logs, f, indent=2)
    plot_metrics(logs, save_path=f"{PLOTS_DIR}/qfl_metrics.png")

    print("Saved QFL artifacts.")
