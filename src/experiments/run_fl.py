import json
from pathlib import Path
from src.config import *
from src.preprocessing.partition_data import load_clients_npz
from src.federated.base_fl import fedavg_train
from src.utils.visualization import plot_metrics

if __name__ == "__main__":
    clients = load_clients_npz(CLIENTS_DIR, num_clients=NUM_CLIENTS)
    if not clients:
        raise RuntimeError("No client data. Run preprocessing first.")
    input_dim = clients[0][0].shape[1]

    model, logs = fedavg_train(
        clients, input_dim,
        comm_rounds=COMM_ROUNDS,
        local_epochs=LOCAL_EPOCHS,
        batch_size=BATCH_SIZE,
        lr=LEARNING_RATE,
        verbose=1
    )

    Path(MODELS_DIR).mkdir(parents=True, exist_ok=True)
    Path(LOGS_DIR).mkdir(parents=True, exist_ok=True)
    Path(PLOTS_DIR).mkdir(parents=True, exist_ok=True)

    model.save(f"{MODELS_DIR}/fedavg_global.keras")
    with open(f"{LOGS_DIR}/fedavg_metrics.json", "w") as f:
        json.dump(logs, f, indent=2)
    plot_metrics(logs, save_path=f"{PLOTS_DIR}/fedavg_metrics.png")

    print("Saved FedAvg artifacts.")
