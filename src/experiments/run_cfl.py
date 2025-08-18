import json
from pathlib import Path
from src.config import *
from src.preprocessing.partition_data import load_clients_npz
from src.federated.cfl_fl import cfl_train
from src.federated.aggregation import average_weights
from src.models.dnn_model import build_dnn
from src.utils.visualization import plot_metrics
from src.utils.metrics import evaluate

if __name__ == "__main__":
    clients = load_clients_npz(CLIENTS_DIR, num_clients=NUM_CLIENTS)
    if not clients:
        raise RuntimeError("No client data. Run preprocessing first.")
    input_dim = clients[0][0].shape[1]

    cluster_models, logs = cfl_train(
        clients, input_dim,
        comm_rounds=COMM_ROUNDS,
        local_epochs=LOCAL_EPOCHS,
        batch_size=BATCH_SIZE,
        lr=LEARNING_RATE,
        n_clusters=N_CLUSTERS,
        verbose=1
    )

    Path(MODELS_DIR).mkdir(parents=True, exist_ok=True)
    Path(LOGS_DIR).mkdir(parents=True, exist_ok=True)
    Path(PLOTS_DIR).mkdir(parents=True, exist_ok=True)

    # save cluster models
    for cid, m in cluster_models.items():
        m.save(f"{MODELS_DIR}/cfl_cluster_{cid}.keras")

    with open(f"{LOGS_DIR}/cfl_metrics.json", "w") as f:
        json.dump(logs, f, indent=2)

    # plot global-avg metrics if present
    if "global_avg" in logs.get("cluster_metrics", {}):
        gl = logs["cluster_metrics"]["global_avg"]
        rounds = logs["round"]
        # build a simple logs dict for plotting
        plot_logs = {"round": rounds}
        for k in ["accuracy", "precision", "recall", "f1"]:
            plot_logs[k] = [m[k] for m in gl]
        plot_metrics(plot_logs, save_path=f"{PLOTS_DIR}/cfl_metrics.png")

    print("Saved CFL artifacts.")
