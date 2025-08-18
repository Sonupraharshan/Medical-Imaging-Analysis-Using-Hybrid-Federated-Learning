import json
import numpy as np
from pathlib import Path
from tabulate import tabulate

from src.config import *
from src.preprocessing.partition_data import load_clients_npz
from src.federated.base_fl import fedavg_train
from src.federated.cfl_fl import cfl_train
from src.federated.qfl_fl import qfl_train
from src.federated.aggregation import average_weights
from src.utils.visualization import plot_metrics
from src.utils.metrics import evaluate
from src.models.dnn_model import build_dnn

if __name__ == "__main__":
    clients = load_clients_npz(CLIENTS_DIR, num_clients=NUM_CLIENTS)
    if not clients:
        raise RuntimeError("No client data. Run preprocessing first.")
    input_dim = clients[0][0].shape[1]
    X_eval = np.vstack([c[0] for c in clients if len(c[0])])
    y_eval = np.hstack([c[1] for c in clients if len(c[1])])

    Path(MODELS_DIR).mkdir(parents=True, exist_ok=True)
    Path(LOGS_DIR).mkdir(parents=True, exist_ok=True)
    Path(PLOTS_DIR).mkdir(parents=True, exist_ok=True)

    summary = []

    # FedAvg
    print("\n=== FedAvg ===")
    fed_model, fed_logs = fedavg_train(
        clients, input_dim,
        comm_rounds=COMM_ROUNDS, local_epochs=LOCAL_EPOCHS,
        batch_size=BATCH_SIZE, lr=LEARNING_RATE, verbose=1
    )
    fed_model.save(f"{MODELS_DIR}/fedavg_global.keras")
    with open(f"{LOGS_DIR}/fedavg_metrics.json", "w") as f:
        json.dump(fed_logs, f, indent=2)
    plot_metrics(fed_logs, save_path=f"{PLOTS_DIR}/fedavg_metrics.png")
    preds = fed_model.predict(X_eval, verbose=0).reshape(-1)
    m = evaluate(y_eval, preds); summary.append(["FedAvg", m["accuracy"], m["precision"], m["recall"], m["f1"]])

    # CFL
    print("\n=== CFL ===")
    cluster_models, cfl_logs = cfl_train(
        clients, input_dim,
        comm_rounds=COMM_ROUNDS, local_epochs=LOCAL_EPOCHS,
        batch_size=BATCH_SIZE, lr=LEARNING_RATE, n_clusters=N_CLUSTERS, verbose=1
    )
    with open(f"{LOGS_DIR}/cfl_metrics.json", "w") as f:
        json.dump(cfl_logs, f, indent=2)

    # Plot CFL metrics (global average if available)
    if "global_avg" in cfl_logs.get("cluster_metrics", {}):
        gl = cfl_logs["cluster_metrics"]["global_avg"]
        rounds = cfl_logs["round"]
        # build a simple logs dict for plotting
        plot_logs = {"round": rounds}
    for k in ["accuracy", "precision", "recall", "f1"]:
        plot_logs[k] = [m[k] for m in gl]
        plot_metrics(plot_logs, save_path=f"{PLOTS_DIR}/cfl_metrics.png")
    m = evaluate(y_eval, preds); summary.append(["CFL", m["accuracy"], m["precision"], m["recall"], m["f1"]])

    # QFL
    print("\n=== QFL ===")
    qnn, qfl_logs = qfl_train(
        clients, input_dim,
        comm_rounds=QFL_COMM_ROUNDS, local_epochs=QFL_LOCAL_EPOCHS,
        batch_size=QFL_BATCH_SIZE, lr=QFL_LR,
        n_qubits=QFL_N_QUBITS, n_layers=QFL_N_LAYERS, verbose=1
    )
    np.save(f"{MODELS_DIR}/qfl_theta.npy", qnn.get_weights())
    with open(f"{LOGS_DIR}/qfl_metrics.json", "w") as f:
        json.dump(qfl_logs, f, indent=2)
    plot_metrics(qfl_logs, save_path=f"{PLOTS_DIR}/qfl_metrics.png")
    preds = qnn.predict_proba(X_eval)
    m = evaluate(y_eval, preds); summary.append(["QFL", m["accuracy"], m["precision"], m["recall"], m["f1"]])

    # Comparison table
    headers = ["Method", "Accuracy", "Precision", "Recall", "F1"]
    table = tabulate(summary, headers=headers, floatfmt=".4f")
    print("\n=== Comparison ===")
    print(table)
    with open(f"{RESULTS_DIR}/comparison_table.txt", "w") as f:
        f.write(table)
