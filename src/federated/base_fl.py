import numpy as np
from src.models.dnn_model import build_dnn
from src.federated.aggregation import average_weights
from src.utils.metrics import evaluate

def fedavg_train(clients, input_dim, comm_rounds=10, local_epochs=2, batch_size=32, lr=1e-3, verbose=1):
    """Standard FedAvg loop."""
    global_model = build_dnn(input_dim, lr=lr)
    global_weights = global_model.get_weights()
    logs = {"round": [], "accuracy": [], "precision": [], "recall": [], "f1": []}

    X_eval = np.vstack([c[0] for c in clients if len(c[0])])
    y_eval = np.hstack([c[1] for c in clients if len(c[1])])

    for r in range(comm_rounds):
        local_weights = []
        for Xc, yc in clients:
            if len(yc) == 0:
                continue
            m = build_dnn(input_dim, lr=lr)
            m.set_weights(global_weights)
            m.fit(Xc, yc, epochs=local_epochs, batch_size=batch_size, verbose=0)
            local_weights.append(m.get_weights())

        if not local_weights:
            break

        global_weights = average_weights(local_weights)
        global_model.set_weights(global_weights)

        preds = global_model.predict(X_eval, verbose=0).reshape(-1)
        met = evaluate(y_eval, preds)
        logs["round"].append(r + 1)
        for k in ["accuracy", "precision", "recall", "f1"]:
            logs[k].append(float(met[k]))

        if verbose:
            print(f"[FedAvg {r+1}/{comm_rounds}] acc={met['accuracy']:.4f} "
                  f"prec={met['precision']:.4f} rec={met['recall']:.4f} f1={met['f1']:.4f}")

    return global_model, logs
