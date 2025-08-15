import copy
from src.models.dnn_model import build_dnn
from src.federated.aggregation import average_weights
from src.utils.metrics import evaluate
import numpy as np

def fedavg_train(clients, input_dim, comm_rounds=10, local_epochs=1, batch_size=32, lr=0.00025, verbose=1):
    """
    clients: list of (X_client, y_client)
    returns: trained global model and log dict
    """
    # initialize global model
    global_model = build_dnn(input_dim, lr=lr)
    global_weights = global_model.get_weights()

    logs = {"round": [], "val_accuracy": []}

    # dummy aggregated validation: optionally build global validation set
    X_all = np.vstack([c[0] for c in clients if len(c[0])>0])
    y_all = np.hstack([c[1] for c in clients if len(c[1])>0])

    for r in range(comm_rounds):
        local_weights = []
        for (Xc, yc) in clients:
            # skip empty client
            if len(yc) == 0:
                continue
            client_model = build_dnn(input_dim, lr=lr)
            client_model.set_weights(global_weights)
            client_model.fit(Xc, yc, epochs=local_epochs, batch_size=batch_size, verbose=0)
            local_weights.append(client_model.get_weights())

        if not local_weights:
            break

        # average and update global
        global_weights = average_weights(local_weights)
        global_model.set_weights(global_weights)

        # evaluate on aggregated data (quick metric)
        preds = global_model.predict(X_all, verbose=0)
        m = evaluate(y_all, preds)
        logs["round"].append(r)
        logs["val_accuracy"].append(m["accuracy"])
        if verbose:
            print(f"[Round {r+1}/{comm_rounds}] val_acc={m['accuracy']:.4f} prec={m['precision']:.4f} recall={m['recall']:.4f}")

    return global_model, logs
