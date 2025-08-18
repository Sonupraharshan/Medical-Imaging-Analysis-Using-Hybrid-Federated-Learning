import numpy as np
from src.models.qnn_model import QNNBinary
from src.utils.metrics import evaluate

def _avg_params(param_list):
    arr = np.stack(param_list, axis=0)  # (clients, L, Q, 3)
    return arr.mean(axis=0)

def qfl_train(clients, input_dim, comm_rounds=5, local_epochs=1, batch_size=16, lr=0.05, n_qubits=None, n_layers=2, verbose=1):
    qnn = QNNBinary(n_features=input_dim, n_qubits=n_qubits, n_layers=n_layers, lr=lr)

    X_eval = np.vstack([c[0] for c in clients if len(c[0])])
    y_eval = np.hstack([c[1] for c in clients if len(c[1])])

    logs = {"round": [], "accuracy": [], "precision": [], "recall": [], "f1": []}

    for r in range(comm_rounds):
        local_params = []
        for Xc, yc in clients:
            if len(yc) == 0:
                local_params.append(qnn.get_weights())
                continue
            qm = QNNBinary(n_features=input_dim, n_qubits=n_qubits, n_layers=n_layers, lr=lr)
            qm.set_weights(qnn.get_weights())
            for _ in range(local_epochs):
                qm.train_one_epoch(Xc, yc, batch_size=batch_size)
            local_params.append(qm.get_weights())

        qnn.set_weights(_avg_params(local_params))

        preds = qnn.predict_proba(X_eval)
        m = evaluate(y_eval, preds)
        logs["round"].append(r + 1)
        for k in ["accuracy", "precision", "recall", "f1"]:
            logs[k].append(float(m[k]))
        if verbose:
            print(f"[QFL {r+1}/{comm_rounds}] acc={m['accuracy']:.4f} prec={m['precision']:.4f} "
                  f"rec={m['recall']:.4f} f1={m['f1']:.4f}")

    return qnn, logs
