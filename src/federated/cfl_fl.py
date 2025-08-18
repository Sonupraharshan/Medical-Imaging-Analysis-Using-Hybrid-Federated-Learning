import numpy as np
from sklearn.cluster import KMeans
from src.models.dnn_model import build_dnn
from src.federated.aggregation import average_weights
from src.utils.metrics import evaluate

def _flatten(weights):
    return np.concatenate([w.ravel() for w in weights], axis=0)

def _client_updates(clients, base_weights, input_dim, local_epochs, batch_size, lr):
    updates, new_weights = [], []
    for Xc, yc in clients:
        if len(yc) == 0:
            if not updates and base_weights:
                updates.append(np.zeros_like(_flatten(base_weights)))
            else:
                updates.append(np.zeros_like(updates[0]))
            new_weights.append(base_weights)
            continue
        m = build_dnn(input_dim, lr=lr)
        m.set_weights(base_weights)
        m.fit(Xc, yc, epochs=local_epochs, batch_size=batch_size, verbose=0)
        nw = m.get_weights()
        updates.append(_flatten(nw) - _flatten(base_weights))
        new_weights.append(nw)
    return np.stack(updates, axis=0), new_weights

def cfl_train(clients, input_dim, comm_rounds=10, local_epochs=2, batch_size=32, lr=1e-3, n_clusters=2, verbose=1):
    init = build_dnn(input_dim, lr=lr)
    base_w = init.get_weights()

    X_eval = np.vstack([c[0] for c in clients if len(c[0])])
    y_eval = np.hstack([c[1] for c in clients if len(c[1])])

    cluster_models = {}
    logs = {"round": [], "cluster_metrics": {}}

    for r in range(comm_rounds):
        upd_mat, client_w = _client_updates(clients, base_w, input_dim, local_epochs, batch_size, lr)

        k = min(n_clusters, max(1, upd_mat.shape[0]))
        labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(upd_mat)
        clusters = {}
        for i, lab in enumerate(labels):
            clusters.setdefault(lab, []).append(i)

        round_metrics = {}
        for cid, idxs in clusters.items():
            agg_w = average_weights([client_w[i] for i in idxs])
            if cid not in cluster_models:
                cluster_models[cid] = build_dnn(input_dim, lr=lr)
            cluster_models[cid].set_weights(agg_w)
            Xc = np.vstack([clients[i][0] for i in idxs if len(clients[i][0])])
            yc = np.hstack([clients[i][1] for i in idxs if len(clients[i][1])])
            preds = cluster_models[cid].predict(Xc, verbose=0).reshape(-1)
            m = evaluate(yc, preds)
            round_metrics[cid] = m

        if cluster_models:
            base_w = average_weights([cluster_models[c].get_weights() for c in cluster_models])

        pseudo = build_dnn(input_dim, lr=lr)
        pseudo.set_weights(base_w)
        preds_g = pseudo.predict(X_eval, verbose=0).reshape(-1)
        m_g = evaluate(y_eval, preds_g)

        logs["round"].append(r + 1)
        for cid, m in round_metrics.items():
            logs["cluster_metrics"].setdefault(str(cid), []).append(
                {k: float(m[k]) for k in ["accuracy","precision","recall","f1"]}
            )
        logs["cluster_metrics"].setdefault("global_avg", []).append(
            {k: float(m_g[k]) for k in ["accuracy","precision","recall","f1"]}
        )

        if verbose:
            msg = f"[CFL {r+1}/{comm_rounds}] global acc={m_g['accuracy']:.4f} f1={m_g['f1']:.4f}"
            for cid, m in round_metrics.items():
                msg += f" | C{cid} acc={m['accuracy']:.4f} f1={m['f1']:.4f}"
            print(msg)

    return cluster_models, logs
