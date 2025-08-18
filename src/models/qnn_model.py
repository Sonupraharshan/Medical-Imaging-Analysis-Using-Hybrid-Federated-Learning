import numpy as np
import pennylane as qml
from src.config import QFL_N_QUBITS, QFL_N_LAYERS

def build_qnn(input_dim, n_qubits=None, n_layers=None, seed=42):
    # Safety caps
    n_qubits = int(n_qubits or QFL_N_QUBITS or input_dim)
    n_qubits = max(1, min(n_qubits, input_dim, 8))   # hard cap 8 for CPU sim
    n_layers = int(n_layers or QFL_N_LAYERS or 1)
    rng = np.random.RandomState(seed)

    # Use Lightning backend if installed (fast). Fallback to default.qubit.
    dev_name = "lightning.qubit" if "lightning" in qml.plugins.list_plugins() else "default.qubit"
    dev = qml.device(dev_name, wires=n_qubits, shots=None)

    @qml.qnode(dev, interface="autograd", diff_method="backprop")
    def circuit(x, weights):
        # angle-embed up to n_qubits features
        x = np.asarray(x, dtype=float)
        features = x[:n_qubits]
        qml.templates.AngleEmbedding(features, wires=range(n_qubits))
        # variational ansatz with trainable weights
        qml.templates.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return qml.expval(qml.PauliZ(0))

    # Initialize weights for StronglyEntanglingLayers: shape (n_layers, n_qubits, 3)
    weights_shape = (n_layers, n_qubits, 3)
    init_weights = rng.normal(scale=0.1, size=weights_shape).astype(float)

    # simple predict wrapper (returns float in [ -1,1 ], convert later)
    def predict_batch(X, weights):
        return np.array([circuit(x, weights) for x in X], dtype=float).reshape(-1)

    return circuit, init_weights, predict_batch

class QNNBinary:
    """
    Small variational quantum classifier (angle encoding + Rot layers + ring entanglement).
    """

    def __init__(self, n_features, n_qubits=None, n_layers=2, lr=0.05, seed=42):
        self.n_features = n_features
        self.n_qubits = n_qubits or n_features
        self.n_layers = n_layers
        self.lr = lr
        self.rng = np.random.RandomState(seed)

        self.dev = qml.device("default.qubit", wires=self.n_qubits)
        self.theta = 0.01 * self.rng.randn(self.n_layers, self.n_qubits, 3)

        @qml.qnode(self.dev, interface="autograd")
        def circuit(x, theta):
            x_pad = np.zeros(self.n_qubits)
            x_pad[: min(len(x), self.n_qubits)] = x[: self.n_qubits]
            for i in range(self.n_qubits):
                qml.RX(x_pad[i], wires=i)
            for l in range(self.n_layers):
                for q in range(self.n_qubits):
                    qml.Rot(theta[l, q, 0], theta[l, q, 1], theta[l, q, 2], wires=q)
                for q in range(self.n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])
            return qml.expval(qml.PauliZ(0))
        self._circuit = circuit
        self._opt = qml.GradientDescentOptimizer(stepsize=self.lr)

    def _scores(self, X):
        logits = np.array([self._circuit(x, self.theta) for x in X], dtype=float).reshape(-1)
        z = 3.0 * (-logits)  # map [-1,1] -> [-3,3]
        return 1.0 / (1.0 + np.exp(-z))

    def predict_proba(self, X):
        return self._scores(X)

    def train_one_epoch(self, X, y, batch_size=16):
        n = len(y)
        idx = np.arange(n)
        self.rng.shuffle(idx)
        X, y = X[idx], y[idx]

        def loss_fn(theta, xb, yb):
            preds = np.array([self._circuit(x, theta) for x in xb], dtype=float).reshape(-1)
            z = 3.0 * (-preds)
            p = 1.0 / (1.0 + np.exp(-z))
            eps = 1e-7
            p = np.clip(p, eps, 1 - eps)
            yb = yb.astype(float)
            return -(yb * np.log(p) + (1 - yb) * np.log(1 - p)).mean()

        for s in range(0, n, batch_size):
            e = min(n, s + batch_size)
            xb, yb = X[s:e], y[s:e]
            self.theta = self._opt.step(lambda th: loss_fn(th, xb, yb), self.theta)

    def get_weights(self):
        return np.copy(self.theta)

    def set_weights(self, theta):
        self.theta = np.array(theta, dtype=float)
