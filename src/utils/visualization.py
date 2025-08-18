import matplotlib.pyplot as plt
from pathlib import Path

def plot_metrics(logs, save_path):
    rounds = logs.get("round", [])
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8,5))
    for k in ["accuracy", "precision", "recall", "f1"]:
        if k in logs:
            plt.plot(rounds, logs[k], label=k.capitalize())
    plt.xlabel("Round"); plt.ylabel("Score"); plt.title("Training Metrics")
    plt.grid(True); plt.legend(); plt.tight_layout()
    plt.savefig(save_path); plt.close()
    