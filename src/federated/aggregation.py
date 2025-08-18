import numpy as np

def average_weights(weight_list):
    """FedAvg: element-wise mean of model weights across clients."""
    avg = []
    for layer_params in zip(*weight_list):
        stacked = np.stack(layer_params, axis=0)
        avg.append(stacked.mean(axis=0))
    return avg
