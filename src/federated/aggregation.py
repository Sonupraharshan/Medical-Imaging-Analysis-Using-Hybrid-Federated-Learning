import numpy as np

def average_weights(weight_list):
    """
    weight_list: list of model.get_weights() outputs (list of numpy arrays)
    returns averaged weights of same shape
    """
    avg_weights = []
    for weights_tuple in zip(*weight_list):
        # weights_tuple is a tuple of numpy arrays for a single weight matrix
        stacked = np.stack([w for w in weights_tuple], axis=0)
        avg = np.mean(stacked, axis=0)
        avg_weights.append(avg)
    return avg_weights
